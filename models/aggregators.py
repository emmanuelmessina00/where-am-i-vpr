"""Aggregation layers used by the VPR descriptor model."""

import math

import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
from torch import nn


class GeM(nn.Module):
    """Generalized-mean pooling over spatial activations."""

    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        if p <= 0:
            raise ValueError("GeM p must be positive.")
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, features):
        clamped = features.clamp(min=self.eps)
        p = self.p.clamp(min=self.eps)
        pooled = clamped.pow(p).mean(dim=(-2, -1))
        return pooled.pow(1.0 / p).unsqueeze(-1).unsqueeze(-1)


class NetVLAD(nn.Module):
    """NetVLAD aggregation with trainable soft assignments and centroids."""

    def __init__(self, num_channels, num_clusters=64, normalize_input=True):
        super().__init__()
        if num_channels < 1 or num_clusters < 1:
            raise ValueError("NetVLAD channel and cluster counts must be positive.")
        self.num_channels = num_channels
        self.num_clusters = num_clusters
        self.normalize_input = normalize_input
        self.assignment = nn.Conv2d(num_channels, num_clusters, kernel_size=1)
        self.centroids = nn.Parameter(torch.rand(num_clusters, num_channels))
        self.alpha = 1.0
        self.register_buffer("_initialized", torch.tensor(False))

    @property
    def output_dim(self):
        return self.num_clusters * self.num_channels

    @torch.no_grad()
    def initialize_clusters(self, local_features, seed=42):
        """Initialize centroids and assignments with k-means on training features."""
        local_features = F.normalize(
            torch.as_tensor(local_features, dtype=torch.float32), dim=1
        ).cpu().numpy()
        if local_features.shape[0] < self.num_clusters:
            raise ValueError(
                f"NetVLAD initialization requires at least {self.num_clusters} "
                "local feature vectors."
            )
        kmeans = MiniBatchKMeans(
            n_clusters=self.num_clusters,
            random_state=seed,
            n_init=5,
            batch_size=min(8192, len(local_features)),
        )
        kmeans.fit(local_features)
        centroids = torch.from_numpy(kmeans.cluster_centers_.astype("float32"))
        centroids = F.normalize(centroids, dim=1)

        distances = torch.cdist(torch.from_numpy(local_features), centroids).square()
        if self.num_clusters == 1:
            self.alpha = 100.0
        else:
            nearest = distances.kthvalue(2, dim=1).values
            nearest_label = distances.argmin(dim=1)
            assigned = distances.gather(1, nearest_label.unsqueeze(1)).squeeze(1)
            gap = nearest - assigned
            gap = gap[torch.isfinite(gap) & (gap > 0)]
            self.alpha = float(
                -math.log(0.01) / gap.mean().item() if len(gap) else 100.0
            )

        self.centroids.copy_(centroids.to(self.centroids.device))
        self.assignment.weight.copy_(
            (2.0 * self.alpha * centroids).unsqueeze(-1).unsqueeze(-1).to(
                self.assignment.weight.device
            )
        )
        self.assignment.bias.copy_(
            (-self.alpha * centroids.square().sum(dim=1)).to(
                self.assignment.bias.device
            )
        )
        self._initialized.fill_(True)

    def forward(self, features):
        batch_size, channels = features.shape[:2]
        if channels != self.num_channels:
            raise ValueError(
                f"NetVLAD expected {self.num_channels} channels, got {channels}."
            )
        if not bool(self._initialized):
            raise RuntimeError(
                "NetVLAD clusters are not initialized. Train with the provided "
                "training entry point or call initialize_clusters first."
            )

        if self.normalize_input:
            features = F.normalize(features, dim=1)
        assignments = F.softmax(self.assignment(features), dim=1).flatten(2)
        flattened = features.flatten(2)
        vlad = torch.empty(
            batch_size,
            self.num_clusters,
            self.num_channels,
            dtype=features.dtype,
            device=features.device,
        )
        for cluster_index in range(self.num_clusters):
            residual = flattened - self.centroids[cluster_index, :, None]
            vlad[:, cluster_index] = (
                residual * assignments[:, cluster_index, :].unsqueeze(1)
            ).sum(dim=-1)
        return F.normalize(F.normalize(vlad, dim=2).flatten(1), dim=1)


def _log_sinkhorn(scores, dustbin_score, num_iterations=20):
    """Return a log-domain Sinkhorn assignment for SALAD."""
    batch_size, num_features, num_clusters = scores.shape
    if num_features <= num_clusters:
        raise ValueError(
            "SALAD needs fewer clusters than spatial features: "
            f"{num_clusters} >= {num_features}."
        )
    log_scores = torch.cat(
        (
            scores,
            dustbin_score.expand(batch_size, num_features, 1),
        ),
        dim=-1,
    )
    log_source = scores.new_zeros(batch_size, num_features)
    log_target = scores.new_zeros(batch_size, num_clusters + 1)
    log_target[:, -1] = math.log(num_features - num_clusters)
    u = torch.zeros_like(log_source)
    v = torch.zeros_like(log_target)
    for _ in range(num_iterations):
        # Match reference SALAD: normalize cluster mass before feature mass.
        v = log_target - torch.logsumexp(log_scores + u.unsqueeze(2), dim=1)
        u = log_source - torch.logsumexp(log_scores + v.unsqueeze(1), dim=2)
    return log_scores + u.unsqueeze(2) + v.unsqueeze(1)


class SALAD(nn.Module):
    """CNN adaptation of Sinkhorn Algorithm for Locally Aggregated Descriptors."""

    def __init__(
        self,
        num_channels,
        num_clusters=64,
        cluster_dim=128,
        token_dim=256,
        dropout=0.3,
    ):
        super().__init__()
        if min(num_channels, num_clusters, cluster_dim, token_dim) < 1:
            raise ValueError("SALAD dimensions must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("SALAD dropout must be in [0, 1).")
        self.num_channels = num_channels
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.token_dim = token_dim
        dropout_layer = nn.Dropout(dropout) if dropout else nn.Identity()
        self.cluster_features = nn.Sequential(
            nn.Conv2d(num_channels, 512, 1),
            dropout_layer,
            nn.ReLU(),
            nn.Conv2d(512, cluster_dim, 1),
        )
        self.score = nn.Sequential(
            nn.Conv2d(num_channels, 512, 1),
            nn.Dropout(dropout) if dropout else nn.Identity(),
            nn.ReLU(),
            nn.Conv2d(512, num_clusters, 1),
        )
        self.token_features = nn.Sequential(
            nn.Linear(num_channels, 512),
            nn.ReLU(),
            nn.Linear(512, token_dim),
        )
        self.dustbin_score = nn.Parameter(torch.tensor(1.0))

    @property
    def output_dim(self):
        return self.num_clusters * self.cluster_dim + self.token_dim

    def forward(self, features):
        local_features = self.cluster_features(features).flatten(2)
        scores = self.score(features).flatten(2).transpose(1, 2)
        global_token = F.adaptive_avg_pool2d(features, 1).flatten(1)
        global_token = self.token_features(global_token)

        log_assignments = _log_sinkhorn(scores, self.dustbin_score, num_iterations=3)
        assignments = log_assignments[..., : self.num_clusters].exp().transpose(1, 2)
        clusters = torch.einsum("bcn,bkn->bkc", local_features, assignments)
        descriptor = torch.cat(
            (
                F.normalize(global_token, dim=1),
                F.normalize(clusters, dim=2).flatten(1),
            ),
            dim=1,
        )
        return F.normalize(descriptor, dim=1)
