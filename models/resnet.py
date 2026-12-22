"""ResNet18 descriptor model with VPR aggregation layers."""

from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from models.aggregators import GeM, NetVLAD, SALAD


class ResNetDescriptor(nn.Module):
    def __init__(
        self,
        aggregation="gem",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet18",
        gem_p=3.0,
        netvlad_clusters=64,
        salad_clusters=64,
        salad_cluster_dim=128,
        salad_token_dim=256,
        salad_dropout=0.3,
        backbone_cut="conv4",
    ):
        super().__init__()
        if backbone_name != "resnet18":
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        if backbone_training not in {"frozen", "full", "conv4"}:
            raise ValueError(f"Unsupported backbone training mode: {backbone_training}")
        if aggregation not in {"gem", "avg", "netvlad", "salad"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")
        if backbone_cut not in {"conv4", "conv5"}:
            raise ValueError(f"Unsupported backbone cut: {backbone_cut}")

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        self.backbone = nn.Sequential(
            OrderedDict(
                (
                    ("conv1", resnet.conv1),
                    ("bn1", resnet.bn1),
                    ("relu", resnet.relu),
                    ("maxpool", resnet.maxpool),
                    ("conv2", resnet.layer1),
                    ("conv3", resnet.layer2),
                    ("conv4", resnet.layer3),
                )
            )
        )
        self.feature_dim = 256
        if backbone_cut == "conv5":
            self.backbone.add_module("conv5", resnet.layer4)
            self.feature_dim = 512
        self.backbone_training = backbone_training
        self.backbone_name = "resnet18"
        self.aggregation = aggregation
        self.aggregation_config = {
            "gem_p": float(gem_p),
            "netvlad_clusters": int(netvlad_clusters),
            "salad_clusters": int(salad_clusters),
            "salad_cluster_dim": int(salad_cluster_dim),
            "salad_token_dim": int(salad_token_dim),
            "salad_dropout": float(salad_dropout),
        }

        if aggregation == "avg":
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.output_dim = self.feature_dim
        elif aggregation == "gem":
            self.pool = GeM(p=gem_p)
            self.output_dim = self.feature_dim
        elif aggregation == "netvlad":
            self.pool = NetVLAD(self.feature_dim, num_clusters=netvlad_clusters)
            self.output_dim = self.pool.output_dim
        else:
            self.pool = SALAD(
                self.feature_dim,
                num_clusters=salad_clusters,
                cluster_dim=salad_cluster_dim,
                token_dim=salad_token_dim,
                dropout=salad_dropout,
            )
            self.output_dim = self.pool.output_dim

        if backbone_training == "full":
            trainable_backbone_modules = set(self.backbone._modules)
        elif backbone_training == "conv4":
            trainable_backbone_modules = {"conv4"}
        else:
            trainable_backbone_modules = set()
        for name, module in self.backbone.named_children():
            module.requires_grad_(name in trainable_backbone_modules)

    def forward(self, images):
        features = self.extract_features(images)
        descriptors = self.pool(features).flatten(1)
        return F.normalize(descriptors, p=2, dim=1)

    def extract_features(self, images):
        """Return ResNet18 activations after the last kept block (conv4 or conv5)."""
        return self.backbone(images)

    @torch.no_grad()
    def initialize_aggregation(self, local_features, seed=42):
        if self.aggregation != "netvlad":
            return
        self.pool.initialize_clusters(local_features, seed=seed)

    @property
    def aggregation_initialized(self):
        if self.aggregation == "netvlad":
            return bool(self.pool._initialized)
        return True

    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
