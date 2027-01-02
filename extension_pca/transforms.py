import numpy as np
from sklearn.decomposition import PCA as SklearnPCA

from utils import l2_normalization


class BaseDescriptorTransform:
    def __init__(self, max_dim=None,eps=1e-6):
        self.mean = None
        self.projection= None
        self.max_dim = max_dim
        self.eps = eps

    def transform(self, descriptors, dim) -> np.ndarray:
        if self.mean is None or self.projection is None:
            raise RuntimeError("Transform must be fitted before calling transform.")
        if not (1 <= dim <= self.projection.shape[1]):
            raise ValueError(
                f"dim must be in [1, {self.projection.shape[1]}], got {dim}"
            )
        centered = descriptors - self.mean
        projected = centered @ self.projection[:, :dim]
        return l2_normalization(projected)


class PCA(BaseDescriptorTransform):
    def __init__(self, max_dim=None, eps=1e-6):
        super().__init__(max_dim=max_dim, eps=eps)

    def fit(self,X):
        pca= SklearnPCA(n_components=self.max_dim)
        pca.fit(X)
        self.mean = pca.mean_.astype(np.float32)
        self.projection = pca.components_.T.astype(np.float32)
        return self

class PCAWhitening(BaseDescriptorTransform):
    def __init__(self, max_dim=None, eps=1e-6):
        super().__init__(max_dim=max_dim, eps=eps)

    def fit(self,X):
        pca = SklearnPCA(n_components=self.max_dim)
        pca.fit(X)
        scale= 1.0/np.sqrt(np.maximum(pca.explained_variance_, 0.0)+self.eps)
        self.mean = pca.mean_.astype(np.float32)
        self.projection = (pca.components_.T * scale).astype(np.float32)
        return self

def _pair_covariance(X, pairs, chunk_size=4096):
    cov = np.zeros((X.shape[1], X.shape[1]), dtype=X.dtype)
    for start in range(0, len(pairs), chunk_size):
        chunk = pairs[start : start + chunk_size]
        diffs = X[chunk[:, 0]] - X[chunk[:, 1]]
        cov += diffs.T @ diffs
    return (1/len(pairs)) * cov

class LearnedWhitening(BaseDescriptorTransform):
    def __init__(self, max_dim=None, eps=1e-6):
        super().__init__(max_dim=max_dim, eps=eps)

    def fit(self,X,pos_pairs,neg_pairs):
        self.mean=np.mean(X,axis=0).astype(np.float32)
        Cs=_pair_covariance(X, pos_pairs)
        Cd=_pair_covariance(X, neg_pairs)

        eigvals_s, eigvecs_s = np.linalg.eigh(Cs)
        inv_sqrt_vals = 1.0 / np.sqrt(np.maximum(eigvals_s, 0.0) + self.eps)
        cs_inv_sqrt = (eigvecs_s * inv_sqrt_vals) @ eigvecs_s.T

        cd_tilde = cs_inv_sqrt @ Cd @ cs_inv_sqrt

        _, eigvecs_d = np.linalg.eigh(cd_tilde)
        eigvecs_d = eigvecs_d[:, ::-1]
        projection = cs_inv_sqrt @ eigvecs_d
        if self.max_dim is not None:
            projection = projection[:, :self.max_dim]
        self.projection = projection.astype(np.float32)
        return self