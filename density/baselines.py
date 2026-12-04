"""Mahalanobis and Gaussian-mixture baselines in the embedding spaces of the kernel heads.

Each baseline is fitted on the support rows of a head after that head's own preprocessing, so only the last step
differs from the head (GP posterior variance against all support points vs. a parametric density of the support):
  ctx  KV-Ctx projection: standardize, PCA (<= 512 components), Ledoit-Wolf scaling per component
  dec  KV-Dec preprocessing: standardize, full Ledoit-Wolf whitening
Scores (higher = less familiar):
  maha  squared Mahalanobis distance to the support mean (Ledoit-Wolf covariance)
  gmm   negative log-likelihood under a Gaussian mixture with full covariances on the first 64 principal components;
        number of components chosen by BIC from {1, 2, 4, 8, 16, 32}
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

GMM_DIMS, GMM_K = 64, (1, 2, 4, 8, 16, 32)


class Baselines:
    """Both baselines fitted on support rows z (n, d) of one head's space."""

    def __init__(self, z: np.ndarray):
        z = np.asarray(z, dtype=np.float64)
        self.mean = z.mean(0)
        self.precision = LedoitWolf().fit(z).precision_
        dims = min(GMM_DIMS, z.shape[1], len(z) - 1)
        self.pca = PCA(n_components=dims, random_state=0).fit(z)
        p = self.pca.transform(z)
        fits = []
        for k in GMM_K:
            if k * (dims + dims * (dims + 1) / 2) >= len(p) * dims:  # far more parameters than data
                continue
            g = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=0, max_iter=300).fit(p)
            fits.append((g.bic(p), k, g))
        self.gmm_bic, self.gmm_k, self.gmm = min(fits, key=lambda f: f[0])

    def score(self, z: np.ndarray) -> dict:
        z = np.asarray(z, dtype=np.float64)
        d = z - self.mean
        return {"maha": np.einsum("ij,jk,ik->i", d, self.precision, d),
                "gmm": -self.gmm.score_samples(self.pca.transform(z))}
