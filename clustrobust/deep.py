"""Optional deep-clustering wrappers (require PyTorch).

These register only when torch is importable, keeping the core install light.
Two methods are provided:

  * ``ae_kmeans``  - train a small autoencoder, run k-means on the embedding.
  * ``dec_lite``   - the above plus a short DEC-style refinement of the embedding
    against a sharpened target distribution.

Both expose the same ``fit_predict`` interface as the classical estimators, so
the perturbation/metric machinery treats them identically. Robustness of deep
clustering is under-studied, which is exactly why having them in the same battery
is worth the dependency.
"""
from __future__ import annotations

import numpy as np


def _make_torch_bits():
    import torch
    import torch.nn as nn

    class AE(nn.Module):
        def __init__(self, d_in, d_emb=10, hidden=(256, 64)):
            super().__init__()
            h1, h2 = hidden
            self.enc = nn.Sequential(
                nn.Linear(d_in, h1), nn.ReLU(),
                nn.Linear(h1, h2), nn.ReLU(),
                nn.Linear(h2, d_emb),
            )
            self.dec = nn.Sequential(
                nn.Linear(d_emb, h2), nn.ReLU(),
                nn.Linear(h2, h1), nn.ReLU(),
                nn.Linear(h1, d_in),
            )

        def forward(self, x):
            z = self.enc(x)
            return self.dec(z), z

    return torch, nn, AE


class _DeepCluster:
    def __init__(self, k, seed, mode="ae_kmeans", d_emb=10, epochs=50, dec_epochs=20):
        self.k = k
        self.seed = seed
        self.mode = mode
        self.d_emb = d_emb
        self.epochs = epochs
        self.dec_epochs = dec_epochs

    def fit_predict(self, X):
        import torch
        from sklearn.cluster import KMeans

        torch, nn, AE = _make_torch_bits()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        Xt = torch.tensor(np.asarray(X, dtype=np.float32))
        d_emb = int(min(self.d_emb, max(2, X.shape[1])))
        model = AE(X.shape[1], d_emb)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            xr, _z = model(Xt)
            loss = loss_fn(xr, Xt)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            Z = model.enc(Xt).cpu().numpy()
        km = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit(Z)
        if self.mode == "ae_kmeans":
            return km.labels_

        # DEC-lite refinement: pull embeddings toward sharpened cluster targets.
        centers = torch.tensor(km.cluster_centers_, dtype=torch.float32, requires_grad=True)
        opt2 = torch.optim.Adam(list(model.enc.parameters()) + [centers], lr=1e-3)
        for _ in range(self.dec_epochs):
            opt2.zero_grad()
            z = model.enc(Xt)
            q = 1.0 / (1.0 + torch.cdist(z, centers) ** 2)
            q = q / q.sum(1, keepdim=True)
            w = (q ** 2) / q.sum(0, keepdim=True)
            p = (w / w.sum(1, keepdim=True)).detach()
            kl = (p * (torch.log(p + 1e-9) - torch.log(q + 1e-9))).sum(1).mean()
            kl.backward()
            opt2.step()
        with torch.no_grad():
            z = model.enc(Xt)
            q = 1.0 / (1.0 + torch.cdist(z, centers) ** 2)
            labels = q.argmax(1).cpu().numpy()
        return labels


def register(ALGORITHMS, ClusterAlgo):
    import torch  # noqa: F401  - raises if unavailable, caller catches

    def _ae_kmeans(k, seed):
        return _DeepCluster(k, seed, mode="ae_kmeans")

    def _dec_lite(k, seed):
        return _DeepCluster(k, seed, mode="dec_lite")

    ALGORITHMS.register(
        "ae_kmeans",
        ClusterAlgo("ae_kmeans", _ae_kmeans, needs_k=True, stochastic=True, standardize=True, max_n=50000),
    )
    ALGORITHMS.register(
        "dec_lite",
        ClusterAlgo("dec_lite", _dec_lite, needs_k=True, stochastic=True, standardize=True, max_n=50000),
    )
