"""Autoencoder-based clustering (PyTorch, CPU-deterministic).

* AE + K-Means      : fully-connected autoencoder on flattened multi-attribute windows.
* CAE + K-Means     : 1-D convolutional autoencoder on (channels x time) windows.
* VAE + GMM         : variational autoencoder; Gaussian mixture on latent means.
* DEC               : Deep Embedded Clustering (Xie et al., 2016) initialised from the CAE,
                      with IDEC-style reconstruction regularisation (Guo et al., 2017).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from .conventional import BaseClusterer


# ---------------------------------------------------------------------------- networks
def _mlp(sizes, last_act=False):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    if not last_act:
        layers = layers[:-1]
    return nn.Sequential(*layers)


class MLPAE(nn.Module):
    def __init__(self, in_shape, latent=8, hidden=(128, 64)):
        super().__init__()
        self.in_shape = tuple(in_shape)
        d = int(np.prod(in_shape))
        self.enc = _mlp([d, *hidden, latent])
        self.dec = _mlp([latent, *reversed(hidden), d])

    def encode(self, x):
        return self.enc(x.flatten(1))

    def decode(self, z):
        return self.dec(z).view(-1, *self.in_shape)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class ConvAE(nn.Module):
    def __init__(self, in_shape, latent=8, channels=(32, 64)):
        super().__init__()
        C, W = in_shape
        c1, c2 = channels
        self.in_shape = (C, W)
        self.enc_conv = nn.Sequential(
            nn.Conv1d(C, c1, 5, padding=2), nn.GELU(),
            nn.Conv1d(c1, c1, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(c1, c2, 3, stride=2, padding=1), nn.GELU())
        with torch.no_grad():
            s = self.enc_conv(torch.zeros(1, C, W))
        self.c2, self.w4 = s.shape[1], s.shape[2]
        w2 = (W + 1) // 2
        self.fc_e = nn.Linear(self.c2 * self.w4, latent)
        self.fc_d = nn.Linear(latent, self.c2 * self.w4)
        self.dec_conv = nn.Sequential(
            nn.Upsample(size=w2, mode="linear", align_corners=False),
            nn.Conv1d(c2, c1, 3, padding=1), nn.GELU(),
            nn.Upsample(size=W, mode="linear", align_corners=False),
            nn.Conv1d(c1, c1, 5, padding=2), nn.GELU(),
            nn.Conv1d(c1, C, 5, padding=2))

    def encode(self, x):
        return self.fc_e(self.enc_conv(x).flatten(1))

    def decode(self, z):
        return self.dec_conv(F.gelu(self.fc_d(z)).view(-1, self.c2, self.w4))

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class VAE(nn.Module):
    def __init__(self, in_shape, latent=8, hidden=(128, 64)):
        super().__init__()
        self.in_shape = tuple(in_shape)
        d = int(np.prod(in_shape))
        self.enc = _mlp([d, *hidden], last_act=True)
        self.mu = nn.Linear(hidden[-1], latent)
        self.logvar = nn.Linear(hidden[-1], latent)
        self.dec = _mlp([latent, *reversed(hidden), d])

    def encode(self, x):
        return self.mu(self.enc(x.flatten(1)))

    def forward(self, x):
        h = self.enc(x.flatten(1))
        mu, lv = self.mu(h), self.logvar(h).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(z).view(-1, *self.in_shape), mu, lv


# ---------------------------------------------------------------------------- training
def _batches(n, bs, gen, shuffle=True):
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        yield order[s:s + bs]


@torch.no_grad()
def _apply(fn, X, bs=8192):
    out = []
    for s in range(0, X.shape[0], bs):
        out.append(fn(torch.from_numpy(np.ascontiguousarray(X[s:s + bs]))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,))


def train_autoencoder(model, X, p: dict, seed: int, kind: str = "ae"):
    """Mini-batch Adam training with validation split and early stopping.

    Convergence: training stops when the validation loss has not improved by more than ``min_rel_delta``
    (relative to the loss at the last significant improvement) for ``patience`` epochs, or at ``epochs``.
    The weights of the epoch with the lowest validation loss are restored. ``stop_reason`` records which
    criterion ended the run ("early_stop" = converged, "max_epochs" = cap reached).
    """
    gen = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    perm = np.random.default_rng(seed).permutation(n)
    n_val = max(1, int(p.get("val_frac", 0.1) * n))
    Xv = torch.from_numpy(X[perm[:n_val]])
    Xt = torch.from_numpy(X[perm[n_val:]])
    opt = torch.optim.Adam(model.parameters(), lr=float(p.get("lr", 1e-3)),
                           weight_decay=float(p.get("weight_decay", 1e-5)))
    epochs, bs = int(p.get("epochs", 60)), int(p.get("batch_size", 256))
    patience = int(p.get("patience", 8))
    min_rel = float(p.get("min_rel_delta", 0.0))
    beta_max, warm = float(p.get("beta", 1.0)), int(p.get("kl_warmup_epochs", 10))
    hist = {"train_loss": [], "val_loss": [], "recon": [], "kl": []}
    best, best_state, bad, best_ep = np.inf, None, 0, 0
    ref = np.inf  # validation loss at the last significant improvement
    stop_reason = "max_epochs"

    def loss_of(xb, beta):
        if kind == "vae":
            xr, mu, lv = model(xb)
            rec = F.mse_loss(xr, xb, reduction="none").flatten(1).sum(1).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            d = float(np.prod(xb.shape[1:]))
            return (rec + beta * kl) / d, rec.detach() / d, kl.detach() / d
        xr, _ = model(xb)
        rec = F.mse_loss(xr, xb)
        return rec, rec.detach(), torch.zeros(())

    for ep in range(epochs):
        beta = beta_max * min(1.0, (ep + 1) / max(warm, 1)) if kind == "vae" else 0.0
        model.train()
        tl, tr, tk, nb = 0.0, 0.0, 0.0, 0
        for b in _batches(Xt.shape[0], bs, gen):
            xb = Xt[b]
            loss, rec, kl = loss_of(xb, beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += float(loss)
            tr += float(rec)
            tk += float(kl)
            nb += 1
        model.eval()
        with torch.no_grad():
            torch.manual_seed(seed + 7919 + ep)
            vl = float(np.mean([float(loss_of(Xv[s:s + 4096], beta_max if kind == "vae" else 0)[0])
                                for s in range(0, Xv.shape[0], 4096)]))
        hist["train_loss"].append(tl / nb)
        hist["val_loss"].append(vl)
        hist["recon"].append(tr / nb)
        hist["kl"].append(tk / nb)
        if vl < best:  # keep the best weights
            best, best_state, best_ep = vl, copy.deepcopy(model.state_dict()), ep + 1
        # in the KL warm-up of a VAE the loss target still changes: do not count those epochs as stalled
        warming = kind == "vae" and ep + 1 < warm
        if not np.isfinite(ref) or vl < ref * (1.0 - min_rel) - 1e-6 or warming:
            ref, bad = min(ref, vl), 0
        else:
            bad += 1
            if bad >= patience:
                stop_reason = "early_stop"
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_val_loss"] = float(best)
    hist["epochs_run"] = len(hist["train_loss"])
    hist["best_epoch"] = int(best_ep)
    hist["stop_reason"] = stop_reason
    hist["max_epochs"], hist["patience"], hist["min_rel_delta"] = epochs, patience, min_rel
    return hist


# ---------------------------------------------------------------------------- clusterers
class _AEBase(BaseClusterer):
    family = "autoencoder"
    input_kind = "window"
    net_kind = "mlp"

    def _make_net(self, in_shape):
        p = self.params
        lat = int(p.get("latent_dim", 8))
        if self.net_kind == "mlp":
            return MLPAE(in_shape, lat, tuple(p.get("hidden", (128, 64))))
        if self.net_kind == "conv":
            return ConvAE(in_shape, lat, tuple(p.get("channels", (32, 64))))
        if self.net_kind == "vae":
            return VAE(in_shape, lat, tuple(p.get("hidden", (128, 64))))
        raise ValueError(self.net_kind)

    def _pretrain(self, X):
        torch.manual_seed(self.seed)
        self.net = self._make_net(X.shape[1:])
        self.history = train_autoencoder(self.net, X, self.params, self.seed,
                                         kind="vae" if self.net_kind == "vae" else "ae")
        self.net.eval()

    def embed(self, X):
        self.net.eval()
        return _apply(self.net.encode, X)

    def reconstruct(self, X):
        self.net.eval()
        if self.net_kind == "vae":
            return _apply(lambda x: self.net.dec(self.net.encode(x)).view(-1, *self.net.in_shape), X)
        return _apply(lambda x: self.net(x)[0], X)

    def n_parameters(self):
        return int(sum(p.numel() for p in self.net.parameters()))

    def state(self):
        return {"state_dict": self.net.state_dict()}


class AEKMeans(_AEBase):
    net_kind = "mlp"

    def fit(self, X):
        self._pretrain(X)
        return self._fit_head(X)

    def _fit_head(self, X):
        Z = self.embed(X)
        self.head = KMeans(self.k, n_init=self.params.get("n_init", 10), random_state=self.seed).fit(Z)
        return self

    def recluster(self, X, k):
        self.k = int(k)
        return self._fit_head(X)

    def predict(self, X):
        return self.head.predict(self.embed(X))


class CAEKMeans(AEKMeans):
    net_kind = "conv"


class VAEGMM(_AEBase):
    net_kind = "vae"

    def fit(self, X):
        self._pretrain(X)
        return self._fit_head(X)

    def _fit_head(self, X):
        Z = self.embed(X)
        self.head = GaussianMixture(self.k, covariance_type="full", n_init=3, reg_covar=1e-4,
                                    random_state=self.seed).fit(Z)
        return self

    def recluster(self, X, k):
        self.k = int(k)
        return self._fit_head(X)

    def predict(self, X):
        return self.head.predict(self.embed(X))


class DEC(_AEBase):
    """DEC / IDEC on a convolutional autoencoder. ``gamma`` = weight of reconstruction loss."""
    net_kind = "conv"

    def __init__(self, n_clusters, seed=0, pretrained=None, **params):
        super().__init__(n_clusters, seed, **params)
        self.pretrained = pretrained  # (state_dict, history) from CAE+K-Means of same seed

    def fit(self, X):
        if self.pretrained is not None:
            torch.manual_seed(self.seed)
            self.net = self._make_net(X.shape[1:])
            self.net.load_state_dict(self.pretrained[0])
            self.history = {"pretrain": copy.deepcopy(self.pretrained[1]), "reused_pretrain": True}
        else:
            self._pretrain(X)
            self.history = {"pretrain": self.history, "reused_pretrain": False}
        self._ae_state = copy.deepcopy(self.net.state_dict())
        return self._refine(X)

    def recluster(self, X, k):
        self.k = int(k)
        self.net.load_state_dict(self._ae_state)
        return self._refine(X)

    def _q(self, z):
        a = float(self.params.get("alpha", 1.0))
        d2 = torch.cdist(z, self.mu) ** 2
        q = (1.0 + d2 / a) ** (-(a + 1.0) / 2.0)
        return q / q.sum(1, keepdim=True)

    def _refine(self, X):
        p = self.params
        torch.manual_seed(self.seed)
        Z = self.embed(X)
        km = KMeans(self.k, n_init=p.get("n_init", 20), random_state=self.seed).fit(Z)
        self.mu = nn.Parameter(torch.tensor(km.cluster_centers_, dtype=torch.float32))
        opt = torch.optim.Adam(list(self.net.parameters()) + [self.mu], lr=float(p.get("lr_dec", 5e-4)))
        gamma = float(p.get("gamma", 0.1))
        bs = int(p.get("batch_size", 256))
        gen = torch.Generator().manual_seed(self.seed)
        Xt = torch.from_numpy(X)
        prev = km.labels_
        hist = {"kl": [], "recon": [], "delta_label": [], "stop_reason": "max_epochs",
                "max_epochs": int(p.get("max_epochs_dec", 30)), "tol": float(p.get("tol", 1e-3))}
        for ep in range(int(p.get("max_epochs_dec", 30))):
            self.net.eval()
            with torch.no_grad():
                q_all = torch.cat([self._q(self.net.encode(Xt[s:s + 8192]))
                                   for s in range(0, Xt.shape[0], 8192)])
                pt = q_all ** 2 / q_all.sum(0)
                pt = pt / pt.sum(1, keepdim=True)
            lab = q_all.argmax(1).numpy()
            delta = float(np.mean(lab != prev)) if ep > 0 else 1.0
            hist["delta_label"].append(delta)
            prev = lab
            if ep > 0 and delta < float(p.get("tol", 1e-3)):
                hist["stop_reason"] = "converged"
                break
            self.net.train()
            kl_s, rc_s, nb = 0.0, 0.0, 0
            for b in _batches(Xt.shape[0], bs, gen):
                xb = Xt[b]
                xr, z = self.net(xb)
                q = self._q(z)
                kl = F.kl_div(q.log(), pt[b], reduction="batchmean")
                rc = F.mse_loss(xr, xb)
                loss = kl + gamma * rc
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                kl_s += float(kl)
                rc_s += float(rc)
                nb += 1
            hist["kl"].append(kl_s / nb)
            hist["recon"].append(rc_s / nb)
        self.net.eval()
        self.history.update({"dec": hist, "epochs_run": len(hist["kl"])})
        return self

    def predict_proba(self, X):
        self.net.eval()
        return _apply(lambda x: self._q(self.net.encode(x)), X)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def state(self):
        return {"state_dict": self.net.state_dict(), "centers": self.mu.detach().numpy()}
