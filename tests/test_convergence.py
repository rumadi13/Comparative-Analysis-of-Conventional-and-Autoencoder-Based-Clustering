"""Autoencoder convergence criterion, DEC stop reason and the training summary table."""
import numpy as np
import torch

from hcclust.latent import convergence_table
from hcclust.models.autoencoders import DEC, MLPAE, train_autoencoder


def _data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2)).astype(np.float32)
    W = rng.normal(size=(2, 3 * 9)).astype(np.float32)
    return (z @ W + 0.05 * rng.normal(size=(n, 27))).astype(np.float32).reshape(n, 3, 9)


def test_relative_threshold_stops_before_cap():
    X = _data()
    torch.manual_seed(0)
    net = MLPAE(X.shape[1:], latent=2, hidden=(16,))
    h = train_autoencoder(net, X, {"epochs": 400, "batch_size": 128, "lr": 1e-2, "patience": 5,
                                   "min_rel_delta": 1e-2}, seed=0)
    assert h["stop_reason"] == "early_stop"
    assert h["epochs_run"] < 400
    assert 1 <= h["best_epoch"] <= h["epochs_run"]
    assert np.isclose(h["best_val_loss"], min(h["val_loss"]))


def test_cap_is_reported_when_not_converged():
    X = _data()
    torch.manual_seed(0)
    net = MLPAE(X.shape[1:], latent=2, hidden=(16,))
    h = train_autoencoder(net, X, {"epochs": 3, "batch_size": 128, "lr": 1e-3, "patience": 10,
                                   "min_rel_delta": 0.0}, seed=0)
    assert h["stop_reason"] == "max_epochs" and h["epochs_run"] == 3


def test_dec_records_stop_reason():
    X = _data(n=800)
    m = DEC(3, seed=0, latent_dim=2, channels=(4, 8), epochs=5, batch_size=128, patience=3,
            max_epochs_dec=4, tol=1e-3, n_init=2)
    m.fit(X)
    dec = m.history["dec"]
    assert dec["stop_reason"] in ("converged", "max_epochs")
    assert dec["max_epochs"] == 4 and len(dec["delta_label"]) >= 1


def test_convergence_table_reads_saved_models(tmp_path):
    d = tmp_path / "models" / "f3"
    d.mkdir(parents=True)
    torch.save({"history": {"val_loss": [3.0, 2.0, 1.9], "epochs_run": 3, "best_epoch": 3,
                            "stop_reason": "early_stop", "max_epochs": 300}}, d / "ae_kmeans_seed0.pt")
    torch.save({"history": {"dec": {"kl": [0.1, 0.05], "delta_label": [1.0, 0.0005], "stop_reason": "converged",
                                    "max_epochs": 200}}}, d / "dec_seed0.pt")
    (tmp_path / "models" / "f3_snr10").mkdir()
    torch.save({"history": {}}, tmp_path / "models" / "f3_snr10" / "ae_kmeans_seed0.pt")  # noise models ignored
    t = convergence_table(tmp_path)
    assert set(t.method) == {"ae_kmeans", "dec"} and len(t) == 2
    ae = t[t.method == "ae_kmeans"].iloc[0]
    assert ae.stop_reason == "early_stop" and ae.epochs_run == 3
    dec = t[t.method == "dec"].iloc[0]
    assert dec.stop_reason == "converged" and np.isclose(dec.final_label_change, 0.0005)


def test_higher_cap_leaves_the_trajectory_unchanged():
    # no learning-rate schedule: the same seed gives the same epochs up to the old cap, so raising the cap
    # only extends runs that had hit it (basis of latent_sensitivity.max_epochs)
    X = _data()
    p = {"batch_size": 128, "lr": 1e-3, "patience": 50, "min_rel_delta": 0.5}
    hs = []
    for cap in (6, 12):
        torch.manual_seed(0)
        net = MLPAE(X.shape[1:], latent=2, hidden=(16,))
        hs.append(train_autoencoder(net, X, dict(p, epochs=cap), seed=0))
    assert hs[0]["stop_reason"] == "max_epochs" and hs[0]["max_epochs"] == 6
    assert hs[1]["epochs_run"] == 12
    assert np.allclose(hs[0]["val_loss"], hs[1]["val_loss"][:6])


def test_capped_latent_models_are_selected_and_archived(tmp_path):
    from hcclust.latent import _archive_capped, _capped_below
    d = tmp_path / "models" / "latent" / "f3"
    d.mkdir(parents=True)
    for name, h in (("capped", {"stop_reason": "max_epochs", "max_epochs": 300}),
                    ("early", {"stop_reason": "early_stop", "max_epochs": 300}),
                    ("new", {"stop_reason": "max_epochs", "max_epochs": 1000})):
        torch.save({"history": h}, d / f"{name}.pt")
    assert _capped_below(d / "capped.pt", 1000) == 300
    assert _capped_below(d / "capped.pt", 300) == 0      # cap not raised
    assert _capped_below(d / "capped.pt", 0) == 0        # option off
    assert _capped_below(d / "early.pt", 1000) == 0      # converged: kept
    assert _capped_below(d / "new.pt", 1000) == 0        # already trained with the higher cap
    assert _capped_below(d / "missing.pt", 1000) == 0
    pred = tmp_path / "predictions" / "latent" / "f3" / "ae_kmeans_z16__kmeans" / "seed0.npz"
    pred.parent.mkdir(parents=True)
    np.savez(pred, a=np.zeros(2))
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "latent_sensitivity.csv").write_text("x\n1\n")
    _archive_capped(tmp_path, "f3", "ae_kmeans", 16, 0, d / "capped.pt", {"kmeans": pred}, 300)
    arch = tmp_path / "archive" / "latent_cap300"
    assert (arch / "models" / "latent" / "f3" / "capped.pt").exists()
    assert (arch / "predictions" / "latent" / "f3" / "ae_kmeans_z16__kmeans" / "seed0.npz").exists()
    assert (arch / "metrics" / "latent_sensitivity.csv").read_text() == "x\n1\n"
    (tmp_path / "metrics" / "latent_sensitivity.csv").write_text("changed\n")
    _archive_capped(tmp_path, "f3", "ae_kmeans", 16, 0, d / "capped.pt", {"kmeans": pred}, 300)
    assert (arch / "metrics" / "latent_sensitivity.csv").read_text() == "x\n1\n"  # oldest copy kept
