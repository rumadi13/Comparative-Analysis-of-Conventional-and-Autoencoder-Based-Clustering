"""End-to-end experiment orchestration with caching.

Stages: prepare -> fit -> evaluate -> noise (Volve SNR sweep) -> figures -> tables -> report.
Every stage reads/writes files under ``output_dir`` / ``cache_dir`` so it can be re-run
independently (``python -m hcclust run --stages figures``).
"""
from __future__ import annotations

import gc
import json

import joblib
import numpy as np
import pandas as pd
import torch

from .attributes import amplitude_rms, compute_attributes
from .config import config_hash, portable_config, portable_path, section_hash
from .data.datasets import build_dataset
from .data.volve_real import reference_rows
from .evaluation.metrics import (binary_metrics, cluster_balance, external_metrics,
                                 hc_cluster_id, hc_presence_map, internal_metrics,
                                 oracle_best_cluster, stability)
from .features import FeatureSpace, build_sets, valid_center_mask
from .models import METHOD_LABELS, build_method
from .utils import (atomic_write, ensure_dir, environment_info, progress_factory, save_json, set_seed,
                    timer)


class Context:
    """Everything needed to run/evaluate methods on one dataset variant."""

    def __init__(self, key, ds, attrs, sets, fs, vmask_frac):
        self.key, self.ds, self.attrs, self.sets, self.fs = key, ds, attrs, sets, fs
        self.vmask_frac = vmask_frac


class Pipeline:
    def __init__(self, cfg: dict, logger, force: bool = False):
        self.cfg = cfg
        self.log = logger
        self.force = force
        p = cfg["project"]
        self.out = ensure_dir(p["output_dir"])
        self.cache = ensure_dir(p["cache_dir"])
        for d in ("figures", "tables", "predictions", "models", "metrics", "metadata", "logs"):
            ensure_dir(self.out / d)
        self.progress = progress_factory(p.get("progress", True))
        torch.set_num_threads(int(p.get("n_threads", 8)))

    # ------------------------------------------------------------------ helpers
    @property
    def seeds(self):
        return list(self.cfg["project"]["seeds"])

    @property
    def k(self):
        return int(self.cfg["project"]["n_clusters"])

    def enabled_datasets(self):
        return [k for k, v in self.cfg["datasets"].items() if v.get("enabled", True)]

    def enabled_methods(self):
        return [k for k, v in self.cfg["methods"].items() if v.get("enabled", True)]

    def _attr_cache(self, key, ds, h):
        return self.cache / key / f"attrs_{h}"

    def compute_attrs(self, key, ds):
        acfg = self.cfg["attributes"]
        h = section_hash(acfg, ds.amp.shape, float(np.nansum(ds.amp[::7, ::7, ::5])), "a3")
        cdir = self._attr_cache(key, ds, h)
        names = list(dict.fromkeys(list(acfg["list"]) +
                                   list(self.cfg["features"]["window"]["channels"])))
        if cdir.exists() and all((cdir / f"{n}.npy").exists() for n in names):
            try:
                return {n: np.load(cdir / f"{n}.npy") for n in names}
            except (OSError, ValueError, EOFError) as e:  # truncated by an interrupted run
                self.log.warning(f"[{key}] attribute cache unreadable ({e}); recomputing")
        ensure_dir(cdir)
        norm = amplitude_rms(ds.amp)
        out = {n: np.empty(ds.amp.shape, np.float32) for n in names}
        step = max(1, int(2_000_000 // max(1, ds.amp.shape[1] * ds.amp.shape[2])))
        rng = range(0, ds.amp.shape[0], step)
        it = self.progress(list(rng), desc=f"attributes {key}") if self.progress else rng
        for s in it:
            a = compute_attributes(ds.amp[s:s + step], ds.dt, acfg, names, norm=norm)
            for n in names:
                out[n][s:s + step] = a[n]
        for n in names:
            with atomic_write(cdir / f"{n}.npy") as fh:
                np.save(fh, out[n])
        return out

    def prepare(self, key, snr_db="default", tag=None, seed_data=0) -> Context:
        tag = tag or key
        with timer() as t:
            ds = build_dataset(key, self.cfg, self.log, self.progress, snr_db=snr_db, seed=seed_data)
            attrs = self.compute_attrs(tag, ds)
            fcfg = self.cfg["features"]
            h = int(round(fcfg["window"]["half_window_s"] / ds.dt))
            vmask = valid_center_mask(ds, h)
            display = self.cfg["datasets"][key].get("display", {})
            ref = ds.reference or {}
            ref_sig = (len(ref["lin"]), int(ref["lin"].sum() % 1_000_000_007)) if "lin" in ref else None
            sh = section_hash(fcfg, display, ds.amp.shape, int(vmask.sum()), ref_sig,
                              sorted(ds.horizons), self.cfg["project"].get("sampling_seed", 12345), "s3")
            spath = self.cache / tag / f"sets_{sh}.npz"
            sets = None
            if spath.exists():
                try:
                    z = np.load(spath)
                    sets = {k: z[k] for k in z.files}
                except Exception as e:  # truncated by an interrupted run
                    self.log.warning(f"[{tag}] voxel-set cache unreadable ({e}); rebuilding")
            if sets is None:
                sets = build_sets(ds, vmask, fcfg, display, self.cfg["project"].get("sampling_seed", 12345))
                with atomic_write(spath) as fh:
                    np.savez_compressed(fh, **sets)
            fs = FeatureSpace(ds, attrs, fcfg, self.cfg["attributes"]).fit(sets["train"])
        self.log.info(f"[{tag}] prepared: shape={ds.amp.shape} dt={ds.dt*1000:.1f} ms "
                      f"valid={vmask.mean():.3f} sets={ {k: len(v) for k, v in sets.items()} } "
                      f"({t['elapsed']:.1f}s)")
        return Context(tag, ds, attrs, sets, fs, float(vmask.mean()))

    def _pred_path(self, tag, method, seed):
        return self.out / "predictions" / tag / method / f"seed{seed}.npz"

    # ------------------------------------------------------------------ fit
    def fit_all(self, ctx: Context, seeds=None, methods=None, k_analysis=True):
        seeds = seeds or self.seeds
        methods = methods or self.enabled_methods()
        kcfg = self.cfg.get("k_analysis", {})
        k_rows = []
        for seed in seeds:
            pretrained = {}
            for m in methods:
                path = self._pred_path(ctx.key, m, seed)
                do_k = (k_analysis and kcfg.get("enabled", True) and seed == seeds[0]
                        and m in kcfg.get("methods", []))
                kpath = self.out / "metrics" / "k_analysis" / f"{ctx.key}__{m}.csv"
                if path.exists() and not _valid_prediction(path):
                    self.log.warning(f"[{ctx.key}] {m} seed={seed}: unreadable prediction file "
                                     f"(interrupted run?) -> refit")
                    path.unlink()
                if path.exists() and not self.force and (not do_k or kpath.exists()):
                    if m == "cae_kmeans" and "dec" in methods:
                        sd = self.out / "models" / ctx.key / f"cae_kmeans_seed{seed}.pt"
                        try:
                            obj = torch.load(sd, weights_only=False)
                            pretrained[m] = (obj["state"]["state_dict"], obj.get("history", {}))
                        except Exception:  # missing/truncated model: refit the CAE (DEC starts from it)
                            if not self._pred_path(ctx.key, "dec", seed).exists():
                                self.log.warning(f"[{ctx.key}] CAE model for seed {seed} unreadable -> refit")
                                path.unlink()
                    if path.exists():
                        continue
                model, rec = self._fit_one(ctx, m, seed, pretrained)
                if m == "cae_kmeans":
                    pretrained[m] = (model.net.state_dict(), model.history)
                if do_k:
                    rows = self._k_analysis(ctx, model, m, seed, kcfg)
                    with atomic_write(kpath, "w") as fh:
                        pd.DataFrame(rows).to_csv(fh, index=False)
                    k_rows += rows
                del model
                gc.collect()
        return k_rows

    def _fit_one(self, ctx, m, seed, pretrained):
        mcfg = self.cfg["methods"][m]
        p = self.cfg["project"]
        set_seed(seed, p.get("n_threads", 8))
        extra = {}
        if m == "dec" and mcfg.get("init_from") == "cae_kmeans" and "cae_kmeans" in pretrained:
            extra["pretrained"] = pretrained["cae_kmeans"]
        model = build_method(m, self.k, seed, mcfg, **extra)
        X = ctx.fs.inputs(model.input_kind, ctx.sets["train"])
        with timer() as tf:
            model.fit(X)
        labels, n_pred = {}, 0
        with timer() as tp:
            for sname, idx in ctx.sets.items():
                if sname == "train":
                    continue
                if len(idx) == 0:
                    labels[sname] = np.zeros(0, np.int16)
                    continue
                out = []
                for s in range(0, len(idx), 100_000):
                    out.append(model.predict(ctx.fs.inputs(model.input_kind, idx[s:s + 100_000])))
                labels[sname] = np.concatenate(out).astype(np.int16)
                n_pred += len(idx)
        z_eval = model.embed(ctx.fs.inputs(model.input_kind, ctx.sets["eval"])).astype(np.float32)
        labels_train = model.predict(X).astype(np.int16)
        path = self._pred_path(ctx.key, m, seed)
        hist = model.history if isinstance(model.history, dict) else {}
        diag = model.diagnostics() if hasattr(model, "diagnostics") else {}
        # model first, prediction file last: the prediction file marks the fit as complete (restart)
        mdir = ensure_dir(self.out / "models" / ctx.key)
        state = model.state()
        if model.family == "autoencoder":
            with atomic_write(mdir / f"{m}_seed{seed}.pt") as fh:
                torch.save({"state": state, "history": hist, "params": self.cfg["methods"][m],
                            "input_shape": tuple(X.shape[1:])}, fh)
        else:
            with atomic_write(mdir / f"{m}_seed{seed}.joblib") as fh:
                joblib.dump({"state": state, "params": self.cfg["methods"][m]}, fh, compress=3)
        with atomic_write(path) as fh:
            np.savez_compressed(fh, **{f"labels__{k}": v for k, v in labels.items()},
                                labels__train=labels_train, z_eval=z_eval,
                                fit_time=tf["elapsed"], predict_time=tp["elapsed"], n_pred=n_pred,
                                n_train=len(X), n_params=model.n_parameters(), k=self.k,
                                history=json.dumps(_jsonable(hist)), diagnostics=json.dumps(_jsonable(diag)))
        self.log.info(f"[{ctx.key}] {METHOD_LABELS[m]:<12} seed={seed} fit={tf['elapsed']:.1f}s "
                      f"predict={tp['elapsed']:.1f}s ({n_pred} voxels)")
        return model, None

    def _k_analysis(self, ctx, model, m, seed, kcfg):
        rows = []
        Xtr = ctx.fs.inputs(model.input_kind, ctx.sets["train"])
        Xev = ctx.fs.inputs(model.input_kind, ctx.sets["eval"])
        Pev = ctx.fs.points(ctx.sets["eval"])
        extra_sets = {}
        for sname in ("band", "wellpath"):
            if sname in ctx.sets:
                extra_sets[sname] = ctx.fs.inputs(model.input_kind, ctx.sets[sname])
        for kk in kcfg.get("k_values", []):
            with timer() as t:
                model.recluster(Xtr, kk)
            lab = model.predict(Xev)
            labs = {"eval": lab}
            for sname, Xs in extra_sets.items():
                labs[sname] = model.predict(Xs)
            row = {"dataset": ctx.key, "method": m, "seed": seed, "k": kk,
                   "recluster_time": t["elapsed"]}
            if hasattr(model, "diagnostics"):
                row.update(model.diagnostics())
            row.update(self._score(ctx, labs, Pev, None, kk, seed))
            rows.append(row)
            self.log.info(f"[{ctx.key}] k-analysis {METHOD_LABELS[m]} k={kk}: "
                          f"sil={row.get('silhouette', np.nan):.3f} f1={row.get('f1', np.nan):.3f}")
        return rows

    # ------------------------------------------------------------------ evaluate
    def dhi_score(self, ctx, P):
        names = self.cfg["evaluation"]["hc_rule"]["attributes"]
        w = self.cfg["evaluation"]["hc_rule"].get("weights", [1.0] * len(names))
        cols = [ctx.fs.point_names.index(n) for n in names]
        return sum(wi * P[:, c] for wi, c in zip(w, cols)) / float(sum(w))

    def _score(self, ctx, labels: dict, P_eval, z_eval, k, seed) -> dict:
        ecfg = self.cfg["evaluation"]
        lab = labels["eval"]
        row = {}
        row.update(internal_metrics(P_eval, lab, ecfg.get("silhouette_sample", 10000), seed))
        if z_eval is not None:
            row.update(internal_metrics(z_eval, lab, ecfg.get("silhouette_sample", 10000), seed,
                                        prefix="own_"))
        row.update(cluster_balance(lab, k))
        dhi = self.dhi_score(ctx, P_eval)
        hc = hc_cluster_id(lab, dhi, k)
        row["hc_cluster"] = hc
        row["hc_volume_frac"] = float(np.mean(lab == hc))
        ref = ctx.ds.reference or {}
        if ref.get("type") == "polygon_window" and "band" in labels:
            idx = ctx.sets["band"]
            pres, seen = hc_presence_map(idx, labels["band"] == hc, ctx.ds.amp.shape[:2],
                                         ref.get("min_voxels", 2))
            row.update(binary_metrics(pres[seen], ref["mask2d"][seen]))
            # oracle (best single cluster / pair) at map level
            best = {"f1": 0.0}
            for c in range(k):
                pc, _ = hc_presence_map(idx, labels["band"] == c, ctx.ds.amp.shape[:2],
                                        ref.get("min_voxels", 2))
                bm = binary_metrics(pc[seen], ref["mask2d"][seen])
                if bm["f1"] > best["f1"]:
                    best = dict(bm, clusters=[c])
            row.update({f"oracle_{a}": b for a, b in best.items() if a != "clusters"})
        elif ref.get("type") in ("labels", "well_logs"):
            if ref["type"] == "labels":  # synthetic Volve: labelled evaluation voxels
                cls, lw = ctx.ds.labels[ctx.sets["eval"][:, 0], ctx.sets["eval"][:, 1], ctx.sets["eval"][:, 2]], lab
            else:  # real Volve: CPI classes on the voxels along the well paths
                if "wellpath" not in labels or not len(labels["wellpath"]):
                    return row
                cls = ref["label"][reference_rows(ref, ctx.sets["wellpath"])]
                lw = labels["wellpath"]
                row["n_reference_voxels"] = int(len(cls))
            row.update(external_metrics(lw, cls))
            true_hc = cls == ref.get("hc_class", 2)
            row.update(binary_metrics(lw == hc, true_hc))
            ob = oracle_best_cluster(lw, true_hc, k)
            row.update({a: b for a, b in ob.items() if a != "oracle_clusters"})
        elif ref.get("type") == "wells":
            fr = {}
            for w in ref["wells"]:
                sname = f"well_{w['name']}"
                if sname in labels and len(labels[sname]):
                    fr[w["name"]] = float(np.mean(labels[sname] == hc))
                    row[f"hc_frac_{w['name']}"] = fr[w["name"]]
            pos = [fr[w["name"]] for w in ref["wells"] if w["name"] in fr and w["expected"] in ("hc", "hc_shows")]
            neg = [fr[w["name"]] for w in ref["wells"] if w["name"] in fr and w["expected"] == "dry"]
            if pos and neg:
                row["well_contrast"] = float(np.mean(pos) - np.mean(neg))
        return row

    def evaluate(self, ctx: Context, seeds=None, methods=None, extra_cols=None) -> pd.DataFrame:
        seeds = seeds or self.seeds
        methods = methods or self.enabled_methods()
        P_eval = ctx.fs.points(ctx.sets["eval"])
        rows = []
        for m in methods:
            eval_sets = []
            for seed in seeds:
                path = self._pred_path(ctx.key, m, seed)
                if not path.exists():
                    continue
                z = np.load(path, allow_pickle=False)
                labels = {f[len("labels__"):]: z[f] for f in z.files if f.startswith("labels__")}
                k = int(z["k"])
                row = {"dataset": ctx.key, "method": m, "method_label": METHOD_LABELS[m],
                       "family": self.cfg["methods"][m].get("family", "conventional"),
                       "seed": seed, "k": k, "fit_time_s": float(z["fit_time"]),
                       "predict_time_per_1e5_s": float(z["predict_time"]) / max(int(z["n_pred"]), 1) * 1e5,
                       "n_params": int(z["n_params"]), "n_train": int(z["n_train"])}
                if "diagnostics" in z.files:
                    row.update({a: b for a, b in json.loads(str(z["diagnostics"])).items()
                                if isinstance(b, (int, float, bool))})
                row.update(self._score(ctx, labels, P_eval, z["z_eval"], k, seed))
                if extra_cols:
                    row.update(extra_cols)
                rows.append(row)
                eval_sets.append(labels["eval"])
            st = stability(eval_sets)
            for r in rows:
                if r["method"] == m:
                    r.update(st)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ run
    def run(self, stages, datasets=None):
        datasets = datasets or self.enabled_datasets()
        env = environment_info()
        save_json({"config_hash": config_hash(self.cfg), "environment": env,
                   "seeds": self.seeds, "n_clusters": self.k, "datasets": datasets,
                   "methods": self.enabled_methods()},
                  self.out / "metadata" / "run_metadata.json")
        import yaml
        with open(self.out / "metadata" / "config_resolved.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(portable_config(self.cfg), fh, sort_keys=False, allow_unicode=True)
        all_metrics = []
        for key in datasets:
            if not ({"prepare", "fit", "evaluate"} & set(stages)):
                break
            ctx = self.prepare(key)
            self._save_dataset_meta(ctx)
            if "fit" in stages:
                self.fit_all(ctx)
            if "evaluate" in stages:
                df = self.evaluate(ctx)
                df.to_csv(self.out / "metrics" / f"metrics_{key}.csv", index=False)
                all_metrics.append(df)
                self.natural_k(ctx)
                self.input_dimensionality(ctx)
            del ctx
            gc.collect()
        if all_metrics:
            pd.concat(all_metrics).to_csv(self.out / "metrics" / "metrics_long.csv", index=False)
        if "volve_relabel" in stages:  # only after a change of datasets.volve.wells: relabel the well path, no refits
            from .volve_relabel import run_volve_relabel
            run_volve_relabel(self, datasets)
        ncfg = self.cfg.get("noise_sweep", {})
        noise_ds = [k for k in ncfg.get("datasets", ["volve"]) if k in datasets]
        if "noise" in stages and ncfg.get("enabled", True) and noise_ds:
            self.noise_sweep(noise_ds)
        if "latent" in stages and self.cfg.get("latent_sensitivity", {}).get("enabled", True):
            from .latent import run_latent_sensitivity
            run_latent_sensitivity(self, datasets)
        if "ablation" in stages and self.cfg.get("ablation", {}).get("enabled", True):
            from .ablation import run_ablation, save_tests
            abl = run_ablation(self, datasets)
            if abl is not None and len(abl):
                save_tests(self, abl)
        # autoencoder on the attribute vector; DHI-threshold baseline without clustering
        if "attr_ae" in stages and self.cfg.get("attribute_ae", {}).get("enabled", True):
            from .attribute_ae import run_attribute_ae
            run_attribute_ae(self, datasets)
        if "dhi_baseline" in stages and self.cfg.get("dhi_baseline", {}).get("enabled", True):
            from .dhi_baseline import run_dhi_baseline
            run_dhi_baseline(self, datasets)
        # every method (and selected ablation cells) at every k, all seeds
        if "k_cross" in stages and self.cfg.get("k_cross", {}).get("enabled", True):
            from .k_cross import run_k_cross
            run_k_cross(self, datasets)
        # F3 scoring variants, Volve well robustness, reproducibility manifest
        if "f3_reference" in stages and self.cfg.get("f3_reference", {}).get("enabled", True):
            from .f3_reference import run_f3_reference
            run_f3_reference(self, datasets)
        if "volve_wells" in stages and self.cfg.get("volve_wells", {}).get("enabled", True):
            from .volve_wells import run_volve_wells
            run_volve_wells(self, datasets)
        if "avo" in stages and self.cfg.get("avo", {}).get("enabled", True):  # Volve angle stacks (extension)
            from .avo import run_avo
            run_avo(self, datasets)
        if "manifest" in stages:
            from .manifest import write_manifest
            write_manifest(self, datasets)
        if "figures" in stages:
            from .viz.figures import make_all_figures
            make_all_figures(self, datasets)
        if "tables" in stages:
            from .reporting.tables import make_all_tables
            make_all_tables(self, datasets)
        if "report" in stages:
            from .reporting.report import make_report
            make_report(self, datasets)

    def noise_sweep(self, datasets=("volve",)):
        """Refit every method on copies of each dataset with added spectrally shaped noise."""
        ncfg = self.cfg["noise_sweep"]
        seeds = ncfg.get("seeds", self.seeds[:3])
        methods = ncfg.get("methods", self.enabled_methods())
        rows = []
        for key in datasets:
            for snr in ncfg["snr_db"]:
                tag = f"{key}_snr{_snr_tag(snr)}"
                ctx = self.prepare(key, snr_db=snr, tag=tag, seed_data=int(ncfg.get("data_seed", 0)))
                self.fit_all(ctx, seeds=seeds, methods=methods, k_analysis=False)
                df = self.evaluate(ctx, seeds=seeds, methods=methods,
                                   extra_cols={"snr_db": snr, "base_dataset": key})
                rows.append(df)
                pd.concat(rows).to_csv(self.out / "metrics" / "noise_sweep.csv", index=False)  # progressive
                del ctx
                gc.collect()
        out = pd.concat(rows)
        out.to_csv(self.out / "metrics" / "noise_sweep.csv", index=False)
        return out

    def input_dimensionality(self, ctx):
        """Linear (PCA) dimensionality of the two model inputs on the training voxels: the 11-D attribute vector
        (conventional methods) and the flattened waveform window (PCA+K-Means and autoencoders). Also lists the
        most correlated attribute pairs. Written to ``metrics/input_dimensionality_<key>.json``."""
        path = self.out / "metrics" / f"input_dimensionality_{ctx.key}.json"
        if path.exists() and not self.force:
            return None
        idx = ctx.sets["train"]
        res = {"dataset": ctx.key, "n_points": int(len(idx))}
        for name, X in (("attributes", ctx.fs.points(idx)),
                        ("window", ctx.fs.windows(idx).reshape(len(idx), -1))):
            X = X.astype(np.float64) - X.mean(0)
            ev = np.linalg.svd(X / np.sqrt(len(X)), compute_uv=False) ** 2
            cum = np.cumsum(ev) / ev.sum()
            res[name] = {"dim": int(X.shape[1]), "cum_var": [float(c) for c in cum[:12]],
                         **{f"k{int(q * 100)}": int(np.searchsorted(cum, q) + 1) for q in (0.90, 0.95, 0.99)}}
        P = ctx.fs.points(idx)
        C = np.corrcoef(P.T)
        names = ctx.fs.point_names
        iu = np.triu_indices(len(names), 1)
        pairs = sorted(((abs(float(C[i, j])), names[i], names[j]) for i, j in zip(*iu)), reverse=True)
        res["top_correlations"] = [{"a": a, "b": b, "abs_r": r} for r, a, b in pairs[:6]]
        save_json(res, path)
        return res

    def natural_k(self, ctx):
        """Data-driven hint on the number of clusters: HDBSCAN on training voxels (attribute space)."""
        from sklearn.cluster import HDBSCAN
        cfg = self.cfg.get("natural_k", {})
        if not cfg.get("enabled", True):
            return None
        path = self.out / "metrics" / f"natural_k_{ctx.key}.json"
        if path.exists() and not self.force:
            return None
        rng = np.random.default_rng(self.cfg["project"].get("sampling_seed", 12345))
        idx = ctx.sets["train"][rng.permutation(len(ctx.sets["train"]))[: int(cfg.get("n_points", 15000))]]
        X = ctx.fs.points(idx)
        res = {"dataset": ctx.key, "n_points": int(len(X))}
        for frac in cfg.get("min_cluster_size_frac", [0.01, 0.002]):
            mcs = max(10, int(round(frac * len(X))))
            with timer() as t:
                lab = HDBSCAN(min_cluster_size=mcs,
                              min_samples=int(cfg.get("min_samples", 2 * X.shape[1]))).fit_predict(X)
            sizes = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.array([0])
            res[f"hdbscan_mcs{frac:g}"] = {"min_cluster_size": mcs, "n_clusters": int(lab.max() + 1),
                                           "noise_frac": float(np.mean(lab < 0)),
                                           "largest_cluster_frac": float(sizes.max() / max(len(lab), 1)),
                                           "time_s": t["elapsed"]}
            self.log.info(f"[{ctx.key}] HDBSCAN (min_cluster_size={mcs}): {lab.max() + 1} clusters, "
                          f"noise {np.mean(lab < 0):.2f}")
        save_json(res, path)
        return res

    def _save_dataset_meta(self, ctx):
        ds = ctx.ds
        meta = {k: v for k, v in ds.meta.items() if k not in ("blocked", "trace_well", "trace_realization")}
        meta.update({"key": ds.key, "label": ds.label, "kind": ds.kind, "shape": ds.amp.shape,
                     "dt_ms": ds.dt * 1000, "t_range_s": (float(ds.t[0]), float(ds.t[-1])),
                     "analysis_t_s": (float(ds.t[ds.analysis_k[0]]), float(ds.t[ds.analysis_k[1] - 1])),
                     "il_range": (int(ds.ils[0]), int(ds.ils[-1])), "xl_range": (int(ds.xls[0]), int(ds.xls[-1])),
                     "valid_fraction": ctx.vmask_frac,
                     "set_sizes": {k: int(len(v)) for k, v in ctx.sets.items()},
                     "reference_type": (ds.reference or {}).get("type"),
                     "horizons": list(ds.horizons.keys())})
        for k in ("data_root", "picks_file"):  # local paths -> <data_root>/...
            if meta.get(k):
                meta[k] = portable_path(meta[k], self.cfg)
        if (ds.reference or {}).get("type") == "polygon_window":
            meta["reference_area_traces"] = int(ds.reference["mask2d"].sum())
        ref = ds.reference or {}
        if ref.get("type") in ("wells", "well_logs"):
            meta["wells"] = ref["wells"]
        if ref.get("type") == "well_logs":
            meta.update({"n_reference_voxels": int(len(ctx.sets.get("wellpath", []))),
                         "reference_class_counts": {ds.meta["class_names"][c]: int(n) for c, n in enumerate(
                             np.bincount(ref["label"][reference_rows(ref, ctx.sets["wellpath"])], minlength=3))},
                         "cpi_cutoffs": ref.get("cutoffs"),
                         "twt_gradient_ms_per_m": ref.get("twt_gradient_ms_per_m"),
                         "cpi_wells_found": ref.get("cpi_wells_found"),
                         "picks_file": portable_path(ref.get("picks_file"), self.cfg)})
        cls_idx = None
        if ds.labels is not None:
            cls_idx = ctx.sets["eval"]
            cls_all = ds.labels[cls_idx[:, 0], cls_idx[:, 1], cls_idx[:, 2]]
        elif ref.get("type") == "well_logs" and len(ctx.sets.get("wellpath", [])):
            cls_idx = ctx.sets["wellpath"]
            cls_all = ref["label"][reference_rows(ref, cls_idx)]
        if cls_idx is not None:  # class-wise attribute means (interpretation of the DHI rule)
            ii, cls = cls_idx, cls_all
            P = ctx.fs.points(ii)
            dhi = self.dhi_score(ctx, P)
            meta["class_attribute_means"] = {
                ds.meta["class_names"][c]: {"n": int((cls == c).sum()),
                                            "dhi_score": float(dhi[cls == c].mean()),
                                            **{a: float(ctx.attrs[a][ii[cls == c, 0], ii[cls == c, 1], ii[cls == c, 2]].mean())
                                               for a in ctx.fs.point_names}}
                for c in sorted(ds.meta["class_names"]) if (cls == c).any()}
        if ref.get("type") == "well_logs":  # well positioning in use (read by the volve_relabel stage)
            meta["trajectory"] = ref.get("trajectory", "picks")
        save_json(meta, self.out / "metadata" / f"dataset_{ctx.key}.json")


def _valid_prediction(path) -> bool:
    """A prediction file is complete if its zip directory and the 'k' entry can be read."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return "k" in z.files and "labels__eval" in z.files and int(z["k"]) > 0
    except Exception:
        return False


def _snr_tag(snr):
    return "inf" if snr is None or (isinstance(snr, float) and not np.isfinite(snr)) else str(snr).replace(".", "p")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o if isinstance(o, (str, bool)) or o is None else str(o)
