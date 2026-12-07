"""Switch the Volve well reference (e.g. to survey-based well positions) without retraining.

Changing ``datasets.volve.wells.trajectory`` only changes the well-path voxel set: the training and evaluation
voxels, the trained models and the labels of every other voxel set stay the same. This stage

* relabels the new well-path voxels in every main-comparison prediction of Volve with the same fitted model
  (deterministic refit of the conventional methods, saved networks of the autoencoders, IDEC from its saved
  state). The refit must reproduce the stored evaluation labels (at least ``volve_relabel.min_eval_match``,
  default 0.999, of them; the autoencoder heads are refitted on network outputs, where floating-point summation
  order can flip a few boundary voxels), otherwise the stage stops; the agreement is stored in the prediction file
  and in ``volve_positioning.json``. The old files are first copied to ``<output>/archive/volve_<old trajectory>/``;
* recomputes the seed-0 k-analysis of Volve;
* moves the Volve results that their own stages recompute (non-main ablation cells, latent, attribute-AE and AVO
  predictions, cross-k fragments, conventional noise-sweep fits) to the same archive; trained autoencoder
  models are kept;
* re-evaluates Volve, rebuilds ``metrics_long.csv`` and the dataset metadata, and writes
  ``metrics/volve_positioning.json`` (per-well comparison of the two positionings, old and new class counts).

Resumable: a relabelled prediction file records the reference signature and is skipped next time.
"""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pandas as pd

from .utils import atomic_write, ensure_dir, load_json


def reference_signature(ref: dict) -> str:
    return hashlib.sha1(np.asarray(ref["lin"], np.int64).tobytes()).hexdigest()[:12]


def _archive_copy(pipe, path, arch):
    dst = arch / path.relative_to(pipe.out)
    if not dst.exists():
        ensure_dir(dst.parent)
        shutil.copy2(path, dst)


def _archive_move(pipe, path, arch):
    if not path.exists():
        return 0
    dst = arch / path.relative_to(pipe.out)
    ensure_dir(dst.parent)
    if dst.exists():  # an earlier switch archived the same item: keep the oldest copy
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    else:
        shutil.move(str(path), str(dst))
    return 1


def run_volve_relabel(pipe, datasets):
    from .volve_wells import fitted_model
    if "volve" not in datasets:
        return None
    vcfg = pipe.cfg["datasets"]["volve"]
    if vcfg.get("mode", "segy") != "segy":
        return None
    log, out = pipe.log, pipe.out
    meta_p = out / "metadata" / "dataset_volve.json"
    old_meta = load_json(meta_p) if meta_p.exists() else {}
    ctx = pipe.prepare("volve")
    ref = ctx.ds.reference
    sig = f"{ref.get('trajectory', 'picks')}:{reference_signature(ref)}"
    arch = ensure_dir(out / "archive" / f"volve_{old_meta.get('trajectory', 'picks')}")
    wp, E = ctx.sets["wellpath"], ctx.sets["eval"]
    n_new = n_skip = 0
    # the autoencoder heads are refitted on network outputs; summation order can flip a handful of boundary voxels
    min_match = float(pipe.cfg.get("volve_relabel", {}).get("min_eval_match", 0.999))
    matches = {}
    for m in pipe.enabled_methods():
        for seed in pipe.seeds:
            p = pipe._pred_path("volve", m, seed)
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            if str(arrays.get("wellpath_reference", "")) == sig:
                n_skip += 1
                matches[f"{m}__seed{seed}"] = float(arrays.get("wellpath_refit_eval_match", 1.0))
                continue
            model = fitted_model(pipe, ctx, m, seed)
            if model is None:
                raise RuntimeError(f"volve {m} seed {seed}: model missing; cannot relabel the well path")
            kind = getattr(model, "input_kind", "point")
            le = np.asarray(model.predict(ctx.fs.inputs(kind, E)))
            match = float(np.mean(le == arrays["labels__eval"]))
            if match < min_match:
                raise RuntimeError(f"volve {m} seed {seed}: refit does not reproduce the stored evaluation labels "
                                   f"({match:.4f} < {min_match}); relabelling stopped")
            if match < 1.0:
                log.warning(f"[volve] {m} seed {seed}: refit reproduces {match:.5f} of the stored evaluation labels "
                            f"({int(np.sum(le != arrays['labels__eval']))} of {len(le)} voxels differ, floating-point "
                            f"order); accepted (>= {min_match})")
            matches[f"{m}__seed{seed}"] = match
            _archive_copy(pipe, p, arch)
            arrays["labels__wellpath"] = np.asarray(model.predict(ctx.fs.inputs(kind, wp))).astype(np.int16)
            arrays["wellpath_reference"] = np.array(sig)
            arrays["wellpath_refit_eval_match"] = np.array(match)
            with atomic_write(p) as fh:
                np.savez_compressed(fh, **arrays)
            n_new += 1
            log.info(f"[volve] relabelled well path ({len(wp)} voxels, {sig}) for {m} seed {seed}")
    # seed-0 k-analysis of Volve (well-path scores)
    kcfg = pipe.cfg.get("k_analysis", {})
    if kcfg.get("enabled", True):
        s0 = pipe.seeds[0]
        for m in kcfg.get("methods", []):
            kp = out / "metrics" / "k_analysis" / f"volve__{m}.csv"
            if kp.exists():
                try:
                    if str(pd.read_csv(kp).get("wellpath_reference", pd.Series([""])).iloc[0]) == sig:
                        continue
                except Exception:
                    pass
                _archive_copy(pipe, kp, arch)
            model = fitted_model(pipe, ctx, m, s0)
            if model is None:
                continue
            rows = pipe._k_analysis(ctx, model, m, s0, kcfg)
            for r in rows:
                r["wellpath_reference"] = sig
            with atomic_write(kp, "w") as fh:
                pd.DataFrame(rows).to_csv(fh, index=False)
    # results recomputed by their own stages
    moved = 0
    for d in sorted((out / "predictions" / "ablation" / "volve").glob("*")):
        moved += _archive_move(pipe, d, arch)
    for sub in (("predictions", "latent", "volve"), ("predictions", "attribute_ae", "volve"),
                ("predictions", "avo", "volve"), ("metrics", "k_cross", "volve")):
        moved += _archive_move(pipe, out.joinpath(*sub), arch)
    for d in sorted((out / "predictions").glob("volve_snr*")):  # conventional noise fits (AE fits are refitted)
        moved += _archive_move(pipe, d, arch)
    for d in sorted((out / "models").glob("volve_snr*")):
        for f in d.glob("*.joblib"):
            moved += _archive_move(pipe, f, arch)
    # re-evaluate Volve, rebuild the long metrics table and the metadata
    df = pipe.evaluate(ctx)
    df.to_csv(out / "metrics" / "metrics_volve.csv", index=False)
    parts = [pd.read_csv(out / "metrics" / f"metrics_{k}.csv") for k in pipe.enabled_datasets()
             if (out / "metrics" / f"metrics_{k}.csv").exists()]
    if parts:
        pd.concat(parts).to_csv(out / "metrics" / "metrics_long.csv", index=False)
    pipe._save_dataset_meta(ctx)
    new_meta = load_json(meta_p)
    new_meta["trajectory"] = ref.get("trajectory", "picks")
    with open(meta_p, "w", encoding="utf-8") as fh:
        json.dump(new_meta, fh, indent=2, default=str)
    pos = {"trajectory_old": old_meta.get("trajectory", "picks"), "trajectory_new": ref.get("trajectory", "picks"),
           "signature": sig, "class_counts_old": old_meta.get("reference_class_counts"),
           "class_counts_new": new_meta.get("reference_class_counts"),
           "n_voxels_old": old_meta.get("n_reference_voxels"), "n_voxels_new": int(len(wp)),
           "wells_old": [w.get("name") for w in old_meta.get("wells", [])],
           "wells_new": [w.get("name") for w in ref.get("wells", [])],
           "per_well": ref.get("positioning_check", {}), "survey_sources": ref.get("survey_sources", {}),
           "relabelled_files": n_new, "already_relabelled": n_skip, "archived_items": moved,
           "refit_eval_match_min": min(matches.values()) if matches else None,
           "refit_eval_match_below_1": {k: v for k, v in matches.items() if v < 1.0},
           "refit_eval_match_threshold": min_match}
    with open(out / "metrics" / "volve_positioning.json", "w", encoding="utf-8") as fh:
        json.dump(pos, fh, indent=2, default=float)
    o = df.groupby("method")["oracle_f1"].mean().sort_values(ascending=False) if "oracle_f1" in df else pd.Series()
    log.info(f"[volve] reference {pos['trajectory_old']} -> {pos['trajectory_new']}: {n_new} predictions relabelled, "
             f"{moved} result items archived for recomputation; classes {pos['class_counts_new']}; oracle F1 " +
             ", ".join(f"{k} {v:.3f}" for k, v in o.head(4).items()))
    return df
