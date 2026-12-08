"""Command-line interface.

Examples
--------
python -m hcclust run --config configs/default.yaml
python -m hcclust run --config configs/quick.yaml --stages prepare,fit,evaluate
python -m hcclust run --stages figures,tables,report          # re-render from saved results
python -m hcclust run --datasets f3 --set project.seeds=[0]
python -m hcclust inspect --config configs/default.yaml        # check data availability
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("KMP_WARNINGS", "0")

ALL_STAGES = ["prepare", "fit", "evaluate", "volve_relabel", "noise", "ablation", "latent", "attr_ae", "dhi_baseline", "k_cross",
              "f3_reference", "volve_wells", "avo", "manifest", "figures", "tables", "report"]
# volve_relabel is run on request only: after a change of datasets.volve.wells it relabels the existing fits
DEFAULT_STAGES = [s for s in ALL_STAGES if s != "volve_relabel"]


def _parser():
    p = argparse.ArgumentParser(prog="hcclust", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "inspect"):
        s = sub.add_parser(name)
        s.add_argument("--config", default="configs/default.yaml")
        s.add_argument("--data-root", default=None)
        s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override config values (YAML-parsed), e.g. project.seeds=[0,1]")
        s.add_argument("--datasets", default=None, help="comma-separated subset, e.g. f3,volve")
    r = sub.choices["run"]
    r.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    r.add_argument("--force", action="store_true", help="refit the main-comparison and noise models even if results exist")
    return p


def main(argv=None):
    args = _parser().parse_args(argv)
    from .config import load_config, parse_set_overrides
    from .utils import get_logger
    ov = parse_set_overrides(args.set)
    if args.data_root:
        ov.setdefault("project", {})["data_root"] = args.data_root
    cfg = load_config(args.config, ov)
    out = cfg["project"]["output_dir"]
    logger = get_logger(os.path.join(out, "logs", "run.log"))
    datasets = args.datasets.split(",") if args.datasets else None
    if args.cmd == "inspect":
        from .datacheck import inspect_data
        inspect_data(cfg, logger)
        return 0
    from .pipeline import Pipeline
    from .utils import keep_awake
    keep_awake(True)  # no idle sleep during a run (Windows)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = set(stages) - set(ALL_STAGES)
    if bad:
        raise SystemExit(f"unknown stages: {bad}")
    logger.info(f"config={args.config} stages={stages} datasets={datasets or 'all enabled'}")
    Pipeline(cfg, logger, force=args.force).run(stages, datasets)
    logger.info("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
