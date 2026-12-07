"""Command line.

  python -m autocal run    configs/my_campaign.yaml           # start or resume
  python -m autocal run    configs/my_campaign.yaml --dry-run # fake BEAR + synthetic score
  python -m autocal status configs/my_campaign.yaml
  python -m autocal score  configs/my_campaign.yaml photo.png [--preview crop.png]
  python -m autocal loo    configs/my_campaign.yaml           # GP leave-one-out check
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path


def _setup_logging(log_file: Path | None = None) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%m-%d %H:%M:%S")


def cmd_run(args) -> int:
    from .config import campaign_dir, load_config
    from .runner import CampaignRunner

    cfg = load_config(args.config)
    if args.dry_run:
        return _dry_run(cfg)
    _setup_logging(campaign_dir(cfg) / "campaign.log")
    CampaignRunner(cfg).run()
    return 0


def _dry_run(cfg) -> int:
    from .bear import BearInterface
    from .params import ParameterSpace
    from .runner import CampaignRunner
    from .simulate import FakeBear, SyntheticScorer

    tmp = Path(tempfile.mkdtemp(prefix="autocal_dry_"))
    cfg["campaign"]["output_dir"] = str(tmp / "campaigns")
    cfg["bear"]["data_path"] = str(tmp / "bear_data")
    cfg["bear"]["request_id_start"] = None
    if cfg["slicing"]["mode"] == "local" and not Path(cfg["slicing"]["slicer_exe"]).exists():
        # no slicer on this machine: write the INI but skip slicing
        cfg["slicing"].update(mode="bear", slicer="slic3r")
    _setup_logging()
    logging.getLogger("autocal").info("DRY RUN in %s (no files outside it are touched)", tmp)

    b = cfg["bear"]
    bear = BearInterface(b["data_path"], b["printer"], b["request"], b["photo_position"],
                         poll_seconds=0.1, settle_seconds=0)
    fake = FakeBear(bear)
    fake.start()
    try:
        runner = CampaignRunner(cfg, bear=bear, scorer=SyntheticScorer(ParameterSpace(cfg["parameters"])))
        runner.run()
        print(runner.summary())
    finally:
        fake.stop()
    return 0


def cmd_status(args) -> int:
    from .config import load_config
    from .runner import CampaignRunner

    print(CampaignRunner(load_config(args.config)).summary())
    return 0


def cmd_score(args) -> int:
    from .config import load_config
    from .scoring import ImageScorer, save_crop_preview

    sc = load_config(args.config)["scoring"]
    if args.preview:
        print("crop preview:", save_crop_preview(args.image, sc["crop"], args.preview))
    scorer = ImageScorer(sc["reference_image"], sc["crop"], sc["backend"], sc["method"],
                         sc["patch_size"], sc["patch_stride"], sc["enhance"])
    print(f"score = {scorer.score(args.image):.4f}")
    return 0


def cmd_loo(args) -> int:
    from .config import load_config
    from .runner import CampaignRunner, loo_report

    y, pred = loo_report(CampaignRunner(load_config(args.config)))
    for i, (t, p) in enumerate(zip(y, pred, strict=True), 1):
        print(f"{i:3d}  true {t:.4f}  loo-pred {p:.4f}  err {abs(t - p):.4f}")
    print(f"mean |err| = {abs(y - pred).mean():.4f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="autocal", description="Autonomous BEAR print calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="start or resume a campaign")
    p.add_argument("config")
    p.add_argument("--dry-run", action="store_true", help="fake BEAR + synthetic score in a temp folder")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("status", help="print the trial table")
    p.add_argument("config")
    p.set_defaults(func=cmd_status)
    p = sub.add_parser("score", help="score one photo against the reference")
    p.add_argument("config")
    p.add_argument("image")
    p.add_argument("--preview", help="also save the crop to this PNG")
    p.set_defaults(func=cmd_score)
    p = sub.add_parser("loo", help="GP leave-one-out check on scored trials")
    p.add_argument("config")
    p.set_defaults(func=cmd_loo)
    args = ap.parse_args(argv)
    from .config import ConfigError

    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
