#!/usr/bin/env python3
"""Reproduce the ProtoLIP K39 no-KD training configuration."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = PACKAGE_ROOT / "src" / "train_natural_full_sharded_prototypes.py"
TAXONOMY = PACKAGE_ROOT / "taxonomy" / "concept_patterns_k39.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--itemizedclip-src", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=1713)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    paths = (args.repo_root, args.manifest, args.checkpoint, TAXONOMY)
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(missing))

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--manifest", str(args.manifest.resolve()),
        "--checkpoint", str(args.checkpoint.resolve()),
        "--feature-dir", str(args.feature_dir.resolve()),
        "--output-dir", str(args.output_dir.resolve()),
        "--max-images", "300000",
        "--model-type", "enhanced",
        "--num-prototypes", "512",
        "--proto-temperature", "0.04",
        "--route-topk", "0",
        "--route-normalizer", "positive",
        "--evidence-enhance", "gated",
        "--enhance-gamma", "0.25",
        "--batch-size", "256",
        "--grad-accum-steps", "4",
        "--score-chunk-size", "8",
        "--family-mask-mode", "hard",
        "--use-checkpoint",
        "--eval-batch-size", "64",
        "--eval-max-pairs", "50000",
        "--steps", str(args.steps),
        "--lr", "0.0015",
        "--weight-decay", "0.001",
        "--match-weight", "1.0",
        "--ground-weight", "0.0",
        "--active-overlap-weight", "0.0",
        "--low-suppression-weight", "0.0",
        "--high-pull-weight", "0.0",
        "--q-margin-weight", "0.0",
        "--q-gate-scale", "0.0",
        "--sparse-weight", "0.0",
        "--balance-weight", "0.0",
        "--route-decorrelation-weight", "0.0",
        "--diversity-weight", "0.0",
        "--compactness-weight", "0.0",
        "--concept-patterns", str(TAXONOMY),
        "--concept-bank-weight", "0.0",
        "--concept-bank-balance-weight", "0.0",
        "--concept-bank-size", "0",
        "--concept-residual-bank-size", "0",
        "--concept-residual-cap", "0.20",
        "--concept-residual-cap-weight", "0.0",
        "--concept-bank-coverage-target", "0.12",
        "--concept-bank-coverage-weight", "0.0",
        "--concept-bank-count-target", "0.12",
        "--concept-bank-count-weight", "0.0",
        "--concept-bank-count-temperature", "0.035",
        "--kd-weight", "0.0",
        "--kd-temperature", "0.07",
        "--teacher-score-chunk-size", "8",
        "--score-blend-kd-weight", "0.0",
        "--caption-listwise-kd-weight", "0.0",
        "--caption-topk-listwise-kd-weight", "0.0",
        "--caption-pairwise-gap-kd-weight", "0.0",
        "--caption-teacher-hard-negative-weight", "0.0",
        "--family-area-cap-weight", "1.5",
        "--family-area-cap-target", "0.14",
        "--family-pair-overlap-weight", "0.25",
        "--family-pair-overlap-mode", "min",
        "--family-pair-overlap-margin", "0.20",
        "--project-init",
        "--projection-topk", "128",
        "--projection-sample", "8192",
        "--log-every", "50",
        "--seed", str(args.seed),
    ]
    if args.force_extract:
        command.append("--force-extract")

    env = os.environ.copy()
    env["PROTOLIP_ROOT"] = str(args.repo_root.resolve())
    if args.itemizedclip_src is not None:
        env["ITEMIZEDCLIP_SRC"] = str(args.itemizedclip_src.resolve())

    print(" ".join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, check=True, cwd=args.repo_root.resolve(), env=env)


if __name__ == "__main__":
    main()
