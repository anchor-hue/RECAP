#!/usr/bin/env python3
"""Run the manuscript PXD046627 experiment on three training seeds."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2021, 2022, 2023)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--outroot", type=Path, default=ROOT / "results/physical/pxd046627")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide each seed once")

    runs = {seed: args.outroot / f"seed_{seed}" for seed in args.seeds}
    for outdir in runs.values():
        if outdir.exists():
            raise FileExistsError(f"Run directory already exists: {outdir}")
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for seed, outdir in runs.items():
        outdir.mkdir(parents=True)
        log_path = outdir / "run.log"
        command = [sys.executable, str(ROOT / "run_recap.py"), "physical", "--seed", str(seed),
                   "--device", args.device, "--outdir", str(outdir)]
        print(f"Running seed {seed}. Log: {log_path}", flush=True)
        with log_path.open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


if __name__ == "__main__":
    main()
