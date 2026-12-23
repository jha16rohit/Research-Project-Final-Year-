"""Sequential T18/T19/T20 research runner.

Save in FINAL YEAR/tests/test_corrections.py and run from the project root:
    python -m tests.test_corrections
Use --dry-run to inspect the command sequence without training.

This is an experiment launcher, not a replacement for tests/test_correction.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


RUNNER = "baselines.Failure_Correction.run_research"
CHECKER = "baselines.Failure_Correction.check_research_outputs"
OUT_NAME = "results_correction_v2_exact_alpha_20261223"
REQUIRED = (
    "baselines/Failure_Correction/run_research.py",
    "baselines/Failure_Correction/check_research_outputs.py",
    "baselines/Failure_Correction/research_protocol.py",
    "baselines/Failure_Correction/correction.py",
    "data/processed/heart_ready.csv",
    "data/processed/scaler_stats.json",
    "data/processed/cdc_kappa100_ready.csv",
    "CDC_FEATURES.json",
)


def project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / REQUIRED[0]).is_file():
            return candidate
    raise FileNotFoundError(
        "Project root not found. Save this file in FINAL YEAR/tests "
        "or directly in FINAL YEAR."
    )


def command_plan(root: Path, stamp: str) -> list[tuple[str, list[str]]]:
    out = str(root / "data" / OUT_NAME)
    cdc = [
        "--profile", "standard",
        "--cdc-source", str(root / "data" / "processed" / "cdc_kappa100_ready.csv"),
        "--cdc-feature-json", str(root / "CDC_FEATURES.json"),
        "--cdc-partition-seed", "2026",
    ]

    def run(stage: str, *extra: str) -> list[str]:
        return [sys.executable, "-m", RUNNER, "--stage", stage, "--out", out, *extra]

    def evidence(stage: str, prefix: str) -> list[str]:
        return [
            sys.executable, "-m", CHECKER,
            "--stage", stage, "--profile", "standard",
            "--out", out, "--zip", str(root / f"{prefix}_{stamp}.zip"),
        ]

    return [
        ("T18 pilot preflight", run("t18", "--check")),
        ("T18 correction pilot", run("t18")),
        ("T18 evidence verification", evidence("t18", "T18_Evidence")),
        ("T19 E4 ablations", run("t19", "--profile", "standard")),
        ("T19 evidence verification", evidence("t19", "T19_Evidence")),
        ("T20 E3 MLP sensitivity", run("e3", "--profile", "standard")),
        ("T20 E3 evidence verification", evidence("e3", "T20_E3_Evidence")),
        ("T20 E5 CDC alpha 1.0", run("e5", *cdc, "--cdc-alpha", "1.0")),
        ("T20 E5 CDC alpha 0.3", run("e5", *cdc, "--cdc-alpha", "0.3")),
        ("T20 E5 evidence verification", evidence("e5", "T20_E5_Evidence")),
        ("Combined evidence verification", evidence("all", "T18_T19_T20_Research_Evidence")),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print commands only.")
    args = parser.parse_args()

    try:
        root = project_root()
        missing = [name for name in REQUIRED if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

        # Fixed root enables resume; never touch the original results_correction.
        out = root / "data" / OUT_NAME
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        plan = command_plan(root, stamp)

        print("Python:", sys.executable, flush=True)
        print("Project:", root, flush=True)
        print("Results:", out, flush=True)
        if not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)

        for i, (label, command) in enumerate(plan, 1):
            print(f"\n[{i}/{len(plan)}] {label}", flush=True)
            print(subprocess.list2cmdline(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=root, check=True)

        if args.dry_run:
            print("\nDRY RUN: no training or evidence files created.", flush=True)
        else:
            print("\nALL STAGES VERIFIED", flush=True)
            print("Evidence:", root / f"T18_T19_T20_Research_Evidence_{stamp}.zip", flush=True)
        return 0

    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"\nSTOPPED at child exit code {exc.returncode}.", file=sys.stderr, flush=True)
        print("Keep the output directory. Fix the reported error, then rerun with the same Python environment.", file=sys.stderr, flush=True)
        return exc.returncode if exc.returncode > 0 else 1
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun with the same Python environment to resume.", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
