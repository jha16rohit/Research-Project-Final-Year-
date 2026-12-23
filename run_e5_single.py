"""Resume exactly one V4 E5 alpha on a separate machine, or audit/export both.
Do not run the same alpha on two computers. Never change historical manifests.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OLD = DATA / "results_correction_v2_exact_alpha_20261223"
PREVIOUS = DATA / "results_correction_v3_e5_strict_20261223"
NEW = DATA / "results_correction_v4_e5_strict_loader_20261223"
ALPHAS = ("1.0", "0.3")
FILES = {"1.0": "cdc_alpha1p0_ready.csv", "0.3": "cdc_alpha0p3_ready.csv"}


def stage(alpha):
    return f"e5_cdc_alpha_{float(alpha):g}_standard"


@contextlib.contextmanager
def relocated_dataset(fix, alpha):
    """Permit a relocated project ONLY when file bytes and metadata agree.
    The manifest retains its historical source string to preserve run IDs.
    All other original checks (including the entire metadata digest) still run.
    """
    historical = fix.P.load_json(OLD / stage(alpha) / "manifest.json")["dataset"]
    path = DATA / "processed" / historical["source"].replace(chr(92), "/").rsplit("/", 1)[-1]
    if not path.is_file():
        raise FileNotFoundError(f"Required frozen partition missing: {path}")
    fix.require(fix.P.file_hash(path) == historical["source_sha256"],
                "Partition bytes changed. Restore the original file; do not regenerate.")
    loader = fix.R.load_dataset

    def load(a):
        fix.require(a.stage == "e5" and float(a.cdc_alpha) == float(alpha),
                    "Unexpected dataset/alpha")
        original_path = a.cdc_source
        a.cdc_source = path
        try:
            result = loader(a)
        finally:
            a.cdc_source = original_path
        meta = result[-1]
        fix.require(meta["source_sha256"] == historical["source_sha256"],
                    "Dataset hash changed during load")
        meta["source"] = historical["source"]
        return result

    fix.R.load_dataset = load
    try:
        yield
    finally:
        fix.R.load_dataset = loader


def check_cache(fix, alpha, item):
    folder = NEW / stage(alpha)
    sites = item[3]
    manifest = folder / "manifest.json"
    paths = sorted((folder / "runs").glob("*.json"))
    fix.require(len(paths) <= 320, "Too many cached runs; inspect before resuming")
    if paths:
        fix.require(manifest.is_file(), "Existing cache has no manifest")
    completed = set()
    for p in sorted((folder / "attempts").glob("*.json")):
        rows = fix.P.load_json(p)
        if rows and all(r["status"] == "completed" for r in rows):
            fix.require(len(rows) == len(sites) and {r["site"] for r in rows} == set(sites)
                        and len({r["run_id"] for r in rows}) == 1,
                        f"Invalid completed ledger: {p.name}")
            completed.add(rows[0]["run_id"])
    for p in paths:
        fix.valid_run(fix.P.load_json(p), p.stem, sites, strict=True)
        fix.require(p.stem in completed,
                    f"Cached run lacks completed ledger: {p.name}. Preserve it and reconcile before resuming.")
    print(f"Validated cache: {len(paths)}/320; up to {320-len(paths)} runs remaining.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alpha", choices=ALPHAS)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    if a.finalize and a.alpha is not None:
        ap.error("--finalize audits both alphas; omit --alpha")
    if not a.finalize and a.alpha is None:
        ap.error("--alpha is required for --check or --run")

    import repair_e5_privacy_v2 as fix

    fix.require(Path.cwd().resolve() == ROOT and fix.ROOT == ROOT,
                "Run from the project root containing the original repair script.")
    fix.require(fix.OLD_NAME == OLD.name and fix.NEW_NAME == NEW.name and
                fix.PREVIOUS_REPAIR_NAME == PREVIOUS.name, "Unexpected repair roots")
    fix.require(OLD.is_dir(), "Historical V2 data missing. Do not start from scratch.")

    # Across devices each machine has its own clone and local root lock.
    # One alpha per machine; do not launch the original two-alpha runner.
    with fix.lock(NEW):
        if a.finalize:
            folders, reports, lineages = [], [], []
            for alpha in ALPHAS:
                folder = NEW / stage(alpha)
                report, lineage = fix.full_audit(folder)
                folders.append(folder)
                reports.append(report)
                lineages.append(lineage)
                print(json.dumps(report), flush=True)
            fix.export(OLD, NEW, PREVIOUS, folders, reports, lineages)
            print("ALL FIVE STAGES VERIFIED; no training was executed.", flush=True)
            return
        versions = fix.R.backend()
        with relocated_dataset(fix, a.alpha):
            item = fix.prepare(OLD, NEW, float(a.alpha), versions)
        check_cache(fix, a.alpha, item)
        print(f"ALPHA {a.alpha} PREFLIGHT PASSED; no protected training executed.", flush=True)
        if a.check:
            return
        for name in ("t18_heart_pilot", "t19_heart_standard", "e3_heart_standard"):
            fix.V.audit(OLD / name)
        fix.R.torch.set_num_threads(item[0].threads)
        fix.R.PrivateClient = fix.StrictPrivateClient
        exp = fix.CorrectedExperiment(item, versions)
        fix.require(exp.p == NEW / stage(a.alpha), "Unexpected output path")
        exp.execute()
        report, _ = fix.full_audit(exp.p)
        print(f"ALPHA {a.alpha} VERIFIED:", json.dumps(report), flush=True)
        print("Run --finalize on the main device only after both alpha directories are reconciled.", flush=True)


if __name__ == "__main__":
    main()
