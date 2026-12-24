"""Two-stage E5 launcher, Windows. Keep repair_e5_privacy_v2.py byte-identical.
--check: no training, memory/progress check only.
--run: holds the existing V4 root lock, starts one isolated process per alpha,
then runs the original full audit and evidence export.
"""
from __future__ import annotations
import argparse
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OLD = DATA / "results_correction_v2_exact_alpha_20261223"
PREVIOUS = DATA / "results_correction_v3_e5_strict_20261223"
NEW = DATA / "results_correction_v4_e5_strict_loader_20261223"
ALPHAS = (1.0, 0.3)
MIN_FREE_GIB = 4.0
MIN_COMMIT_GIB = 6.0
GIB = 1024**3

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def memory_status():
    if sys.platform != "win32":
        raise RuntimeError("Memory guard is intended for Windows.")
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in
            ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
             "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise ctypes.WinError()
    return m.ullAvailPhys / GIB, m.ullAvailPageFile / GIB

def folder(alpha):
    return NEW / f"e5_cdc_alpha_{alpha:g}_standard"

def current_counts():
    for alpha in ALPHAS:
        p = folder(alpha)
        print(f"Alpha {alpha:g}: {len(list((p / 'runs').glob('*.json')))}/320", flush=True)

def resource_gate():
    free, commit = memory_status()
    print(f"Available RAM: {free:.2f} GiB; commit headroom: {commit:.2f} GiB", flush=True)
    ok = free >= MIN_FREE_GIB and commit >= MIN_COMMIT_GIB
    print("PARALLEL MEMORY GATE: " + ("PASS" if ok else "NOT READY"), flush=True)
    return ok

def worker(alpha):
    # Isolated native process. No shared Torch RNG, calibration, or stage files.
    import repair_e5_privacy_v2 as fix
    require(fix.ROOT == ROOT, "Incorrect repair module location")
    versions = fix.R.backend()
    item = fix.prepare(OLD, NEW, alpha, versions)
    fix.R.torch.set_num_threads(item[0].threads)
    fix.R.PrivateClient = fix.StrictPrivateClient
    exp = fix.CorrectedExperiment(item, versions)
    print(f"WORKER ALPHA {alpha:g} STARTED (PID {os.getpid()})", flush=True)
    exp.execute()
    result, _ = fix.full_audit(exp.p)
    print(f"WORKER ALPHA {alpha:g} VERIFIED: {json.dumps(result)}", flush=True)

def join_workers(workers):
    """Wait for both workers before releasing the original root lock."""
    pending = list(workers)
    while pending:
        for p in pending[:]:
            p.join(timeout=0.25)
            if p.exitcode is not None:
                print(f"{p.name} exit code: {p.exitcode}", flush=True)
                pending.remove(p)
        time.sleep(0.25)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--run", action="store_true")
    a = ap.parse_args()
    require(Path.cwd().resolve() == ROOT, "Run from the FINAL YEAR project root")
    require((ROOT / "repair_e5_privacy_v2.py").is_file(), "Original V2 repair script missing")
    require(OLD.is_dir() and NEW.is_dir(), "Expected existing V2 and V4 result roots are missing")
    current_counts()
    enough = resource_gate()
    if a.check:
        print("Read-only check. Existing training was not interrupted.", flush=True)
        return 0 if enough else 2
    require(enough, "Insufficient memory for two workers. Keep running sequentially.")
    import repair_e5_privacy_v2 as fix
    require(fix.ROOT == ROOT, "Incorrect repair module location")
    require(fix.NEW_NAME == NEW.name and fix.OLD_NAME == OLD.name, "Unexpected result root")
    # Uses the exact same root-wide lock as the sequential V4 runner.
    # The original process must be completely stopped before this point.
    with fix.lock(NEW):
        for name in ("t18_heart_pilot", "t19_heart_standard", "e3_heart_standard"):
            fix.V.audit(OLD / name)
        require(resource_gate(), "Memory headroom declined during startup")
        workers = []
        try:
            ctx = mp.get_context("spawn")
            for alpha in ALPHAS:
                proc = ctx.Process(target=worker, args=(alpha,), name=f"e5-alpha-{alpha:g}")
                proc.start()
                workers.append(proc)
            join_workers(workers)
        except KeyboardInterrupt:
            print("Interrupted. Waiting for workers to exit; preserve their attempt ledgers.", flush=True)
            # Ctrl+C in the Windows console normally reaches children as well.
            # Never abandon a live child while releasing the V4 root lock.
            for p in workers:
                if p.is_alive():
                    p.join()
            return 130
        except BaseException:
            # If startup fails after a child starts, wait for it, rather than allow a duplicate.
            for p in workers:
                if p.is_alive():
                    p.join()
            raise
        require(all(p.exitcode == 0 for p in workers),
                "At least one worker failed; preserve all files, inspect output, then resume.")
        folders, reports, lineages = [], [], []
        for alpha in ALPHAS:
            p = folder(alpha)
            report, lineage = fix.full_audit(p)
            folders.append(p)
            reports.append(report)
            lineages.append(lineage)
        fix.export(OLD, NEW, PREVIOUS, folders, reports, lineages)
        print("ALL FIVE STAGES VERIFIED (parallel E5, original protocol).", flush=True)
    return 0

if __name__ == "__main__":
    mp.freeze_support()
    try:
        sys.exit(main())
    except RuntimeError as e:
        print(f"STOPPED SAFELY: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
