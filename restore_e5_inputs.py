"""Recover original E5 input bytes only when SHA-256 matches the frozen manifest.
No data regeneration, manifest edits, training, or changes to run/attempt files.
Keep a backup of any replaced input outside the project repository.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import os
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OLD = DATA / "results_correction_v2_exact_alpha_20261223"
NEW = DATA / "results_correction_v4_e5_strict_loader_20261223"
FILES = {"1.0": "cdc_alpha1p0_ready.csv", "0.3": "cdc_alpha0p3_ready.csv"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def variants(data):
    yield "exact", data
    lf = data.replace(b"\r\n", b"\n")
    yield "LF", lf
    yield "CRLF", lf.replace(b"\n", b"\r\n")


def git(*args):
    try:
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)
        return p.stdout if p.returncode == 0 else None
    except FileNotFoundError:
        return None


def find_bytes(target, expected, original):
    paths = [target]
    if original:
        paths.append(Path(original))
        if not target.is_file() or sha(target.read_bytes()) != expected:
            paths.extend(DATA.rglob(target.name))
    seen = set()
    for p in paths:
        p = p.resolve()
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        for label, candidate in variants(p.read_bytes()):
            if sha(candidate) == expected:
                return candidate, f"{p} ({label})"
    rel = target.relative_to(ROOT).as_posix()
    commits = git("log", "--all", "--format=%H", "--", rel) or b""
    for commit in dict.fromkeys(["HEAD", *commits.decode("ascii").splitlines()]):
        blob = git("show", f"{commit}:{rel}")
        if blob is not None:
            for label, candidate in variants(blob):
                if sha(candidate) == expected:
                    return candidate, f"git {commit[:12]}:{rel} ({label})"
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alpha", choices=("1.0", "0.3", "both"), default="both")
    ap.add_argument("--restore", action="store_true",
                    help="Replace mismatched inputs only after exact SHA-256 verification; otherwise diagnose.")
    a = ap.parse_args()
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run from the project root.")
    alphas = tuple(FILES) if a.alpha == "both" else (a.alpha,)
    required = {}

    def register(target, expected, original=None):
        target = target.resolve()
        if not target.is_relative_to(ROOT):
            raise RuntimeError(f"Manifest source escapes project: {target}")
        if target in required and required[target][0] != expected:
            raise RuntimeError(f"Conflicting historical input hashes: {target}")
        required[target] = (expected, original or required.get(target, (None, None))[1])

    for alpha in alphas:
        stage = f"e5_cdc_alpha_{float(alpha):g}_standard"
        historical = json.loads((OLD / stage / "manifest.json").read_text(encoding="utf-8"))
        dataset = historical["dataset"]
        register(DATA / "processed" / FILES[alpha], dataset["source_sha256"], dataset["source"])
        manifests = [historical]
        corrected = NEW / stage / "manifest.json"
        if corrected.is_file():
            manifests.append(json.loads(corrected.read_text(encoding="utf-8")))
        for m in manifests:
            for rel, expected in m["source_hashes"].items():
                register(ROOT / rel.replace("\\", "/"), expected)

    backup = ROOT.parent / "E5_manifest_input_backups" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    failures = 0
    for path, (expected, original) in required.items():
        rel = path.relative_to(ROOT)
        current = sha(path.read_bytes()) if path.is_file() else "MISSING"
        print(f"\n{rel}\n  Expected: {expected}\n  Actual:   {current}", flush=True)
        if current == expected:
            print("  PASS", flush=True)
            continue
        found, source = find_bytes(path, expected, original)
        if found is None:
            print("  NOT RECOVERABLE from local inputs, line endings or local Git history.", flush=True)
            failures += 1
            continue
        print(f"  EXACT MATCH FOUND: {source}", flush=True)
        if not a.restore:
            failures += 1
            continue
        if path.is_file():
            destination = backup / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            if sha(destination.read_bytes()) != current:
                raise RuntimeError("Backup verification failed; original was not replaced.")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".e5-recovery-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(found)
            if sha(Path(tmp).read_bytes()) != expected:
                raise RuntimeError("Temporary file hash mismatch")
            os.replace(tmp, path)
        finally:
            if Path(tmp).exists():
                Path(tmp).unlink()
        if sha(path.read_bytes()) != expected:
            raise RuntimeError("Restored hash mismatch")
        print("  RESTORED EXACT HISTORICAL BYTES", flush=True)
    if backup.exists():
        print(f"Backups of replaced inputs: {backup}", flush=True)
    print(f"\n{'PASS: all selected manifest inputs match' if failures == 0 else f'BLOCKED: {failures} input(s) unresolved'}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
