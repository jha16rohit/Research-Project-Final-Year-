"""Build a byte-preserving, allowlisted E5 transfer ZIP, with no Git history or private noise seeds.

Run only after all experiment workers have stopped. Share only with an authorized
research device/collaborator: the checkpoint files contain research diagnostics.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OLD = DATA / "results_correction_v2_exact_alpha_20261223"
NEW = DATA / "results_correction_v4_e5_strict_loader_20261223"
OUTPUT = ROOT / "E5_Device2_Transfer.zip"
EARLIER = ("t18_heart_pilot", "t19_heart_standard", "e3_heart_standard")
AUDIT_FILES = ("manifest.json", "frozen_selection.json", "completion.json",
               "runs.csv", "per_site.csv", "reference_manifest.csv", "selection.csv",
               "comparisons.csv", "privacy_ledger.csv", "accounting_summary.json")
STAGES = ("e5_cdc_alpha_1_standard", "e5_cdc_alpha_0.3_standard")
CSV_FILES = ("cdc_alpha1p0_ready.csv", "cdc_alpha0p3_ready.csv")
FILES = set()


def add(p, required=True):
    if not p.is_file():
        if required:
            raise FileNotFoundError(p)
        return
    rel = p.relative_to(ROOT)
    if any(part in (".git", ".venv", "private_noise_seeds", "__pycache__")
           for part in rel.parts) or p.name == ".repair_worker.lock":
        raise RuntimeError(f"Forbidden transfer path: {rel}")
    if p.resolve() != ROOT / rel:
        raise RuntimeError(f"Linked or redirected file: {rel}")
    FILES.add(p)


def hash_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def add_stage(folder, required=False):
    if not folder.is_dir():
        if required:
            raise FileNotFoundError(folder)
        return
    if required:
        add(folder / "manifest.json")
    for name in AUDIT_FILES:
        add(folder / name, required=False)
    for sub in ("runs", "attempts", "reuse_lineage"):
        for p in (folder / sub).glob("*.json"):
            add(p)


def main():
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run from the FINAL YEAR project root.")
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists; rename it before a new export.")
    for name in ("run_e5_single.py", "repair_e5_privacy_v2.py"):
        add(ROOT / name)
    for p in (ROOT / "baselines").rglob("*.py"):
        if "__pycache__" not in p.parts:
            add(p)
    for name in EARLIER:
        for fn in AUDIT_FILES:
            add(OLD / name / fn)
    for stage, name in zip(STAGES, CSV_FILES):
        add_stage(OLD / stage, required=True)
        add_stage(NEW / stage)
        manifest = json.loads((OLD / stage / "manifest.json").read_text(encoding="utf-8"))
        csv = DATA / "processed" / Path(manifest["dataset"]["source"]).name
        add(csv)
        if hash_file(csv) != manifest["dataset"]["source_sha256"]:
            raise RuntimeError(f"Original partition hash mismatch: {csv}")
        for rel, expected in manifest["source_hashes"].items():
            path = ROOT / rel.replace("\\", "/")
            add(path)
            if hash_file(path) != expected:
                raise RuntimeError(f"Historical source hash mismatch: {path}")
    deps = subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    with ZipFile(OUTPUT, "x", ZIP_DEFLATED) as z:
        for path in sorted(FILES):
            z.write(path, path.relative_to(ROOT).as_posix())
        z.writestr("requirements-e5-transfer.txt", deps)
        z.writestr("python-e5-transfer.txt", sys.version + "\n")
    with ZipFile(OUTPUT) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP verification failed: {bad}")
        assert not any("private_noise_seeds" in Path(n).parts or
                       ".git" in Path(n).parts or n.endswith(".repair_worker.lock")
                       for n in z.namelist())
        for stage in STAGES:
            prefix = f"data/{NEW.name}/{stage}/runs/"
            n = sum(p.startswith(prefix) and p.endswith(".json") for p in z.namelist())
            print(f"{stage}: {n}/320 cached runs in ZIP")
    print(f"Verified archive: {OUTPUT}")
    print(f"SHA256: {hash_file(OUTPUT)}")
    print("Private RNG seeds, active locks, Git history and raw source data excluded.")


if __name__ == "__main__":
    main()
