"""Versioned E5 repair. Put in the FINAL YEAR project root.
Default --check is read-only (real loader wrapping and synthetic one-step probes; no protected training).
--run executes both corrected alpha stages and validates/export evidence.
Original runner, manifests, outputs, attempts and RNG seeds are not modified.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from baselines.Failure_Correction import run_research as R
from baselines.Failure_Correction import research_protocol as P
from baselines.Failure_Correction import check_research_outputs as V

ROOT = Path(__file__).resolve().parent
OLD_NAME = "results_correction_v2_exact_alpha_20261223"
PREVIOUS_REPAIR_NAME = "results_correction_v3_e5_strict_20261223"
NEW_NAME = "results_correction_v4_e5_strict_loader_20261223"
TARGET = 4.0
HEADROOM = 0.01
TOLERANCE = 0.0001
SIGMA = {}
POLICY = "E5_STRICT_RDP_ACTUAL_POISSON_LOADER_V2"
EXPECTED_SCHEDULES = {}
ORIGINAL_RUNNER_HASH = "9237fba8981f0ac7280afaee062af1be437e77a96a0bc3a2a7c6baf3857eb54a"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def projected_epsilon(sigma, q, steps):
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant()
    for _ in range(steps):
        acc.step(noise_multiplier=sigma, sample_rate=q)
    return float(acc.get_epsilon(delta=P.DELTA))


def noise_for(batches, rounds, eps=TARGET, q=None):
    """Calibrate against exact loader-derived RDP step count, not approximate epsilon."""
    from opacus.accountants.utils import get_noise_multiplier
    q = 1.0 / batches if q is None else float(q)
    require(batches > 0 and math.isfinite(q) and 0 < q <= 1, "Invalid actual sampler schedule")
    steps = batches * rounds * R.EPOCHS
    key = (batches, q, steps, eps, P.DELTA)
    if key not in SIGMA:
        sigma = float(get_noise_multiplier(
            target_epsilon=eps - HEADROOM, target_delta=P.DELTA,
            sample_rate=q, steps=steps, accountant="rdp",
            epsilon_tolerance=TOLERANCE,
        ))
        require(math.isfinite(sigma) and sigma > 0, "Invalid calibrated sigma")
        prediction = projected_epsilon(sigma, q, steps)
        for _ in range(64):
            if math.isfinite(prediction) and prediction <= eps - HEADROOM:
                break
            sigma *= 1.01
            prediction = projected_epsilon(sigma, q, steps)
        else:
            raise RuntimeError("Unable to calibrate conservative RDP schedule")
        SIGMA[key] = (sigma, prediction)
    return SIGMA[key]


ORIGINAL_PRIVATE_CLIENT = R.PrivateClient


class StrictPrivateClient(ORIGINAL_PRIVATE_CLIENT):
    def __init__(self, X, y, d, kind, eps, seed, noise_seed, rounds):
        self.planned_steps = None
        if eps is None:
            # Exactly the original non-private clipping path.
            super().__init__(X, y, d, kind, eps, seed, noise_seed, rounds)
            return
        model = R.model_for(d, kind, seed)
        opt = R.torch.optim.SGD(model.parameters(), lr=R.LR)
        loader = R.DataLoader(R.TensorDataset(X, y), batch_size=R.BATCH, shuffle=True,
                              generator=R.torch.Generator().manual_seed(seed))
        original_batches = len(loader)
        self.engine = R.PrivacyEngine(accountant="rdp")
        self.eps = eps
        # Construct the real private loader first. This provisional multiplier
        # is never used for an optimizer step; replace it before any training.
        self.model, self.opt, self.loader = self.engine.make_private(
            module=model, optimizer=opt, data_loader=loader,
            noise_multiplier=1.0, max_grad_norm=R.CLIP, poisson_sampling=True,
            noise_generator=R.torch.Generator().manual_seed(noise_seed),
        )
        batches = len(self.loader)
        sampler = self.loader.batch_sampler
        sampler_q = float(sampler.sample_rate)
        loader_q = float(self.loader.sample_rate)
        require(math.isclose(sampler_q, loader_q, rel_tol=1e-12, abs_tol=0),
                "Private loader and sampler disagree about inclusion probability")
        require(batches > 0 and math.isfinite(sampler_q) and 0 < sampler_q <= 1,
                "Invalid actual Poisson schedule")
        # Opacus normally attaches the hook with 1/len(private_loader).
        # Use the larger of that value and the actual inclusion probability.
        q = max(sampler_q, 1.0 / batches)
        self.planned_steps = batches * rounds * R.EPOCHS
        sigma, prediction = noise_for(batches, rounds, eps, q=q)
        self.opt.noise_multiplier = sigma
        self.opt.attach_step_hook(self.engine.accountant.get_optimizer_hook_fn(sample_rate=q))
        self.sigma = float(self.opt.noise_multiplier)
        self.loss = R.nn.BCEWithLogitsLoss()
        require(self.sigma == sigma, "Noise multiplier changed unexpectedly")
        require(not self.engine.accountant.history, "Unexpected optimizer steps during setup")
        self.prediction = prediction
        self.accounting_q = q
        self.schedule = {"n_train": len(X), "original_batches_per_epoch": original_batches,
                         "batches_per_epoch": batches, "planned_steps": self.planned_steps,
                         "sampler_rate": sampler_q, "sample_rate": q, "sigma": sigma,
                         "planned_epsilon": prediction}
        expected = EXPECTED_SCHEDULES.get((len(X), rounds, eps))
        if expected is not None:
            require(P.digest(self.schedule) == P.digest(expected),
                    f"Runtime schedule differs from synthetic preflight: n={len(X)}")

    def verify_history(self, expected_steps):
        history = self.engine.accountant.history
        steps = sum(int(x[2]) for x in history)
        require(steps == expected_steps,
                f"RDP step mismatch: actual={steps}, expected={expected_steps}")
        require(all(math.isclose(float(x[0]), self.sigma, rel_tol=1e-12, abs_tol=0)
                    and math.isclose(float(x[1]), self.accounting_q, rel_tol=1e-12, abs_tol=0)
                    for x in history), "Actual accountant history differs from planned sigma/sample rate")

    def spent(self):
        value = super().spent()
        if self.eps is not None:
            self.verify_history(self.planned_steps)
            require(math.isfinite(value) and value <= self.eps,
                    f"Actual epsilon {value} exceeds target {self.eps}; attempt remains reserved")
        return value


def synthetic_schedule(n, d, rounds):
    """Exercise the installed Opacus wrapping AND one step, on dummy data only."""
    key = (n, rounds, TARGET)
    if key in EXPECTED_SCHEDULES:
        return EXPECTED_SCHEDULES[key]
    X = R.torch.zeros((n, d), dtype=R.torch.float32)
    y = R.torch.zeros(n, dtype=R.torch.float32)
    client = StrictPrivateClient(X, y, d, "logreg", TARGET, 12345, 67890, rounds)
    client.model.train()
    # Use the actual private loader, including the original empty-batch path.
    xb, yb = next(iter(client.loader))
    client.opt.zero_grad()
    out = client.model(xb).squeeze(1)
    loss = client.loss(out, yb) if len(yb) else out.sum()
    loss.backward()
    client.opt.step()
    client.verify_history(1)
    schedule = client.schedule
    EXPECTED_SCHEDULES[key] = schedule
    return schedule


def normalized_sources(meta):
    return {k.replace("\\", "/"): v for k, v in meta["source_hashes"].items()}


def historical_attempts(folder):
    # Only public-to-server accounting summaries; never read private_noise_seeds.
    return [(p, P.load_json(p)) for p in sorted((folder / "attempts").glob("*.json"))]


def valid_run(obj, rid, sites, cfg=None, strict=False):
    r = obj["run"]
    require(r["run_id"] == rid, "Cached run identity mismatch")
    if cfg is not None:
        require(all(P.digest(r.get(k)) == P.digest(v) for k, v in cfg.items()),
                "Cached configuration mismatch")
    rows = obj["sites"]
    require(len(rows) == len(sites) and {x["site"] for x in rows} == set(sites),
            "Cached site coverage mismatch")
    require(all(x["run_id"] == rid and x["dp"] == r["dp"] and
                x["honest"] == (x["site"] != r["attacker"]) for x in rows), "Cached site identity mismatch")
    if r["dp"] == "clip":
        require(all(x["sigma"] == 0 and x["epsilon_spent"] is None for x in rows),
                "Invalid clipping-only cache")
    elif r["dp"] == "eps4":
        values = [x["epsilon_spent"] for x in rows if x["honest"]]
        limit = TARGET if strict else TARGET + 1e-6
        require(values and all(isinstance(v, (int, float)) and math.isfinite(v) and v <= limit for v in values)
                and r["honest_epsilon_ok"] is True and abs(max(values)-r["honest_max_epsilon"]) < 1e-9,
                "Invalid accountant cache")
    else:
        raise RuntimeError("Unknown DP condition in cache")
    if r["phase"] in ("calibration", "development"):
        require(isinstance(obj.get("trace"), dict) and
                len(obj["trace"]["scores"]) == r["rounds"] and
                len(obj["trace"]["valid"]) == r["rounds"], "Missing cached diagnostic trace")


def prepare(old_root, new_root, alpha, versions):
    name = f"e5_cdc_alpha_{alpha:g}_standard"
    old = old_root / name
    m = P.load_json(old / "manifest.json")
    require(m["stage"] == "e5" and m["profile"] == "standard" and m["model"] == "logreg",
            f"Wrong historical stage: {old}")
    hashes = normalized_sources(m)
    require(hashes.get("baselines/Failure_Correction/run_research.py") == ORIGINAL_RUNNER_HASH,
            "Historical runner differs from the inspected version; stop and review")
    for rel, digest in hashes.items():
        require(P.file_hash(ROOT / rel) == digest, f"Historical code changed: {rel}")
    d = m["dataset"]
    part = d["partition"]
    frozen = "frozen" in str(part.get("mode", "")).lower()
    require(frozen or "partition_seed" in part, "Unknown historical partition mode")
    a = SimpleNamespace(stage="e5", profile="standard", out=new_root, threads=m["settings"]["threads"],
                        cdc_source=Path(d["source"]), cdc_alpha=alpha,
                        cdc_label="y", cdc_split="split", cdc_features=d["features"],
                        cdc_feature_json=None, cdc_already_scaled=d["preprocessed"],
                        cdc_partition_seed=part.get("partition_seed", 2026),
                        cdc_frozen_partition=frozen, cdc_client="client")
    f, features, sites, mixes, sick, dataset, meta = R.load_dataset(a)
    conf = R.profile(a, sites, mixes)
    require(P.digest(meta) == P.digest(d), f"Frozen dataset/partition differs: {name}")
    require(P.digest(conf) == P.digest(m["config"]), f"Protocol settings differ: {name}")
    require(P.digest(dict(versions)) == P.digest(m["versions"]), "Dependency versions differ")
    expected_settings = {"lr": R.LR, "batch": R.BATCH, "epochs": R.EPOCHS, "clip": R.CLIP,
                         "delta": P.DELTA, "accountant": "rdp", "poisson": True,
                         "recall_tolerance": P.RECALL_TOL, "threads": a.threads, "ema_beta": .8}
    require(P.digest(expected_settings) == P.digest(m["settings"]), "Historical training settings differ")
    require(sum(R.planned(conf).values()) == 320, "Unexpected E5 run count")
    schedules = {}
    R.torch.set_num_threads(a.threads)
    for site in sites:
        n = int(((f.site == site) & (f.split == "protected")).sum())
        require(n > 0, f"Empty train cohort: {site}")
        schedules[site] = synthetic_schedule(n, len(features), conf["rounds"])
    previous = [P.load_json(p)["run"] for p in sorted((old / "runs").glob("*.json"))]
    invalid = [r for r in previous if r["dp"] == "eps4" and r["honest_epsilon_ok"] is not True]
    reuse_candidates = [r for r in previous if r["dp"] == "clip" and r["method"] == "baseline"]
    print(f"\n{name}: manifest/source/config/version checks PASSED", flush=True)
    print(f"  Historical cached={len(previous)}/320; failed epsilon={len(invalid)}; "
          f"potentially reusable independent clip baselines={len(reuse_candidates)}", flush=True)
    for site, s in schedules.items():
        print(f"  {site}: n={s['n_train']} batches={s['original_batches_per_epoch']}->{s['batches_per_epoch']} steps={s['planned_steps']} sigma={s['sigma']:.9f} "
              f"projected_epsilon={s['planned_epsilon']:.9f}", flush=True)
    return a, f, features, sites, mixes, sick, dataset, meta, conf, old, m, schedules


class CorrectedExperiment(R.Experiment):
    def __init__(self, item, versions):
        a, frame, features, sites, mixes, sick, name, meta, conf, old, old_manifest, schedules = item
        self.a, self.frame, self.features, self.sites = a, frame, features, sites
        self.mixes, self.sick, self.name, self.conf = mixes, sick, name, conf
        self.kind = "logreg"
        self.main = [s for s in sites if s != "switzerland"]
        self.main_idx = [sites.index(s) for s in self.main]
        self.p = Path(a.out) / f"e5_{name}_{a.profile}"
        self.old, self.old_manifest = old, old_manifest
        self.old_hash = P.digest(old_manifest)
        self.data = R.tensors(frame, features, sites)
        self.manifest = copy.deepcopy(old_manifest)
        self.manifest["source_hashes"][Path(__file__).name] = P.file_hash(Path(__file__))
        self.manifest["privacy_repair"] = {
            "policy": POLICY, "historical_manifest_digest": self.old_hash,
            "historical_stage": old.name, "target_epsilon": TARGET, "headroom": HEADROOM,
            "epsilon_tolerance": TOLERANCE, "schedules": schedules,
            "cache_policy": "Reuse only independent clipping-only baseline runs with original manifest identity, full accounting ledger and explicit lineage. Rerun all eps4 and calibration-dependent candidates.",
            "historical_attempts_retained": True,
            "sampling_policy": "Actual Poisson loader length and conservative max of sampler inclusion rate and inverse loader length; synthetic optimizer hook check before protected training.",
            "note": "Historical overshoots remain actual historical expenditures; reruns do not erase them.",
        }
        P.fixed_manifest(self.p / "manifest.json", self.manifest)
        self.manifest_hash = P.digest(self.manifest)
        self.refs, self.selection, self.expected = {}, {}, set()
        self.started, self.completed = R.time.time(), 0
        self.attempt_index = {}
        for path, rows in historical_attempts(old):
            require(isinstance(rows, list) and rows, f"Invalid historical ledger: {path.name}")
            require(len({r["run_id"] for r in rows}) == 1, "Mixed run IDs in old attempt")
            self.attempt_index.setdefault(rows[0]["run_id"], []).append((path, rows))

    def run(self, phase, mix, draw, seed, dp, family, method, attack, attacker, cal=None, ema=False):
        _, ref = self.ref(phase, mix, draw)
        cfg = {"stage": "e5", "profile": self.a.profile, "phase": phase, "dataset": self.name,
               "model": self.kind, "mix": mix, "draw": draw, "reference_hash": ref["reference_hash"],
               "seed": seed, "dp": dp, "family": family, "method": method,
               "variant": None if cal is None else cal.variant, "ema": bool(ema),
               "k": None if cal is None else float(cal.k), "attack": attack,
               "attacker": attacker, "rounds": self.conf["rounds"]}
        def run_id(manifest_hash):
            h = P.digest({"manifest": manifest_hash, "cfg": cfg,
                          "cal": None if cal is None else P.cal_dict(cal)})
            return f"e5-{phase}-{h[:24]}"
        rid = run_id(self.manifest_hash)
        new_path = self.p / "runs" / (rid + ".json")
        if new_path.exists():
            valid_run(P.load_json(new_path), rid, self.sites, cfg, strict=True)
        elif dp == "clip" and method == "baseline" and cal is None and not ema:
            old_id = run_id(self.old_hash)
            old_path = self.old / "runs" / (old_id + ".json")
            if old_path.is_file():
                obj = P.load_json(old_path)
                valid_run(obj, old_id, self.sites, cfg)
                candidates = [(p, rows) for p, rows in self.attempt_index.get(old_id, [])
                              if all(r["status"] == "completed" for r in rows)]
                # A replay is allowed only with unambiguous complete original provenance.
                if len(candidates) == 1:
                    source_attempt, rows = candidates[0]
                    require(len(rows) == len(self.sites) and {r["site"] for r in rows} == set(self.sites)
                            and all(r["dp"] == "clip" and r["phase"] == phase and
                                    r["honest"] == (r["site"] != attacker) and
                                    r["epsilon_spent"] is None and r["nominal_epsilon"] is None
                                    for r in rows), "Invalid historical clipping ledger")
                    reused = copy.deepcopy(obj)
                    reused["run"]["run_id"] = rid
                    for site in reused["sites"]:
                        site["run_id"] = rid
                    carried = copy.deepcopy(rows)
                    for row in carried:
                        row["run_id"] = rid
                        row["note"] = f"REUSED existing clipping result; original run {old_id}; no new training."
                    lineage = {"new_run_id": rid, "old_run_id": old_id, "original_run_sha256": P.file_hash(old_path),
                               "original_attempt_id": rows[0]["attempt_id"],
                               "original_attempt_sha256": P.file_hash(source_attempt),
                               "old_manifest_digest": self.old_hash, "new_training": False}
                    P.fixed_manifest(self.p / "reuse_lineage" / (rid + ".json"), lineage)
                    P.fixed_manifest(self.p / "attempts" / (rows[0]["attempt_id"] + ".json"), carried)
                    P.fixed_manifest(new_path, reused)
                    print(f"REUSED {old_id} -> {rid} (no new training)", flush=True)
        obj = super().run(phase, mix, draw, seed, dp, family, method, attack, attacker, cal, ema)
        valid_run(obj, rid, self.sites, cfg, strict=True)
        return obj


def full_audit(folder):
    result = V.audit(folder)
    manifest = P.load_json(folder / "manifest.json")
    require(manifest["privacy_repair"]["policy"] == POLICY, "Correction version absent")
    sites = manifest["dataset"]["sites"]
    objs = [P.load_json(p) for p in sorted((folder / "runs").glob("*.json"))]
    require(len(objs) == 320, "Missing individual run evidence")
    for obj in objs:
        valid_run(obj, obj["run"]["run_id"], sites, strict=True)
        if obj["run"]["dp"] == "eps4":
            for row in obj["sites"]:
                schedule = manifest["privacy_repair"]["schedules"][row["site"]]
                require(abs(row["sigma"] - schedule["sigma"]) <= 1e-12
                        and row["epsilon_spent"] <= TARGET, "Corrected schedule mismatch")
    lineage = [P.load_json(p) for p in sorted((folder / "reuse_lineage").glob("*.json"))]
    by_id = {o["run"]["run_id"]: o["run"] for o in objs}
    require(len({x["new_run_id"] for x in lineage}) == len(lineage)
            and all(x["new_run_id"] in by_id and by_id[x["new_run_id"]]["dp"] == "clip"
                    and by_id[x["new_run_id"]]["method"] == "baseline"
                    and x["new_training"] is False for x in lineage), "Invalid reuse lineage")
    result["reused_clip_baselines"] = len(lineage)
    result["new_valid_runs"] = 320 - len(lineage)
    return result, lineage


def export(old_root, new_root, previous_root, folders, reports, lineages):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    legacy_reports = []
    for name in ("t18_heart_pilot", "t19_heart_standard", "e3_heart_standard"):
        legacy_reports.append(V.audit(old_root / name))
    lineage_index = dict(zip((p.name for p in folders), lineages))
    e5_report = {"corrected_stages": reports, "previous_failed_attempts_retained": True,
                 "note": "Historical and corrected attempt ledgers overlap on explicitly reused baseline attempts. Deduplicate by attempt_id and site; no joint privacy guarantee is claimed."}
    for combined, file_prefix in ((False, "T20_E5_Strict_Evidence"), (True, "T18_T19_T20_Strict_Research_Evidence")):
        zip_path = ROOT / f"{file_prefix}_{stamp}.zip"
        with ZipFile(zip_path, "x", ZIP_DEFLATED) as z:
            if combined:
                for name in ("t18_heart_pilot", "t19_heart_standard", "e3_heart_standard"):
                    for fn in V.REQUIRED:
                        z.write(old_root / name / fn, f"{name}/{fn}")
            for corrected in folders:
                for fn in V.REQUIRED:
                    z.write(corrected / fn, f"{corrected.name}/{fn}")
                z.writestr(f"{corrected.name}/reuse_lineage.json",
                           json.dumps(lineage_index[corrected.name], indent=2))
                old = old_root / corrected.name
                prefix = f"historical_invalid_or_partial/{old.name}"
                z.write(old / "manifest.json", f"{prefix}/manifest.json")
                # Export accounting rows only, not historical scores/traces or private noise seeds.
                led = [row for _, rows in historical_attempts(old) for row in rows]
                z.writestr(f"{prefix}/privacy_attempts.json", json.dumps(led, indent=2))
                failures = [P.load_json(p)["run"] for p in sorted((old / "runs").glob("*.json"))]
                failures = [r for r in failures if r["dp"] == "eps4" and r["honest_epsilon_ok"] is not True]
                z.writestr(f"{prefix}/budget_failures.json", json.dumps(failures, indent=2))
                prior = previous_root / corrected.name
                if (prior / "manifest.json").is_file():
                    prefix3 = f"previous_repair_v3_partial/{prior.name}"
                    z.write(prior / "manifest.json", f"{prefix3}/manifest.json")
                    prior_led = [row for _, rows in historical_attempts(prior) for row in rows]
                    z.writestr(f"{prefix3}/privacy_attempts.json", json.dumps(prior_led, indent=2))

            z.writestr("verification_summary.json",
                       json.dumps({"earlier_stages": legacy_reports if combined else [], **e5_report}, indent=2))
        print("VERIFIED EVIDENCE:", zip_path, flush=True)


@contextlib.contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    p = root / ".repair_worker.lock"
    with p.open("a+b") as fp:
        fp.seek(0, 2)
        if not fp.tell():
            fp.write(b"0")
            fp.flush()
        fp.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    flags = ap.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--run", action="store_true")
    ap.add_argument("--old-out", type=Path, default=ROOT / "data" / OLD_NAME)
    ap.add_argument("--new-out", type=Path, default=ROOT / "data" / NEW_NAME)
    ap.add_argument("--previous-out", type=Path, default=ROOT / "data" / PREVIOUS_REPAIR_NAME)
    a = ap.parse_args()
    old, new = a.old_out.resolve(), a.new_out.resolve()
    previous = a.previous_out.resolve()
    require(old != new and old not in new.parents and new not in old.parents,
            "Historical and corrected roots must be separate")
    require(previous != new and previous not in new.parents and new not in previous.parents,
            "Previous repair root must remain separate")
    require(Path.cwd().resolve() == ROOT, "Run from the FINAL YEAR project root")
    versions = R.backend()
    items = [prepare(old, new, alpha, versions) for alpha in (1.0, 0.3)]
    print("\nBOTH ALPHA PREFLIGHTS PASSED; synthetic optimizer hooks verified; no protected training executed.", flush=True)
    if not a.run:
        return
    with lock(new):
        # Audit the earlier finished stages before incurring new training cost.
        for name in ("t18_heart_pilot", "t19_heart_standard", "e3_heart_standard"):
            V.audit(old / name)
        R.PrivateClient = StrictPrivateClient
        folders, reports, lineages = [], [], []
        for item in items:
            R.torch.set_num_threads(item[0].threads)
            exp = CorrectedExperiment(item, versions)
            exp.execute()
            report, lineage = full_audit(exp.p)
            folders.append(exp.p)
            reports.append(report)
            lineages.append(lineage)
            print("STRICT E5 VERIFIED:", json.dumps(report), flush=True)
        export(old, new, previous, folders, reports, lineages)
        print("ALL FIVE STAGES VERIFIED (historical T18/T19/E3 + corrected E5 alphas).", flush=True)


if __name__ == "__main__":
    main()
