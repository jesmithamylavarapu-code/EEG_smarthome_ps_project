"""
Reproducible Participant Selection & Download Script for
jml226/Home-Appliance-Control-Dataset -> datasets/home_appliance_control/

Selects at most 15 participants per appliance (69 total):
  - AirConditioner  : 10 / 10
  - BluetoothSpeaker: 14 / 14
  - Doorlock        : 15 / 15
  - ElectricLight   : 15 / 15
  - TV              : 15 / 30 (reproducibly sampled with seed=42)

Downloads the uniform 30 block files per selected participant (plus param/metadata
where present, and extra held-out AC Training31..40 for verification if needed)
using concurrent HTTPS downloads with retries and resume-skipping.
"""

from __future__ import annotations

import json
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "datasets" / "home_appliance_control"
REPO_TREE_PATH = DATASET_DIR / "repo_tree.json"
MANIFEST_PATH = DATASET_DIR / "selected_participants_manifest.json"

RAW_BASE = "https://raw.githubusercontent.com/jml226/Home-Appliance-Control-Dataset/main"

APPLIANCE_TARGETS = {
    "AirConditioner": 10,
    "BluetoothSpeaker": 14,
    "Doorlock": 15,
    "ElectricLight": 15,
    "TV": 15,
}


def select_participants(seed: int = 42) -> Dict[str, List[str]]:
    with open(REPO_TREE_PATH, "r", encoding="utf-8") as f:
        blobs = json.load(f)

    subs_by_app: Dict[str, set] = defaultdict(set)
    for b in blobs:
        parts = b["path"].split("/")
        if len(parts) >= 3 and parts[0] in APPLIANCE_TARGETS:
            subs_by_app[parts[0]].add(parts[1])

    rng = random.Random(seed)
    selected: Dict[str, List[str]] = {}
    for app, target_n in APPLIANCE_TARGETS.items():
        all_subs = sorted(subs_by_app[app])
        if len(all_subs) > target_n:
            chosen = sorted(rng.sample(all_subs, target_n))
        else:
            chosen = all_subs
        selected[app] = chosen
    return selected


def build_download_list(selected: Dict[str, List[str]]) -> List[Tuple[str, int]]:
    with open(REPO_TREE_PATH, "r", encoding="utf-8") as f:
        blobs = json.load(f)

    selected_pairs = {(app, sub) for app, subs in selected.items() for sub in subs}
    files_to_get: List[Tuple[str, int]] = []
    for b in blobs:
        parts = b["path"].split("/")
        if len(parts) < 3:
            continue
        app, sub, fname = parts[0], parts[1], parts[-1]
        if (app, sub) not in selected_pairs:
            continue

        # Download Testing1..30 for all selected subjects, param.mat for AC,
        # and Training1..30 for AC (since AC Testing lacks target cues between 11 and 12)
        is_testing = "_Testing" in fname and fname.endswith(".mat")
        is_ac_train_block = (
            app == "AirConditioner"
            and "_Training" in fname
            and fname.endswith(".mat")
            and not fname.endswith("_Training.mat")
        )
        is_param = fname == "param.mat"
        if is_testing or is_ac_train_block or is_param:
            files_to_get.append((b["path"], int(b.get("size", 0))))

    return sorted(files_to_get)


def _download_one(rel_path: str, expected_size: int) -> Tuple[str, bool, str]:
    dest = DATASET_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size == 0 or dest.stat().st_size == expected_size):
        return rel_path, True, "cached"

    url = f"{RAW_BASE}/{rel_path}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NeuroHome-Dataset-Fetcher/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if expected_size > 0 and len(data) != expected_size:
                raise IOError(f"Size mismatch: got {len(data)}, expected {expected_size}")
            dest.write_bytes(data)
            return rel_path, True, "downloaded"
        except Exception as exc:
            last_err = str(exc)
    return rel_path, False, last_err


def main() -> None:
    selected = select_participants(seed=42)
    files_to_get = build_download_list(selected)
    total_mb = sum(sz for _, sz in files_to_get) / (1024 * 1024)

    manifest = {
        "seed": 42,
        "selected_participants": selected,
        "participant_counts": {k: len(v) for k, v in selected.items()},
        "total_participants": sum(len(v) for v in selected.values()),
        "files_planned": len(files_to_get),
        "planned_mb": round(total_mb, 2),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Planned: {manifest['total_participants']} participants, {len(files_to_get)} files ({total_mb:.1f} MB)")

    ok_count = 0
    failed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_download_one, p, sz) for p, sz in files_to_get]
        for idx, fut in enumerate(as_completed(futures), start=1):
            rel_path, ok, status = fut.result()
            if ok:
                ok_count += 1
            else:
                failed.append((rel_path, status))
            if idx % 200 == 0 or idx == len(files_to_get):
                print(f"Progress: {idx}/{len(files_to_get)} (ok={ok_count}, failed={len(failed)})", flush=True)

    if failed:
        print("FAILED FILES:", failed[:10])
        raise RuntimeError(f"{len(failed)} files failed to download.")
    print("All selected dataset files downloaded cleanly.")


if __name__ == "__main__":
    main()
