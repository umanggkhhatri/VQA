#!/usr/bin/env python3
"""
Pre-download AMGoT-VQA benchmark datasets to local disk (`save_to_disk` Arrow format)
on a machine with internet access, then upload to PARAM-Rudra scratch storage.

Usage:
    python scripts/download_datasets.py
    python scripts/download_datasets.py --out-dir ~/amgot_datasets
    python scripts/download_datasets.py --datasets scienceqa math
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("download_datasets")

# (dataset_key, local_split_name, [(hf_repo_id, hf_split), ...])
DATASET_SPECS: Dict[str, List[Tuple[str, List[Tuple[str, str]]]]] = {
    "scienceqa": [
        ("test", [("derek-thomas/ScienceQA", "test")]),
        ("validation", [("derek-thomas/ScienceQA", "validation")]),
    ],
    "okvqa": [
        ("val", [("lmms-lab/OK-VQA", "val2014")]),
    ],
    "math": [
        ("test", [("DigitalLearningGmbH/MATH-lighteval", "test")]),
    ],
}


def download_one(ds_key: str, local_split: str, candidates: List[Tuple[str, str]], out_dir: Path) -> bool:
    """Downloads and saves one dataset split via Dataset.save_to_disk."""
    from datasets import load_dataset

    target_dir = out_dir / f"{ds_key}_{local_split}"
    if target_dir.is_dir() and (
        (target_dir / "dataset_info.json").is_file()
        or (target_dir / "state.json").is_file()
    ):
        logger.info(f"✓ Already exists, skipping: {target_dir}")
        return True

    for repo_id, hf_split in candidates:
        try:
            logger.info(f"Downloading {ds_key} ({repo_id}, split={hf_split}) ...")
            ds = load_dataset(repo_id, split=hf_split)
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            ds.save_to_disk(str(target_dir))
            logger.info(f"✓ Saved {len(ds)} rows -> {target_dir}")
            return True
        except Exception as e:
            logger.warning(f"Failed loading {repo_id} ({hf_split}): {e}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download AMGoT-VQA datasets for PARAM-Rudra")
    parser.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/amgot_datasets"),
        help="Local directory to save Arrow datasets",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["scienceqa", "okvqa", "math"],
        choices=list(DATASET_SPECS.keys()),
        help="Datasets to download",
    )
    args = parser.parse_args()

    out_dir = Path(os.path.abspath(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"Saving pre-loaded datasets to: {out_dir}")
    logger.info("=" * 60)

    failures = []
    for ds_key in args.datasets:
        for local_split, candidates in DATASET_SPECS[ds_key]:
            ok = download_one(ds_key, local_split, candidates, out_dir)
            if not ok:
                failures.append(f"{ds_key}_{local_split}")

    logger.info("=" * 60)
    if failures:
        logger.warning(f"Some datasets failed: {failures}")
    else:
        logger.info("✓ All requested datasets saved successfully!")
    logger.info("Upload datasets to PARAM-Rudra with:")
    logger.info(f"  rsync -avz --progress {out_dir}/ paramrudra:/scratch/shivangk_iitp/amgot_datasets/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
