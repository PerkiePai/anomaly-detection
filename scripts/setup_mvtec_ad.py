"""Download and extract the original MVTec AD data for the shared split."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "splits" / "mvtec_ad_seed42.json"
ARCHIVES = REPO / "data" / "mvtec_ad_archives"
DOWNLOAD_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
TIERS = {
    1: ("grid", "wood", "bottle", "transistor"),
    2: ("carpet", "leather", "zipper", "tile"),
}
CATEGORIES = TIERS[1] + TIERS[2]


def missing_files(root, category_splits):
    for samples in category_splits.values():
        for sample in samples:
            for key in ("image", "mask"):
                path = sample[key]
                if path is not None and not (root / path).is_file():
                    yield path


def prepare_category(root, category, category_splits):
    target = root / category
    if target.exists():
        missing = next(missing_files(root, category_splits), None)
        if missing is not None:
            raise ValueError(f"{target} is incomplete (missing {missing}). Move it aside and rerun.")
        print(f"{category}: already complete", flush=True)
        return

    archive = ARCHIVES / f"{category}.tar.xz"
    with tempfile.TemporaryDirectory(prefix=f".{category}-", dir=root) as temporary:
        staging = Path(temporary)
        source = archive
        if not archive.is_file():
            curl = shutil.which("curl.exe") or shutil.which("curl")
            if curl is None:
                raise ValueError(f"curl is required to download {category}. Install curl or place the archive at {archive}.")
            source = staging / archive.name
            print(f"{category}: downloading from MVTec", flush=True)
            subprocess.run(
                [
                    curl, "--fail", "--location", "--retry", "3", "--connect-timeout", "15",
                    "--speed-limit", "4096", "--speed-time", "60", "--output", str(source),
                    f"{DOWNLOAD_URL}/{archive.name}",
                ],
                check=True,
            )

        extracted = staging / "extracted"
        extracted.mkdir()
        print(f"{category}: extracting", flush=True)
        with tarfile.open(source, "r:xz") as bundle:
            bundle.extractall(extracted, filter="data")
        missing = next(missing_files(extracted, category_splits), None)
        if missing is not None:
            raise ValueError(f"{archive.name} is missing a file listed in the split: {missing}")

        # Publish only after verifying every image and mask listed in the split.
        (extracted / category).rename(target)
        if source != archive:
            source.replace(archive)
        print(f"{category}: ready", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Set up MVTec AD in data/mvtec_ad using the team's existing seed-42 split.",
        epilog="Requires Python 3.12+ and curl for downloads. By default, prepare all eight categories, Tier 1 first.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tier", type=int, choices=TIERS, help="prepare one tier")
    selection.add_argument("--categories", nargs="+", choices=CATEGORIES, help="prepare selected categories")
    args = parser.parse_args()

    selected = set(args.categories or TIERS.get(args.tier, CATEGORIES))
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        root = REPO / manifest["dataset_root"]
        root.mkdir(parents=True, exist_ok=True)
        ARCHIVES.mkdir(parents=True, exist_ok=True)
        for category in CATEGORIES:
            if category in selected:
                prepare_category(root, category, manifest["categories"][category])
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Setup failed: {error}\n")

    print(f"Data:  {root}\nSplit: {MANIFEST}")


if __name__ == "__main__":
    main()
