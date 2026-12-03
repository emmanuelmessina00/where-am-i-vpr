"""Download the project datasets into a persistent local directory."""

import argparse
from pathlib import Path
import shutil

import gdown


URLS = {
    "tokyo_xs": (
        "https://drive.google.com/file/d/"
        "15QB3VNKj93027UAQWv7pzFQO1JDCdZj2/view?usp=share_link"
    ),
    "sf_xs": (
        "https://drive.google.com/file/d/"
        "1tQqEyt3go3vMh4fj_LZrRcahoTbzzH-y/view?usp=share_link"
    ),
    "gsv_xs": (
        "https://drive.google.com/file/d/"
        "1q7usSe9_5xV5zTfN-1In4DlmF5ReyU_A/view?usp=share_link"
    ),
    "svox": (
        "https://drive.google.com/file/d/"
        "16iuk8voW65GaywNUQlWAbDt6HZzAJ_t9/view?usp=drive_link"
    ),
}

EXPECTED_PATHS = {
    "tokyo_xs": (
        Path("tokyo_xs/test/database"),
        Path("tokyo_xs/test/queries"),
    ),
    "sf_xs": (
        Path("sf_xs/test/database"),
        Path("sf_xs/test/queries"),
    ),
    "gsv_xs": (Path("gsv_xs/train"),),
    "svox": (
        Path("svox/images/test/gallery"),
        Path("svox/images/test/queries_snow"),
        Path("svox/images/test/queries_rain"),
        Path("svox/images/test/queries_sun"),
        Path("svox/images/test/queries_night"),
        Path("svox/images/test/queries_overcast"),
    ),
}


def _contains_images(path):
    return path.is_dir() and any(
        child.is_file() and child.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for child in path.rglob("*")
    )


def download_all(data_root, force=False):
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    for dataset_name, url in URLS.items():
        expected_paths = [
            data_root / relative_path
            for relative_path in EXPECTED_PATHS[dataset_name]
        ]
        if not force and all(_contains_images(path) for path in expected_paths):
            print(f"Skipping {dataset_name}: expected images are already present")
            continue

        zip_path = data_root / f"{dataset_name}.zip"
        print(f"Downloading {dataset_name} to {zip_path}")
        downloaded = gdown.download(url, str(zip_path), fuzzy=True)
        if downloaded is None:
            raise RuntimeError(f"Google Drive download failed for {dataset_name}.")
        shutil.unpack_archive(zip_path, extract_dir=data_root)
        zip_path.unlink()
        if not all(_contains_images(path) for path in expected_paths):
            raise RuntimeError(
                f"{dataset_name} was extracted but an expected image folder is "
                f"incomplete: {expected_paths}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--force",
        action="store_true",
        help="download and extract datasets even when images already exist",
    )
    args = parser.parse_args()
    download_all(args.data_root, force=args.force)


if __name__ == "__main__":
    main()
