"""Unpack the dataset archives stored on Google Drive to the Colab VM disk."""

from pathlib import Path
import shutil
import sys


ARCHIVES = Path("/content/drive/MyDrive/where-am-i-vpr/datasets")
DATA = Path("/content/data")
DATASETS = ("tokyo_xs", "sf_xs", "gsv_xs", "svox")


def main():
    pending = [name for name in DATASETS if not (DATA / name).is_dir()]
    missing = [name for name in pending if not (ARCHIVES / f"{name}.zip").is_file()]
    if missing:
        names = ", ".join(f"{name}.zip" for name in missing)
        sys.exit(f"Error: {names} not found in {ARCHIVES}. See colab/README.md.")

    # Unpack elsewhere first, so an interrupted run leaves no partial dataset.
    partial = DATA / ".partial"
    for name in pending:
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        print(f"Copying {name}.zip from Google Drive")
        archive = shutil.copy(ARCHIVES / f"{name}.zip", partial)
        print(f"Unpacking {name}")
        shutil.unpack_archive(archive, extract_dir=partial)
        (partial / name).rename(DATA / name)
    if partial.exists():
        shutil.rmtree(partial)
    print(f"Datasets ready in {DATA}: {', '.join(DATASETS)}")


if __name__ == "__main__":
    main()
