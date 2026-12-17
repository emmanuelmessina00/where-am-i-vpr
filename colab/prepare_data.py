"""Unpack the dataset archives stored on Google Drive to the Colab VM disk.

Only the folders used by the experiments are unpacked. The archives also contain
SF-XS and SVOX training and validation images, which add minutes to the setup.
"""

from pathlib import Path
import shutil
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from download_datasets import EXPECTED_PATHS


ARCHIVES = Path("/content/drive/MyDrive/where-am-i-vpr/datasets")
DATA = Path("/content/data")


def _unpack(name, partial):
    archive = ARCHIVES / f"{name}.zip"
    folders = tuple(f"{path.as_posix()}/" for path in EXPECTED_PATHS[name])
    with zipfile.ZipFile(archive) as source:
        members = [item for item in source.infolist() if item.filename.startswith(folders)]
    # Copying first is faster when most of the archive is needed.
    if sum(item.compress_size for item in members) > archive.stat().st_size / 2:
        archive = Path(shutil.copy(archive, partial))
    with zipfile.ZipFile(archive) as source:
        source.extractall(partial, members)
    (partial / name).rename(DATA / name)


def main():
    pending = [name for name in EXPECTED_PATHS if not (DATA / name).is_dir()]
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
        print(f"Unpacking {name} from Google Drive", flush=True)
        started = time.monotonic()
        _unpack(name, partial)
        print(f"  done in {time.monotonic() - started:.0f} s", flush=True)
    if partial.exists():
        shutil.rmtree(partial)
    print(f"Datasets ready in {DATA}: {', '.join(EXPECTED_PATHS)}")


if __name__ == "__main__":
    main()
