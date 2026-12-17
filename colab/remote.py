"""Executed on the Colab VM by colab/run.sh: unpack the code and run one script.

The project directory is rebuilt on every run. Inside it, `data` points to the
VM disk, while `artifacts` and `log` point to Google Drive, so the commands use
the same relative paths as on the cluster and results outlive the session.
"""

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


DRIVE = Path("/content/drive/MyDrive")
STORAGE = DRIVE / "where-am-i-vpr"
PROJECT = Path("/content/where-am-i-vpr")
LINKS = {
    "data": Path("/content/data"),
    "artifacts": STORAGE / "artifacts",
    "log": STORAGE / "log",
}

if not DRIVE.is_dir():
    sys.exit("Error: Google Drive is not mounted. Run ./colab/run.sh setup first.")

if PROJECT.exists():
    shutil.rmtree(PROJECT)
PROJECT.mkdir()
with tarfile.open("/content/code.tar.gz") as archive:
    archive.extractall(PROJECT, filter="data")
for name, target in LINKS.items():
    target.mkdir(parents=True, exist_ok=True)
    (PROJECT / name).symlink_to(target)

script_args = json.loads(os.environ["VPR_ARGS"])
log_path = PROJECT / "log" / f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(script_args[0]).stem}.log"
started = time.monotonic()
process = subprocess.Popen(
    [sys.executable, "-u", *script_args],
    cwd=PROJECT,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
# The copy on the VM disk is what `./colab/run.sh log` reads while a run is active.
with log_path.open("w", encoding="utf-8") as log, open("/content/run.log", "w", encoding="utf-8") as live_log:
    header = f"commit {os.environ['VPR_COMMIT']}\npython {' '.join(script_args)}\n"
    print(header, end="", flush=True)
    log.write(header)
    live_log.write(header)
    # newline="" keeps the carriage returns of progress bars.
    for line in io.TextIOWrapper(process.stdout, encoding="utf-8", errors="replace", newline=""):
        print(line, end="", flush=True)
        for file in (log, live_log):
            file.write(line)
            file.flush()
    exit_code = process.wait()
    minutes = (time.monotonic() - started) / 60
    footer = f"finished with exit code {exit_code} in {minutes:.1f} min\n"
    print(footer, end="", flush=True)
    log.write(footer)
    live_log.write(footer)
sys.exit(exit_code)
