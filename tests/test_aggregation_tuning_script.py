import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
BASH = (
    Path(r"C:\Program Files\Git\bin\bash.exe")
    if sys.platform == "win32"
    else shutil.which("bash")
)


@unittest.skipUnless(BASH and Path(BASH).is_file(), "Bash is required")
class AggregationTuningScriptTests(unittest.TestCase):
    def test_optuna_retries_the_current_aggregation_up_to_three_times(self):
        with tempfile.TemporaryDirectory(prefix="optuna test ") as directory:
            root = Path(directory)
            train = root / "train"
            train.mkdir()
            fake_python = root / "fake-python"
            fake_python.write_text("""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == -c ]]; then
    exec "$REAL_PYTHON" "$@"
fi
[[ "$1" == -u && "$2" == */tune_optuna.py ]] || exit 97
shift 2
while (($#)); do
    case "$1" in
        --aggregation) aggregation="$2" ;;
        --batch-id) batch_id="$2" ;;
    esac
    shift 2
done
printf '%s %s\\n' "$aggregation" "$batch_id" >> "$MOCK_LOG"
if [[ "$aggregation" == gem ]]; then
    attempts="$(grep -c '^gem ' "$MOCK_LOG")"
    if ((attempts <= FAILURES)); then
        exit 7
    fi
fi
""", encoding="utf-8", newline="\n")
            fake_python.chmod(0o755)
            for failures, status, remaining in (
                (3, 0, ["netvlad", "salad"]),
                (4, 7, []),
            ):
                with self.subTest(failures=failures):
                    log = root / f"calls-{failures}.log"
                    result = subprocess.run(
                        [
                            str(BASH), str(PROJECT_DIR / "bash" / "run_optuna_aggregation_tuning.sh"),
                            str(train), str(root / "output"), "1", "0",
                        ],
                        env={
                            **os.environ, "PYTHON": str(fake_python),
                            "REAL_PYTHON": sys.executable, "MOCK_LOG": str(log),
                            "FAILURES": str(failures),
                        },
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, status, result.stderr)
                    aggregations, batch_ids = zip(*(
                        line.split() for line in log.read_text(encoding="utf-8").splitlines()
                    ))
                    self.assertEqual(list(aggregations), ["gap", *["gem"] * 4, *remaining])
                    self.assertEqual(len(set(batch_ids)), 1)

    def test_runs_all_searches_without_test_datasets_or_evaluation(self):
        with tempfile.TemporaryDirectory(prefix="aggregation test ") as directory:
            root = Path(directory)
            train = root / "train"
            train.mkdir()
            fake_python = root / "fake-python"
            fake_python.write_text("""#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == -u && "$2" == */tune.py ]] || exit 97
shift 2
while (($#)); do
    case "$1" in
        --aggregation) aggregation="$2" ;;
        --strategies) strategy="$2" ;;
        --output-dir) output="$2" ;;
        --num-workers) workers="$2" ;;
    esac
    shift 2
done
printf 'tune %s %s %s\\n' "$aggregation" "$strategy" "$workers" >> "$MOCK_LOG"
if [[ "$aggregation" == netvlad ]]; then
    attempts="$(grep -c '^tune netvlad ' "$MOCK_LOG")"
    if ((attempts <= FAILURES)); then
        exit 7
    fi
fi
mkdir -p "$output"
""", encoding="utf-8", newline="\n")
            fake_python.chmod(0o755)
            for failures, status in ((0, 0), (3, 0), (4, 7)):
                with self.subTest(failures=failures):
                    log = root / f"calls-{failures}.log"
                    output = root / f"results-{failures}"
                    result = subprocess.run(
                        [
                            str(BASH), str(PROJECT_DIR / "bash" / "run_aggregation_tuning.sh"),
                            str(train), str(output), "2",
                        ],
                        env={
                            **os.environ, "PYTHON": str(fake_python),
                            "MOCK_LOG": str(log), "STRATEGY": "conv4", "FAILURES": str(failures),
                        },
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, status, result.stderr)
                    attempts = ["gap", "gem", *["netvlad"] * min(failures + 1, 4)]
                    completed = {"gap", "gem"}
                    if status == 0:
                        attempts.append("salad")
                        completed.update(("netvlad", "salad"))
                    self.assertEqual(log.read_text(encoding="utf-8").splitlines(), [
                        f"tune {aggregation} conv4 2" for aggregation in attempts
                    ])
                    self.assertEqual({path.name for path in output.iterdir()}, completed)


if __name__ == "__main__":
    unittest.main()
