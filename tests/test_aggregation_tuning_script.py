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

    def test_runs_all_searches_before_evaluating_their_winners(self):
        with tempfile.TemporaryDirectory(prefix="aggregation test ") as directory:
            root = Path(directory)
            train = root / "train"
            train.mkdir()
            data = root / "data"
            for name in (
                "sf_xs/test/database", "sf_xs/test/queries",
                "tokyo_xs/test/database", "tokyo_xs/test/queries",
                "svox/images/test/gallery", "svox/images/test/queries_snow",
                "svox/images/test/queries_rain", "svox/images/test/queries_sun",
                "svox/images/test/queries_night", "svox/images/test/queries_overcast",
            ):
                (data / name).mkdir(parents=True)

            fake_python = root / "fake-python"
            fake_python.write_text("""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == -c ]]; then
    exec "$REAL_PYTHON" "$@"
fi
shift
script="$1"
shift
if [[ "$script" == *tune.py ]]; then
    while (($#)); do
        case "$1" in
            --aggregation) aggregation="$2" ;;
            --strategies) strategy="$2" ;;
            --output-dir) output="$2" ;;
        esac
        shift 2
    done
    printf 'tune %s %s\\n' "$aggregation" "$strategy" >> "$MOCK_LOG"
    if [[ "$aggregation" == "${FAIL_AGG:-}" ]]; then
        exit 7
    fi
    mkdir -p "$output/winner"
    touch "$output/winner/best.pt"
    printf '{"%s":{"checkpoint":"winner/best.pt"}}\\n' "$strategy" > "$output/winners.json"
else
    printf 'evaluate\\n' >> "$MOCK_LOG"
    printf '%s\\n' "$@" >> "$MOCK_LOG"
fi
""", encoding="utf-8", newline="\n")
            fake_python.chmod(0o755)
            log = root / "calls.log"
            environment = {
                **os.environ,
                "PYTHON": str(fake_python),
                "REAL_PYTHON": sys.executable,
                "MOCK_LOG": str(log),
                "STRATEGY": "conv4",
            }
            output = root / "results"
            subprocess.run(
                [
                    str(BASH), str(PROJECT_DIR / "bash" / "run_aggregation_tuning.sh"),
                    str(train), str(data), str(output), "2",
                ],
                env=environment, check=True, capture_output=True, text=True,
            )
            calls = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls[:5], [
                "tune gap conv4", "tune gem conv4", "tune netvlad conv4",
                "tune salad conv4", "evaluate",
            ])
            self.assertEqual(calls.count("--checkpoint"), 4)
            for aggregation in ("gap", "gem", "netvlad", "salad"):
                self.assertTrue(any(
                    aggregation in value and value.endswith("best.pt") for value in calls[5:]
                ))

            log.unlink()
            environment["FAIL_AGG"] = "netvlad"
            failed = subprocess.run(
                [
                    str(BASH), str(PROJECT_DIR / "bash" / "run_aggregation_tuning.sh"),
                    str(train), str(data), str(root / "failed"), "2",
                ],
                env=environment, capture_output=True, text=True,
            )
            self.assertEqual(failed.returncode, 7)
            self.assertEqual(log.read_text(encoding="utf-8").splitlines(), [
                "tune gap conv4", "tune gem conv4", "tune netvlad conv4",
            ])


if __name__ == "__main__":
    unittest.main()
