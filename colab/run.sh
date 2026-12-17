#!/usr/bin/env bash
# Run project commands on a Google Colab GPU from the local terminal.
# See colab/README.md.
set -euo pipefail

SESSION="${COLAB_SESSION:-vpr}"
GPU="${COLAB_GPU:-T4}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
  cat >&2 <<'EOF'
Usage:
  ./colab/run.sh setup                  start the GPU session, mount Drive, download the datasets
  ./colab/run.sh SCRIPT.py [ARGS...]    run a project script on Colab, e.g. main.py --mode train ...
  ./colab/run.sh log                    print the last lines of the current or latest run
  ./colab/run.sh stop                   flush Drive and release the GPU session

Environment: COLAB_SESSION (default vpr), COLAB_GPU (default T4; T4, L4, G4, A100, H100).
EOF
  exit 2
}

# Send the last commit to the VM and run one project script there.
run_remote() {
  if [[ -n "$(git status --porcelain)" ]]; then
    echo "Warning: uncommitted changes are not sent to Colab; running commit $(git rev-parse --short HEAD)." >&2
  fi

  local archive script_args
  archive="$(mktemp -d)/code.tar.gz"
  git archive --format=tar.gz --output="${archive}" HEAD -- . ':!doc'
  colab upload -s "${SESSION}" "${archive}" content/code.tar.gz
  rm -r "$(dirname "${archive}")"

  script_args="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@")"
  colab exec -s "${SESSION}" -f colab/remote.py --timeout 0 \
    --env "VPR_ARGS=${script_args}" \
    --env "VPR_COMMIT=$(git rev-parse HEAD)"
}

case "${1:-}" in
  setup)
    case "${GPU}" in
      T4|L4|G4|A100|H100) ;;
      *) echo "Error: unknown COLAB_GPU '${GPU}'." >&2; exit 2 ;;
    esac
    if colab status -s "${SESSION}" >/dev/null 2>&1; then
      echo "Reusing the running session '${SESSION}'."
    else
      colab new -s "${SESSION}" --gpu "${GPU}"
    fi
    colab drivemount -s "${SESSION}"
    run_remote download_datasets.py --data-root data
    ;;
  log)
    log_copy="$(mktemp)"
    colab download -s "${SESSION}" content/run.log "${log_copy}" >&2
    tail -n 40 "${log_copy}"
    rm "${log_copy}"
    ;;
  stop)
    echo 'from google.colab import drive; drive.flush_and_unmount()' |
      colab exec -s "${SESSION}" --timeout 0
    colab stop -s "${SESSION}"
    ;;
  *.py)
    if ! git cat-file -e "HEAD:$1" 2>/dev/null; then
      echo "Error: $1 is not in the last commit." >&2
      exit 1
    fi
    run_remote "$@"
    ;;
  *)
    usage
    ;;
esac
