#!/usr/bin/env bash
# Compares the Criterion benchmarks of HEAD against an older commit on the same machine.
#
# Usage: scripts/bench-regression.sh [BASE_REF]
#
# BASE_REF defaults to the last commit on HEAD's history that is at least 24 hours old, which
# is what the nightly workflow wants: everything merged since the previous run. The base is
# built in a temporary worktree that shares this checkout's target directory, so Criterion
# stores both measurements side by side and compares them directly.
#
# A benchmark that is slower by more than NOISE_THRESHOLD (default 0.10, i.e. 10 %) with
# statistical significance counts as a regression. Each one is printed, written to the
# GitHub step summary when running in Actions, and makes the script exit with status 1.
# Benchmarks the base does not have are measured but not compared.
#
# MEASUREMENT_TIME and WARM_UP_TIME (seconds, defaults 3 and 1) trade precision for time.
set -euo pipefail

noise="${NOISE_THRESHOLD:-0.10}"
measurement="${MEASUREMENT_TIME:-3}"
warm_up="${WARM_UP_TIME:-1}"
root="$(git rev-parse --show-toplevel)"
base="${1:-$(git rev-list -1 --before='24 hours ago' HEAD)}"

if [[ -z "$base" ]]; then
  echo "no commit older than 24 hours; nothing to compare against"
  exit 0
fi

base="$(git rev-parse --verify "$base^{commit}")"

if [[ "$base" == "$(git rev-parse HEAD)" ]]; then
  echo "base $base is HEAD; nothing to compare against"
  exit 0
fi

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target}"
criterion_args=(--noise-threshold "$noise" --measurement-time "$measurement" --warm-up-time "$warm_up")
worktree="$(mktemp -d)"
log="$(mktemp)"
trap 'git -C "$root" worktree remove --force "$worktree" >/dev/null 2>&1 || true; rm -f "$log"' EXIT

echo "measuring base $base"
git -C "$root" worktree add --detach "$worktree" "$base" >/dev/null
(cd "$worktree" && cargo bench --workspace --all-features --bench '*' -- \
  "${criterion_args[@]}" --save-baseline previous)

echo "measuring HEAD $(git rev-parse HEAD) against it"
(cd "$root" && cargo bench --workspace --all-features --bench '*' -- \
  "${criterion_args[@]}" --baseline-lenient previous) | tee "$log"

# Criterion prints the benchmark id on its own line, the change, then the verdict.
regressions="$(awk '
  /^[^ ].*/ && !/^(Benchmarking|Found|Gnuplot|Running|WARNING)/ { id = $1 }
  /Performance has regressed/ { print id }
' "$log" | sort -u)"

if [[ -z "$regressions" ]]; then
  echo "no regressions above ${noise} against ${base}"
  exit 0
fi

echo "regressions above ${noise} against ${base}:"

while IFS= read -r id; do
  echo "  $id"
  [[ -n "${GITHUB_ACTIONS:-}" ]] && echo "::warning title=Benchmark regression::$id is slower than at $base"
done <<< "$regressions"

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "### Benchmark regressions against \`${base:0:12}\`"
    echo
    echo "Slower by more than ${noise} with statistical significance:"
    echo
    sed 's/^/- `/; s/$/`/' <<< "$regressions"
  } >> "$GITHUB_STEP_SUMMARY"
fi

exit 1
