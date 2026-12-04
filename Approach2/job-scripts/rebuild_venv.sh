#!/bin/bash
# Rebuild the venv off $SCRATCH, from whatever record of it still survives.
#
# Alliance purges scratch by file age. On 2026-11-19 it took torch's modules out
# of the installed package while pip's metadata still looked healthy, and by
# 2026-12-03 it had taken pip itself (`No module named pip._internal.cli.main`),
# so `pip freeze` was no longer possible. The `.dist-info` directory NAMES carry
# name and version, so the package list is recoverable from the filesystem even
# when nothing in the venv runs.
#
# Load the modules first, in your own shell -- `module` is a shell function and
# is not reliably defined inside a script:
#
#   module load StdEnv/2023 python/3.11.5 cudacore/.12.2.2 arrow/21.0.0
#   bash Approach2/job-scripts/rebuild_venv.sh
#
# Env: VENV (target, default $HOME/venvs/m2-align), OLD (the purged venv), REQ
set -uo pipefail

[ -d Approach2/job-scripts ] || { echo "run this from the repo root"; exit 1; }
VENV="${VENV:-$HOME/venvs/m2-align}"
OLD="${OLD:-$SCRATCH/venvs/m2-align}"
REQ="${REQ:-Approach2/job-scripts/requirements.txt}"

PYV=$(python -V 2>&1)
case "$PYV" in
  *3.11.*) echo "python: $PYV" ;;
  *) echo "ERROR: $PYV — load the modules first:"
     echo "  module load StdEnv/2023 python/3.11.5 cudacore/.12.2.2 arrow/21.0.0"
     exit 1 ;;
esac

# Never activate the purged venv to read it: importing anything from it fails
# and its .pth files poison every later interpreter start in the same shell.
if [ ! -s "$REQ" ]; then
  SITE="$OLD/lib/python3.11/site-packages"
  [ -d "$SITE" ] || { echo "ERROR: no $REQ and no $SITE to recover it from"; exit 1; }
  ls "$SITE" | grep '\.dist-info$' \
    | sed -E 's/\.dist-info$//; s/-([0-9][^-]*)$/==\1/' | sort > "$REQ"
  echo "recovered $(wc -l < "$REQ") packages from $SITE into $REQ"
else
  echo "using the $(wc -l < "$REQ") packages already in $REQ"
fi

# Alliance ships these through modules, not wheels: pip finds a dummy wheel that
# fails on purpose and tells you to load the module instead. They are importable
# inside the venv anyway, because the module puts them on PYTHONPATH, so they
# must be absent from the list or every install attempt dies on them.
MODULE_PROVIDED='^(pyarrow|arrow)([=<>!~ ]|$)'
if grep -qiE "$MODULE_PROVIDED" "$REQ"; then
  grep -ivE "$MODULE_PROVIDED" "$REQ" > "$REQ.tmp" && mv "$REQ.tmp" "$REQ"
  echo "dropped the module-provided packages; $(wc -l < "$REQ") left for pip"
fi

if [ -d "$VENV" ]; then
  echo "$VENV exists; installing into it rather than replacing it"
else
  python -m venv "$VENV" || { echo "ERROR: could not create $VENV"; exit 1; }
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Alliance wheels only. PyPI would pull a build with no CUDA for this stack, and
# the recorded versions carry +computecanada local tags that only exist there.
#
# Pins recovered from dist-info names are brittle: a package installed without a
# local tag records a bare version (filelock 3.29.7) that the wheelhouse, which
# ships only +computecanada builds, cannot satisfy. So the pinned set is a first
# attempt and the names alone are the fallback -- the wheelhouse is a curated,
# mutually consistent set, which is why dropping the versions resolves rather
# than drifting apart.
if ! pip install --no-index -r "$REQ"; then
  NAMES="${REQ%.txt}.names.txt"
  sed -E 's/[=<>!~].*$//' "$REQ" | sed -E 's/[[:space:]]+$//' \
    | grep -v '^$' | grep -ivE "$MODULE_PROVIDED" | sort -u > "$NAMES"
  echo
  echo "The pinned set did not resolve; retrying with the $(wc -l < "$NAMES") names unpinned."
  if ! pip install --no-index -r "$NAMES"; then
    echo
    echo "Still unresolved. Install the top level and let pip fill in the rest:"
    echo "  pip install --no-index torch torchvision transformers numpy accelerate \\"
    echo "    pillow huggingface_hub sentencepiece datasets"
    echo "(no pyarrow: it comes from the arrow module, already loaded)"
    exit 1
  fi
fi

python - <<'PY'
import importlib, sys
missing = [m for m in ("torch", "transformers", "PIL", "huggingface_hub")
           if not importlib.util.find_spec(m)]
if missing:
    sys.exit(f"INCOMPLETE: {missing} did not install")
# From the arrow module rather than the venv, so its absence is a module
# problem and names a different fix.
if not importlib.util.find_spec("pyarrow"):
    sys.exit("INCOMPLETE: pyarrow is missing; load arrow/21.0.0 BEFORE activating the venv")
import torch, transformers
print(f"ready: torch {torch.__version__}, transformers {transformers.__version__}")
PY
RC=$?
[ $RC -eq 0 ] || exit $RC

# What is committed must be what is installed, not what was guessed: these
# versions are the ones every number produced from here was computed under.
pip freeze > "$REQ" 2>/dev/null && echo "recorded $(wc -l < "$REQ") installed packages into $REQ"

echo
echo "Commit it so the next purge costs minutes, not a day:"
echo "  git add $REQ && git commit -m 'capture the installed environment' && git push"
echo "Then, in this same shell:"
echo "  bash Approach2/job-scripts/cg_xgqa.sh"
echo "  bash Approach2/job-scripts/cg_singapore.sh build"
echo "  bash Approach2/job-scripts/cg_singapore.sh eval"
