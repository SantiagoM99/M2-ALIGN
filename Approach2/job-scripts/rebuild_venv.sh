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

MODULES="module load StdEnv/2023 python/3.11.5 cudacore/.12.2.2 arrow/21.0.0"
PYV=$(python -V 2>&1)
case "$PYV" in
  *3.11.5*) echo "python: $PYV" ;;
  *) echo "ERROR: $PYV, expected 3.11.5. Load the modules first, in this shell:"
     echo "  $MODULES"
     exit 1 ;;
esac

# pyarrow decides whether this run can work at all. Alliance ships it through
# the arrow module and puts a wheel in the wheelhouse that fails on purpose, and
# `datasets` requires pyarrow>=21, so pip reaches that dummy wheel transitively
# no matter what this script leaves out of the list. The module being loaded is
# the only thing that stops it, and a fresh login does not have it.
if ! python -c "import pyarrow" 2>/dev/null; then
  echo "ERROR: pyarrow does not import, so the arrow module is not loaded."
  echo "  Every pip run will die on its dummy wheel, pulled in by datasets."
  echo "  In this shell:  $MODULES"
  exit 1
fi
echo "pyarrow: $(python -c 'import pyarrow; print(pyarrow.__version__)') from the arrow module"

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

# --system-site-packages is what lets the venv see the arrow module's pyarrow,
# so pip counts the requirement as satisfied instead of building the dummy. A
# venv created without it cannot be fixed in place, so it is rebuilt: only
# wheels are lost, and they reinstall below.
CFG="$VENV/pyvenv.cfg"
if [ -d "$VENV" ] && grep -qi 'include-system-site-packages *= *true' "$CFG" 2>/dev/null; then
  echo "$VENV exists and sees system packages; installing into it"
else
  if [ -d "$VENV" ]; then
    echo "$VENV cannot see the arrow module's pyarrow; rebuilding it"
    rm -rf "$VENV"
  fi
  python -m venv --system-site-packages "$VENV" \
    || { echo "ERROR: could not create $VENV"; exit 1; }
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
# --ignore-installed --no-deps, both load-bearing:
#
# Without --ignore-installed, pip sees the module copies of numpy, packaging,
# pandas, pillow, six, sympy and friends on PYTHONPATH, calls them satisfied and
# puts nothing in the venv. The job scripts load arrow but NOT scipy-stack, so
# those packages then do not exist on the compute node and `import transformers`
# dies on `packaging`.
#
# Without --no-deps, resolving `datasets` reaches pyarrow>=21 and pip builds
# Alliance's dummy wheel, which fails on purpose. The recovered list is the
# complete package set of a venv that worked, so it is already
# dependency-closed; pyarrow is the one exception and it comes from the module.
PIP_ARGS=(--no-index --ignore-installed --no-deps)
if ! pip install "${PIP_ARGS[@]}" -r "$REQ"; then
  NAMES="${REQ%.txt}.names.txt"
  sed -E 's/[=<>!~].*$//' "$REQ" | sed -E 's/[[:space:]]+$//' \
    | grep -v '^$' | grep -ivE "$MODULE_PROVIDED" | sort -u > "$NAMES"
  echo
  echo "The pinned set did not resolve; retrying with the $(wc -l < "$NAMES") names unpinned."
  if ! pip install "${PIP_ARGS[@]}" -r "$NAMES"; then
    echo
    echo "Still unresolved. Install the top level and let pip fill in the rest:"
    echo "  pip install --no-index torch torchvision transformers numpy accelerate \\"
    echo "    pillow huggingface_hub sentencepiece datasets"
    echo "(no pyarrow: it comes from the arrow module, already loaded)"
    exit 1
  fi
fi

python - <<'PY'
import importlib.util, sys
# numpy and packaging are here because they are the ones the module copies hid:
# transformers imports packaging at module scope and torch warns and degrades
# without numpy, and neither is on a compute node, which loads arrow only.
missing = [m for m in ("torch", "transformers", "numpy", "packaging", "PIL",
                       "huggingface_hub", "safetensors", "tokenizers")
           if not importlib.util.find_spec(m)]
if missing:
    sys.exit(f"INCOMPLETE: {missing} are not in the venv")
import transformers  # the real test: it imports packaging at module scope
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
pip freeze --local > "$REQ" 2>/dev/null \
  && echo "recorded $(wc -l < "$REQ") installed packages into $REQ (--local: the"
echo "  arrow module's packages stay out, since pip did not install them)"

echo
echo "Commit it so the next purge costs minutes, not a day:"
echo "  git add $REQ && git commit -m 'capture the installed environment' && git push"
echo "Then, in this same shell:"
echo "  bash Approach2/job-scripts/cg_xgqa.sh"
echo "  bash Approach2/job-scripts/cg_singapore.sh build"
echo "  bash Approach2/job-scripts/cg_singapore.sh eval"
