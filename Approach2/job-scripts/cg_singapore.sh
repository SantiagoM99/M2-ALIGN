#!/bin/bash
# The China-against-Singapore control: same language, a culture never trained.
#
# Registered before submission (DESIGN 2026-12-03, and prediction 2 of the
# 11-02 registration, which has had no data until now). Chinese is the only
# language CVQA splits over two countries. The cultural rows are built from
# **China** alone, so Singapore is a culture the arm never saw in a language it
# was fully supervised in. It is the one contrast in the design that separates
# "the matched culture did the work" from "the language was supervised".
#
# **Nothing is retrained.** The three cultural checkpoints and the control
# already exist; this builds the missing panel and scores them on it. The
# builder reads images embedded in the CVQA parquet, so no image download and
# no network beyond the parquet already on disk.
#
# Step 1 runs on a LOGIN node (pyarrow, no GPU). Step 2 is four short jobs.
#
#   bash Approach2/job-scripts/cg_singapore.sh build
#   bash Approach2/job-scripts/cg_singapore.sh eval
#
# Env: DT, PARQUET, MATCHED_PIXELS
set -uo pipefail

[ -d Approach2/job-scripts ] || { echo "run this from the repo root"; exit 1; }
STEP="${1:-}"
DT="${DT:-/scratch/santimn/datatransfer}"
PARQUET="${PARQUET:-$DT/Stage3/data/cvqa/parquet}"
MATCHED_PIXELS="${MATCHED_PIXELS:-602112}"
PANEL="zh_Singapore"
O="$PWD/Approach2/outputs"

case "$STEP" in
  build)
    [ -n "${VIRTUAL_ENV:-}" ] || {
      echo "no venv active: source \${VENV:-\$HOME/venvs/m2-align}/bin/activate first"
      exit 1
    }
    [ -e "$PARQUET" ] || { echo "ERROR: no CVQA parquet at $PARQUET"; exit 1; }
    OUT="$DT/Stage3/data/cvqa"
    python3 Approach2/build_cvqa_s1.py build \
      --parquet "$PARQUET" \
      --unit Chinese/Singapore \
      --extract-images-for Chinese_Singapore \
      --output-dir "$OUT" \
      --images-dir "$OUT/images" \
      --report Approach2/audits/cvqa_singapore_build.json \
      --repo-root . || exit 1
    # The builder names the file after the unit; the evaluator wants the panel
    # name it will be addressed by.
    SRC=$(ls "$OUT"/chinese_singapore.jsonl "$OUT"/Chinese_Singapore.jsonl 2>/dev/null | head -1)
    [ -n "$SRC" ] || { echo "ERROR: the builder wrote no Chinese_Singapore panel"; exit 1; }
    [ "$SRC" = "$OUT/$PANEL.jsonl" ] || mv "$SRC" "$OUT/$PANEL.jsonl"
    echo "panel: $OUT/$PANEL.jsonl ($(wc -l < "$OUT/$PANEL.jsonl") rows; the inventory says 212)"
    echo "Now: bash Approach2/job-scripts/cg_singapore.sh eval"
    ;;
  eval)
    [ -s "$DT/Stage3/data/cvqa/$PANEL.jsonl" ] || {
      echo "ERROR: no $PANEL panel yet; run the build step first"; exit 1; }
    submit () {  # submit <name> <ckpt> <tag>
      local id
      id=$(CKPT="$2" BENCHMARK=cvqa VISUAL_PIXELS="$MATCHED_PIXELS" \
        LANGS="zh@$PANEL" TAG="$3" \
        sbatch --job-name="$1" --time=3:00:00 \
        Approach2/job-scripts/a1_eval.sh | awk '{print $NF}')
      echo "  $1: ${id:-DID NOT SUBMIT}  -> eval_cvqa_${PANEL}_$3.jsonl"
    }
    submit sgctrl "$O/a1_pooled_stage3/pytorch_model.bin"        a1_pooled_matched
    submit sgcg42 "$O/a1_pooled_cg_stage3/pytorch_model.bin"     a1_pooled_cg_matched
    submit sgcg13 "$O/a1_pooled_cg_s13_stage3/pytorch_model.bin" a1_pooled_cg_s13_matched
    submit sgcg7  "$O/a1_pooled_cg_s7_stage3/pytorch_model.bin"  a1_pooled_cg_s7_matched
    echo
    echo "Read against the China panel, which is the existing zh cell."
    ;;
  *)
    echo "usage: bash Approach2/job-scripts/cg_singapore.sh build|eval"; exit 1 ;;
esac
