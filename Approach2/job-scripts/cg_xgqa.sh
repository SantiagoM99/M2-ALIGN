#!/bin/bash
# xGQA for the cultural arm: the missing half of the paper's main claim.
#
# The claim is that the complete method beats the backbone it is built from on
# BOTH benchmarks. CVQA is settled (+11.04 over Qwen3-VL zero-shot, three seeds,
# SD 0.51, ten panels). On xGQA only Bengali exists for the cultural arm, so
# "both benchmarks" currently rests on one language out of seven.
#
# **Her default visual budget, not the matched one.** Every xGQA number in the
# record was scored at 65536, including the pooled control's +4.61 over the
# backbone. The cultural row has to sit beside those, and a contrast across two
# budgets is the mistake that cost us the October CVQA reading.
#
# Nothing is retrained. Seed 42 alone settles the claim; the other two make the
# row match CVQA's three-seed treatment. The fan-out skips any panel already
# scored, so bn is not redone and a partial run only fills gaps.
#
#   bash Approach2/job-scripts/cg_xgqa.sh            # seed 42, the six missing
#   SEEDS="42 13 7" bash Approach2/job-scripts/cg_xgqa.sh
#
# Env: SEEDS, LANGS, TIME, XGQA_PIXELS
set -uo pipefail

[ -d Approach2/job-scripts ] || { echo "run this from the repo root"; exit 1; }
O="$PWD/Approach2/outputs"
SEEDS="${SEEDS:-42}"
LANGS="${LANGS:-bn de id ko pt ru zh}"
TIME="${TIME:-12:00:00}"
XGQA_PIXELS="${XGQA_PIXELS:-65536}"

for S in $SEEDS; do
  case "$S" in
    42) CKPT="$O/a1_pooled_cg_stage3/pytorch_model.bin";     TAG=a1_pooled_cg_her_default ;;
    *)  CKPT="$O/a1_pooled_cg_s${S}_stage3/pytorch_model.bin"; TAG=a1_pooled_cg_s${S}_her_default ;;
  esac
  if [ ! -f "$CKPT" ]; then
    echo "seed $S: no checkpoint at $CKPT — skipping"
    continue
  fi
  echo "=== seed $S -> tag $TAG ==="
  CKPT="$CKPT" TAG="$TAG" BENCHMARK=xgqa LANGS="$LANGS" \
    VISUAL_PIXELS="$XGQA_PIXELS" TIME="$TIME" \
    bash Approach2/job-scripts/a1_eval_fanout.sh
done

echo
echo "Control already scored at the same budget: eval_xgqa_<L>_a1_pooled_her_default.jsonl"
echo "Backbone zero-shot: qwen_xgqa_<L>.jsonl"
echo "Watch with: squeue -u \$USER"
