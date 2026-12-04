# Approach 2 — Design Log

Running record of every design decision, why it was made, and the measured
effect of each change. One entry per decision, chronological. Numbers cite the
summary JSONs in `Approach2/results/`; "ΔV" = full-image accuracy minus blind
(gray-image) accuracy. **Renamed Δ_gray on 2026-09-07**: it measures sensitivity
to a natural image versus a gray canvas, not instance-specific grounding, which
is Δ_ground = correct − shuffled (S1 v2). Every "ΔV" below is Δ_gray.

**Architecture in one line**: frozen NLLB-200-600M (text) + frozen
SigLIP2-so400m-384 (vision) → two trainable MLP mappings →
frozen Gemma-2-9b-it. Prefix: `[BOS] + X_f + b_txt + V_f + b_vis + T`.
Curriculum: stage 1 text-only, stage 2 vision-only, stage 3 joint VQA
warm-started from both.

Trainable parameter count depends on `--vis-layers`: `mapping_txt` is 9.4M
throughout, `mapping_vis` is 10.9M last-layer-only and **48.7M** under the
DenseConnector DCI setting `"9,18,-1"` (input 1152x3 = 3456). So **58.1M
total for v3/v4**, 20.4M before D9. The header previously said "~40M", which
matched neither configuration.

---

## Decision log

### D1 — Initial pipeline (2026-07-15)
Encoder-injection paradigm (MindMerger/LangBridge) extended with a second,
visual mapping into a text-only LLM. Everything frozen except the mappings, so
any capability change is attributable to the 40M trainable params.
**Result**: xGQA-bn 32.0.

### D2 — Blind (gray-image) control (2026-07-21)
Replace every image with a 384×384 gray canvas at eval; the same trained
stack minus image content. Decomposes accuracy into language prior vs vision.
**Finding**: xGQA-bn blind 30.7 vs full 32.0 → ΔV only +1.3; the model was
nearly vision-blind. Diagnosis: stage-2 data-limited (745 usable WIT pairs).
Also discovered the reasoning collapse: MGSM-bn 74.8 (raw Gemma) → ~12 with
the mapping prefix. Mechanism verified in samples: fluent English CoT over
corrupted premises → the OOD prefix actively interferes (frozen LLM rules out
weight updates as cause).

### D3 — Protocol parity with Approach 1 (2026-08-17)
Adopted Maryam's exact prompt (`"...Answer with a single word or short
phrase, in English."`), her CVQA answer-choice log-likelihood protocol, and
verified her answer normalization shifts our accuracy by 0.00pp (full) /
≤0.25pp (blind). **Effect**: no accuracy claim; makes every cross-approach
comparison legitimate. Pre-/post-prompt-change numbers are NOT comparable.

### D4 — Stage-2 data scaling, 745 → ~11.5k pairs (2026-08-19)
CC3M translated set (English captions; only one copy needed — our stage 2
requires no bilingual pairs, a structural advantage over mBLIP-style
approaches) + all languages' WIT pairs. Plus recipe fix v2: 10 epochs,
lr 1e-4, grad-accum 2 (was 1 epoch lr 2e-5 → val_ppl 48.8; v2 → 11.7@ep4).
**Result**: ΔV +1.3 → **+11.0** (7-lang xGQA avg blind 32.4 → full 43.3).
The single most effective change so far. Key asymmetry: the same extra data
did nothing for Approach 1 (Qwen already sees; our mapping IS the vision
channel).

### D5 — Multi-language round B (2026-08-19)
11 languages, per-language stage 1/3, shared stage 2. **Scoreboard**: xGQA
(7 langs) 43.3 full / 32.4 blind; CVQA (10 langs) 42.6 / 33.9 — beats
Approach 1 (M2RB 38.81) in 8/10 languages and the zero-shot Qwen3-VL
baseline (40.75). Category breakdown: vision gains concentrate in
object/other (+18.5 ΔV); spatial is flat (−0.6) — captions teach content,
not geometry.

### D6 — Reasoning replay in stage 3 (2026-08-25) — ACCEPTED
Text-only replay batches (GSM8K questions NLLB-translated to bn with
eval-exact math prompts, + stage-1 translation rows) interleaved every 3
VQA steps (IJCNLP'25 IFL / MindMerger stage-2, applied to our pipeline).
**Result**: MGSM 9.2 → **37.6**, MSVAMP 36.2 → **49.8**, xGQA untouched
(41.2 → 41.3 full, 29.9 → 31.0 blind). ~14% wall-clock overhead. Confirms
the D2 interference diagnosis causally. Now part of the standard recipe.

### D7 — Zero-init prefix gate (2026-08-25) — REJECTED (as trained)
LLaMA-Adapter-style learnable scalar gate on each mapping, initialized to 0
in stage 3 so the prefix must earn influence. **Result**: best reasoning yet
(MGSM 54.4, MSVAMP 56.5) but the vision channel never re-opened in 1 epoch:
xGQA collapsed to 19.4 full / 10.1 blind. Defines the trade-off frontier;
possible future work with a gradual gate ramp. The `gate` parameter remains
in `Mapping` (init 1.0 = identity, old checkpoints unaffected).

### D8 — Qwen3-VL zero-shot 2×2 baseline (2026-08-26)
Ported Maryam's `Baseline/evaluate.py` verbatim + `--blind` + per-item
output. **Protocol validation**: our port reproduces her numbers to 0.04pp
(xGQA 53.00 vs 52.96; CVQA 40.75 vs 40.65).

| avg | xGQA full | xGQA blind | ΔV | CVQA full | CVQA blind | ΔV |
|---|---|---|---|---|---|---|
| Qwen3-VL-8B zero-shot | 53.0 | 23.2 | +29.8 | 40.75 | 33.78 | +6.97 |
| A2 (frozen Gemma2 + 40M) | 43.3 | 32.4 | +11.0 | **42.56** | 33.89 | **+8.67** |

- xGQA: A2's −9.7 gap = −18.8 vision extraction + +9.2 trained format prior
  (both McNemar-significant, n=88k paired items).
- CVQA: blind priors statistically identical (p=0.87) → A2's +1.8 win
  (8/10 langs) is genuinely visual; pooled McNemar p=0.135 (consistent
  trend, not significant at n=2943).

Category breakdown of the xGQA gap (7 langs pooled, by gold-answer type):

| category | n | Qwen ΔV | A2 ΔV | share of the 9.7pp gap |
|---|---|---|---|---|
| object/other | 44k | +30.8 | +18.5 | 12% (full acc: 36.6 vs 34.2 — near parity) |
| yes/no | 32k | +22.0 | +3.2 | **54%** |
| spatial | 5k | +62.5 | −0.6 | 17% |
| color | 5k | +38.2 | +7.8 | 12% |
| material | 2k | +26.6 | +4.3 | 4% |

**Diagnosis**: the mapping transmits *what* is in the image (object naming
near-matches an 8B VLM) but not structure — verification (yes/no), spatial
layout, fine attributes. Consistent with caption-only stage-2 supervision:
captions carry content words, never negative evidence or precise geometry.
Not a token-budget issue: all 729 SigLIP2 patches pass through, in raster
order.

### D9 — DenseConnector multi-layer vision features (2026-08-26) — ACCEPTED
DCI variant: channel-concatenate SigLIP2 hidden states from layers 9, 18 and
the post-layernorm final layer per patch before the vision mapping
(`--vis-layers "9,18,-1"`; mapping input 1152→3456). Motivated by D8:
shallow/mid ViT layers carry the low-level attribute and layout information
(color, texture, position) that the final contrastive-aligned layer
discards — exactly the failing categories. ~15-line change in
`model.py::_encode_vision`; default `""` keeps old behavior so existing
checkpoints load unchanged. Checkpoints are only interchangeable under the
same `--vis-layers`; stage 3 and all evals must pass the value the stage-2
checkpoint was trained with.

**Ablation discipline**: the pilot (`job-scripts/pilot_dense.sh`) keeps
stage 3 at 1 epoch with replay — identical to D6's `stage3_bn_replay` in
every respect except the connector, so the delta is attributable. The
stage-3-epochs lever (targets yes/no, learned from GQA itself, not from
captions) is tested separately afterwards by re-running with `S3_EPOCHS=2`
(reuses the stage-2 DC checkpoint).

**Result** (bn, job 19664268, ~10h wall-clock):

| bench | baseline | + DenseConnector | Δ |
|---|---|---|---|
| xGQA full | 41.26 | **44.23** | **+2.97** |
| xGQA blind | 31.01 | 30.93 | −0.08 |
| xGQA ΔV | +10.25 | **+13.30** | +3.05 |
| CVQA full | 39.16† | 39.16 | ±0.00 |
| CVQA blind | 32.52† | 28.32 | −4.20 |
| CVQA ΔV | +6.64† | **+10.84** | +4.20 |
| MGSM | 37.6 | 32.4 | −5.2 (n=250, ~1.7σ) |
| MSVAMP | 49.8 | 49.4 | −0.4 (noise) |

† CVQA baseline is stage3_bn_v2 — the replay pilot didn't run CVQA; D6
showed replay leaves VQA intact, so the comparison stands with that caveat.

**Reading**: the +2.97 xGQA gain is entirely visual — blind is unchanged, so
ΔV rises 1:1 with full accuracy. First genuine vision-extraction gain since
D4 and the best xGQA-bn to date. Unpaired z ≈ 4.8 at n=12,578 (paired
McNemar pending per-item harvest). CVQA tells the same story differently:
identical full accuracy but −4.2 blind — the model answers the same
questions leaning less on prior and more on pixels. MSVAMP flat; MGSM −5.2
is ~1.7σ at n=250 — watch whether the e2 arm recovers it (more replay
steps). Paired McNemar on the full-image runs: b/c = 1161/1534,
p = 6.7e-13. **ACCEPTED into the standard recipe.**

**Category attribution** (bn, paired per-item,
`analysis/xgqa_category_breakdown.py`) — every category moved in the
predicted direction:

| category | n | Δ full | ΔV: replay → DC | McNemar p |
|---|---|---|---|---|
| color | 758 | +5.80 | +3.8 → **+16.0** | 3e-4 |
| yes/no | 4525 | +4.38 | +2.5 → +5.8 | 9e-8 |
| spatial | 713 | +3.37 | **−0.3 → +3.7** | 0.10 |
| material | 309 | +2.27 | +0.7 → +4.5 | 0.35 |
| object/other | 6273 | +1.59 | +18.3 → +19.9 | 9e-4 |

Color is the standout (ΔV ×4, exactly the shallow-layer signal the final
contrastive layer discards) and spatial turns positive for the first time.
The two small-n categories (spatial, material) are trends, not yet
significant. yes/no contributes the largest share of the total gain by
volume but its ΔV (+5.8) is still far from Qwen's (+22) — the D8 diagnosis
stands: verification needs training signal (stage-3 epochs / existence-QA),
not just better features.

### D9b — Stage-3 epochs 1 → 2 (2026-08-27) — ACCEPTED
The epochs lever isolated in D9's ablation plan: a second epoch of joint VQA
training on the same `stage2_dc` checkpoint (`S3_EPOCHS=2`, job 19737101).
It also doubles the number of replay steps.

| bench | DC 1 ep | DC 2 ep | Δ |
|---|---|---|---|
| xGQA full | 44.23 | **46.34** | **+2.11** |
| xGQA blind | 30.93 | 30.98 | +0.05 |
| xGQA ΔV | +13.30 | **+15.36** | +2.06 |
| CVQA full | 39.16 | **41.61** | +2.45 |
| CVQA blind | 28.32 | 32.52 | +4.20 |
| MGSM | 32.4 | 35.6 | +3.2 |
| MSVAMP | 49.4 | **54.2** | +4.8 |

Paired McNemar on xGQA full: b/c = 613/879, p = 5.7e-12. Wins on every
benchmark with nothing traded away — blind is flat again, so the xGQA gain
is visual. MSVAMP 54.2 is the best figure measured anywhere in this project
(beats D6's replay-only 49.8) and MGSM recovers most of the D9 dip, which
is what doubling the replay steps should do.

Category attribution vs DC at 1 epoch:

| category | n | Δ full | ΔV: 1ep → 2ep | McNemar p |
|---|---|---|---|---|
| material | 309 | **+6.15** | +4.5 → +11.0 | 1e-3 |
| color | 758 | +2.77 | +16.0 → +18.7 | 0.011 |
| yes/no | 4525 | +2.72 | +5.8 → **+8.9** | 2e-6 |
| object/other | 6273 | +1.79 | +19.9 → +21.2 | 4e-6 |
| spatial | 713 | −1.26 | +3.7 → +3.1 | 0.44 |

The D8 prediction holds from the other side: yes/no barely responded to
better features (D9: +2.5 ΔV) but responds to training signal (+3.1 ΔV
here), because verification is learned from GQA, not from captions.
Spatial is now the only category that moves for neither lever — it stays
the open problem (queue item 4). **v3 runs with `S3_EPOCHS=2`.**

### D10 — Round v3: replay + DenseConnector, all 11 languages (2026-08-27)
Composition of every accepted lever into a full round: per-language stage 3
warm-started from round-B stage 1 + the shared D9 `stage2_dc` (nothing
retrained below stage 3), with text replay (D6) in every language — each
language's GSM8K math replay is NLLB-built in-job on first use
(`train_stage3_all.sh` gained `REPLAY`/`VIS_LAYERS`/per-language NLLB
tags; `--replay-default-tag` matters: translation rows carry no tag and
default to ben_Beng otherwise). `evaluate_all.sh` gained `VIS_LAYERS` and
now harvests per-item xGQA predictions for paired analyses. Launcher
`launch_v3.sh`: two chained jobs (train → eval), one GPU at a time.
`S3_EPOCHS=2` per D9b. Outputs
`stage3_<lang>_v3`, results harvested as `*_v3`.

Amended 2026-08-28 after D11: `launch_v3.sh` now takes `ROUND` and
`S2_CKPT` (defaulting to the LLaVA-scaled `stage2_dc_llava` when present),
and `seed_round_from_pilot.sh` transplants a finished bn pilot into a
round's bn slot (~5-6 h of GPU saved). `evaluate_all.sh` runs the text
benchmarks for every language MGSM/MSVAMP covers among ours — **bn, de, ru,
zh** — with the right NLLB tag, so D11's reasoning claim stops resting on
one language and n=250.

Benchmark provenance: `fetch_text_benchmarks.py` (stdlib only, so it runs on
a login node or a laptop) pulls MGSM from `juletxara/mgsm` and MSVAMP from
`Mathoctopus/MSVAMP` — the same two releases Approach 1 uses — with the same
field mapping as her `Stage1/tools/read_datasets.py` (MSVAMP `m_query` /
`response`; MGSM question / numeric answer), and `--from-mindmerger` converts
her local copies directly when they are reachable. Validated against the
Bengali files behind every number above: MGSM identical, MSVAMP identical in
all 1000 golds and in all 1000 questions after whitespace normalization (76
rows carry a leading space in the July file). The bn evals keep using the
original `MGSM.jsonl` / `MSVAMP.jsonl` so continuity is exact.

**Result** (jobs 19753766 + 19853876). The levers generalize: all 7 xGQA
languages gain 3.5-5.5 points with the blind score flat, so the round-level
gain is entirely visual.

| | round B | v3 | Δ |
|---|---|---|---|
| xGQA full (7 langs) | 43.34 | **47.73** | +4.39 |
| xGQA blind | 32.37 | 32.29 | −0.08 |
| xGQA ΔV | +10.96 | **+15.43** | +4.47 |
| CVQA full (10 langs) | 42.56 | **44.02** | +1.46 |
| CVQA blind | 33.89 | 31.44 | −2.45 |
| CVQA ΔV | +8.67 | **+12.58** | +3.91 |

Pooled paired McNemar on xGQA, n = 88,046 shared items: b/c = 8155/12023,
z = 27.2, p = 3.5e-163. Against the D8 references, xGQA is now 47.73 vs
Qwen3-VL zero-shot 53.0 (gap 9.7 → 5.3) and Maryam's M2RB 55.59, while CVQA
44.02 beats both (Qwen 40.75, M2RB 38.81) on a *lower* blind prior.

**Replication / noise floor.** `stage3_bn_v3` retrains the D9b recipe from
scratch, so comparing it against the `dc_e2` pilot measures run-to-run
variance directly: xGQA −0.42, xGQA blind −0.16, MGSM −0.40, MSVAMP +0.30 —
but **CVQA −2.80**. xGQA and the text benchmarks are stable to ~0.4 points,
which every accepted lever clears by 3-5x; CVQA at n=286 has a noise floor
of ±2.8 points, so no CVQA delta below ~3 points means anything, D11's −2.45
included. Every CVQA claim in this document should be read against that bar.

**Reasoning is not uniformly broken — Bengali is the outlier.** First
measurement outside bn:

| lang | MGSM | MSVAMP |
|---|---|---|
| bn | 35.2 | 54.5 |
| de | 62.4 | 77.3 |
| ru | **75.6** | 78.1 |
| zh | 69.2 | 78.5 |

de/ru/zh land 27-40 points above Bengali on MGSM, and their MSVAMP scores
(77-78) exceed the *Bengali* frozen-LLM ceiling of 69.6 outright.

Read against the project's actual target — low-resource languages — this is
the levers landing on the intended population, not a weakened claim. MGSM
and MSVAMP intersect our 11 languages in bn, de, ru, zh: one low-resource
language and three high-resource ones. The collapse appears in the former
and not the latter, and D6/D9b/D11 recover it there while leaving the
high-resource languages untouched, which is what a targeted fix looks like.
The honest limit is n=1: Bengali is our only low-resource observation on
these benchmarks, so "low-resource" rather than "Bengali" is a hypothesis
the reasoning data cannot yet separate. The four remaining LRLs (jv, mn, si,
ga) have no reasoning benchmark at all.
**Per-language ceilings (measured 2026-08-29, `launch_ceilings.sh`).** Frozen
Gemma-2-9b-it answering each language's own questions with no mapping:

| lang | MGSM ceiling | v3 | % of ceiling | MSVAMP ceiling | v3 | % of ceiling |
|---|---|---|---|---|---|---|
| **bn** | 74.8 | 35.2 | **47.1%** | 69.6 | 54.5 | **78.3%** |
| de | 70.8 | 62.4 | 88.1% | 80.7 | 77.3 | 95.8% |
| ru | 76.8 | 75.6 | **98.4%** | 77.9 | 78.1 | **100.3%** |
| zh | 72.0 | 69.2 | 96.1% | 80.9 | 78.5 | 97.0% |

The bridge already works for de/ru/zh — Russian is at ceiling on both
benchmarks. The system's entire deficit is Bengali's.

**This is the project's thesis, measured against the right denominator.**
Each language against its own ceiling, not against English and not against a
mean. D11's arm on Bengali:

| Bengali | deficit vs its own ceiling |
|---|---|
| v3 (control stage 2, 11.5k pairs) | MGSM −39.6, MSVAMP −15.1 |
| dcl (LLaVA stage 2, ~111k pairs) | MGSM −12.8, MSVAMP −5.1 |

Visual grounding removes **68% of the MGSM deficit and 66% of the MSVAMP
deficit**. Two benchmarks, independent item sets, the same fraction.

It also kills the obvious confound. Gemma's Bengali MGSM ceiling (74.8) is
the *highest* of the four, above German (70.8) and Chinese (72.0); all four
sit in a 70-77 band, so the spread is noise at n=250, but that is the point —
the frozen LLM reads Bengali grade-school maths perfectly well. The 40-point
deficit was never the language's nor the LLM's, it was the bridge's, and
scaling English caption data recovered two thirds of it.

**Same-task limitation, and what answers it.** The replay trains on GSM8K
train and MGSM *is* GSM8K test, so MGSM alone cannot support a
generalization claim (Santiago, 2026-09-02). Three findings settle what to
do about it:

- MetaMathQA does not fix it. Its `type` field shows 240k/395k rows
  (**60.8%**) are `GSM_*` — rephrasings of GSM8K train. It dilutes the
  overlap, it does not remove it.
- The `MATH_*` subset (155k, 39.2%) would remove it entirely — MATH train
  shares no source with either evaluation — but it is unusable here: 7 of 8
  sampled `MATH_AnsAug` queries carry LaTeX (`$\dbinom{14}{11}$`,
  `$10101_3$`), and this pipeline must NLLB-translate the question. The
  translation would be noise.
- **MSVAMP already is the out-of-source evaluation.** It derives from SVAMP,
  which shares no origin with GSM8K, and the D11 law holds there
  independently (slope 0.73 against 0.71 on MGSM, disjoint items). Present it
  as the out-of-distribution arm, not as a second math benchmark.

Decision: move the replay to MetaMathQA's `GSM_*` rows for **volume and
phrasing diversity** — 30k per language, MindMerger's scale and the same
source Approach 1 uses (`Stage3/load_text.py:162`) — and justify it that way,
never as a generalization argument. **Stated limitation**: every reasoning
benchmark here is a math word problem. XNLI and X-CSQA would not help, since
neither covers jv/mn/si/ga.

**No contamination.** The D6 replay is built from GSM8K's *train* split
(`build_math_replay.py`: `load_dataset("openai/gsm8k", "main", split="train")`,
7,473 problems); MGSM's 250 items come from GSM8K's *test* split. Disjoint.
MSVAMP derives from SVAMP and shares no origin with GSM8K at all — which is
why the two benchmarks agreeing on the recovery slope (0.71 vs 0.73) matters:
one shares a source with the replay data and the other cannot.

**Prediction for v4, recorded before it lands**: de/ru/zh should move very
little (≤3 points — they have 1-8 points of headroom and Russian has none),
while Bengali holds the pilot's 62.0/64.5. If de/ru/zh improve substantially
under the LLaVA arm, the effect is not low-resource-specific and this section
needs rewriting.

**Where the LRLs can be read: CVQA.** It is the only benchmark covering all
five (bn, jv, mn, si, ga). Splitting the round B → v3 delta by resource
level:

| group | CVQA full B → v3 | ΔV B → v3 |
|---|---|---|
| low-resource (bn jv mn si ga) | 38.66 → 40.37 (+1.71) | +7.97 → +10.51 (**+2.54**) |
| higher-resource (ru zh pt id ko) | 46.46 → 47.66 (+1.20) | +9.37 → +14.64 (**+5.27**) |

The vision-extraction gap between the groups **widens**, −1.40 → −4.13: the
accepted levers buy roughly twice as much ΔV for the languages that were
already ahead. At n=286 per language (noise floor ±2.8, so ±1.3 on a
5-language mean) the between-group difference is about 1σ — a signal, not a
result. But it is the signal that matters most for an LRL-focused paper, and
averaging cannot settle it. It needs a pooled paired test over the
low-resource group (n ≈ 1430), which is why the harvest now keeps per-item
CVQA predictions.

If it holds, it is an argument for a lever aimed at LRLs specifically rather
than more of the same: every accepted lever so far (multi-layer features,
more epochs, more English captions) improves the *vision* side, which is
language-independent by construction, so its benefit can only reach a
language through a text mapping that is already good enough to carry it.

### D11 — Stage-2 scale-up to LLaVA-Pretrain (2026-08-28) — ACCEPTED
D4's derivative is the strongest evidence we have (745 → 11.5k pairs bought
+9.7 ΔV), and the 558k BLIP-LAION-CC-SBU captions are English-only, which
this architecture accepts as-is. `build_llava_pretrain.py` streams a seeded
sample straight out of `images.zip` into the `sha1(url).jpg` cache (no full
unzip: 558k files would threaten the scratch inode quota; a larger
`--sample` later re-extracts the same prefix plus new rows). Default sample
100k → ~111k stage-2 pairs with CC3M+WIT.

**Ablation discipline**: `job-scripts/pilot_scale.sh` keeps the D9 connector
and a stage 3 identical to `stage3_bn_dc_e2` (the D9b recipe), so stage-2
*data* is the only variable and the delta measures what LLaVA adds on top of
everything already accepted. Epochs drop 10 → 2 to hold sample-epochs comparable (11.5k×10 =
115k vs 111k×2 = 222k) — D4's best val_ppl landed at epoch 4 of 10 (~46k),
so 2 epochs is already well past that point.

**Result** (job 19754253, `stage3_bn_dcl`): the largest single-lever gain
measured in this project, and it lands on *reasoning*, not on VQA.

| bench | stage2_dc (11.5k) | + LLaVA (~111k) | Δ |
|---|---|---|---|
| xGQA full | 46.34 | **47.66** | +1.32 |
| xGQA blind | 30.98 | 30.83 | −0.15 |
| xGQA ΔV | +15.36 | **+16.83** | +1.47 |
| CVQA full | 41.61 | 39.16 | −2.45 |
| CVQA blind | 32.52 | 30.42 | −2.10 |
| CVQA ΔV | +9.09 | +8.74 | −0.35 |
| MGSM | 35.6 | **62.0** | **+26.4** |
| MSVAMP | 54.2 | **64.5** | **+10.3** |

Paired McNemar on xGQA full: b/c = 1146/1312, p = 8.1e-4; blind flat again,
so the whole VQA gain is visual. CVQA moves 7 items on n=286 (≈1σ) with ΔV
unchanged — noise, not a regression.

**The reasoning result is the finding.** Stage-2 data is vision-caption data
that never touches the text mapping, yet it nearly doubles MGSM. Placed
against the frozen-LLM ceiling (Gemma-2-9b-it answering the same items in
English: MGSM 74.8, MSVAMP 69.6), the pipeline now recovers **83%** of the
MGSM ceiling and **93%** of MSVAMP, from 9.2/36.2 before replay.

| variant | MGSM | MSVAMP | xGQA full |
|---|---|---|---|
| stage 3, no replay (D2) | 9.2 | 36.2 | 41.2 |
| + replay (D6) | 37.6 | 49.8 | 41.3 |
| + zero-init gate (D7) | 54.4 | 56.5 | 19.4 ✗ |
| + DC + 2 ep (D9/D9b) | 35.6 | 54.2 | 46.34 |
| **+ LLaVA stage 2 (D11)** | **62.0** | **64.5** | **47.66** |
| frozen Gemma-2-9b-it, English | 74.8 | 69.6 | — |

Mechanism: **the first hypothesis was tested and refuted.** It held that a
poorly aligned vision mapping puts large gradients on the shared input space,
so the text mapping drifts off its stage-1 solution to compensate, and better
visual alignment removes that pressure. `analysis/mapping_drift.py` states
the prediction (the dcl arm should drift less) and measures it:

| arm | ‖ΔW‖ / ‖W₁‖ on `mapping_txt` | `end_boundary` |
|---|---|---|
| dc_e2 | 6.17% | 16.19% |
| dcl | **6.44%** | **23.86%** |

dcl drifts marginally *more*, not less, so the prediction fails and the
drift-magnitude story is dead.

`stage3_bn_v3` retrains the dc_e2 recipe, which supplies the missing noise
floor for free, and it separates the two quantities cleanly:

| pair | cosine of update direction | drift |
|---|---|---|
| dc_e2 vs **v3** (same recipe) | **+0.928** | 6.17 / 6.30 |
| dc_e2 vs dcl (different stage 2) | **+0.515** | 6.17 / 6.44 |
| v3 vs dcl (different stage 2) | **+0.514** | 6.30 / 6.44 |

Magnitude carries no signal: same-recipe runs differ by 0.13 points against
0.27 between arms, the same order. Direction does. Retraining reproduces the
update direction at 0.93, while changing the stage-2 checkpoint drops it to
0.51 — against both runs, 0.5147 and 0.5140, far outside the run-to-run
spread. The falsification condition was named before the measurement ("if
same-recipe runs also sit near 0.51, this is noise") and did not trigger.

**Revised claim, and it is stronger than the one it replaces**: the stage-2
checkpoint *determines where joint training takes the text mapping*. English
caption data, which never touches the text path, reroutes it to a
substantially different solution — far more than retraining does. The two
mappings are not independent; they are coupled through the frozen LLM's
shared input space, which is the coupling D11's effect requires in order to
exist at all. The parameter separating the arms most is `end_boundary`, the
embedding marking the seam between injected prefix and native text. The gate
sits at ~1.009 in all three (identity, no differential).

Still open, and post-hoc, is *which* destination is better and why. Weight
geometry cannot answer that — two 2-layer MLPs can sit 6% apart and compute
nearly the same map — so the instrument is functional:
`analysis/mapping_function_drift.py` encodes benchmark questions with NLLB,
pushes them through each arm's mapping and compares the produced prefixes.

**D11's result stands regardless**; what does not stand is the explanation
for it.
This **moves the D7 frontier instead of trading along it**: D7 bought
MGSM 54.4 by closing the vision channel (xGQA 19.4); D11 beats that MGSM
*and* posts the best xGQA measured. Reasoning retention in joint training is
therefore partly a function of the *other* modality's alignment quality —
a claim worth its own ablation in the paper.

**Generation-health verification** (`analysis/text_gen_health.py`): an
accuracy jump this large could come from fewer broken generations rather
than better reasoning. It does not — the opposite holds. `dcl` degenerates
*more* (MGSM repetition loops 1.2% → 4.4%, unparseable 0% → 1.2%), and the
gap **widens** once degenerate rows are dropped:

| run | acc | loops | no-extract | acc, clean subset |
|---|---|---|---|---|
| MGSM dc_e2 | 35.6 | 1.2% | 0.0% | 36.2 |
| MGSM **dcl** | 62.0 | 4.4% | 1.2% | **65.3** (+29.1) |
| MSVAMP dc_e2 | 54.2 | 1.0% | 1.4% | 55.3 |
| MSVAMP **dcl** | 64.5 | 3.1% | 3.9% | **68.4** (+13.1) |

Loops score 9% on MGSM against 65% for everything else, so they are almost
pure loss — a repetition penalty at decoding is ~2-3 points of untapped
headroom, deliberately left alone to preserve the D8 protocol parity
(future work / separately-marked row).

The frozen-LLM ceiling measured the same way (`text_eval_bn_v2_v2`, Gemma
answering in English with no mapping): MGSM 74.8 raw / **75.0 clean**,
MSVAMP 69.6 raw / **74.0 clean** — the extractor costs the ceiling 5.9% of
MSVAMP rows, more than it costs us. Comparing like with like, D11 recovers
**87% of the MGSM ceiling and 92% of MSVAMP** (raw-vs-raw gives 83%/93%, so
the claim is robust to how degenerate rows are handled). Not parity, but the
remaining gap is 9.7 points on MGSM where it was 65.6 before replay.

One qualitative difference worth a sentence in the paper: the frozen LLM
writes a median 499 characters of chain-of-thought per MGSM item, the mapped
pipeline 227. It reasons correctly in half the tokens — or stops too early,
which the repetition/length axis above could disambiguate.

Category attribution vs `stage3_bn_dc_e2` (paired, n = 12,578):

| category | n | Δ full | ΔV: dc_e2 → dcl | McNemar p |
|---|---|---|---|---|
| material | 309 | **+7.77** | +11.0 → **+19.4** | 1.3e-3 |
| color | 758 | **+6.46** | +18.7 → +21.8 | 6.7e-5 |
| spatial | 713 | +2.66 | +3.1 → +2.1 | 0.25 |
| object/other | 6273 | +0.81 | +21.2 → +22.3 | 0.092 |
| yes/no | 4525 | +0.51 | +8.9 → +10.6 | 0.48 |

Fine attributes (material, color) take the whole gain — more captions teach
more attribute vocabulary. Spatial's *full* accuracy rises but its ΔV falls:
the gain there is prior, not sight. Both open categories from D8/D9b stand
unmoved by data volume, which sharpens the queue: **spatial needs
architecture (C-Abstractor), yes/no needs task supervision (existence-QA)**;
neither is a data-quantity problem.

### D12 — Joint multilingual stage-1 mapping (2026-08-29) — PENDING

**Why this and not another vision lever.** D10 measured two gaps, and the
accepted levers move both the wrong way:

| gap | round B | v3 |
|---|---|---|
| resource, CVQA full (LRL − HRL) | −7.80 | −7.29 |
| resource, CVQA ΔV (LRL − HRL) | −1.40 | **−4.13** |
| cultural (CVQA − xGQA, 6 shared langs) | +2.25 | **−1.18** |

Every accepted lever so far — multi-layer features, more stage-3 epochs,
more English captions — improves the *vision* side, which is
language-independent by construction. Its benefit can only reach a language
through a text mapping good enough to carry it, which predicts exactly what
we see: high-resource languages convert the better visual channel into
accuracy and low-resource ones do not. The cultural gap has a second, blunter
cause: CC3M, WIT and LLaVA-Pretrain are Western English web imagery, so
scaling stage 2 optimizes the distribution xGQA is drawn from.

Judged by MindMerger's own standard this is a failure so far. Its thesis is
that a frozen LLM already reasons and what non-English inputs lack is
*understanding*, supplied by a multilingual encoder — so success is gap
closure, not a higher mean.

**The divergence, and who shares it.** MindMerger's mapping stage trains ONE
mapping over nine languages at once. In the upstream repo,
`MindMerger/run_training.py:35` selects
`['Bengali','Thai','Swahili','Japanese','Chinese','German','French','Russian','Spanish']`
for the math task and hands them to `read_lego`
(`mindmerger_tools/read_datasets.py:36`), which accumulates every language
into a single `dataset_train`. Approach 2 trains eleven separate mappings
(`train_stage1_all.sh` passes `--languages "$name"`, one per run).

Approach 1 does the same as us: its stage-1 job invokes
`--nllb_languages Bengali` (`Stage1/job-scripts/train.sh:89`), one language
per run. So the two approaches are configured alike — the cross-approach
comparison is apples to apples — but **both deviate from the baseline they
cite**, and neither has tested the joint setting. Sharing parameters across
languages is precisely the mechanism by which a low-resource language borrows
structure from a high-resource one. A flat result closes the question; not
running it leaves a reviewer's objection open. If it wins, the fix is one
argument and it applies to Approach 1 too.

**Design.** `launch_joint.sh`: one stage-1 mapping over all 11 languages
(`train_stage1_joint.sh`), then the standard per-language stage 3 warm-started
from it, then evals. Single variable vs v4 — the origin of the text mapping;
stage 2, recipe, replay and epochs are unchanged (`train_stage3_all.sh` gained
`STAGE1_CKPT` to pin a shared mapping, `evaluate_all.sh` gained `BENCHES` to
order the benchmarks). `TRAIN_NUM=30000` per language x 11 ≈ 330k samples,
about one per-language run's budget (100k x 3 epochs), so the joint mapping
is handicapped on per-language data: winning under that handicap is the
stronger result.

**Metric**: `analysis/gap_report.py v4 vj` — the LRL−HRL gap and the
CVQA−xGQA cultural gap. A round that lifts the mean while widening either
gap does not count as progress here. **Result**: _pending._

---

## Positioning (literature sweep, 2026-09-01)

11 searches over arXiv and the ACL Anthology, 10 abstracts read at source.
Not a substitute for a related-work pass on a draft, but enough to fix the
claim.

**Occupied — do not claim these.**

| work | setup | why it does not cover us |
|---|---|---|
| MERLIN (arXiv 2509.08105, EACL'26) | NLLB-600M + Gemma-2-9b, text only, DoRA in the decoder | no vision; LLM not frozen. Reports MGSM 76.2 / MSVAMP 79.2 with **our exact components** |
| LLINK, "Languages are Modalities" (2510.27254) | frozen decoder, contrastive projector + soft slots | text only, one bridge. **The phrase is taken** |
| MindMerger, LangBridge, SOLAR (2606.26466) | text encoder → frozen LLM | one bridge |
| mBLIP (ACL'24 ALVR) | frozen multilingual LLM + vision bridge | requires MT'd multimodal data in 95 languages; no text-only eval; multilinguality lives in the LLM, not in a bridge |
| X-Fusion (ICCV'25) | frozen LLM + vision, dual tower, "preserving language capabilities" | monolingual, no multilingual bridge |
| VFA (2608.26155) | task-vector merging | fine-tunes; measures the text→vision direction |
| AlignVLM (2502.01341) | Align connector: convex combination of LLM vocab embeddings | **trains the full LLM and reports no text-only benchmark** |
| Cai et al. (2505.19616) | owns the term *modality interference* | spurious signals at inference, fixed by fine-tuning |
| TowerVision (2510.21849) | multilingual VLM design study | fine-tunes; no text-only reasoning eval |
| Puranegedara et al. (2508.09091) | fuses all intermediate layers of the text encoder into the LLM | kills the "text-side DenseConnector" idea outright |

**What survives.** *Superseded 2026-09-07*: all four claims once listed
here were retracted or narrowed (see "Corrections to the record", items
5–7): "no instance of two bridges into one frozen LLM" → X-LLM exists;
"degradation with zero weight updates" → connector-mediated interference,
the 58M mapping parameters do move; the D11 recovery law → removed; "no
translated multimodal data" → "no target-language multimodal supervision".
What actually survives is the claim chain in `SCIENCE.md` §2.

**Consequences** *(2026-09-07: the AlignVLM connector is out of scope before
the deadline, and the CVQA − xGQA difference is a cross-benchmark gap, not a
causal cultural measurement).*

- Terminology: cite Cai et al. and LLINK, and find our own words for the
  phenomenon.
- **Required experiment**: the AlignVLM connector under our frozen setting.
  A reviewer will say the interference is an artifact of a plain MLP
  projection. Constraining the prefix to the convex hull of Gemma's
  embeddings either leaves the interference standing (the law is robust) or
  removes it (we found the fix). Note the cost: Gemma's 256k vocabulary makes
  `P_vocab` large per patch, and logits memory already dominates here.
- The cultural gap is promoted. The multilingual-VLM survey (2509.22123, 33
  models / 23 benchmarks) names "language neutrality vs cultural awareness"
  as the field's central tension, and TowerVision works that line. Our
  measurement — scaling Western web captions widens the CVQA−xGQA gap, with a
  blind control — lands directly in it.

### The English arm of xGQA (2026-09-05)

Every "drop of X points from English" claim needs an English arm on the SAME
items, and `$DT/Stage3/data/xgqa/` had none. The HF mirror `floschne/xgqa`
carries an `en` split but only 9,666 rows against our 12,578, so a comparison
against it would fold an item-set difference into the language difference.

Our per-language rows keep GQA's question `id`, so the join is exact:
`fetch_gqa_english.py` pulls GQA test-dev questions keyed by `question_id`
from `theblackcat102/gqa-testdev-balanced` (dev 10,062 + test 2,516 = 12,578,
the exact size of our files), and `build_xgqa_english.py` emits the English
file. Verified: **matched 12,578/12,578 (100%), 0 missing, 0 gold
disagreements with GQA**. The gold is taken from our file so every language is
scored against identical labels.

Rows carry `nllb_lang_tag: eng_Latn`, which `evaluate_vqa.row_nllb_tag` reads
before falling back to `source_language` (`en` is not in `ISO_TO_NLLB`).

**Caveat to state when comparing against Pfeiffer et al.'s 38 points**: this
arm is `stage3_bn_v4` reading English, not a system *trained* in English. It
is the right denominator for a drop measured inside our system; it is not
their baseline, which was English-trained.

### E2 — Zero-shot cross-lingual multimodal transfer (2026-09-05) — WORKS, AND FAILS INFORMATIVELY

`stage3_bn_v4`, trained on Bengali VQA only, evaluated on nine other CVQA
languages. None was ever seen with an image. Threshold declared before the
run: retain ≥50% of the supervised arm's ΔV.

| | supervised ΔV | zero-shot ΔV | retention |
|---|---|---|---|
| average over 9 | +10.45 | **+6.96** | **67%** |

Per-language retention runs 12% to 218%, which at n=286 is mostly noise — the
Russian 218% reflects an anomalously low *supervised* ΔV (+5.50), not a
zero-shot system beating its teacher. The pooled paired test is the readable
statistic:

| group | n | blind-only | image-only | p |
|---|---|---|---|---|
| all 9 | 2657 | 182 | **353** | **2.0e-13** |
| ru zh pt id si | 1432 | 81 | 223 | 6.1e-16 |
| **jv mn ga** | 935 | 81 | 94 | **0.36** |
| ko | 290 | 20 | 36 | 0.045 |

**The pixels genuinely contribute** in a language the model never saw with an
image — a positive answer to the question xGQA left open (Pfeiffer et al.
report a 38-point drop and "latent multilingual multimodal misalignment").

**And it fails completely for jv, mn and ga**, where ΔV is +0.9 to +1.9 and
the paired test is flat. None of the obvious explanations survives:

- Not typology: Sinhala is Indo-Aryan like Bengali and retains 86%, but
  Russian — Slavic — retains more.
- Not script: Mongolian is Cyrillic like Russian; one fails, the other is the
  best transfer in the set.
- Not the frozen LLM's competence in the language: Sinhala's MGSM ceiling is
  37.6 and it transfers well; Javanese's is 47.2, higher, and it transfers at
  13%.
- Not the blind prior: jv/mn/ga sit at 34.3-34.6 blind, the same band as
  si (33.3), pt (32.8) and ru (34.0).

What remains untested is **the quality of each language's text mapping**,
which this project has never measured. `analysis/` has no instrument for it;
the sibling ALIGNFREEZE work (`scripts/2027_eacl/sufficiency_scoring.py`)
scores exactly that, label-free, as retrieval@1 over held-out parallel
sentences — and MERLIN uses Retrieval@5 for its layer-wise analysis, so the
measure is already established in this lineage.

**Next**: retrieval@1 per language, correlated against transfer retention. If
it predicts, the paper gains a mechanism *and* a cheap way to say in advance
which languages will transfer — without any multimodal data or evaluation in
the target language.

### E3 — Zero-shot multimodal transfer on xGQA (2026-09-06) — TRANSFER IS ESSENTIALLY FREE

`stage3_bn_v4`, trained on Bengali VQA only, evaluated on seven xGQA languages
it never saw with an image. n=12,578 per language, and the item sets are
parallel — the same GQA questions translated — so image content is held
constant and language is the only variable. (E2 could not do this: CVQA varies
language *and* culturally-specific images at n=286.)

| lang | full | blind | ΔV | ΔV retention | McNemar p |
|---|---|---|---|---|---|
| **bn*** | 47.66 | 30.83 | **+16.83** | (reference) | 2.0e-263 |
| en | 50.86 | 33.40 | +17.46 | 104% | 3.3e-269 |
| de | 49.24 | 31.64 | +17.59 | 105% | 3.9e-300 |
| ru | 48.39 | 31.11 | +17.28 | 103% | 2.0e-265 |
| zh | 48.88 | 32.11 | +16.77 | 100% | 4.9e-254 |
| pt | 48.65 | 31.89 | +16.76 | 100% | 1.6e-258 |
| id | 48.00 | 31.36 | +16.65 | 99% | 9.1e-269 |
| ko | 47.33 | 32.01 | +15.32 | 91% | 1.0e-220 |

\* in-language and supervised; every other row is zero-shot from Bengali.

Mean ΔV over the six unseen languages is **+16.73 against the supervised
+16.83 — 99.4% retention**, and ΔV spans only 15.3–17.6 across all seven.
A paired bootstrap over the 12,578 shared question ids (2,000 resamples) puts
six of seven **statistically indistinguishable from the in-language supervised
model**; only Korean is lower, by 1.51 points [−2.46, −0.56], and it still
retains 91%.

**Absolute accuracy goes up, not down**: source 47.66 → 48.42 mean over the six
unseen, **+0.75 points**. Pfeiffer et al. report roughly −38 for zero-shot
transfer on this benchmark.

**Do not report that as a 38-point win.** The protocols differ in ways that
favour us and must be stated: they transfer from English and fine-tune a
multimodal transformer; we transfer from Bengali into a frozen LLM that
already speaks all seven target languages, with NLLB doing the language work.

**The mechanism is architectural, and it is checkable in the code rather than
inferred from the numbers.** `model.py:325` — `mapping_vis` consumes only
`encoder_vis(pixel_values)`. No language input, no cross-attention with the
question; the visual prefix is computed independently of the question text.
So the visual pathway *cannot* be language-specific, and cross-lingual visual
transfer costs nothing by construction.

That is the honest claim, and it is a better one than "we transfer better":
**we do not transfer better, we decoupled the two axes so that there is
almost nothing left to transfer.** The residual variation across languages is
therefore attributable to the text bridge alone — which is what E2 and E4
independently point at.

**What the trainable parameters actually saw.** Worth stating precisely,
because it makes the result stronger than "never seen with an image".
`stage3_bn_v4`'s two mappings (58.1M params) were trained on, in full:
stage 1 Bengali→English text (`train_stage1.sh:25`, `LANGUAGES=Bengali`;
`outputs/stage1/` is the Bengali-only mapping), stage 2 English LLaVA-Pretrain
captions, and stage 3 Bengali VQA + Bengali maths replay + the
`Bengali_to_English` translation replay (`pilot_dense.sh:46-47`). **de, ru, zh,
pt, id and ko appear in no training signal at any stage, in any modality.**
The only components that have ever seen them are frozen NLLB and frozen Gemma.

**English is not a clean zero-shot cell** and should be reported separately or
dropped: it is the target side of the stage-1 translation data and the whole
of stage 2. Its 104% is unsurprising. The six-language mean of 99.4% excludes
it.

**Scope limit.** All six clean languages are mid-to-high resource and all are
well served by NLLB. jv/mn/ga — the E2 failures — are not in xGQA at all. E3
says nothing about them, and the 99.4% must never be quoted as a
low-resource result.

---

### E4 — D11 tested out of sample on four LRLs (2026-09-06) — THE LAW DOES NOT HOLD

D11's recovery law was fitted on bn/de/ru/zh: refitting through the origin on
those 8 cells gives gain = **0.677 × deficit**, r = **+0.989**. jv/si/ga/mn
were never used to fit it and now have both v3 and v4 arms.

| lang | bench | ceiling | v3 | v4 | deficit | gain | predicted | residual |
|---|---|---|---|---|---|---|---|---|
| jv | MGSM | 47.2 | 42.4 | 40.4 | 4.8 | −2.0 | +3.2 | −5.2 |
| jv | MSVAMP | 53.6 | 52.4 | 45.9 | 1.2 | **−6.5** | +0.8 | −7.3 |
| si | MGSM | 37.6 | 34.8 | 32.4 | 2.8 | −2.4 | +1.9 | −4.3 |
| si | MSVAMP | 35.0 | 38.7 | 39.7 | −3.7 | +1.0 | −2.5 | +3.5 |
| ga | MGSM | 43.2 | 33.6 | 33.2 | **9.6** | −0.4 | +6.5 | −6.9 |
| ga | MSVAMP | 61.4 | 56.9 | 57.3 | 4.5 | +0.4 | +3.0 | −2.6 |
| mn | MGSM | 17.2 | 16.4 | 14.4 | 0.8 | −2.0 | +0.5 | −2.5 |
| mn | MSVAMP | 27.0 | 25.7 | 26.0 | 1.3 | +0.3 | +0.9 | −0.6 |

Mean predicted gain **+1.8**, mean observed **−1.4**; out-of-sample RMSE
**4.65** against a ±0.4 noise floor. Pooled paired McNemar over the four LRLs
has v4 **significantly worse** than v3 (v4-only 323, v3-only 388, **p=0.016**),
driven by Javanese MSVAMP (p=1.8e-06). The same pooled test on the fitted
four is null (p=0.22), as it should be — they are at ceiling.

The sharpest single miss is **Irish MGSM: a genuine 9.6-point deficit, 6.5
predicted, 0 delivered.** Sinhala cannot test the law at all — its deficits
are 2.8 and −3.7, i.e. it is already at its ceiling.

**D11 must be restated.** It is not a law about deficits. It holds where the
text bridge works and fails where it does not, and scaling *visual* pretraining
buys nothing for a language whose *text* pathway is broken. The r=+0.989 was
fitted on four languages that all have working text bridges.

**The convergence is the finding.** The three languages where D11 fails —
**jv, ga, mn** — are exactly the three where E2's visual transfer was flat
(p=0.36). Two experiments, different benchmarks, different modalities,
different metrics, same three languages. Sinhala, the fourth LRL, is the one
that transfers well in E2 (86%) and is also the one with no deficit to test.

---

### H1 — Is the vision branch a tax on the text bridge? (2026-09-06) — NO

The control the launcher header asks for: identical stage 3 — same VQA data,
replay, epochs, lr — with `--no-vision`. Bengali:

| arm | visual alignment | MGSM | MSVAMP |
|---|---|---|---|
| stage 1 only | — | 11.6 | 34.1 |
| stage 3, `--no-vision` | none | 23.6 | 46.0 |
| stage 3 v3 | weak (11.5k pairs) | 35.2 | 54.5 |
| stage 3 v4 | strong (~111k pairs) | **62.0** | **64.5** |
| frozen-LLM ceiling | — | 74.8 | 69.6 |

**Monotone in visual alignment quality on both benchmarks.** "Vision costs,
and better vision costs less" is refuted in its strong form: removing vision
does not free the text bridge, it costs 38.4 MGSM points against the matched
v4 arm and 11.6 against the weaker v3 arm.

**The caveat that keeps this honest.** `--no-vision` does not merely remove an
input, it makes the VQA task *unanswerable* — ~34k examples per epoch asking
what colour a shirt is with no shirt. Some of the 38.4 is therefore "training
on an impossible task damages generation", not "pixels help maths". The
`--no-vision` arm is a **lower anchor, not a clean third dose**. The
confound-free dose-response is v3 → v4: both have real images, both are
answerable, only alignment quality differs — and that is D11, which for
Bengali is +26.8 MGSM.

**The confound was tested and does not hold** (2026-09-06, per-item files
recovered). `analysis/text_gen_health.py`, `--no-vision` against v3:

| | median chars | empty | no-extract | loops | clean-subset acc |
|---|---|---|---|---|---|
| MGSM `--no-vision` | 307 | 6.0% | 9.2% | 0.8% | **26.2%** (n=225) |
| MGSM v3 | 242 | 0.8% | 1.6% | 3.6% | **37.1%** (n=237) |
| MSVAMP `--no-vision` | 234 | 2.3% | 5.3% | 0.5% | **48.8%** (n=942) |
| MSVAMP v3 | 136 | 0.1% | 1.2% | 2.3% | **56.2%** (n=964) |

The prediction was that the unanswerable VQA task would push the model toward
short ungrounded answers. It did the opposite — outputs are **longer** (307 vs
242, 234 vs 136), not shorter, so the "collapsed to VQA-style short answers"
mechanism is refuted. Degeneration is genuinely higher (6.0% vs 0.8% empty)
but does not account for the gap: **on the clean subset the deficit survives
at 10.9 points on MGSM and 7.4 on MSVAMP.** H1's conclusion stands on cleaned
data, and the `--no-vision` arm can be reported as a real ablation rather than
a broken run.

**Closed against the matched v4 arm** (2026-09-06, `stage3_bn_dcl` per-item
files recovered). Paired McNemar on the same items, vision vs `--no-vision`:

| bench | n | vision-only right | no-vision-only right | Δ | p |
|---|---|---|---|---|---|
| MGSM | 250 | **102** | 6 | +38.4 | 1.3e-23 |
| MSVAMP | 1000 | **238** | 53 | +18.5 | 3.7e-29 |

The discordance is 17:1 on MGSM and 4.5:1 on MSVAMP — this is not a shifted
distribution, it is one arm solving problems the other cannot touch.

And on the clean subset, with degenerate generations dropped from **both**
arms, **the gap widens**: MGSM 26.2 → 65.3 (**+39.1**, raw +38.4) and MSVAMP
48.8 → 68.4 (**+19.6**, raw +18.5). Every route by which this could have been
an artefact is now closed: not short-answer collapse (outputs are longer), not
degeneration (the gap grows once it is removed), not unpaired comparison
(McNemar on identical items). **The vision branch is not a tax on the text
bridge; it is what makes the text bridge work.**

---

### Sufficiency is not alignment (2026-09-06) — REFUTES THE LOOSE MECHANISM CLAIM

E2 and E4 both ended with "the text bridge is what remains untested". Before
spending compute on that, the cheapest version of the claim was checked
against data already on disk: **is the text bridge simply worse for the
languages that fail?** Percentage of each language's own frozen-LLM ceiling
reached by the v4 mapping (raw extraction, no cleaning):

| lang | MGSM v4 | ceiling | % | MSVAMP v4 | ceiling | % | CVQA transfer retention |
|---|---|---|---|---|---|---|---|
| bn | 62.0 | 74.8 | 83% | 64.5 | 69.6 | 93% | (source) |
| de | 70.0 | 70.8 | 99% | 78.4 | 80.7 | 97% | (not in CVQA) |
| ru | 75.2 | 76.8 | 98% | 76.5 | 77.9 | 98% | 218% |
| zh | 68.0 | 72.0 | 94% | 80.4 | 80.9 | 99% | 48% |
| si | 32.4 | 37.6 | 86% | 39.7 | 35.0 | 113% | 86% |
| **jv** | 40.4 | 47.2 | **86%** | 45.9 | 53.6 | **86%** | **13%** |
| **mn** | 14.4 | 17.2 | **84%** | 26.0 | 27.0 | **96%** | **25%** |
| **ga** | 33.2 | 43.2 | **77%** | 57.3 | 61.4 | **93%** | **12%** |

**The text bridge is sufficient in every language, including all three that
fail.** Javanese reaches 86% of its ceiling on both benchmarks and transfers
at 13%; Chinese reaches 94–99% and transfers at 48%; Sinhala reaches 86%/113%
and transfers at 86%. There is no relationship.

So "jv/mn/ga fail because their text bridge is worse" is **false as stated**.
Whatever is broken is not decodability of the prefix by the frozen LLM.

**The distinction this forces.** Two different properties were being conflated:

- **Sufficiency** — can Gemma reason from the mapped prefix? Measured by % of
  ceiling. High everywhere (77–99%).
- **Alignment** — does language L's prefix land in the *same region* of prefix
  space as the source language's, so that a visual prefix tuned during
  Bengali stage 3 still composes with it? **Never measured.**

Transfer needs alignment; monolingual reasoning needs only sufficiency. That
is why a language can be fluent and untransferable at once, and it is the
reason the instrument has to be contrastive (retrieval@1, matched vs
mismatched margin) rather than a task score.

**Discriminating prediction for the retrieval@1 run**: the alignment score
must correlate with transfer retention and **not** with % of ceiling. If it
correlates with both, it is measuring general bridge quality, the mechanism
claim is unsupported, and the finding degrades to a description.

**Caveat on the dependent variable.** CVQA retention is noisy — n=200–412 per
language, ±2.8 on ΔV, and it disagrees with xGQA for zh (48% vs 100%), ko
(50% vs 91%) and id (67% vs 99%). Only the pooled jv/mn/ga group result
(n=935, p=0.36 flat, against n=1432, p=6.1e-16 for the strong group) is
solid enough to build on. Per-language CVQA retention must not be used as a
regression target.

---

### X1-X3 — the mechanism slate (2026-09-06) — PREDICTIONS RECORDED BEFORE LAUNCH

Everything below is written before any of the three runs. Each states what
would refute it, so a null result is reportable rather than embarrassing.

**X1 — source or target?** `job-scripts/source_ablation.sh`, evaluation only,
no training: all eleven `stage3_<L>_v4` checkpoints already exist. CVQA
transfer into jv/mn/ga (plus si as a positive control) from bn, id, ru and
zh. SRC=bn is free — those summaries exist and are skipped.

- *H_source* — jv/mn/ga fail because **Bengali** is a bad source for them.
  Predicts id→jv works where bn→jv does not (both Austronesian; Indonesian
  retains 99% on xGQA, so its own bridge is known healthy).
- *H_align* — they fail because **their own** text bridge is misaligned.
  Predicts flat from every source alike.
- **Refutation of the harness rather than the hypothesis**: if Sinhala also
  goes flat under a new source, something is wrong with the run, because it
  retains 86% from Bengali (n=225, p=3.6e-05). Check that before reading
  anything else.

Read with `analysis/source_ablation_report.py` — pooled paired McNemar over
the failing group, never per-language dV, for the reason in the caveat above.

**X2 — the instrument.** `alignment_score.py` + `job-scripts/alignment_score.sh`,
3h partition, no generation and no labels: NLLB encoder forwards plus a Gemma
embedding lookup over 1,000 held-out parallel sentences per language. Two
references — `bridge` (prefix(L) vs prefix(en), is the mapping
language-consistent?) and `llm` (prefix(L) vs Gemma's own embedding, does it
land where the LLM already represents that meaning?).

**Pre-registered discriminating prediction**: the score must correlate with
transfer retention and **must not** correlate with % of frozen-LLM ceiling.
Correlating with both means it is measuring general bridge quality, the
mechanism claim is unsupported, and the result degrades to description.
`analysis/alignment_vs_transfer.py` prints that verdict automatically —
Spearman with an exact permutation p, because n=9-11 languages.

Second refutation condition, structural: **the primary statistic is `margin`,
not retrieval@1.** The prefix space is 3584-dimensional; R@1 over N=1000 may
saturate at 1.000 for every language, which is the metric bottoming out, not
a finding.

X2 also scores `stage1_joint` when it exists — so it prices D12 **before**
eleven stage-3 runs. If the joint mapping does not raise jv/mn/ga's margin,
X3 will not fix their transfer either.

**X3 — the intervention.** Already implemented and chained:
`launch_joint.sh` (D12). One shared multilingual stage-1 mapping instead of
eleven per-language ones, everything else identical to v4.

**Pre-registered differential prediction**: it must lift **jv/mn/ga** and
leave **de/ru/zh flat** — those are at 97-99% of ceiling and 99-105% ΔV
retention, with nowhere to go. A uniform lift across all languages refutes
the alignment mechanism just as surely as no lift does, because it would mean
D12 improved something general rather than the specific thing X2 measures.
Judge with `analysis/gap_report.py v4 vj`, not with the mean.

**Launch order matters.** X1 first (no training, decides which hypothesis is
live), X2 second (cheap, and prices X3), X3 last (the expensive one).

---

### X1 — Source or target? (2026-09-06) — H_source WINS, AND E2's CONCLUSION WAS WRONG

CVQA transfer into jv/mn/ga from four sources, si as the positive control.
Evaluation only; every checkpoint already existed.

| source | jv | mn | ga | pooled ΔV (n=935) | retention | pooled p |
|---|---|---|---|---|---|---|
| bn | +1.35 | +1.92 | +0.92 | +1.39 | 17% | 0.36 |
| **id** | **+5.05** | **+4.81** | **+4.29** | **+4.71** | **56%** | **0.00085** |
| ru | +0.67 | +1.60 | +1.23 | +1.18 | 14% | 0.40 |
| zh | +4.38 | 0.00 | +6.44 | +3.64 | 44% | 0.011 |
| supervised | +10.10 | +7.69 | +7.36 | +8.34 | 100% | — |

Control si transfers from every source (86%, 100%, 97%, 89%; p from 3.6e-05
to 1.2e-06), so the harness is sound.

**E2's conclusion is refuted, and it was ours.** E2 recorded that jv/mn/ga
"fail completely" and hunted for a property of those languages — typology,
script, LLM competence, prior — that would explain it. All of that was
looking in the wrong place. **Transferability is a property of the
source–target pair, not of the target.** Indonesian extracts significant
visual signal in all three (pooled p=0.00085) where Bengali extracts none.
Refuting a target-intrinsic explanation needs exactly one source that works,
and Indonesian is it.

**What is NOT established.** The direct paired comparison between the two
sources on the same 935 items is **p=0.051** — id-better 110, bn-better 82.
Borderline. "id is significant and bn is not" is not the same claim as
"id > bn", and the difference-of-significance fallacy is the obvious way to
oversell this. What carries the weight instead is consistency: id retains
50%/62%/58% across three unrelated targets (Austronesian, Mongolic, Celtic),
each at p≈0.06-0.07 alone and 0.00085 pooled.

Chinese is not a general donor — it is the *best* source for Irish (+6.44,
87% retention, p=0.0055) and worthless for Mongolian (0.00, p=1.0). Russian
is flat everywhere despite being the best *target* in E2 (218% retention).
**Being a good target and being a good donor are different properties.**

**Bengali was a poor choice of source language, and that choice silently
shaped every transfer result in this project.**

---

### X2 — Alignment scoring (2026-09-06) — PREDICTION FAILED, AND THE DESIGN WAS CONFOUNDED

Scored `stage3_bn_dcl`'s text mapping on 1,000 held-out parallel sentences
per language.

| | outcome |
|---|---|
| bridge retrieval@1 | 0.779 (mn) to 0.996 (ru); did **not** saturate |
| vs transfer retention (must correlate) | rho=+0.50, permutation **p=0.18** |
| vs % of ceiling (must not correlate) | rho=+0.19, p=0.66 |

The pre-registered verdict is **FAILED**: alignment does not track transfer.
Javanese is the direct counterexample — retrieval@1 **0.960**, near the top of
the set, and 13% retention from Bengali.

**Two instrument problems, recorded so the re-run does not repeat them.**

1. `margin` was declared the primary statistic and is unusable. The prefix
   space is severely anisotropic: *mismatched* sentences sit at cosine
   **0.987**, so every margin is crushed into 0.007-0.010 and measures the
   residual scale, not alignment. The docstring anticipated saturation at the
   top; the failure was at the bottom. Retrieval@1 is the usable statistic
   here and is now the analysis default. A re-run should mean-center before
   the cosine.
2. The `llm` reference carries **no signal whatsoever** — retrieval@1 = 0.001
   at n=1000 (chance), median rank ~485, for all eleven languages. In
   hindsight this is expected: the mapping is trained so the LLM can *read*
   the prefix through attention, not so it lands on the embedding table's
   geometry. Drop it.

**The deeper problem is that X1 invalidated X2's design.** X2 correlated a
**target-intrinsic** measure (how well language L's bridge retrieves its own
translations) against a **pair-dependent** outcome (retention *from Bengali*).
X1 showed the outcome is a property of the pair. The experiment could not have
worked, and its null says nothing about alignment as a mechanism.

**The fix is a pair-level measure**: alignment between the *source* and
*target* prefixes, not target-to-English — the visual mapping was tuned while
the source's prefixes were in play, so that is the distance that should
matter. This needs a multi-way parallel corpus, which the stage-1 files are
not (each is a different L→English corpus, so L and S share no sentences).
**FLORES-200** is the right one: 1,012 dev sentences, all eleven languages,
and it is NLLB's own evaluation set. xGQA is multi-way parallel too but does
not cover jv/mn/ga/si, which are the languages in question.

**Prediction for the pair-level re-run**: source-target alignment should rank
id above bn and ru as a donor for jv/mn/ga, and should rank zh high for ga
and low for mn — the one clean dissociation X1 produced. If it cannot
reproduce that dissociation, the alignment mechanism should be abandoned
rather than re-instrumented a third time.

---

### Correction to the E2/E4 "convergence" claim (2026-09-06)

DESIGN.md previously recorded that E2 and E4 "converge" on jv/mn/ga and called
that the finding. **That claim is now half retracted.** E2's failure has a
source explanation (X1: Bengali is a poor donor; Indonesian is not). E4's
failure does not — it used each language's **own** supervised checkpoint, so
no source is involved, and why the v4 visual scale-up buys those languages
nothing is still open. Two different things go wrong for the same three
languages, and the most likely reason they are the same three is simply that
they are the lowest-resource in the set. They are not one mechanism.

---

### The question — corrected back to its anchor (2026-09-06)

Santiago caught a drift and he was right. The previous entry here promoted
donor selection to "the question". It is not the question; it is a finding
inside it. The anchor has been xGQA since the positioning sweep, and the
anchor is a literal call for methods. Verified at source (arXiv 2109.06082,
Pfeiffer, Geigle, Kamath, Steitz, Roth, Vulić, Gurevych), final sentence of
the abstract:

> "Our results suggest that simple cross-lingual transfer of multimodal
> models yields latent multilingual multimodal misalignment, **calling for
> more sophisticated methods for vision and multilingual language
> modeling.**"

**The question is that call.** Can zero-shot cross-lingual transfer for VQA
avoid the ~38-point collapse, and what makes the misalignment "latent"?

**The answer, and it is E3.** Decoupled bridges into a frozen LLM:
**+0.75 points instead of −38** on their benchmark, six unseen languages,
ΔV retained at 99.4% of the in-language supervised arm, six of seven
statistically indistinguishable from it, McNemar p < 1e-220 everywhere.

**E3 was wrongly demoted.** It was recorded above as "a control, not a
contribution" because the result follows from `mapping_vis` taking only
pixels. That reasoning was backwards. xGQA's whole finding is that this
transfer is *hard*; an architecture in which the difficulty does not arise is
exactly what a call for more sophisticated methods asks for. The
language-blind visual pathway is not a reason to discount the result — it is
**the mechanism**, and it answers their diagnosis directly: the misalignment
is "latent" because language and modality share one pathway, and it does not
occur when they do not.

The blind control is what stops this from being a degenerate win: the pixels
are demonstrably doing the work in every one of the seven languages, so the
system is not transferring a language prior that happens to score well.

**Where the answer stops, and this is X1's place in the paper.** All seven
xGQA languages are mid-to-high resource and well served by NLLB. Extend past
that set to jv/mn/ga/si — which xGQA does not cover — and transfer becomes
**donor-dependent**: 17% retention from Bengali, 56% from Indonesian, and
Bengali was chosen by default. That is the honest limit of the answer and a
new failure mode inside the same problem, not a different question.

So the paper's spine:

1. xGQA calls for more sophisticated methods. (their words)
2. Decoupling the bridges answers it: −38 becomes +0.75. (E3)
3. The mechanism is architectural and checkable in code, and it explains why
   their misalignment was latent. (`model.py:325`)
4. Beyond their language set the answer becomes conditional on donor choice.
   (X1)
5. Open: can donor quality be predicted label-free, before building
   anything? (X2b)

**Donor quality, measured** (`analysis/donor_matrix.py`, mean retention over
ga/jv/mn/si — the four targets every source was run on):

| donor | quality |
|---|---|
| **id** | **68%** |
| zh | 55% |
| ru | 35% |
| bn | 34% |

Donor quality must be averaged over a **common** target set. Averaging each
source over whatever it happened to be run on ranks Bengali first at 71%,
purely because Bengali was the only source run on the easy targets (pt, ru,
si, ko, zh) — which inverts X1's finding. The script enforces the common set
and prints which targets it used.

---

### X2b — pairwise alignment on FLORES-200 (2026-09-06) — IMPLEMENTED, NOT YET RUN

`pair_alignment.py` + `job-scripts/pair_alignment.sh`, with
`fetch_flores.py` to build the data.

X2's design was invalidated by X1: it correlated a target-only measure against
a pair-dependent outcome. X2b measures the pair — how close target T's prefix
is to source S's prefix on the *same* sentence — which requires a multi-way
parallel corpus. The stage-1 files cannot serve: each is a different
L→English corpus, so two languages share no sentence.

**FLORES-200 dev**, 997 sentences × 12 languages, verified line-aligned
(row 0 is the same Stanford-scientists sentence in all twelve). The HF
mirrors `facebook/flores` and `openlanguagedata/flores_plus` both answer
**401** without a token, and tokens do not belong in repo scripts, so the
fetcher pulls the canonical no-auth NLLB tarball
(`dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`, ~25 MB) and reads
members with `extractfile()` rather than `extractall()`.

Two fixes carried over from X2's failure: prefixes are **mean-centered per
language** before the cosine (mismatched sentences sat at 0.987 without it,
crushing every margin into a 0.007–0.010 band), and the `llm` reference is
dropped entirely — it scored exactly chance (retrieval@1 = 0.001 at n=1000)
for all eleven languages, because the mapping is trained so the LLM can
*read* the prefix through attention, not so it lands on the embedding
table's geometry.

**Pre-registered**: the pair score must rank id above bn and ru as a donor
for jv/mn/ga, and must reproduce X1's one clean dissociation — zh high for ga
(87% retention) and low for mn (0%). A correlation that misses that
dissociation is not the mechanism, and the alignment hypothesis should then be
abandoned rather than re-instrumented a third time.

It also scores `stage1_joint`, which prices D12 before eleven stage-3 runs:
if the shared mapping does not pull the languages' prefixes together, it will
not fix transfer either.

---

### X2b — first results (2026-09-06) — MY FIRST ANALYSIS WAS WRONG; VERDICT DEFERRED

Four checkpoints scored on FLORES-200 dev (997 sentences x 12 languages).

**The analysis error.** The first pass read every source's row out of
`pairalign_stage3_bn_dcl.json`. That is the wrong bridge: transferring from
source S runs **S's** mapping, so S's prefix space is the one the target has
to land in. Only the bn rows were right. `analysis/donor_matrix.py` now reads
`pairalign_stage3_<S>_v4.json` per source and marks any row that had to fall
back.

With the wrong file the global correlation looked significant (rho=+0.587,
p=0.0059) but the **within-target** correlation — does alignment pick the
*source* for a fixed target, which is the only question that matters — was
**−0.20**, i.e. the whole effect was target difficulty: si has both the
highest mean alignment (0.941) and the highest mean retention (92.9%), while
jv/mn/ga cluster at 0.89-0.90 and 27-44%.

**Corrected, for the two sources that have their own checkpoint:**

| pair | alignment (own ckpt) | (bn ckpt) | retention |
|---|---|---|---|
| bn→jv | 0.894 | 0.894 | 13.3 |
| bn→mn | 0.921 | 0.921 | 25.0 |
| bn→ga | 0.895 | 0.895 | 12.5 |
| bn→si | 0.959 | 0.959 | 85.7 |
| **id→jv** | **0.987** | 0.937 | **50.0** |
| **id→mn** | **0.979** | 0.901 | **62.5** |
| **id→ga** | **0.977** | 0.891 | **58.3** |
| **id→si** | **0.993** | 0.932 | **100.0** |

id beats bn on alignment **and** on retention in all four targets, 4/4.
Within-target Spearman rises from −0.20 to **+0.35** once id uses its own
file.

**The pre-registered verdict cannot be pronounced yet.** Both conditions
name ru and zh, and neither has been scored — `pairalign_stage3_ru_v4.json`
and `pairalign_stage3_zh_v4.json` do not exist. The earlier "FAILED" was
computed from the wrong bridge and is withdrawn. Score those two, then read
the verdict.

**A donor-level hypothesis is what the data actually suggests**, and it is
stronger than the pair-level one because it needs no target-side data at all:

| checkpoint | mean pairwise R@1 | donor quality (X1) |
|---|---|---|
| `stage1` (bn-only, pre-VQA) | 0.968 | — |
| **`stage1_joint`** (D12) | **0.986** | untested |
| `stage3_id_v4` | 0.983 | **68%** |
| `stage3_bn_dcl` | 0.918 | **34%** |

**Stage 3 in Bengali degrades cross-lingual alignment (0.968 → 0.918);
stage 3 in Indonesian does not (0.968 → 0.983).** Per-language, bn's stage 3
costs jv 0.957→0.892, ga 0.953→0.901, mn 0.955→0.906. That is a concrete
mechanism for X1's donor effect: training VQA in S pulls the shared text
mapping toward S, and how much collateral damage that does is a property of
S. n=2 donors, so this is an observation, not a test.

**Prediction, recorded now**: mean pairwise alignment of `stage3_<S>_v4`
predicts S's donor quality across all eleven sources. Both halves are cheap —
`pair_alignment.sh` with `CKPTS` covering the eleven, and job 20398782 is
already filling the donor matrix. If it holds, the "can you tell before you
build it" half of the question is answered **without any multimodal data or
evaluation in any target language**.

**And it re-motivates D12.** `stage1_joint` has the highest mean alignment of
any checkpoint measured (0.986), lifting exactly the languages bn's stage 3
damages (jv 0.981, ga 0.982, mn 0.977). The X3 gate is void — it assumed
alignment predicts transfer, which is what is still being decided — but X3's
own differential prediction (lift jv/mn/ga, leave de/ru/zh flat) stands on
its own and should simply be run.

---

---

### Corrections to the record (2026-09-07)

Three independent reviews on 2026-09-06/07 (Santiago, Claude, a second
reviewing agent) converged on the items below. Each was verified against
code or per-item results; the number that replaces the old one is given.

1. **E3's reference was Bengali's supervised arm.** The conventional
   reference is each target's own `stage3_<L>_v4`, and those checkpoints
   already existed. Recomputed from per-item files:

| lang | target-supervised full / ΔV | bn→L zero-shot full / ΔV | retention | D = ΔV_zs − ΔV_sup, two-sided 95% CI, image-cluster bootstrap | δ=1.0 | δ=1.75 |
|---|---|---|---|---|---|---|
| de | 51.52 / 18.57 | 49.24 / 17.59 | 94.7% | −0.98 [−1.79, −0.20] | inconclusive | non-inferior |
| ru | 49.68 / 17.47 | 48.39 / 17.28 | 98.9% | −0.19 [−1.07, +0.71] | non-inferior | non-inferior |
| zh | 48.75 / 16.04 | 48.88 / 16.77 | 104.5% | +0.72 [−0.14, +1.59] | non-inferior | non-inferior |
| pt | 51.15 / 18.87 | 48.65 / 16.76 | 88.8% | −2.11 [−3.03, −1.21] | materially inferior | inconclusive |
| id | 50.17 / 17.94 | 48.00 / 16.65 | 92.8% | −1.29 [−2.25, −0.29] | inconclusive | inconclusive |
| ko | 48.66 / 15.98 | 47.33 / 15.32 | 95.9% | −0.66 [−1.60, +0.30] | inconclusive | non-inferior |
| mean | 49.99 / 17.48 | 48.42 / 16.73 | **95.7%** | −0.75 | | |

   Generated by `analysis/e3_noninferiority.py` (B=4000, seed 1; one RNG per
   estimand and stratum with canonical ordering, so reordering or dropping
   targets never moves a primary interval, `analysis/test_invariance.py`;
   regions read on the image-cluster one-sided 5/95 bounds, which the script
   also prints; the script aborts on unequal item sets or unmapped ids).
   Pooled over the six targets with each image resampled jointly across its
   translations: D = −0.75, 95% CI [−1.21, −0.29]. Re-running with other seeds
   moves the second decimal; the regions did not change across seeds 0 and 1.

   Headline becomes: **−1.58 full-accuracy points and 95.7% of the
   target-supervised visual contribution with Bengali-only VQA
   supervision.** "6/7 indistinguishable" and "+0.75 vs source" are
   withdrawn as headlines; source-relative figures may appear as secondary.
   Non-inferiority (one-sided 95% lower bound; post hoc, so sensitivity
   only; three regions, image-cluster bootstrap, `analysis/e3_noninferiority.py`):
   at δ=1.0 ru and zh are non-inferior, pt is materially inferior, de/id/ko are
   inconclusive; at δ=1.75 de/ru/zh/ko are non-inferior and pt/id inconclusive.
   Clustering by image (398 images behind 12,578 questions) changes no verdict. "Statistically indistinguishable" is non-rejection,
   never equivalence.

2. **X1's p=0.051 was McNemar on full accuracy**, not on visual
   contribution. The estimand is the paired difference-in-differences
   (ΔV_id − ΔV_bn) on identical items, **image-cluster bootstrap** (CVQA ids
   are `<image>_<k>`, up to three questions per image; 935 items on 401
   images): pooled jv/mn/ga **+3.32, 95% CI [+0.32, +6.43]** (stratified by target); per language
   jv +3.70 [−2.03, +9.36], mn +2.88 [−2.61, +8.62], ga +3.37 [−1.19, +7.89]
   (`analysis/x1_did.py`, B=4000, seed 0; pooled interval stratified by
   target; one RNG per estimand and stratum, canonical order, invariance
   tested; the script aborts on duplicate ids, unequal item sets, ids
   without the `<image>_<k>` structure, or a pool outside the targets). Wording: "source choice
   matters; evidence for an Indonesian advantage is suggestive".
   Retention ratios divide by a supervised ΔV measured at n=200–412 and are
   descriptive only.

3. **The donor-level alignment table compared different lineages.**
   `stage3_id_v4` was warm-started from `outputs/stage1_id`
   (`train_stage3_all.sh:110`), which was never scored. "Indonesian stage 3
   preserves alignment 0.968 → 0.983" is **withdrawn**. Only Bengali's
   stage 1 → stage 3 (0.968 → 0.918) is longitudinal. Every source's own
   `stage1_<S>` must be scored before any drift claim.

4. **`donor_matrix.py` cannot compute donor quality once jv/mn/ga/si are
   sources**: `source_ablation.sh:105` skips source==target, so the
   common-target set is empty. Fix: donor panel restricted to the seven
   disjoint sources bn/de/ru/zh/pt/id/ko over jv/mn/ga/si, or a model with
   source and target effects. Classification by timestamp: discovery donors bn/id/ru/zh (outcomes
   inspected before the donor-level hypothesis was recorded). de/pt/ko are
   prospective **only if** the cluster audit shows that none of their
   outcomes was committed, produced or read before the freeze; see S1 Block
   D. Until that audit, all seven are treated as discovery data.

5. **"±0.4 noise floor" is one retrain pair, not a run distribution, and
   is wrong for MGSM/MSVAMP**: binomial SE alone is ±3.0 at n=250 and ±1.6
   at n=1000. E4's out-of-sample failure rests on jv MSVAMP (−6.5, ~3σ);
   the other cells are within noise. The D11 "law" was fitted on two real
   points (Bengali) plus six near-zero cells; it is **removed**, not
   restated.

6. **Wording that changes.** "No translated multimodal data" → "no
   target-language multimodal supervision" (stage 3 is NLLB-translated
   GQA). "Frozen-LLM ceiling" → "direct-prompt baseline", and "% of
   ceiling" is dropped as a denominator (si MSVAMP already exceeds it).
   "Language-blind visual pathway" → "question-independent visual
   features": SigLIP2 is itself trained on multilingual image-text data
   (arXiv 2502.14786), and stage 3 tunes `mapping_vis` on source-language
   VQA, so the downstream effect can be source-conditioned. "Label-free,
   before building anything" → "without target VQA labels or target
   images, after donor training". "Pre-registered" → "recorded in the
   shared repository before the result artifacts were committed" (e.g.
   2045930 → 08b8334, 1 h 26 min apart); `sacct -j <id>
   --format=JobID,Submit,Start,End` on the cluster can settle whether a run
   started after its prediction commit. "Cultural gap CVQA − xGQA" → a
   cross-benchmark difference, not interpretable causally.

7. **Claims dropped as not novel.** "Answers xGQA's call": Nooralahzadeh &
   Sennrich 2022, Liu et al. EACL 2023 Findings, Scheduled Unfreezing 2024,
   mBLIP, Centurio (ACL 2025), and our own D8 (Qwen3-VL zero-shot 53.0 on
   all seven languages) already show the −38 collapse is not a property of
   modern systems. "No instance of two bridges into one frozen LLM":
   X-LLM (arXiv 2305.04160). Related work to add: Translation Deserves
   Better (every stage-3 set is NLLB-translated GQA); LangRank, NN-Rank,
   Shah et al. 2024 (source selection); IAA, eP-ALM, Implicit Multimodal
   Alignment. Image-induced Fidelity Loss is already cited in D6.

**Spine, restated.** Not "decoupling solves xGQA". The honest statement
today, to be upgraded from "investigate whether" to "show that" only if
the S1 gate below passes:

> Using separately pretrained language and vision connectors into a frozen
> LLM, a checkpoint tuned for VQA in Bengali retains 95.7% of the
> target-supervised visual contribution across six unseen xGQA languages.
> Transfer varies with the VQA source language. We investigate whether
> this variation arises from source-conditioned connector co-adaptation
> and whether preserving pre-VQA alignment improves transfer.

The coupled-architecture baseline is a stated limitation, not a required
experiment, because the causal claim about xGQA's latent misalignment is
dropped. D11/H1 stay as the ablation that justifies the vision path and as
one mechanism paragraph; the mechanistic reasoning paper waits for a second
low-resource language and a second backbone.

---

### S1 — Specification v2.1.3: input-necessity audit, branch factorial, freeze factorial (2026-09-07) — FROZEN 2026-09-08, NOT RUN

**Revision history.** v1 → v2.1.3 in four review rounds on 2026-09-07
(Santiago, Claude, a second reviewing agent); the intermediate texts are in
git history, not here. What changed at the level of principle: endpoints
split into utility U and grounding Δ_ground; three-region non-inferiority
with substantive margins; per-stratum RNGs and fail-closed analysis scripts
with tests; one primary panel and endpoint per gate; G1 split into inference
dependence (A2) and training necessity (C5); a matched replay-only control
R0/R1 for any preservation loss; G3 as a separate, confirmatory-only
contribution; a compute ledger and a scope decision. No revision changed the
canonical E3 or X1 numbers. **Edit this entry, not the launchers, when the
design changes; then make the launcher match.**

**Freeze rule**: the commit that freezes this entry must exist **before any
new run of S1** (Blocks A–D and the confirmatory panel). Every launcher
**must** refuse to submit if the working tree is dirty or if `HEAD` does not
contain the freeze commit, and must write the spec SHA into the manifest at
submit time; none of this exists yet. "Before harvest" is not enough:
`source_ablation.sh:159` commits harvested results on the cluster by itself.
Job 20398782 predates the freeze and is **legacy / discovery** unless the
audit in Block D shows otherwise.

**Freeze record, 2026-09-08.** This entry is frozen by the commit titled
"docs: freeze S1 v2.1.3 experimental specification"; its hash is the **spec
SHA** every S1 manifest must carry. Verified in the tree at that commit:
the four documents (`SCIENCE.md`, `DESIGN.md`, `README.md`, `CLAUDE.md`),
`analysis/_boot.py`, `e3_noninferiority.py`, `x1_did.py`,
`test_invariance.py`, `test_fail_closed.py`, `power_sim.py` +
`audits/power_sim.json` (shared-image xGQA clusters), `block_d.py` +
`test_block_d.py` (paired bootstrap, four G3 conditions),
`inventory_cvqa.py` + `audits/cvqa_inventory.json` (sha256 `599afbf9…`
matches its `.sha256`), `audits/20398782.md`, `audits/cvqa_s1_prefreeze.json`
(job 20483784) and `audits/review_2026-09-08.md`; all four test suites pass.
The pre-declared "promising" rule for the optional confirmatory donor launch
was accepted by Santiago on 2026-09-08 as written under the Option 1
decision. After this commit nothing in S1 is edited in place: a change is a
new dated amendment below this entry that leaves the frozen text visible,
and any run submitted before the amendment is analysed under the text that
was frozen when it was submitted. No S1 job has been submitted yet; the
implementation prerequisites listed at the end of this entry come first.

#### Endpoints and statistics

- **Utility** U = Acc(correct image). **Grounding** Δ_ground =
  Acc(correct) − mean over permutations of Acc(shuffled), averaged *within
  item* first; permutations are never counted as independent observations.
  **Δ_gray** = Acc(correct) − Acc(gray canvas), secondary, continuity with
  every earlier "ΔV". **Δ_none** = Acc(correct) − Acc(no visual tokens),
  Block A only.
- **Every contrast is reported on both U and Δ_ground.** A change in
  Δ_ground with U falling is not an improvement; a bridge is "dispensable
  at inference" only if non-inferior on both.
- **Permutation rule**: three seeded derangements (0, 1, 2) on **every**
  panel. The unit of randomisation is the image, and xGQA has only 398 of
  them behind 12,578 questions, so question counts do not justify a single
  map anywhere. Shuffles permute *unique image ids* with no fixed
  points; every question of an image receives the same wrong image; the
  map is keyed by question id, so it is identical across xGQA languages,
  checkpoints and arms; on CVQA the derangement is drawn **within the target
  language, and within each country subset of a pooled unit**, never across
  subsets (mixing cultural pools would make Δ_ground a sum of instance
  mismatch and domain shift); each map is stored as
  `evaluation/shuffle_<panel>_seed<k>.json` with `original_image_id`,
  `assigned_image_id` and its sha256, and the hash goes into every
  manifest.
- **Pooling**: micro (item-pooled) for every pooled contrast; per-language
  macro reported as secondary. Bootstrap stratified by target, clustered by
  image where an image carries several questions (xGQA: 398 images), with
  **one cluster resample applied jointly to all arms and translations**
  (paired). 4,000 resamples, fixed seed.
- **Non-inferiority, three regions.** The operational statistic, the one
  `analysis/_boot.region` and every S1 script compute and report, is
  **D = candidate − reference** on the same items, in accuracy points,
  **negative = candidate worse**: non-inferior if the one-sided 5th
  percentile LB5(D) > −δ; materially inferior if the 95th percentile
  UB95(D) < −δ; inconclusive otherwise. The contrasts P1–P8 below are
  written the other way round (reference − candidate) for readability; each
  is the negation of the statistic that is computed, and every reported
  interval, including E3's −0.75 [−1.21, −0.29] and the power tables, is in
  the candidate − reference convention. Failing non-inferiority never means
  inferiority.
- **Margins are substantive, then power is computed; never the reverse.**
  δ_U = δ_G = **1.0 point** on every VQA panel: the largest loss this project
  treats as immaterial, below the smallest lever it ever accepted (D11's
  +1.32 xGQA). The reasoning-retention guard uses δ_R = **1.0 accuracy
  point** separately on MGSM and MSVAMP. Power at those margins: xGQA
  (12,578 items / 398 images,
  cluster half-width ≈ 0.8) can establish non-inferiority under equality;
  on the pooled CVQA jv/mn/ga panel (935 items / 401 images, half-width ≈ 3)
  **power under equality is low**: non-inferiority there needs A2 to be
  genuinely better, not merely equal. The three regions apply everywhere;
  the margin is not widened to make CVQA decidable, and the paper states
  the power. **Power, simulated** (`analysis/power_sim.py` → `audits/power_sim.json`;
  δ = 1.0, B = 400 bootstrap resamples, S = 120 Monte Carlo repetitions, seed
  7; exact NI rule: 5th percentile of the image-cluster bootstrap of D above
  −δ). Per-item paired differences D_i = d + ε_i, where ε_i is the observed,
  centred paired difference between two real arms on the same items (xGQA:
  bn zero-shot vs target-supervised; CVQA: bn-source vs id-source), and a
  new realisation flips the sign of every image's ε at once. Assumed
  quantities, from the real arms:

  | panel | endpoint | items / images | discordance | intra-image corr. of ε |
  |---|---|---|---|---|
  | xGQA bn/de/ko | grounding (Δ_gray proxy) | 37,734 / 398 shared images | 0.24 | 0.002 |
  | xGQA bn/de/ko | utility | 37,734 / 398 shared images | 0.16 | 0.004 |
  | CVQA jv/mn/ga | grounding (Δ_gray proxy) | 935 / 401 | 0.21 | ≈ 0 |
  | CVQA jv/mn/ga | utility | 935 / 401 | 0.14 | ≈ 0 |

  Δ_ground has never been measured, so its noise is proxied by Δ_gray's;
  grounding power is therefore optimistic. Dominant region and its
  probability per true effect d (candidate − reference; d = −2 is a true
  2-point loss of the candidate):

  | panel | endpoint | d = 0 | d = −0.5 | d = −1 | d = −2 | d = −3 | half-width |
  |---|---|---|---|---|---|---|---|
  | xGQA bn/de/ko | grounding | NI .93 | NI .55 | inc .93 | MI .95 | MI 1.00 | 0.58 |
  | xGQA bn/de/ko | utility | NI 1.00 | NI .69 | inc .90 | MI .99 | MI 1.00 | 0.47 |
  | CVQA jv/mn/ga | grounding | inc .79, NI .21 | inc .84 | inc .88 | inc .80, MI .18 | inc .57, MI .43 | 3.0 |
  | CVQA jv/mn/ga | utility | inc .68, NI .32 | inc .87 | inc .88 | inc .77, MI .23 | inc .53, MI .47 | 2.2 |

  Under equality xGQA establishes non-inferiority with probability 0.93–1.00,
  CVQA with 0.21–0.32; a true 2-point loss is detected on xGQA (0.95–0.99)
  and rarely on CVQA (0.18–0.23); a loss exactly at the margin is
  inconclusive everywhere, as it should be. (Recomputed 2026-09-08 with the
  398 shared xGQA image clusters perturbed and resampled jointly across the
  three translations, as the pooling rule above requires; the first artifact
  had treated the 1,194 (language, image) pairs as independent clusters and
  was slightly optimistic: NI under equality 0.96, MI at −2 0.97–0.98. CVQA
  images are disjoint across languages and its rows did not change.) **G3
  attainable power, correlation criterion only**, seven donors, α_conf = −1.0
  × rank(damage) + N(0, σ) points, exact one-sided permutation test at 0.10:
  P(p < 0.10) = 1.00 at σ = 0.5 and 1.0, 0.75 at σ = 2.0, 0.54 at σ = 3.0.
  This says nothing about the conjunction with the regret, pooled-grounding
  and utility guardrails, whose power depends on the unmeasured Δ_ground
  panel; MGSM/MSVAMP (δ_R) power is not simulated, since no paired per-item
  text results with a comparator arm exist yet. For the paper's appendix
  rerun with `--boot 2000 --sims 400`.
- **Seeds, inferential rule.** Replicated arms use the same paired seed
  list. Each contrast is computed per seed on identical items; the primary
  statistic is the mean over seeds, and its CI comes from the cluster
  bootstrap in which every resample recomputes the per-seed contrasts on the
  resampled clusters and averages them. This CI is **conditional on the three
  observed training seeds**; it does not estimate a population distribution
  over all possible training runs. Report the three seed-level estimates,
  their mean, SD and range next to it. Directional superiority claims must
  have the predicted sign in every seed. NI claims instead require the
  conditional pooled bound to pass **and** every seed-level point estimate
  of reference minus candidate to be below δ; a same-sign rule is not used
  for NI or for two-sided P4/P6/P7. Wording is "replicated across these three
  seeds", not an unrestricted recipe-population claim.
- **Hierarchy of claims, separated by family.** *Intervention primary*: G0,
  G1, G2, G4 and G5, combined as the loss-gate conjunction; training-arm
  claims remain conditional on one seed until their three-seed replication.
  *Donor-predictor primary*: G3-confirmatory on the new panel only;
  G3-current is exploratory. *Preservation-method primary*: the frozen R1
  versus matched-R0 contrast and its C2/utility guardrails below. These are
  three separate conclusions, not one omnibus paper-success test.
  *Secondary*: the components of P3–P8 that are not gate conditions, P4,
  P6, P7, the xGQA panels in Block A and si. *Exploratory*: every remaining
  cell. Every table labels its rows with one of these families.
- **Scope of wording**: conclusions are "in the evaluated panels". xGQA vs
  CVQA confounds resource level with benchmark, images and protocol; no
  resource-level conclusion is drawn from that comparison. A resource
  claim needs languages of several tiers *within* one benchmark and an
  external tier criterion (e.g. NLLB training volume or Joshi et al. 2020
  classes), which S1 does not attempt.
- Every number in the paper comes from a versioned script in
  `analysis/`. `analysis/e3_noninferiority.py` and `analysis/x1_did.py`
  exist as of this revision and reproduce the 2026-09-07 corrections.

#### Block A — input-necessity audit (eval-only)

Checkpoint `stage3_bn_dcl`, `--vis-layers "9,18,-1"`. Runs first; its
outcome is gate condition G1. Flags: `--prompt-mode
{question,instruction}`, `--no-text-branch`, `--shuffle-map PATH`,
`--no-image`.

| arm | LLM input | tests |
|---|---|---|
| A1 | X_f + V_f + T(question) | current system |
| A2 | V_f + T(question) | is the NLLB bridge used at inference? |
| A3 | X_f + V_f + T(instruction only) | does the bridge carry the question? |
| A4 | V_f + T(English question) | **original-English direct-prompt reference**, not a translate-test. xGQA: `build_xgqa_english.py` recovers GQA's original English question, shared by bn/de/ko, so A4 runs **once** there. CVQA: the dataset's `Translated Question` field is the English question (verified on the datasets-server rows API, 2026-09-07; `Question` is the native one), so A4 runs per target on CVQA jv/mn/ga/si. The active loader must keep both fields (see Data construction below) |

Panels: xGQA bn, de, ko (source, best, worst); CVQA jv, mn, ga, si.
Conditions, every panel: correct, shuffled 0/1/2, gray, no-image (6).

Count: xGQA 3 arms × 3 languages × 6 + A4 × 6 = **60 evals** at ~40 min
≈ 40 h; CVQA 4 arms × 4 languages × 6 = **96 evals** at ~5 min ≈ 8 h.
**≈ 48 h → four chained 12 h jobs.**

A2 and A3 are **inference ablations of a checkpoint trained with X_f**.
They measure that checkpoint's dependence on its inputs, not whether the
bridge was unnecessary during training. Call the A2 decision **G1-I**
(inference dependence). If G1-I is inconclusive, C5 is mandatory as a
separate **G1-T** test of training necessity; C5 can decide whether training
without the branch is viable, but it can never relabel the A2 inference
result. C5 is skipped if G1-I is dispensable and optional (not gate-relevant)
if G1-I is used.

Reading rule (P1 / G1-I): with D_U = U(A1) − U(A2) and D_G = Δ_ground(A1) −
Δ_ground(A2), per panel (xGQA pooled bn/de/ko; CVQA pooled jv/mn/ga; si
alone), at δ_U = δ_G = 1.0, the bridge is *dispensable at inference for this
checkpoint in that panel* only if A2 is non-inferior on **both** D_U and D_G;
*used* only if A2 is materially inferior on D_G (the primary endpoint);
otherwise inconclusive. **Primary panel for G1: CVQA pooled jv/mn/ga;
primary endpoint: Δ_ground; U is co-primary only for "dispensable".** The
xGQA panel and si are secondary and descriptive. Same rule
for A3 ("the bridge carries the question" only if A3 is non-inferior on
both).

**P2, grounding**: Δ_ground of A1 per target and pooled per panel, with its
95% CI; predicted **> 0** everywhere. On the primary panel P2 is also gate
condition **G0**: if LB95(Δ_ground(A1)) ≤ 0 there, no other gate is
evaluated, Blocks B–C are reported as exploratory, and the paper is the
descriptive version (Δ_gray sensitivity, no grounding claim). A target whose Δ_ground CI includes 0
has no demonstrated instance-specific grounding, whatever its Δ_gray says.
P1 and P2 are the two Block A primary contrasts; P3–P7 follow below, and P8
is conditional on C5.

#### Block B — branch factorial (eval-only)

Text branch × vision branch, each loaded from its own checkpoint.
`end_boundary` and `gate` live inside each `Mapping` and travel with
their branch.

| text \ vision | `stage2_dc_llava` (V2) | `stage3_bn_dcl` (V3_bn) | `stage3_id_v4` (V3_id) |
|---|---|---|---|
| `stage1` (T1_bn) | pre-VQA composition, bn lineage | vision-branch-associated (bn) | vision-branch-associated (id) |
| `stage1_id` (T1_id) | pre-VQA composition, id lineage | cross-lineage | vision-branch-associated (id) |
| `stage3_bn_dcl` (T3_bn) | text-branch-associated (bn) | bn checkpoint | swap |
| `stage3_id_v4` (T3_id) | text-branch-associated (id) | swap | id checkpoint |

Panels and controls:
- Transfer targets: CVQA jv, mn, ga, si. Conditions correct, shuffled
  0/1/2, gray (5). 12 cells × 4 × 5 = 240 evals.
- **CVQA-bn** is a *same-language, out-of-domain* control (CVQA is not GQA);
  12 × 5 = 60 evals.
- **Task positive controls** are xGQA-bn and xGQA-id (stage 3 trains on
  translated GQA): the four corner cells (bn/bn, id/id, both swaps) on
  xGQA-bn and xGQA-id, correct + gray: 4 × 2 × 2 = 16 evals ≈ 11 h.
  bn/bn on xGQA-bn and id/id on xGQA-id already exist and are reused.
- **No-X_f controls** (arm A2 applied) on three cells, bn/bn, id/id and
  T1_bn/V2, on the four transfer targets and bn, correct + shuffled 0/1/2:
  3 × 5 × 4 = 60 evals.

**Total ≈ 360 CVQA evals (~30 h) + 16 xGQA evals (~11 h) ≈ 41 h → four
chained 12 h jobs**, with `eval_matrix.py` loading NLLB, SigLIP2 and Gemma
once and swapping mapping state dicts.

Matrix-runner guarantees (each is a test in `tests/`):
1. loads only the requested branch from each file;
2. resets both `Mapping` modules to a pristine copy before every cell;
3. `stage1` and every `stage1_<L>` predate the gate (commit 4beae75,
   2026-08-24) and carry no `gate` key: they get `gate = 1.0` explicitly;
   any *other* missing or unexpected key is an error, never `strict=False`;
4. before the matrix runs, the bn/bn and id/id cells must reproduce the
   existing per-item predictions of `eval_cvqa_<L>_v4` exactly; a mismatch
   aborts the job.

Labels are **functional, not causal**: Block B says which branch the donor
difference *follows* when trained checkpoints are recombined; only Block C
can say that stage 3 *imprinted* it.

Contrasts, on both U and Δ_ground, pooled jv/mn/ga (micro), CI from the
paired cluster bootstrap. G(·,·) denotes the endpoint of a cell.

- **P3, functional localisation.**
  D_T = [G(T3_id, V2) − G(T1_id, V2)] − [G(T3_bn, V2) − G(T1_bn, V2)]
  (what stage-3 text training added, id lineage minus bn lineage, vision
  held at the shared pre-VQA V2);
  D_V = ½ Σ_{T ∈ {T1_bn, T1_id}} [G(T, V3_id) − G(T, V3_bn)]
  (vision imprint, id minus bn, text held at each lineage's pre-VQA stage 1).
  Primary statistic **D_T − D_V**. "The donor difference follows the text
  branch" iff **LB95(D_T) > 0 and LB95(D_T − D_V) > 0** (one-sided lower
  bounds, as in G2).
  "Text significant and vision not" is never the criterion.
- **P4, co-adaptation.**
  P4 = ½ [G(T3_bn, V3_bn) + G(T3_id, V3_id) − G(T3_bn, V3_id) − G(T3_id, V3_bn)].
  Two-sided; positive means matched pairs compose better than crossed
  pairs. No direction is predicted.

#### Block C — freeze factorial (training, Bengali, single seed = pilot)

Identical `stage1` + `stage2_dc_llava` initialisation, identical data
order (seed 13, order hash in the manifest), `S3_EPOCHS=2`, **no replay in
any arm** (a frozen text branch leaves replay with no trainable path, and
replay must not be confounded with the freeze factor).

| arm | `mapping_txt` | `mapping_vis` | note |
|---|---|---|---|
| C1 | trainable | trainable | |
| C2 | frozen | trainable | text-only pathway bit-identical to `stage1` (freeze covers `end_boundary` and `gate`; text evals carry no V_f): MGSM/MSVAMP = 11.6 / 34.1 and FLORES alignment = 0.968 **by construction** |
| C3 | trainable | frozen | |
| C4 | frozen | frozen | = pre-VQA composition; no training; a Block B cell |
| C5 | absent | trainable | **vision-only trained arm**; mandatory as G1-T iff G1-I is inconclusive, skipped if G1-I is dispensable, optional if G1-I is used. **Must be implemented**, and it is more than a flag: `train_stage3_vqa.py` forces `use_text_branch=True` (`:259`), every batch tokenises and feeds NLLB, and the load / freeze / gate paths assume `mapping_txt` exists. No FLORES alignment: it has no `mapping_txt`. Cost ~10 h per seed; three paired seeds whenever P8 is used to pass the loss gate or enter the paper |

v4 (`stage3_bn_dcl`, trained with replay) is an external reference, not a
cell. **Prediction, not a fact**: C1 without replay is expected to show a
reasoning collapse of the D2 kind; D2 used a different stage 2 and one
epoch, so the size is unknown. Block C speaks to transfer only.

Two implementation corrections **before** any Block C launch, both
recorded as properties of every existing checkpoint:
1. `train_stage3_vqa.py:356` calls `model.train()` after each validation
   pass, which puts the frozen NLLB encoder (dropout 0.1) back into train
   mode; SigLIP2 and Gemma have no dropout. Every existing checkpoint **with a
   text branch** (stage 1, stage 3) was trained with stochastic NLLB
   prefixes; stage-2 vision-only checkpoints never run NLLB. Block C forces the three towers
   to `eval()` after every `model.train()`; v4 is external, so the arms
   stay comparable among themselves.
2. The validation split is `random.shuffle` by row (`:235`), so questions
   of one GQA image land on both sides. Block C splits by `vg_image_id`.

Evaluate every arm on CVQA jv/mn/ga/si/bn (correct, shuffled 0/1/2, gray)
and xGQA-bn (correct, shuffled 0/1/2, gray); FLORES pair-alignment for
C1–C4 only. Cost: three runs (C1–C3) × ~10 h, plus ~10 h for C5 if triggered.

Contrasts, pooled jv/mn/ga, both endpoints, paired cluster bootstrap:
- **P5** = G(C2) − G(C1); predicted **> 0** on Δ_ground if stage-3 text
  drift is causal; U reported alongside, and xGQA-bn utility of C2 must be
  non-inferior to C1 at δ_U = 1.0 (source task retained).
- **P6** = G(C3) − G(C1); two-sided, no prediction.
- **P7** = (C4 − C3) − (C2 − C1); two-sided, no prediction.
- **P8 / G1-T** (conditional on C5): **D8 = G(C1) − G(C5)**, reference minus
  candidate, on both endpoints, so the P1 regions apply with the same sign
  (positive = the vision-only arm is worse). On the primary panel: the text
  branch is dispensable *in training* only if C5 is non-inferior to C1 on
  both U and Δ_ground (UB95(D8) < δ on each); then the text branch is
  dispensable **during training** and no preservation loss is pursued.
  Material inferiority on Δ_ground (LB95(D8_G) > δ_G) means it is needed
  during training and G1-T passes the loss gate. Anything else leaves G1-T
  unresolved and no loss is pursued. None of these outcomes changes G1-I.

**Two baselines are required for any preservation loss.** Matched replay-only
R0 isolates the effect of the loss; C2 is the simplest alignment-preserving
alternative it must at least match on transfer. C1 alone is neither: a
replay-trained loss versus no-replay C1 mixes two interventions. If R1 does
not improve on R0 and match C2, there is no preservation-loss method.

**Single seed means pilot.** Item bootstraps do not contain training
variability; P5–P7 from one trajectory are effects conditional on that
seed. If LB95(P5) > 0, C1 and C2 are replicated with three paired seeds before
any "show that"; C3 too if P6/P7 enter the paper; C5 uses three seeds whenever
P8 decides G1-T; and matched R0/R1 need three seeds of their own. The extra
seeds of `bn_v4` / `id_v4` estimate checkpoint stability only; they do not
replicate D9/D9b/D11 without their comparators.

#### Block D — donor predictor, two separate analyses (eval-only)

`pair_alignment.sh` with `CKPTS` = all eleven `stage1_<L>` (Bengali's is
`stage1`) + all eleven `stage3_<L>_v4` (Bengali's is `stage3_bn_dcl`) +
`stage1_joint`. Instrument note: `pair_alignment.py` excludes
`end_boundary` and the cosine cancels the scalar `gate`, so it measures the
directional geometry of the text MLP only; Block B swaps whole branches.
Centered R@1 **and** centered margin are both reported (R@1 is near
saturation for id).

- **D-pair, exploratory**: primary transfer endpoint Δ_ground(s,t), with U
  reported alongside, against centered-margin alignment(s,t); source and
  target fixed effects give the within-target reading and permutations are
  blocked by target. Centered R@1 is a secondary predictor. This analysis is
  not G3 and cannot rescue it.
- **D-donor, frozen.** *Predictor*: **centered margin** is primary (centered
  R@1 is secondary). *Damage* of donor S = mean over T ∈ {jv, mn, ga, si}
  of [margin_stage1_S(S→T) − margin_stage3_S(S→T)], read from S's **own**
  stage-1 and stage-3 checkpoints, positive = deterioration. This produces
  one fixed, committed ranking before any confirmatory outcome is evaluated.
  For any target panel P, define donor effect α_S(P) by the additive model
  Δ_ground(s,t) = μ + α_s + β_t, least squares with sum-to-zero constraints.
  Each (s,t) cell is the item-micro Δ_ground estimate (subset-stratified for
  pooled Spanish); target-language units receive equal weight in the model.
  P_current has four targets and a 7 × 4 matrix; its Spearman is exploratory.
  P_confirm has the twelve frozen language units and a 7 × 12 matrix;
  α_conf = α(P_confirm) is the only confirmatory outcome. A source fixed
  effect and a per-source constant are collinear, so this is separate from
  D-pair and is the declared macro-over-target exception to general micro
  pooling.

  *G3 test*: Spearman(damage, α_conf) over the seven donors, using standard
  midranks for ties and exact permutation of the seven α labels (5,040),
  one-sided (more damage → lower α), p < 0.10. The operational selector is
  the parameter-free rule "least damage = best donor"; a damage tie is
  broken by NLLB code only for selection, not for Spearman. The selected
  donor is fixed before evaluation. In each paired cluster-bootstrap
  replicate, resample images jointly over all seven donors within each
  target/subset, refit α_conf, and compute max_s α_s − α_selected. G3 requires
  the 95th percentile of that max-regret distribution ≤ 1.0 point. It also
  requires LB95 of the selected donor's pooled Δ_ground > 0 and a utility
  guardrail UB95(max_s α_s^U − α_selected^U) ≤ δ_U, calculated analogously.
  Inference is conditional on these twelve fixed languages and seven trained
  checkpoints; it does not generalise to an arbitrary language population.
  `donor_matrix.py` implements none of this (it uses Δ_gray and retention,
  auto-discovers every `zs*` file and permutes two-sided);
  `analysis/block_d.py` and synthetic tests **must be in the freeze commit**.
- **Δ_ground does not exist for any donor yet**: `source_ablation.sh:108`
  produced correct + gray only. Block D needs the shuffled condition for
  the seven donors × four targets × three seeds = **84 CVQA evals (~7 h)**,
  plus correct + gray for de/pt/ko if job 20398782 did not deliver them.
  Budget added to the roadmap.
- **Audit before classifying prospectivity**: `sacct -j 20398782
  --format=JobID,Submit,Start,End,State`, its log, the cluster clone's
  `git log` **and reflog**, and the mtimes of any partial
  `outputs/zeroshot_*` files (the job can write predictions and expire
  before its own commit), because `source_ablation.sh:159` commits
  harvested results by itself; "not harvested" cannot be asserted from the
  laptop. Until the audit says otherwise the job is legacy / discovery.
  **Audit outcome, 2026-09-07** (`Approach2/audits/20398782.md`): the job
  completed all 96 files (correct + gray only), auto-committed on the cluster
  at 01:30 −04:00 and was pushed as `1aafc1a` before any freeze commit.
  **de/pt/ko are not prospective**; the seven-donor analysis on the current
  targets is exploratory in its entirety, and G3 rests on the confirmatory
  panel alone. **Audit complete (cluster appendix collected 2026-09-07)**:
  submitted 03:43 UTC, before the hypothesis commit; auto-committed 05:30
  UTC; rebased and pushed 06:22 UTC. Then, by timestamp: discovery donors = bn, id, ru, zh (transfer
  inspected before the donor-level hypothesis was recorded on 2026-09-06);
  prospective donors = de, pt, ko **only if** their transfer results were
  neither produced, committed nor read before the freeze commit; otherwise
  none of the seven is prospective and the confirmatory targets carry G3
  alone.
  jv/mn/ga/si are excluded as donors (self-cells are skipped,
  `source_ablation.sh:105`).
- **Confirmatory targets**: rule = every CVQA `Subset` whose language has
  an NLLB-200 tag, is not one of the eleven, has ≥ 150 valid items and at
  least four unique images (enough for three distinct derangements). The
  inventory aborts on duplicate question ids; each of the three maps must
  have no fixed points and a distinct hash within every subset. **The
  freeze commit must contain the verified list.** `Stage3/load_vqa_eval_data.py`
  cannot produce it (it only configures the project's own codes and rejects
  others, `:219`); `Approach2/inventory_cvqa.py` (exists as of 2026-09-07;
  runs from any machine with network through the datasets-server rows API,
  validating every tag against the NLLB tokenizer's own token list) emits `Subset → language → NLLB tag → valid items / images → target unit`.
  Target unit = one per language; country subsets of one language form
  **one** unit with subset as a bootstrap stratum. **Cap, deterministic**:
  the 12 languages with the most valid items, ties broken by NLLB code.
  **Inventory run 2026-09-07** (`Approach2/inventory_cvqa.py` through the
  datasets-server rows API, tags validated against the NLLB tokenizer;
  `audits/cvqa_inventory.json`, sha256 `599afbf39481bae4…`): 10,374 rows, 39
  subsets, 31 languages, 20 eligible (Breton has no NLLB-200 tag; the
  eleven are excluded), panel of 12 with **5,202 items**:

  | unit | NLLB | items | subsets |
  |---|---|---|---|
| Spanish | `spa_Latn` | 2058 | 7 |
| Urdu | `urd_Arab` | 436 | 2 |
| Bulgarian | `bul_Cyrl` | 371 | 1 |
| Malay | `zsm_Latn` | 315 | 1 |
| Romanian | `ron_Latn` | 302 | 1 |
| Norwegian | `nob_Latn` | 299 | 1 |
| Swahili | `swh_Latn` | 273 | 1 |
| Minangkabau | `min_Latn` | 251 | 1 |
| Kinyarwanda | `kin_Latn` | 235 | 1 |
| Amharic | `amh_Ethi` | 234 | 1 |
| Oromo | `gaz_Latn` | 214 | 1 |
| Tamil | `tam_Taml` | 214 | 1 |

  Over the cap, eligible: Filipino, Japanese, Marathi, Hindi, Sundanese,
  Telugu, Igbo, Egyptian Arabic (200–203 items each). Every subset has ≥ 87
  images. **Images**: only 20–85% of rows per subset carry an `Image Source`
  URL; the rest are embedded in the 4.9 GB parquet and must be extracted from
  a local copy before evaluation, which the timed pilot has to include.
  *Budget*: the pre-freeze
  pilot (job 20483784, 2026-09-08) measured 0.337 s/item + 19.5 s load per
  invocation, so one (donor, condition) pass over the 5,202-item panel costs
  0.55 GPU-h and donor confirmation is 7 donors × 5 conditions = **19.3
  GPU-h** (the earlier 5-min-per-eval placeholders gave 35 h and 51 h; both
  are superseded). Spanish alone is 40% of the panel. Under Option 1 this
  runs only if Block D's exploratory test is promising (defined under the
  Option 1 decision below) and budget remains at A+12. The confirmatory panel is the **only**
  prospective test of the donor predictor (see G3): the seven-donor Spearman
  on the current targets is exploratory because four donors' outcomes shaped
  the hypothesis, and a three-donor ranking has chance 1/6. Candidate subsets
  from the dataset card, read through a summarizer and therefore **to be
  verified at source, not trusted**: Amharic, Egyptian Arabic, Bulgarian,
  Filipino, Hindi, Igbo, Kinyarwanda, Malay, Minangkabau, Norwegian, Oromo,
  Romanian, Spanish (six country subsets), Sundanese, Swahili, Tamil,
  Telugu, Urdu. Donor predictions for the verified list are written and
  committed before any of them is evaluated. All ten local CVQA languages
  already have results and cannot serve.

#### Loss gate, operationalised at A+12 days

This date is an **operational allocation gate**. G4/G5 initially come from
the single-seed Block-C pilot and do not become paper-level training-recipe
claims unless their three-seed criteria later pass.

The **loss gate** is G0, G1, G2, G4 and G5, all of them. **G3 is not part of
it**: the donor predictor is a separate contribution, decided only on the
confirmatory panel, and its failure does not invalidate an intervention that
helps. "G1 holds" means the branch is shown to be used at inference (G1-I)
or, after an inconclusive G1-I, needed during training (G1-T); dispensable or
unresolved never passes. Proceed to the preservation-method stage only if
the five hold:

| # | condition | statistic | threshold |
|---|---|---|---|
| G0 | grounding exists where the mechanism is tested | Block A, P2, primary panel | LB95(Δ_ground(A1)) > 0 on CVQA pooled jv/mn/ga. If it fails, do not launch Blocks B–C, do not evaluate G1/G2/G4/G5, and use the descriptive paper. Block D may continue as its separate contribution, but G3 has its own confirmatory grounding requirement |
| G1 | branch is used in the path that justifies preservation | G1-I = Block A/P1; G1-T = P8 only if G1-I is inconclusive | G1-I *used* (A2 materially inferior on Δ_ground) → **pass**. G1-I *dispensable* (A2 NI on Δ_ground and U) → stop, skip C5/loss. G1-I *inconclusive* → retain that label and run three-seed C5; G1-T *needed* (C5 materially inferior on Δ_ground) → **pass for the training intervention only**; G1-T *dispensable* (C5 NI on both endpoints) or inconclusive → stop. Neither P8 outcome rewrites G1-I |
| G2 | the donor difference follows the text branch | Block B, D_T − D_V on Δ_ground | **LB95(D_T) > 0 and LB95(D_T − D_V) > 0** (one-sided lower bounds; "excludes 0" would also pass an all-negative interval) |
| G3 | *(separate contribution, not in the loss gate)* damage predicts donor grounding on the fixed confirmatory panel | Block D-donor **on the confirmatory panel only** | apply the exact frozen D-donor procedure above: one-sided exact Spearman p < 0.10, paired max-regret UB95 ≤ 1.0, selected-donor pooled Δ_ground LB95 > 0, and utility-regret UB95 ≤ δ_U. Failure is a null for this contribution only; the current-target analysis remains exploratory |
| G4 | freezing text helps transfer **and** utility is retained | Block C, P5, primary panel | LB95(Δ_ground(C2) − Δ_ground(C1)) > 0 **and true non-inferiority on utility, UB95(U(C1) − U(C2)) < δ_U**. Under equality the utility half has low power on CVQA and the gate may fail for that reason alone; then the paper says "no utility loss above 1 point was detected" and does not claim retention. "Not materially inferior" is not accepted here |
| G5 | source task retained | Block C | xGQA-bn U(C2) non-inferior to U(C1) at δ_U = 1.0 |

Passing authorises **only** a matched method-stage experiment; it does not
authorise comparing a replay-trained loss directly with no-replay C1/C2.
Train three paired seeds of **R0** (same corrected C1 recipe plus reasoning
replay, no preservation loss) and **R1** (identical to R0 plus the frozen
preservation loss). Initialisation, data order, replay examples, optimizer,
steps and validation split are identical within each seed. Existing v4 is
external and descriptive because it used the old dropout/split behavior.

The preservation-method family succeeds only if all of the following hold:

1. the loss itself improves grounding over its matched replay control:
   LB95(Δ_ground(R1) − Δ_ground(R0)) > 0 on the primary panel and again on
   the confirmatory panel, with U(R1) non-inferior to U(R0) on both;
2. R1 is non-inferior to the simple freeze C2 on **both** Δ_ground and U on
   both panels;
3. reasoning recovery is attributed to replay only if **R0 beats C1** on MGSM
   and MSVAMP (LB95 > 0 for each paired contrast; both arms trainable, replay
   the only difference, which is D6's original comparison). R0 versus C2 is
   **not** informative here: C2's text-only pathway is bit-identical to
   stage 1, so its MGSM/MSVAMP are 11.6 / 34.1 by construction and any arm
   with replay beats it trivially. The preservation loss retains the recovery
   only if R1 is truly non-inferior to R0 at δ_R = 1.0 point on each
   benchmark (n = 250 / 1,000: MGSM is expected to have low power at δ_R =
   1.0 under equality; `power_sim.py` must quantify it). If its NI bound does not pass, the criterion fails and
   reasoning retention is **inconclusive**; absence of detected material harm
   is not reported as retention. v4 is context, not the matched control.

All bounds follow the three-seed conditional rule above. C1 is evaluated on
the confirmatory panel as the original-training reference, but R1 − C1 is
secondary because it mixes replay and the loss. Failure against R0 means the
loss has no demonstrated effect; failure against C2 means C2 remains the
method. Passing does **not** change "investigate whether" to "show that"
until the three-seed and confirmatory criteria are complete.

If the chain fails, the paper is: the 95.7% system result, source
dependence as exploratory, negative controls, no consolidated causal
explanation. No correlation is added to rescue the mechanism.

#### Compute ledger and minimum viable path (estimates, 2026-09-07)

All figures use S1's own unit costs on one H100: xGQA eval ≈ 40 min, CVQA
eval ≈ 5 min, one stage-3 training run ≈ 10 h, one pair-alignment job ≈ 3 h.
They are to be replaced by the timed pilot the roadmap requires; the ranking
of the rows will not change. **Measured 2026-09-08 (job 20483784, see the
pre-freeze note under Data construction):** a CVQA invocation costs 0.337
s/item + 19.5 s load, i.e. 2.8 min for an average panel unit of 433 items,
plus ≈10 min cold load once per allocation. The confirmatory-panel row and
the totals below use that measurement; the other rows keep their placeholders.

| stage | content | GPU-h |
|---|---|---|
| Block A | 60 xGQA + 96 CVQA evals (4 arms × 4 languages × 6, as specified in Block A) | 48 |
| Block B | 360 CVQA + 16 xGQA evals | 41 |
| Block D | 84 shuffled CVQA evals + 23 alignment scorings (11 stage 1 + 11 stage 3 + joint) | 10 |
| Block C pilot | C1–C3 training/evals plus C4 reuse and its 3 missing xGQA shuffles | 50 |
| C5 × 3 seeds, if G1-I is inconclusive | 3 × (10 + 6) | 48 |
| `bn_v4` / `id_v4` extra seeds | 4 × (10 + 3) | 52 |
| C1/C2 three-seed replication | 4 × (10 + 6) | 64 |
| R0/R1 × 3 seeds | 6 × (10 + 8) | 108 |
| confirmatory panel | 1,140 invocations (measured 09-08; was 95 at 5 min/eval); Option 1's 420 donor-confirmation calls alone = 19 | 52 |
| **full method path**, without optional checkpoint-stability seeds | | **≈ 373–421** |
| full path plus `bn_v4` / `id_v4` stability seeds | | **≈ 425–473** |
| **minimum scientific path**: A, B, D, C pilot | | **≈ 149** |
| minimum plus optional checkpoint-stability seeds | | **≈ 201** |

Window: 2026-09-08 to 10-06 is 28 days, i.e. 672 h of a single GPU with zero
queue time; the project's own constraints are minimal concurrency and 12 h
chained jobs, so realistic throughput in that window is on the order of
300–400 GPU-h. The implementation prerequisites (evaluator flags with a
prompt-only path, branch loading, `eval_matrix.py` and its tests, the shuffle
generator, manifests, the submit guard, C5 plumbing, the Block C fixes,
`inventory_cvqa.py`, `power_sim.py`, `block_d.py`) are about one week of
work, so Block A cannot start before roughly 09-15; the former fixed 09-20
gate becomes A+12, roughly 09-27 at the earliest, and the R0/R1 seeds plus the confirmatory
intervention evals (≈ 200 h) would have to run between 09-28 and 10-06.

**Consequence, stated before any result exists**: the full path does not fit
before 2026-10-12 under these constraints.

**Decision, 2026-09-07: Option 1.** Taken by Santiago after the reviewing
agents independently recommended it. What runs before the deadline: Blocks
A, B and D (D's 84 shuffled donor evals included, its seven-donor analysis
exploratory), the Block C single-seed pilot, and, only if capacity remains
after those, the extra seeds of `bn_v4` and `id_v4` (checkpoint-stability
work, never a prerequisite for any gate). What is declared **future work**
now, not after a result: R0/R1, the preservation loss and its confirmatory
intervention evals, the three-seed replication of C1/C2/C5.
**Option 1 override for C5 / G1-T**: if G1-I is inconclusive, C5 runs as a
single-seed pilot arm (its cost is in the C-pilot row), but the three paired
seeds that P8 requires to decide G1-T are future work; G1-T is therefore
**undecidable under Option 1**, G1 is reported as inconclusive, and the loss
gate cannot pass through the G1-T route. The confirmatory **donor** panel
runs only if Block D's exploratory test is promising and budget remains at
A+12. **"Promising" is pre-declared as**: the exploratory D-donor analysis
on P_current (7 × 4, `block_d.py`, the identical procedure and thresholds,
including the four G3 conditions with their bootstrap) returns a *defined*
one-sided exact p < 0.10 **and** the least-damage donor's exploratory
Δ_ground regret point estimate ≤ 1.0. If either fails, or the correlation is
undefined, the panel is not launched and G3 is reported as not tested;
nothing about P_current's outcome is allowed to alter the confirmatory
procedure itself.
The paper's method section is therefore the functional decomposition (Block
B) with the freeze-text pilot reported as exploratory; C2 is discussed as the
candidate method, never claimed. Every criterion in this entry stays as
written; what is not run is reported as not run. Recorded before the freeze
commit, as required:

- *Option 1, pre-declared scope*: the paper is the minimum scientific path.
  The 52 h of checkpoint-stability seeds run only if capacity remains. Block C is a
  single-seed pilot reported as exploratory; C2 is discussed as the candidate
  method, not claimed; R0/R1 and the confirmatory intervention evals are
  future work. The confirmatory **donor** evals (420, 19.3 GPU-h measured) run only if
  Block D's exploratory test is promising, as defined above, and budget
  remains on 09-27.
- *Option 2, full path*: requires either a second concurrent GPU through the
  post-implementation window **or** an extension beyond 10-12, subject to the
  timed pilot and queue. The full path is not reachable on one GPU by the
  current deadline; this does not make the minimum path unreachable.

Gate dates are re-stated relative to Block A's start (A+0): B and D at A+3
days, C pilot at A+7, loss gate at A+12. Whichever option is taken, the
v2.1.3 criteria stay as written; only what is *run* before the deadline
changes, and what is not run is reported as not run.

#### Roadmap

- Week of 09-08, before freeze: **done on 09-07**: the complete 20398782
  audit record (laptop and cluster-side evidence), `inventory_cvqa.py` and its inventory,
  `power_sim.py` and its output, `block_d.py` with synthetic tests, the
  Option 1 decision. `build_cvqa_s1.py` and
  `job-scripts/cvqa_s1_prefreeze.sh` implement the remaining two checks in
  one fail-closed 3 h job: native-query reconstruction is compared by id and
  canonical query hash against Bengali's current cluster JSONL, then the job
  extracts Spanish's embedded parquet images (the cold extraction is what is
  timed there) and times two correct-image evaluations of **Japanese**, a
  non-panel unit (full run and a `--limit` run, so per-item cost and
  model-load overhead are separated). **The timing unit is never a panel
  unit**: evaluating a donor on Spanish before the damage ranking is committed
  would burn the bn × Spanish cell of the prospective G3 test, and the
  builder's `attach-pilot` refuses any panel unit. Synthetic builder tests are in
  `analysis/test_cvqa_s1_builder.py`. **Done on 09-08**: job 20483784
  completed both checks (third attempt; see the data-construction note below
  for the two earlier failures) and its `audits/cvqa_s1_prefreeze.json` is
  committed as `d3bfc4a`. **Still open: commit "docs: freeze S1 v2.1.3
  experimental specification" before any new S1 `sbatch`.**
- After that freeze: implement evaluator flags, shuffle-map generator,
  `eval_matrix.py`, its tests, manifests and launcher submit guard; generate
  and verify map hashes; submit Block A. If G0 passes, submit Blocks B and D
  (including the 84 shuffled donor evals); otherwise do not launch B–C, while
  D may proceed independently under its own confirmatory grounding guard.
- A+7: Block C pilot (C1–C3, C5 single-seed only if G1-I is inconclusive;
  G1-T stays undecidable under Option 1, see the decision above); extra
  `bn_v4` / `id_v4` seeds are checkpoint-stability work, run only if capacity
  remains, not a prerequisite for the gate.
- A+12: loss gate (G0, G1, G2, G4, G5). G3 cannot be decided here; it waits
  for the confirmatory panel and does not block R0/R1.
- After A+12: under Option 1, write the minimum-path paper and run only the
  420 donor-confirmation invocations if the frozen contingency is met. Under
  Option 2, replicate C1/C2, train matched R0/R1, and run the full 1,140-call
  confirmatory panel. Lock the R1 recipe before either R0/R1 result is read.
  The loss enters the submission only if every frozen criterion finishes
  before the chosen deadline; otherwise it remains future work.
- In parallel, Approach 1 (Maryam): blind arms; bn → de/ru/zh zero-shot
  with her checkpoint; replay in her stage 3.
- Out of scope before 2026-10-12: coupled-architecture baseline
  (limitation); backbone expansion (sw/th); X3/D12 beyond exploratory.
  Also out of scope, carried over from the 2026-08-26 improvement queue
  (its items 1–3 became D9, D9b and D11): LLaVA sample 100k → 300k;
  culturally diverse stage-2 imagery (a hypothesis the CVQA − xGQA gap
  cannot test); Honeybee C-Abstractor for spatial; existence-QA for yes/no;
  an LwF-KL do-no-harm loss; a gate ramp-up schedule for D7's frontier.

#### Review corrections, 2026-09-08 (pre-freeze; accepted by Santiago the same day)

An independent review (`audits/review_2026-09-08.md`) reproduced E3 and X1
and found that two pre-freeze artifacts did not implement what this entry
promises. Corrections, all verified by synthetic tests that encode the
failure they fix:

- **`analysis/block_d.py`, rewritten (schema 2).** (i) The bootstrap drew
  images independently per donor because the RNG key contained the donor;
  seven identical donors gave regret 0 with UB95 = 25 points. Now one image
  draw per (target, subset) stratum is shared by every donor; identical
  donors give a regret distribution that is exactly 0. (ii) A constant
  damage or α vector made Spearman NaN, every permutation comparison false,
  and p = 0: a degenerate case became significant evidence. Now the
  correlation is reported as undefined, p is null and the verdict is
  `undefined`, never a pass. (iii) The verdict had three conditions; G3 has
  four. The utility regret UB95(max_s α^U_s − α^U_selected) ≤ δ_U is
  implemented from a second per-item endpoint, and the selected donor's
  pooled Δ_ground is item-micro over all targets (α stays macro over
  targets, the declared exception). (iv) The input carries subset, image
  and question ids and every donor must present the identical item universe,
  otherwise the analysis aborts; non-finite values abort. The production
  adapter from `eval_*` files remains post-freeze work: no evaluator
  produces the shuffled condition yet.
- **`analysis/power_sim.py`, xGQA pairing.** bn/de/ko are translations of
  the same questions on the same 398 images, and the pooling rule above
  requires one cluster resample applied jointly to all translations. The
  simulation had 1,194 independent (language, image) clusters for both the
  sign-flip perturbation and the bootstrap. Now one stratum of 398 shared
  image clusters; the artifact is regenerated (numbers above), the sign
  convention is explicit in the code, the artifact and this entry (see
  "Non-inferiority, three regions"), and the G3 grid is labelled as the
  correlation criterion only.
- **Specification reconciled** (this entry): Block A's ledger row now
  carries the 96 CVQA evals Block A specifies; the 35 h / 51 h donor
  estimates are superseded by the measured 19.3 GPU-h; Option 1 states the
  C5 / G1-T override, makes the `bn_v4` / `id_v4` seeds conditional on
  capacity everywhere, and pre-declares what "promising" means for the
  optional confirmatory donor launch. `README.md` (root and Approach 2)
  point to S1 and no longer propose LoRA.
- **Not changed, deliberately**: the scientific question, the architecture,
  Option 1, every threshold and margin. The review's remaining findings
  (evaluator flags, strict branch loading, `eval_matrix.py`, manifests,
  submit guard, the stage-3 completion marker and exact resume) block the
  corresponding launches, not the freeze; they are listed below.
- **Still missing for reproducibility**: a pinned environment capture of the
  validated cluster venv (`pip freeze`) with model and tokenizer revisions.
  To be added from a Rorqual login node.

#### Post-freeze implementation prerequisites (none exist yet)

- **Data construction, fail-closed.** The active `Stage3/load_vqa_eval_data.py`
  cannot build S1's panels: it configures only bn for xGQA and id/jv for CVQA
  (`:62–73`), it prefers CVQA's `Translated Question`, which is the **English**
  question, over the native `Question` (`:259`), and it drops `Subset` and the
  image id (`:265`). The existing CVQA result files carry native queries, so
  they came from Maryam's loader, not from this one. The S1 builder must emit
  `id`, `image_id` (the `<image>` prefix of `ID`), `subset`, `language`,
  `nllb_lang_tag`, `query` = native `Question`, `english_query` =
  `Translated Question`, `choices` = `Translated Options`, `answer_index`, and
  abort on any row whose image cannot be obtained (`Image Source` is a URL for
  external images and the literal `Self-open` for embedded ones, which need
  the parquet). Before the freeze, rebuild one existing panel and hash its
  `query` column against the file on the cluster; a mismatch blocks the freeze.
  `Approach2/build_cvqa_s1.py` now implements this schema directly from local
  parquet, never follows `Image Source`, verifies the inventory's item/image
  counts, and writes both canonical image-id files and question-id hardlinks
  for the legacy evaluator. `job-scripts/cvqa_s1_prefreeze.sh` runs the
  Bengali hash audit and cold Spanish extraction/pilot together. The code
  exists; its cluster report is not evidence until that job completes.
  **First run, job 20441017 (2026-09-07, HEAD `18b5536`): audit FAILED,
  freeze still blocked.** Bengali rebuilt from the parquet matched the
  cluster `cvqa/bn.jsonl` on all 286 ids (identical id-universe hash) and
  the existing queries are native Bengali, so the provenance claim above
  holds. The 6 mismatched items differed only in leading/trailing
  whitespace: the existing file keeps CVQA's raw `Question`, the builder
  applied `.strip()`. Decision: the builder now emits `query` and
  `english_query` verbatim (emptiness is still checked on the stripped
  value), because the prompts of every existing CVQA run contain that
  whitespace and new units must be built the same way; the audit itself
  stays byte-exact. Spanish (2058 items, 1155 images) and Japanese (203,
  94) extracted in under 4 min before the gate. The next submission runs
  from a new commit, so it starts a fresh scratch directory and the Spanish
  cold-extraction timing is unaffected.
  **Second run, job 20443726 (2026-09-07, HEAD `ea3b4e3`): query audit
  PASSED** (Bengali canonical query sha256 `e7342734…a086c`, identical to the
  cluster file), Spanish and Japanese rebuilt again in under 5 min, and both
  Japanese evaluations with `stage3_bn_dcl` completed (correct image: 57/203
  = 0.281; `--limit 40`: 12/40 = 0.300). **The job still exited 1**, at
  `attach-pilot`: the two-point subtraction gave 2.81 s/item and a load cost
  of −70 s. Cause, from the evaluator's own timestamps: the full run loaded
  the weights cold from Lustre (356 s from data load to "Loaded mapping"),
  the `--limit` run loaded them from the page cache (12 s); inference itself
  was 0.37 s/item in both runs (75 s/203 and 15 s/40). The two-point method
  assumes both runs pay the same load cost, and the first run in an
  allocation never does. Decision: the launcher now runs one untimed
  `--limit` warm-up before the timed pair, so both timed runs load from the
  cache; its wall time minus the per-item cost is recorded as
  `pilot.warmup_run.cold_load_seconds`, the first-load overhead each S1
  allocation pays once. It is recorded, not scaled into the GPU-hour
  estimate, because the number of allocations is a scheduling choice.
  `attach-pilot` refuses a warm-up that loaded faster than the timed runs.
  Expected from the next run: ≈0.37 s/item, warm load ≈12 s, cold load
  ≈350 s.
  **Third run, job 20483784 (2026-09-08, HEAD `4049c83`): COMPLETED, both
  checks pass; report committed as `d3bfc4a`.** Query audit PASS (0 missing,
  0 extra, 0 mismatched of 286). Cold Spanish build 194 s (35 s parquet
  hashing, 158 s scan/extract/write; 1,249 canonical images, 2,261 question
  links). Japanese, `stage3_bn_dcl`, correct image: 57/203 = 0.281 (full) and
  12/40 = 0.300 (`--limit`), same predictions as job 20443726. Measured
  costs, page cache warm: **0.337 s/item, 19.5 s model load per
  invocation**; cold first load 612 s (626 s warm-up minus 40 items), larger
  than the 356 s seen on 20443726, so the cold load is Lustre-bound and
  varies by node; budget ≈10 min per allocation. Scaled to the 12-unit,
  5,202-item panel: 1,989 s ≈ 0.55 GPU-h per (donor, condition) panel pass;
  **420 donor-confirmation invocations (Option 1) = 19.3 GPU-h**; the full
  1,140-call panel (Option 2) = 1,140 × 165.6 s ≈ 52 GPU-h. Both are about
  55% of the ledger's 5-min-per-eval placeholders (35 h and 95 h); the ledger
  row is updated below. Pre-freeze evidence is complete.
- **Evaluators abort on a missing image** instead of skipping it
  (`evaluate_vqa.py:174`, `evaluate_cvqa.py:140` skip today); incompatible flag
  combinations are rejected; NLLB and SigLIP2 are loaded only when their branch
  is used.
- **Block C launcher**: a dedicated script, not `train_stage3.sh` (one epoch,
  seed 42, no `--vis-layers` today); S1 needs two epochs, seed 13,
  `"9,18,-1"`, a dedicated deterministic sampler whose order hash goes into
  the manifest and survives a resumed job.

- Evaluators: `--prompt-mode {question,instruction}`, `--no-text-branch`,
  `--shuffle-map`, `--no-image`. **`--no-image` with `--no-text-branch` (A2/A4
  no-image cells) needs a prompt-only path**: `_build_prefix_raw` raises when
  neither `input_ids_mt` nor `pixel_values` is given (`model.py:347`).
- Branch loading `--txt-ckpt` / `--vis-ckpt`, explicit `gate = 1.0` for
  pre-gate checkpoints, strict keys otherwise; `eval_matrix.py` with its four
  guarantees as tests.
- C5: `use_text_branch=False` through `train_stage3_vqa.py`, batches that do
  not tokenise NLLB, and load / freeze / gate paths that tolerate a missing
  `mapping_txt`.
- Block C: frozen towers to `eval()` after `model.train()`; validation split
  by `vg_image_id`; matched R0/R1 replay arms with a frozen loss recipe.
- The shuffle-map generator under `Approach2/shuffle/`, launcher submit
  guard and manifests.
- `analysis/block_a.py`: P1/P2, G0/G1-I, U and Δ_ground from correct + three
  shuffles, validation of ids, manifests and map hashes across conditions,
  shuffles averaged within item, paired image-cluster bootstrap stratified by
  target, three regions, with invariance and fail-closed tests. **Must exist
  before Block A is submitted**; without it Block A yields predictions but
  no reproducible decision.
- Pre-freeze analysis artifacts that now exist: `Approach2/inventory_cvqa.py`
  (+ `audits/cvqa_inventory.json` and its sha256), `analysis/power_sim.py`
  (+ `audits/power_sim.json`), `analysis/block_d.py` (+ `test_block_d.py`).

#### Shuffle maps and git

`evaluation/` is gitignored (`.gitignore:34`), so the maps themselves are
not versioned. What is versioned, under `Approach2/shuffle/`: the
deterministic generator, the seeds, the sha256 of each panel's id universe
and the sha256 of every generated map. A launcher **must** regenerate the
maps, check the hashes, and abort on mismatch. None of `Approach2/shuffle/`,
the guards or the manifests exists yet; they are implementation work, not
verified properties.

#### Provenance

Every launcher **must** write a JSON manifest next to its outputs: experiment id,
hypothesis, estimand, prediction, source/targets, seed, **spec SHA** (the
S1-freeze commit), **code SHA**, dirty flag, full arguments, checkpoint
paths and sha256, data and split hashes, shuffle-map hashes,
`vis_layers`, decoding settings, SLURM job id. `eval_*.summary.json`
carries the same fields. Recommended commit order: (1) the four documents;
the five analysis files already present (`_boot.py`,
`e3_noninferiority.py`, `x1_did.py`, `test_invariance.py`,
`test_fail_closed.py`); the required pre-freeze `power_sim.py`, `block_d.py`
and their tests; `inventory_cvqa.py`, its machine-readable output/hash; and
the versioned 20398782 audit record, as "docs: freeze S1 v2.1.3 experimental
specification"; (2) implementation, tests and launchers. The freeze commit
does not exist until every item in (1) exists and agrees with this entry.

---

### Implementation record — 2026-09-09 (after S1 freeze; no protocol amendment)

Spec SHA remains `3b4faff4d673fad94cd3115b3f14212eeca9c12e`. The frozen S1
entry above is unchanged. The post-freeze evaluator controls, strict branch
loader, deterministic shuffle generator/registries, shared matrix runner,
submission/runtime provenance guards, and `analysis/block_a.py` now exist.
Stage 3 has optimizer-boundary snapshots, deterministic schedules, a distinct
completion marker and the corrected S1 tower/split/C5 paths. Operational
commands and the scope of verification are in `S1_IMPLEMENTATION.md`.

**Measured effect:** software verification only. The synthetic A plan has
156 cells and B has 376; per-item hash/condition failures abort. Tiny CPU
models reproduce the frozen full-prefix forward/generation path and the
production stage-3 loop produces identical mapping weights after interrupted
and uninterrupted training. These tests do not establish parity for the
real 9B checkpoints, GPU determinism or task accuracy. No S1 GPU job was
submitted and no hypothesis verdict changes. Santiago will capture the
Rorqual environment from his authenticated cluster session.

### Block A result — 2026-09-11 (job 20674060, spec SHA `3b4faff`)

156 cells, 27 h 53 min on one H100, report `audits/s1_A_analysis.json`
(committed `345ad4d`). Every gate applied exactly as frozen; nothing below
was chosen after seeing a number.

**Pipeline validation.** A1 on xGQA-bn returns utility **47.66**, identical
to the historical `eval_xgqa_bn_dcl` accuracy for the same checkpoint. The
rewritten S1 evaluator therefore agrees with the pre-S1 one on a real panel.

**G0 passes.** A1 Δ_ground on the primary CVQA panel jv/mn/ga is **+3.89
[+2.24, +5.64]**, LB5 > 0, so Blocks B and C are authorised. On xGQA it is
+19.01 [+18.00, +20.00]. This closes the caveat E2 and E3 have carried since
09-07: the visual contribution is instance-specific, not only "an image
beats a gray canvas". Per unit it is uneven: ga +8.69 [+5.88, +11.49], jv
+4.15 [+0.67, +7.78], **mn −1.39 [−4.01, +1.23]** and si (secondary) +17.04.
Mongolian shows no instance-specific grounding at all, which is evidence on
E4 and a limitation the paper must state: the pooled pass is carried by ga
and jv.

**G1-I inconclusive, and the reason matters.** A2 removes the text branch and
leaves the question in Gemma's own prompt. On xGQA, Δ_ground is **−0.22
[−0.48, +0.04], non-inferior** at δ=1 with 12,578 items per language, and
utility is −0.82 [−1.09, −0.55], which misses non-inferiority by **0.09 of a
point**. On CVQA pooled, +0.14 [−1.10, +1.44] and −0.11 [−1.29, +1.10], both
inconclusive as `power_sim.py` predicted for this panel (inconclusive with
probability 0.79–0.88 across the whole grid). The frozen rule requires both
endpoints non-inferior to call the branch dispensable, so the verdict is
**inconclusive**, recorded as such. What the numbers bound, separately from
the gate: the text bridge's entire contribution at inference is under one
point on either endpoint. A4, the English question straight into the prompt
with no bridge, scores **+36.90** utility on CVQA against A1's +35.72.

**A3: the bridge does not carry the question.** Removing the question from
the prompt and leaving only NLLB to carry it costs xGQA utility 47.66 →
**11.06** and Δ_ground 19.01 → **2.08**, both materially inferior; CVQA
utility −4.39 [−6.31, −2.35]. So the bridge is neither necessary nor
sufficient at inference: the question reaches the model as prompt tokens.

**What this does and does not decide.** It is an inference verdict on a
checkpoint *trained* with the bridge. DESIGN has separated these since v2.1.2
(G1-I versus G1-T) precisely so this reading is available: A cannot say the
bridge was unnecessary during training. That is Block C, and **C5, the arm
trained with no text branch at all, is now the most informative run in the
plan**: C5 ≈ C1 would mean the bridge is idle in training too; C5 < C1 would
mean it shapes training while remaining removable at inference. Under Option
1 the three paired seeds P8 needs stay future work, so G1-T remains
undecidable and C5 runs as a single-seed pilot arm, exactly as the Option 1
override says.

**Consequence for Block B, recorded before B runs.** B asks whether the donor
difference *follows* the text branch, with LB95(D_T) > 0 required. A has
bounded the branch's whole inference contribution on CVQA at roughly zero, so
a detectably positive D_T is now unlikely; substitution is not removal, so it
is not impossible. No criterion, margin or cell is changed. What changes is
**execution order only**: `s1_plan.py` now emits the eight P3/P4 cells on
jv/mn/ga first, so the ~4 h that can falsify the main hypothesis run before
the remaining ~19 h of factorial and controls. Cheapest falsifier first; the
full grid still runs.

**Not restated.** The question in `SCIENCE.md` §2 stands. A bounds one
channel; it does not answer whether the transfer variation comes from
source-conditioned connector co-adaptation.

### Environment change and the parity gate — 2026-09-11 (job 20919626)

Block B's first allocation aborted after nine minutes on its first parity
cell, `s1_B_cvqa_jv_T3_id__V3_id_correct`, item `5865939224274762645_2`.

**What the gate proved, and what it did not.** `query`, `choices` and
`answer_index` were identical to the historical `eval_cvqa_jv_zsid.jsonl`, so
the CVQA panels rebuilt by `build_cvqa_s1.py` reproduce the files the legacy
runs used, for Javanese as well as the Bengali unit the pre-freeze audit
checked. What differed were the choice log-likelihoods: −14.156, −12.585,
−12.452, −21.719 became −13.599, −12.275, −12.395, −21.756, shifts of 0.037
to 0.557 nats. The reference's top two choices were 0.133 apart, so the argmax
flipped.

**Corrected on 2026-09-12: the cause stated in the next paragraph is wrong.** The drift comes from the CVQA image files, not from transformers; the evidence is in the entry "Block B result, and the corrected cause of the CVQA parity drift". The original text is kept below as it was written.

**Cause.** The cluster venv now carries transformers 5.13.1; the reference
runs were produced under 4.x. Gemma 2 applies attention-logit soft-capping,
whose implementation differs across versions and attention backends. This is
consistent with the rest of Block A: xGQA reproduced the historical
`eval_xgqa_bn_dcl` accuracy exactly (47.66), because greedy decoding is
robust, while an argmax over four nearly tied log-likelihoods is not. In the
reference cells 4% of items have their top two choices within 0.1 nat and
10% within 0.2; resampling them with shifts of the observed size flips 4 to 9%
of predictions.

**Decision.** Exact per-item parity is not satisfiable across that boundary,
and dropping the gate would lose a real regression guard, so
`compare_predictions` is recalibrated rather than removed. Inputs stay
absolutely strict: the item universe, `query`, `choices` and `answer_index`
must be identical, which is what catches a wrong checkpoint, panel, prompt or
image. Open-ended cells still demand exact prediction equality. For choice
cells three guards replace exact equality: the 99th percentile of the per-item
score shift, measured over items that did **not** flip, must stay under 2.0
nats; disagreements must stay under 25% of the panel, against the 50 to 75%
a wrong checkpoint would give on four choices; and no disagreement may sit on
an item whose reference top-2 gap exceeds twice the largest shift observed on
an item that agreed. The drift is estimated on agreeing items on purpose: over
all items a broken pipeline would inflate the estimate until it excused its
own flips. Each cell prints its disagreement count, drift and both accuracies.

**Consequence for the record, and it is not small.** Numbers produced under
4.x and under 5.13.1 are not interchangeable on CVQA multiple choice. Every
S1 block computes all of its own cells in one environment, so its contrasts
are paired and unaffected. But **no contrast may mix a legacy CVQA number
with a new one**, and the legacy figures in this log (E3, X1, the D series)
stay valid only as the internally consistent set they were. The paper reports
the environment with the results.

**Not changed**: no gate, margin, endpoint or cell. `analysis/block_a.py` is
untouched and Block A's report stands, since all 156 of its cells ran in the
same environment.

### Block D implementation — 2026-09-11 (no protocol amendment)

The frozen Block D-donor procedure had an analysis (`analysis/block_d.py`) and
no way to feed it. That path now exists, in three pieces, and nothing in the
frozen text changed.

- **`s1_plan.py --block D`** emits the grid: seven donors, each a whole stage-3
  checkpoint (bn is `stage3_bn_dcl`, the rest are v4), on the four current
  transfer targets, correct plus the three seeded shuffles. **112 cells,
  about four hours.** The grey canvas is absent on purpose: D's endpoint is
  Δ_ground and Δ_gray is a different quantity. The historical correct-image
  files are not reused either, although they exist for exactly these donors and
  targets: they predate the move to transformers 5.x, so pairing an old correct
  with a new shuffled would not be a paired difference (see the entry above).
- **`analysis/block_d_input.py`** joins the matrix to the predictor. It
  authenticates every cell through `block_a.load_cells`, now shared, then emits
  per item `ground` = correct − mean of the three shuffles and `utility` =
  correct, keyed by subset and image so the bootstrap can resample images
  jointly across donors. Damage comes from each donor's OWN stage-1 and stage-3
  pair-alignment files, as the spec requires, and the adapter aborts with the
  exact `CKPTS=` line to run when one is missing rather than treating an absent
  margin as zero. Tests in `analysis/test_block_d_input.py`, including that its
  output is accepted by `block_d.analyse`.
- **Still to run before the plan is built**: eleven `pair_alignment.sh`
  scorings, `stage1_{id,ru,zh,de,pt,ko}` and `stage3_{ru,zh,de,pt,ko}_v4`. Only
  four of the fourteen checkpoints are scored today. **The scorings are
  committed before the D plan is built**, which is what fixes the donor ranking
  ahead of any outcome.

`pair_alignment.sh` and `evaluate_all.sh` no longer commit their harvest by
themselves, for the reason given under the environment entry: a harvest that
moves HEAD kills a queued S1 allocation. And S1 allocations now run from a
detached worktree of their own commit, so pulling in the main clone is safe.

### Block B analysis, one pre-declared reading, and the D13 and D12 runs — 2026-09-12

**Recorded before `analysis/block_b.py` is run on Block B's data.** B's 376
cells finished in job 20925480 (16 h 10 min, exit 0). Their outputs exist only
on the cluster; no contrast has been computed or looked at.

**Block B analysis.** `analysis/block_b.py` implements P3, P4 and G2 as frozen.
Each contrast is a fixed linear combination of cell endpoints taken item by
item on identical items, pooled micro over jv/mn/ga, with the CI from the
paired image-cluster bootstrap stratified by target and subset, 4,000
resamples; Δ_ground per item is correct minus the mean of the three shuffles.
It fails closed on an incomplete 376-cell grid, a checkpoint that is not the
arm's lineage, a text-branch flag that does not match the arm, and unpaired or
differing items. `analysis/test_block_b.py` fixes every contrast's arithmetic
in closed form, including a null factorial that must return exactly zero.

**Sign, clarified and not amended.** The non-inferiority paragraph says P1–P8
are written reference − candidate and are the negation of what is computed.
That sentence governs contrasts judged against the δ margin. P3 and P4 have no
margin: their formulas state their direction (Indonesian lineage minus Bengali
lineage; matched minus crossed pairs) and G2's own gate row fixes the sign as
LB95(D_T) > 0. `block_b.py` reports them exactly as written. Reading the
negation into them would invert G2 against its own row.

**One exploratory reading, declared now.** Block A bounded the text branch's
inference contribution near zero (09-11), which makes "the donor difference
follows the vision branch" the likelier outcome. No frozen criterion names
that reading; G2 defines only the text one. It is therefore declared here,
before the analysis runs, as an **exploratory** reading symmetric to G2 and
not as a gate: **LB95(D_V) > 0 and UB95(D_T − D_V) < 0**, on Δ_ground, primary
panel. It cannot pass or fail the loss gate and cannot rescue G2; if it holds
it is reported as a localisation observation from recombined checkpoints,
functional and not causal, as Block B's labels already say. The statement on
09-11 that such an outcome would be "a clean positive result" was made without
a criterion and is withdrawn in that form.

**D13, MetaMathQA replay: measured, not attributable.** Job 20925481,
`stage3_bn_mm30000` against the v4 reference `stage3_bn_dcl`, identical items:

| benchmark | v4 | mm30000 | lost / gained | exact McNemar |
|---|---|---|---|---|
| MGSM (n=250) | 62.00 | 35.20 | 76 / 9 | p = 2.4e-14 |
| MSVAMP (n=1000) | 64.50 | 50.70 | 193 / 55 | p = 3.7e-19 |
| xGQA full (n=12,578) | 47.66 | 47.54 | 875 / 859 | p = 0.72 |
| xGQA blind | 30.83 | 30.10 | | |

An answer-format artifact was checked and ruled out: `extract_math_answer`
accepts MetaMathQA's "The answer is:" form, and the lost items extract cleanly
and are wrong on the arithmetic. **The run was not a single variable**,
contrary to its launcher header: besides the replay pool, the stage-3 trainer
was rewritten on 09-09 (optimizer-boundary snapshots, deterministic replay
schedule) and the environment moved to transformers 5.13.1, whereas
`stage3_bn_dcl` was trained and evaluated before both. The drop cannot be
attributed to MetaMathQA until the GSM8K replay is reproduced with the current
trainer and environment. The measured statement is only that this run, as a
whole, lost about 27 MGSM and 14 MSVAMP points and left xGQA unchanged. MSVAMP
shares no source with GSM8K, so a loss of MGSM train-test overlap alone would
not explain the MSVAMP drop either.

**D12, pooling: training finished, and its comparison is confounded the same
way.** `launch_joint.sh` with `LANGS="jv mn ga de ru zh"`: job 20937497 trained
all six in 22 h 25 min and job 20937498 only verified completion (58 s);
`train_stage3_all.sh` exits non-zero on any failed language and both exited 0.
The `vj` arm was trained with the rewritten trainer under transformers 5.x.
The independent arm, the v4 checkpoints, was trained and evaluated before
both. **So `gap_report.py v4 vj` is not a single variable**, and on CVQA it
would also pair multiple-choice scores from two environments, which the 09-11
entry forbids. Recorded now so the pooling result is never read without it.
The evaluation half is removable by re-evaluating the six v4 checkpoints in
the current environment; the training half is removable only by retraining
the independent arm with the current trainer, about as long as the vj run.
The registered prediction in D12 and X3 stands as written; what changes is
that no verdict is drawn from a mixed-environment comparison.

**Evaluation half of the D12 confound: how it is removed.** `evaluate_all.sh`
gained `EVAL_TAG`. With `EVAL_TAG=tf5`, both arms are evaluated in the current
environment into tagged subdirectories and harvested as
`eval_<bench>_<L>[_BLIND]_<round>_tf5`, so the versioned 4.x-era v4 files are
never overwritten and a mixed read is impossible by name: the pooling
comparison is `gap_report.py v4_tf5 vj_tf5`, and the untagged `vj` files never
exist. Same six languages, same benchmarks, same launcher for both arms. The
training half of the confound (old trainer for v4, rewritten trainer for vj)
is not removed by this and stays stated with any pooling result.

### D13 and D12 controls, recorded before launch — 2026-09-12

Decided by Santiago the same day: reproduce the GSM8K replay in the current
environment, and retrain the independent arm of the pooling comparison with
the current trainer. Both are launched only after this entry is pushed.

**Replay volume, a correction to the D13 record.** The stage-3 trainer caps
every replay file at `--replay-max-rows-per-file`, default 10,000, a cap that
entered in `4beae75` on 2026-08-24, before D11 trained `stage3_bn_dcl`. So the
run tagged `mm30000` trained on a seeded 10,000-row sample of its 30,000
MetaMathQA rows, against GSM8K's 7,473, all of which are kept; the Bengali
translation file is capped at 10,000 rows in every arm, dcl included. D13
compared 10,000 against 7,473 math rows, not 30,000. The tag stays as it is
for traceability.

**D13 control: `REPLAY_SOURCE=gsm8k`, checkpoint `stage3_bn_gsm8k`.** Same
launcher, stage 1, stage 2, VQA data, translation replay, row cap, replay
interval, epochs, learning rate, trainer and environment as `mm30000`; only
the math pool differs, and it is the GSM8K file `stage3_bn_dcl` trained with.
Two paired comparisons on identical items, each with its own exact McNemar
test and point difference, never one read from the other's significance:
- **pool**: `mm30000` against `gsm8k`, on MGSM, MSVAMP and xGQA full;
- **trainer and environment**: `gsm8k` against `stage3_bn_dcl`, on the same.

What each outcome means, fixed now. If `gsm8k` does not differ significantly
from dcl on MGSM and MSVAMP while `mm30000` is significantly below `gsm8k`,
the MetaMathQA sample costs reasoning. If `gsm8k` is itself significantly
below dcl, the loss belongs at least in part to the trainer rewrite or to
transformers 5.x, and then **every checkpoint trained after 09-09 carries it,
including the pooled `vj` round and every Block C arm**: that outcome is the
more urgent one and would be raised before any C launch. If both differences
are significant, both are reported with their sizes and no single cause is
named.

**D12 control: `launch_v4r.sh`, round `v4r`.** Stage 3 for jv, mn, ga, de, ru
and zh, each from its own `stage1_<L>`, with `stage2_dc_llava`, replay, two
epochs and the current trainer: exactly the arguments `launch_joint.sh` gave
`vj`, minus the shared text mapping. The launcher requires all six own stage-1
mappings, unsets any exported `STAGE1_CKPT` so the control cannot silently
become a second joint arm, and chains its evaluations with `afterok` under
`EVAL_TAG=tf5`. `vj` is evaluated under the same tag.

**How D12 is read, fixed before any tf5 number exists.** D12 registered
`gap_report.py` and the differential prediction "lift jv/mn/ga, leave de/ru/zh
flat; a uniform lift refutes it as surely as no lift". `gap_report.py`'s groups
(low-resource bn jv mn si ga, higher-resource ru zh pt id ko) contain
languages neither arm trained; it reports them as missing and is shown for
completeness. The verdict is read on the six named languages, `vj_tf5` minus
`v4r_tf5`, paired on identical items with the image-cluster bootstrap:
- **lift**: CVQA pooled jv/mn/ga, LB5 > 0;
- **flat**: xGQA pooled de/ru/zh within the project's δ = 1.0, that is
  LB5 > −1.0 and UB95 < +1.0 (xGQA's 12,578 items per language can resolve
  that; CVQA's ru/zh cannot and are reported descriptively).
Supported only if both hold. Refuted if the lift fails, or if de/ru/zh lift by
at least as much as jv/mn/ga. Anything else is inconclusive. `v4_tf5` against
`v4r_tf5` measures the trainer's effect on the independent arm and is
descriptive.

### Block B result, and the corrected cause of the CVQA parity drift — 2026-09-12

**The cause recorded on 09-11 was wrong, and Block B's own parity cells refute
it.** Every gray-canvas parity cell reproduced its historical run exactly:
0 of 297, 312, 326, 225 and 286 predictions differ, score drift 0.000. The
gray canvas is generated in memory, so those cells run the same NLLB, SigLIP 2,
both mappings and Gemma 2 as the correct-image cells, under transformers
5.13.1. Had the library moved Gemma 2's numerics, they would drift too. Only
real images drift: the correct-image cells differ on 0 to 10 items with drift
p99 of 0.71 to 1.03 nats. xGQA, whose image files are the same in both
pipelines, reproduced exactly (47.66). The CVQA files are not the same: of 20
Javanese items compared between the legacy copy (`$DT/Stage3/data/cvqa/images`)
and the S1 panel (`$DT/Stage3/data/cvqa_s1/images`), **0 are byte-identical**,
all have the same size, and the largest per-pixel difference is 11 to 28 out of
255. `build_cvqa_s1.py` decodes every embedded image and re-encodes it as JPEG
at quality 95 (`canonical_image_bytes`); the legacy copies came through a
different pipeline. **The S1 CVQA panels feed the model different pixels.
Transformers 5.x is not implicated at inference.**

What changes because of it:
- **The rule stands, with a different reason.** No contrast may pair a CVQA
  number scored on the legacy image copy with one scored on an S1 panel. Every
  S1 block (A, B, D, the confirmatory panel) evaluates all of its arms on the
  S1 panels, so its contrasts are unaffected; the legacy CVQA figures (E2, X1,
  the D series) stay valid as their own internally consistent set.
- **A sensitivity to state in the paper.** Lossy re-encoding alone moved one
  CVQA cell by 1.05 accuracy points (the bn correct-image parity cell, 39.16
  historical against 38.11), the size of δ. CVQA multiple-choice accuracy is
  fragile at that scale, which is one more reason the project reads CVQA only
  pooled.
- **`compare_predictions` stays as recalibrated**; only its stated cause is
  corrected. Its tolerance was sized on this drift, and all ten Block B parity
  cells passed with at most 10 of 286 predictions differing.
- **D12.** `evaluate_all.sh` scores both arms on the legacy copy and the model
  path reproduces across versions, so the evaluation half of the D12 confound
  is very likely absent. The tagged re-evaluation is kept as a check, with a
  prediction fixed now: a `v4_tf5` evaluation reproduces the historical v4
  numbers exactly on xGQA and within a handful of items per CVQA cell. The
  training half (old trainer for v4, rewritten trainer for vj) is real, and is
  what round `v4r` removes.
- **D13.** MGSM and MSVAMP have no images, so evaluating under 5.x is no
  confound there either. The live confound is training alone: the rewritten
  trainer, and training numerics under 5.x, which the gray cells do not test.
  The GSM8K control addresses exactly that.
- **Retracted wording**, kept visible where it was written: "Gemma 2 applies
  attention-logit soft-capping, whose implementation differs across versions"
  (09-11 environment entry); "they predate the move to transformers 5.x" as the
  reason not to reuse historical correct-image files (09-11 Block D
  implementation entry); the same claim in the 09-12 D13/D12 entries. The
  decisions those sentences supported stand: historical correct-image CVQA
  files are still not reused in S1, now because their pixels differ.

**Block B result** (job 20925480; report `audits/s1_B_analysis.json`,
`1c34190`). Primary panel CVQA jv/mn/ga pooled, 935 items, paired
image-cluster bootstrap stratified by target and subset, 4,000 resamples.
Contrasts exactly as frozen; one-sided 5/95 bounds, and the two-sided 95% CI
for P4.

| contrast | Δ_ground | LB5 / UB95 | utility | LB5 / UB95 |
|---|---|---|---|---|
| D_T, stage-3 text imprint, id − bn, vision at V2 | +3.24 | +0.72 / +5.74 | +1.93 | −0.54 / +4.39 |
| D_V, vision imprint, id − bn, text at stage 1 | +3.24 | +1.93 / +4.59 | +4.65 | +3.19 / +6.24 |
| D_T − D_V | +0.00 | −2.75 / +2.81 | −2.73 | −5.60 / +0.11 |
| P4, matched − crossed | −0.87 | CI95 −2.29 / +0.58 | −1.66 | CI95 −3.06 / −0.32 |

- **G2 fails.** LB95(D_T) = +0.72 > 0, but LB95(D_T − D_V) = −2.75. The
  frozen text-localisation prediction is not supported and is recorded as
  failed.
- **The exploratory vision reading declared this morning fails too.**
  LB95(D_V) = +1.93 > 0, but UB95(D_T − D_V) = +2.81.
- **What the numbers do say.** Both connectors carry a positive
  Indonesian-minus-Bengali grounding difference, each with its lower bound
  above zero, and the difference between them is estimated at 0.00 with an
  interval 5.6 points wide. On this panel the donor difference is carried by
  both branches and cannot be localised to either. The 09-11 reasoning "if the
  text bridge carries nothing at inference, the imprint must live on the
  vision mapping" is refuted by D_T's positive lower bound and is withdrawn.
- **P4 on grounding is null; on utility it is negative** with a CI excluding
  zero: crossed pairs compose slightly better than matched ones, the opposite
  sign to co-adaptation. P4 predicted no direction; this is reported as
  measured, functional, one seed per checkpoint.
- **Secondary panels and controls, descriptive only.** CVQA-bn, the
  same-language out-of-domain control: D_V +7.98 [LB5 +4.76], D_T −0.93,
  D_T − D_V −8.92 [UB95 −3.22], so there the difference follows the vision
  branch clearly. Per target the pattern varies (mn: D_V +4.43 [+2.21], D_T
  +1.92 [−1.79]; ga: D_T +5.01 [+0.20], D_V +3.99 [+1.75]; jv: neither lower
  bound above zero) and single-language cells are not read alone. No-X_f
  controls: removing the text branch from the bn checkpoint moves grounding by
  +0.14 and utility by −0.11, the same values Block A measured for A2 on these
  cells, a cross-block consistency check; removing it from the id checkpoint
  **raises** grounding by +2.85 [+0.77, +4.91] and utility by +4.92 [+3.00,
  +6.85]. xGQA task controls: the matched bn checkpoint reproduces 47.66, and
  swapping either branch costs 2.9 to 3.5 utility points on xGQA-bn.
- Every label is functional, not causal, and conditional on one seed per
  checkpoint.

**What it does to the question, stated and not acted on.** SCIENCE.md §2
point 4 asks whether the source effect arises from source-conditioned
connector co-adaptation. P4 does not support co-adaptation in its registered
sense, and localisation is undetermined. The question is not restated here;
restating it is Santiago's decision, and if made it will be dated and recorded
in both files.

### Block D damage ranking, fixed before any Block D evaluation — 2026-09-13

Pair alignment for the seven donors' own checkpoints was scored in job
20993899 and committed as `1a74d1c` (the six `stage1_<L>`) and `9e43428` (the
five `stage3_<L>_v4`), before the Block D plan was built; `stage1`,
`stage3_bn_dcl` and `stage3_id_v4` were already in the repository. All
fourteen files carry a centered margin for every donor-to-target pair.
Damage, as frozen, is the mean over jv/mn/ga/si of the centered margin at
stage 1 minus the same margin at stage 3, each read from the donor's own files
by `analysis/block_d_input.py`; positive means deterioration. The same ranking
serves the exploratory panel and the confirmatory panel, because damage is
defined on these four targets in both.

| donor | damage | jv | mn | ga | si |
|---|---|---|---|---|---|
| zh | −0.01190 | −0.0129 | −0.0118 | −0.0105 | −0.0124 |
| de | −0.01005 | −0.0122 | −0.0097 | −0.0087 | −0.0096 |
| pt | −0.00910 | −0.0111 | −0.0090 | −0.0070 | −0.0093 |
| id | −0.00520 | −0.0052 | −0.0051 | −0.0055 | −0.0050 |
| ru | −0.00490 | −0.0060 | −0.0055 | −0.0028 | −0.0053 |
| ko | −0.00265 | −0.0029 | −0.0031 | −0.0012 | −0.0034 |
| bn | +0.00240 | +0.0030 | +0.0004 | +0.0054 | +0.0008 |

**Selected donor by the frozen rule, least damage: zh.** No two donors tie,
so the NLLB-code tie-break is not used.

Two properties of this predictor, recorded before any outcome exists:
- **Only Bengali's stage 3 lowered its centered margin to the four targets;
  the other six raised it.** On this panel "damage" is therefore mostly an
  improvement axis, and G3 reads as "donors whose stage 3 raised pair
  alignment more transfer better". The sign of the effect G3 tests is
  unchanged: more damage, lower α.
- **The spread is small**, 0.0143 in centered margin from zh to bn, and pair
  alignment has no measured noise floor: each checkpoint was scored once on
  997 FLORES sentences, with no repeated scoring and one training seed. The
  ranking is used exactly as frozen; its reliability is a stated limitation,
  not a reason to revise it.

### D13 control result: most of the drop is not the pool, and it is not yet a trainer effect — 2026-09-13

Job 20991975, `stage3_bn_gsm8k`, results `d2fc6ef`. Identical items, exact
McNemar; "gained / lost" counts items the later arm got right and wrong
relative to the earlier one.

| benchmark | dcl | gsm8k | mm30000 | gsm8k − dcl | mm30000 − gsm8k |
|---|---|---|---|---|---|
| MGSM (n=250) | 62.00 | 39.20 | 35.20 | −22.80, 8 / 65, p = 3.2e-12 | −4.00, 19 / 29, p = 0.19 |
| MSVAMP (n=1000) | 64.50 | 54.40 | 50.70 | −10.10, 65 / 166, p = 2.3e-11 | −3.70, 78 / 115, p = 0.009 |
| xGQA full (n=12,578) | 47.66 | 47.62 | 47.54 | −0.04, 858 / 863, p = 0.92 | −0.09, 242 / 253, p = 0.65 |
| xGQA blind | 30.83 | 30.55 | 30.10 | −0.28, p = 0.36 | −0.45, p = 0.016 |

Under the rule fixed on 09-12, both differences are significant on MSVAMP and
both are reported with their sizes; on MGSM only gsm8k − dcl is. **Most of
D13's MGSM drop (−26.8) is the gsm8k − dcl term (−22.8).** The MetaMathQA
sample adds −3.7 on MSVAMP, significant, and −4.0 on MGSM, not significant, and
it changes the output style: the median answer doubles in length and 27% of
its MGSM outputs run on for more than 40 characters after the stated answer,
against 2 to 4% for dcl and gsm8k.

**The gsm8k − dcl term is not yet a trainer effect.** The 09-12 rule attributed
it to "the trainer rewrite or transformers 5.x", and the 09-12 correction
entry stated that MGSM and MSVAMP carry no evaluation confound because they
have no images. That statement went further than the evidence and is withdrawn
in that form. The gray parity cells show that choice scoring reproduces, and
xGQA that greedy answers of one to three tokens reproduce; neither tests long
chain-of-thought generation, and `model.generate` changed on 09-09. It used to
slice `ids[:, prefix_len:]` whenever the returned sequence was longer than the
prefix, and now decodes the whole returned sequence. `evaluate_text.py` itself
is unchanged since the freeze.

What the static evidence says, before the deciding run:
- Since dcl's pilot (`b45552a`, 08-27) the stage-3 trainer changed on 09-05
  (`--no-vision`, offline flags) and was rewritten on 09-09. Replay dataset,
  collate, label construction (`replay_max_gen_len` 512 with EOS), loss scaling
  and every relevant default (replay every 3, 10,000-row cap, `max_gen_len` 64,
  `max_seq_len` 512) are the same. What differs: a deterministic replay
  schedule instead of a shuffled, cycled loader; gradient accumulation per
  epoch with a normalised partial final step, where the old counter ran across
  epochs; deterministic CUDA algorithms with TF32 off; and the stage-2 warm
  start, which now loads only `mapping_vis`, whereas the dcl-era trainer loaded
  every branch present in each checkpoint, stage 2 after stage 1.
- The gsm8k outputs read like a weaker model rather than a decoding artifact:
  coherent, about as long as dcl's (median 280 against 228 characters), stating
  an answer about as often (67% against 72%), rarely running on after it (3.6%
  against 2.4%), and a tolerant extractor keeps the gap (27.6% against 48.4%
  exact numeric match). The lost items contain reasoning errors.
- The two generation paths are demonstrably not equivalent for long outputs.
  The historical dcl outputs start mid-sentence in 6.8% of MGSM and 5.7% of
  MSVAMP items ("18 a day.\nThe goose earns $18 a day...", "= $0.23328..."),
  against 0.4% for gsm8k and under 1% for mm30000 under the current code: the
  old `ids[:, prefix_len:]` slice was cutting the start of long generations.
  That removes text before the answer rather than the answer itself, so it
  does not by itself explain a lower accuracy, but it shows evaluation code is
  a live candidate and not a formality.

**Deciding run, recorded before it is submitted.** `job-scripts/reeval_text.sh`
re-evaluates `stage3_bn_dcl` on MGSM and MSVAMP with the current code and
environment, as `dcl_tf5`. Two paired exact McNemar tests on each benchmark:
dcl_tf5 against the historical dcl run, and dcl_tf5 against gsm8k.
- **Training**: dcl_tf5 is significantly above gsm8k and not significantly
  below historical dcl, on both benchmarks. Then every checkpoint trained with
  the rewritten trainer carries the loss on reasoning, including `vj`, `v4r`
  and every Block C arm; the pooling verdict is unaffected because it is read
  on VQA with both arms on the same trainer; and **no Block C arm is launched
  until the cause is found**, starting with the stage-2 warm start and the
  replay schedule.
- **Evaluation**: dcl_tf5 is significantly below historical dcl and not
  significantly above gsm8k, on both benchmarks. Then no checkpoint is
  implicated, every MGSM and MSVAMP number produced since 09-09 is re-read, and
  `model.generate` is fixed before any further text evaluation.
- Anything else, including a split between benchmarks, is reported as a split
  with both sizes.

**One candidate excluded before the deciding run returns.** The keys of
`outputs/stage2_dc_llava/mapping/pytorch_model.bin` are `loss`, `mapping_vis`
and `step`: the stage-2 checkpoint has no text branch. The dcl-era trainer's
habit of loading every branch present in each warm-start checkpoint therefore
loaded nothing into `mapping_txt` from stage 2, and that warm-start difference
cannot explain the gsm8k − dcl gap. Also confirmed in production: Block D's
allocation (job 21009129) started from the detached worktree of its submitted
commit, `/scratch/santimn/s1_worktrees/807a08e...`.

### Deciding run: the reasoning loss is in training, not in evaluation — 2026-09-13

Job 21009320 re-evaluated `stage3_bn_dcl` on MGSM and MSVAMP with the current
code and environment (results `9efea67`, tag `dcl_tf5`). Identical items,
exact McNemar, "gained / lost" relative to the reference named second.

| benchmark | dcl historical | dcl_tf5 | gsm8k | dcl_tf5 − historical | dcl_tf5 − gsm8k |
|---|---|---|---|---|---|
| MGSM (n=250) | 62.00 | 60.80 | 39.20 | −1.20, 3 / 6, p = 0.51 | +21.60, 63 / 9, p = 4.2e-11 |
| MSVAMP (n=1000) | 64.50 | 65.00 | 54.40 | +0.50, 7 / 2, p = 0.18 | +10.60, 166 / 60, p = 1.1e-12 |

The extracted answer is identical between the historical and current
evaluation on 234 of 250 MGSM items and 977 of 1,000 MSVAMP items.

**Verdict under the rule fixed before this run: training.** On both
benchmarks dcl_tf5 is significantly above gsm8k and not significantly below
the historical dcl run. The current evaluation code reproduces dcl's reasoning
scores, including long chain-of-thought generation; the start-of-text slice
of the old `generate` changed how some outputs read, not what they answered.
The 22.8-point MGSM and 10.1-point MSVAMP gap between `stage3_bn_gsm8k` and
`stage3_bn_dcl` comes from how the checkpoint was trained.

Consequences, as pre-declared:
- **Every checkpoint trained with the rewritten trainer carries this loss on
  reasoning**: `stage3_bn_gsm8k`, `stage3_bn_mm30000`, the pooled round `vj`,
  the independent round `v4r` now training, and any Block C arm. Their MGSM and
  MSVAMP numbers are not comparable with any pre-09-09 checkpoint.
- **The pooling verdict is unaffected**: it is read on VQA, both arms share the
  trainer, and xGQA reproduced dcl within 0.04 points.
- **No Block C arm is launched until the cause is found and fixed.** Block C
  has no replay by design, but the cause is not yet known to be confined to
  replay.
- **D13 re-read**: the pool effect is the mm30000 − gsm8k row of the previous
  entry, −4.0 MGSM (not significant) and −3.7 MSVAMP (significant), plus a more
  verbose output style. The −26.8 first reported was mostly the trainer.
- Candidate already excluded: the stage-2 warm start (the checkpoint has no
  text branch). Next, the remaining training differences between the trainer
  at `b45552a` and at `d224c15`.

**Where the training loss can come from, and the run that splits it
(recorded before launch).** Read side by side, the trainer at `b45552a`
(dcl's pilot) and at `d224c15` run the same training loop: plain AdamW at the
same learning rate, no scheduler, no gradient clipping, no autocast, one replay
batch every three VQA batches, the same accumulation cadence, and the best
checkpoint chosen by VQA validation loss. What differs is small on paper: the
old replay stream was `itertools.cycle` over a shuffled loader, which repeats
its first shuffled pass in the same order forever, while the new one reshuffles
deterministically each cycle; the validation split is a different permutation;
and the new trainer turns on deterministic CUDA algorithms and turns TF32 off.
The stage-2 warm start is already excluded. None of these is an obvious
23-point cause, so the next step is an experiment rather than more reading.

`job-scripts/bisect_trainer.sh` trains Bengali stage 3 with the GSM8K replay
using the trainer at `287bae9`, the last commit before the rewrite, from a
detached worktree so its `model.py` and `common.py` come with it, in the
current venv, with the exact arguments of `stage3_bn_gsm8k`; it evaluates MGSM
and MSVAMP with the current code, which reproduces dcl. Tag `gsm8k_old287bae9`.
- **Near dcl** (not significantly below 62.0 / 64.5 and significantly above
  gsm8k, paired exact McNemar, both benchmarks): the rewrite causes the loss,
  and the next step bisects the 09-09 changes inside the trainer.
- **Near gsm8k** (significantly below dcl and not significantly above gsm8k,
  both benchmarks): training under the current environment causes the loss,
  whatever the code, and the next step is the environment (torch 2.13 and
  transformers 5.13.1 during training, where inference was shown to reproduce).
- Anything else is reported as a split with both sizes.

One operational caveat: the old `common.py` calls `torch.load` without
`weights_only`, which defaults to `True` in the current torch. Mapping
checkpoints load under that default; a resumed `training_state.pt` may not.
The job requests 12 h for a training of about 4 h, so a resume is not expected.

**Training logs, read before the bisect returns.** dcl's pilot (job 19754253,
old trainer) loaded 7,473 GSM8K and 10,000 translation replay rows, one replay
batch per three VQA batches, VQA validation loss 0.693 then 0.617, epoch 1
kept, and a final running replay loss of 1.750. The GSM8K control (job
20991975, rewritten trainer) reached VQA validation loss 0.681 then 0.639,
comparable, as xGQA's reproduction implies. It took **1 h 50 per epoch against
1 h 17**, 43% slower, which fits deterministic CUDA algorithms with TF32 off
and a replay schedule that reshuffles all 17,473 rows at every replay step;
that is a lead, not a cause. The rewritten trainer logs neither its replay row
counts nor its replay loss, so the most direct diagnostic is unavailable for
the runs already made. It is not added now: `v4r` is training from the main
clone, and editing the trainer would change the implementation fingerprint its
resume checks. It is added before any bisection inside the rewrite.

### Block D exploratory result: not promising, confirmatory panel not launched — 2026-09-13

Job 21009129 (112 cells, 3 h 08), analysis `4430465`: `audits/s1_D_input.json`
and `audits/s1_D_analysis.json`. P_current, seven donors on jv/mn/ga/si, 1,160
items on 547 images, paired image-cluster bootstrap over target × subset
strata, 2,000 resamples. Damage ranking as committed in `5befc65` before the
run.

| donor | damage | α on Δ_ground | α on utility |
|---|---|---|---|
| zh | −0.01190 | +0.69 | +1.21 |
| de | −0.01005 | −0.48 | −0.42 |
| pt | −0.00910 | +0.30 | −0.54 |
| id | −0.00520 | +0.86 | +0.71 |
| ru | −0.00490 | −1.41 | −0.98 |
| ko | −0.00265 | +0.19 | +0.24 |
| bn | +0.00240 | −0.15 | −0.23 |

- Spearman(damage, α) **−0.32**, in the predicted direction; exact one-sided
  permutation **p = 0.249**.
- Selected donor **zh**. Grounding regret **+0.17**, UB95 +1.98. Utility
  regret **0.00**, UB95 +1.26. Selected donor's pooled Δ_ground **+7.70**,
  LB95 +5.85.
- G3's four conditions, applied here only as the exploratory readout: p < 0.10
  fails; UB95 regret ≤ 1.0 fails; LB95 pooled grounding > 0 passes; UB95
  utility regret ≤ δ_U fails. `g3: fail` on P_current.

**Under the rule pre-declared on 09-08, the result is not promising**: that
rule required a defined p < 0.10 and a selected-donor regret point estimate of
at most 1.0. The regret point estimate passes (0.17) and p does not (0.249).
Under Option 1 the confirmatory twelve-unit panel is therefore **not
launched**, and G3 is reported as **not tested**, not as refuted: the
confirmatory test never ran. What the exploratory panel says is recorded as
measured: the least-damaged donor was a good choice here, its regret interval
is too wide to certify it, and damage does not rank the seven donors well
enough to reach p < 0.10. With seven donors the permutation test is coarse,
and `power_sim.py` gave it power of 0.54 to 1.00 across the simulated noise
levels, so this is weak evidence against the predictor, not strong evidence.
Four of the seven donors shaped the hypothesis, which is why this panel was
exploratory from the start.

### D12 reading: endpoint made explicit, and the analysis written before the data — 2026-09-13

The reading fixed on 09-12 named its thresholds ("lift: CVQA pooled jv/mn/ga,
LB5 > 0"; "flat: xGQA pooled de/ru/zh within ±1.0") but not the endpoint.
Fixed now, while `v4r_tf5` does not yet exist and `vj_tf5` has not been read:
**the primary endpoint is utility U, accuracy with the correct image**, which
is what D12 registered through `gap_report.py`. `evaluate_all.sh` scores the
correct image and the gray canvas only, so Δ_gray is reported descriptively
and Δ_ground does not exist for these runs. Nothing else changes: joint minus
independent, item-micro, paired on identical items, image-cluster bootstrap
with CVQA stratified by target and xGQA's three translations resampled as one
stratum of shared images; supported only if lift and flat both hold; refuted
if the lift fails or de/ru/zh lift by at least as much as jv/mn/ga; otherwise
inconclusive. `analysis/pooling_d12.py` implements exactly this, with
`analysis/test_pooling_d12.py` covering all four outcomes and the pairing
aborts.

### Bisect result: most of the reasoning loss is not the trainer rewrite — 2026-09-14

Job 21023176 (3 h 25), `stage3_bn_gsm8k_old287bae9`, results `d4dab51`: the
trainer at `287bae9` with its own `model.py` and `common.py`, trained in the
current environment with the arguments of the GSM8K control, evaluated with the
current code. Identical items, exact McNemar, "gained / lost" relative to the
reference named second.

| benchmark | dcl historical | dcl_tf5 | old trainer today | new trainer (gsm8k) | old − dcl | old − new |
|---|---|---|---|---|---|---|
| MGSM (n=250) | 62.00 | 60.80 | 43.60 | 39.20 | −18.40, 16 / 62, p = 1.5e-07 | +4.40, 27 / 16, p = 0.13 |
| MSVAMP (n=1000) | 64.50 | 65.00 | 58.00 | 54.40 | −6.50, 78 / 143, p = 1.5e-05 | +3.60, 95 / 59, p = 0.005 |

**Under the rule fixed before launch, this is a split.** MGSM meets "near
gsm8k": significantly below dcl and not significantly above the new trainer.
MSVAMP is significantly below dcl but significantly above the new trainer.
Both sizes are reported and no single cause is named:
- **The pre-rewrite code, trained today, already loses 18.4 of the 22.8 MGSM
  points and 6.5 of the 10.1 MSVAMP points.** The rewrite adds the rest,
  +4.4 on MGSM (not significant) and +3.6 on MSVAMP (significant), for which
  the 43% slowdown and the missing replay logging stay as leads.
- **The larger part appears whenever the dcl recipe is trained today, with
  either code.** Two explanations remain and this run cannot separate them:
  the training environment (torch 2.13 and transformers 5.13.1 during
  training, where inference was shown to reproduce exactly), or training
  variance. dcl is a single training run, no stage-3 recipe in this project has
  seed replicates, and reasoning scores have moved by more than 20 points with
  recipe changes before (D6, D11). Even the variance explanation would be a
  finding: it would mean a single training run cannot certify a reasoning
  number for this system.
- **Separating them costs one more training of about 3.5 h**: the same old
  trainer in the current environment with a second seed. Not launched here.

**Block C.** The block recorded on 09-13 was "until the cause is found and
fixed". That condition is not met: the cause is only partly located. Lifting
the block is a decision, recorded as a decision, not a consequence of this run.
What bears on it: Block C has no replay, is read on VQA transfer, and VQA
reproduced dcl within 0.1 point in every rewritten-trainer run compared with it.

### D12 pooling result: refuted — 2026-09-14

`analysis/pooling_d12.py` on `vj_tf5` (joint stage-1 mapping) minus `v4r_tf5`
(each language's own stage-1 mapping); both rounds trained by the same
rewritten trainer and scored by one launcher, one tag, one image copy. Report
`audits/d12_pooling_analysis.json`. Primary endpoint utility, as fixed on
09-13; bounds one-sided, image-cluster bootstrap, 4,000 resamples.

| panel | U, joint − independent | LB5 / UB95 |
|---|---|---|
| **lift**: CVQA jv/mn/ga pooled, 935 items | −1.18 | −2.99 / +0.65 |
| **flat**: xGQA de/ru/zh pooled, 37,734 items | −0.19 | −0.48 / +0.10 |

**Verdict: refuted.** The lift fails, so the registered differential prediction
fails; the flat half holds. Descriptive, not part of the verdict: Javanese is
significantly *worse* under the joint mapping, −4.04 [LB5 −7.09, UB95 −1.01];
Mongolian −0.64 and Irish +0.92 cross zero; CVQA ru/zh *gain* +2.54 [LB5 +0.39];
Δ_gray on jv/mn/ga pooled −2.35 [UB95 −0.10]; on the text benchmarks the joint
round scores higher for de/ru/zh by +1.2 to +5.6 points (n = 250 and 1,000, both
rounds carrying the rewritten trainer's reasoning loss). The `uniform_lift`
flag is also true on point estimates, but the verdict follows from the failed
lift alone.

Reading: sharing one text mapping across eleven languages does not help the
low-resource targets here, costs Javanese, and if anything helps the
higher-resource languages on CVQA, the opposite of what D12 registered. The
caveats stated at registration apply: one seed per language, and a joint stage
1 with about a tenth of each language's own exposure. Closed with evidence: do
not retry the joint stage-1 mapping as a low-resource lever without a new
reason.

### Decisions on 2026-09-14: Block C unblocked, and a seed replicate for the reasoning loss

Taken by Santiago after the bisect split and the D12 refutation.

**1. Block C is unblocked, as a decision.** The condition recorded on 09-13,
"until the cause is found and fixed", is not met: the bisect located only part
of the reasoning loss. The block is lifted anyway, for reasons that belong to
Block C's own design: its arms train without replay, it is read on VQA
transfer (P5–P8, G4, G5), VQA reproduced dcl within 0.1 point in every
rewritten-trainer run compared with it, and all four arms share one trainer
and one environment, so their contrasts are internally paired. What the
decision does not license: **no MGSM or MSVAMP number from a Block C arm is
compared with any earlier checkpoint, or read as a reasoning result**, until
the reasoning loss is explained. Arms: C1, C2, C3 and, because G1-I was
inconclusive, C5 as a single-seed pilot arm, seed 13, through
`s1_train_submit.py`; C4 needs no training and is Block B's `T1_bn__V2` cell.

**2. Seed replicate of the old-trainer run, reading fixed before launch.**
`bisect_trainer.sh` gained `SEED`; the replicate is the same trainer at
`287bae9`, same environment and arguments, seed 13 instead of 42, tag
`gsm8k_old287bae9_s13`. Two paired exact McNemar tests per benchmark: the
replicate against historical dcl, and against the seed-42 old-trainer run.
- **Environment**: on both benchmarks, significantly below dcl and not
  significantly different from the seed-42 run. Two runs of identical code in
  today's environment agree with each other and not with dcl.
- **Variance**: on both benchmarks, significantly different from the seed-42
  run. Two runs of identical code and environment disagree, so a single
  training run does not certify a reasoning number here, dcl's included.
- Anything else is mixed and reported with both sizes. One extra seed is a
  coarse probe: "not significantly different" is weak evidence of agreement,
  and the reading says so.

### Block C evaluation and analysis, written before any Block C checkpoint exists — 2026-09-14

The four trained arms were submitted today (C1 job 21060938, C2 21060942, C3
21060943, C5 21060946, seed 13) with no evaluation grid or analysis in place.
Both now exist, implemented from the frozen Block C text, before any arm has
finished training.

- **Grid** (`s1_plan.py --block C`): C1, C2, C3, C5 and the untrained C4
  (`stage1` text with `stage2_dc_llava` vision) on CVQA jv/mn/ga/si/bn and
  xGQA-bn, correct, three shuffles and gray: **150 cells**. C5 is evaluated
  with its text branch absent. The builder refuses to plan until every trained
  arm has written `complete.json`, because the best checkpoint appears after
  epoch 1 and does not mean the two-epoch run finished. The runner requires a
  passing G0, as for Block B.
- **Analysis** (`analysis/block_c.py`, tests in `analysis/test_block_c.py`):
  primary panel jv/mn/ga pooled micro, both endpoints, paired image-cluster
  bootstrap. P5 = G(C2) − G(C1), P6 = G(C3) − G(C1),
  P7 = (C4 − C3) − (C2 − C1), D8 = G(C1) − G(C5), each reported as written.
  **G4**: LB95(P5 on Δ_ground) > 0 and UB95(U(C1) − U(C2)) < 1.0. **G5**:
  xGQA-bn U(C2) non-inferior to U(C1) at 1.0. **G1-T readout** from D8:
  dispensable if UB95 < 1.0 on both endpoints, needed if LB95 on Δ_ground
  > 1.0, otherwise unresolved, always labelled a single-seed pilot and not
  decidable under Option 1.
- **Sign.** P5 to P7 are candidate minus reference; D8 and G4's utility half
  are reference minus candidate. The code reads each bound from the statistic
  as written. Where it derives a reference-minus-candidate bound from a
  candidate-minus-reference contrast, the equivalence is exact on the same
  resamples: the 95th percentile of X is minus the 5th percentile of −X.
- **As decided this morning**, no MGSM or MSVAMP number from a C arm is read as
  a reasoning result; Block C's frozen evaluation contains none.

### Seed replicate: the reasoning loss is the training environment — 2026-09-15

Job 21060746 (3 h 31), `stage3_bn_gsm8k_old287bae9_s13`, results `01d1479`:
the trainer at `287bae9`, current environment, seed 13, evaluated with the
current code. Identical items, exact McNemar, "gained / lost" relative to the
reference named second.

| benchmark | dcl | old trainer s42 | old trainer s13 | new trainer | s13 − dcl | s13 − s42 | s13 − new |
|---|---|---|---|---|---|---|---|
| MGSM (n=250) | 62.00 | 43.60 | 45.60 | 39.20 | −16.40, 16 / 57, p = 1.5e-06 | +2.00, 19 / 14, p = 0.49 | +6.40, 32 / 16, p = 0.029 |
| MSVAMP (n=1000) | 64.50 | 58.00 | 59.80 | 54.40 | −4.70, 84 / 131, p = 0.0016 | +1.80, 73 / 55, p = 0.13 | +5.40, 102 / 48, p = 1.2e-05 |

**Verdict under the rule fixed before launch: environment.** On both
benchmarks the replicate is significantly below dcl and not significantly
different from the seed-42 run. Two runs of identical code in today's
environment agree with each other and not with dcl. As the rule said, one extra
seed is a coarse probe, and "not significantly different" is weak evidence of
agreement; the verdict is the rule's, with that limit.

What this establishes:
- **Most of the reasoning loss comes from training in the current
  environment**, about 17 MGSM and 6 MSVAMP points averaged over the two old
  seeds, whichever code is used. "Environment" means everything that differs
  between the August training and today with the code held fixed: torch 2.13
  and transformers 5.13.1 at training time above all, since inference was shown
  to reproduce. It is not yet traced to a single component.
- **The 09-09 rewrite adds a smaller loss of its own**, now significant on both
  benchmarks against the replicate: about 5 MGSM and 5 MSVAMP points.
- **VQA is untouched by either**: xGQA reproduced dcl within 0.1 point in every
  run trained in the current environment. Block C, read on VQA, is unaffected,
  and the decision of 09-14 stands.
- **Consequence for the paper's reasoning results.** H1, D6, D9b and D11 rest on
  MGSM and MSVAMP numbers from single training runs in the August environment,
  which today's environment does not reproduce. They stay valid as measured,
  as a set, and cannot be compared with any reasoning number trained since. If
  they enter the paper, the environment is stated with them, and a claim that
  depends on their absolute level needs re-running its comparison inside one
  environment.
- **dcl as a draw.** A high draw under the old environment is not excluded,
  since that environment can no longer be sampled; what is excluded is that
  today's environment produces dcl-level reasoning by seed variation alone.

### S1 Block C: freezing the text mapping does not improve transfer. G4 fails, and the loss gate cannot pass — 2026-09-20

Job 21145732, `s1_eval`, 15 h 10, COMPLETED 2026-09-16; 150 of 150 cells; spec
SHA `3b4faff`; report `Approach2/audits/s1_C_analysis.json`. Primary panel CVQA
jv/mn/ga pooled micro, 935 items over 401 image clusters; xGQA-bn 12,578 items
over 398 clusters; 4,000 paired image-cluster resamples stratified by target
and subset. **One training seed per arm (13)**, so every bound is conditional
on those four trajectories and excludes training variance, as the frozen text
requires.

| arm | stage-3 text | stage-3 vision | CVQA U | CVQA Δ_ground [CI95] | xGQA-bn U | xGQA-bn Δ_ground |
|---|---|---|---|---|---|---|
| C1 | trainable | trainable | 37.86 | +5.10 [+2.94, +7.23] | 46.84 | +18.44 |
| C2 | frozen | trainable | 37.33 | +4.85 [+2.64, +7.05] | 46.96 | +18.10 |
| C3 | trainable | frozen | 40.11 | +6.45 [+4.14, +8.71] | 42.35 | +14.13 |
| C4 | frozen | frozen (no stage 3) | 40.43 | +6.42 [+4.36, +8.55] | 12.29 | +6.05 |
| C5 | absent | trainable | 37.01 | +5.38 [+3.20, +7.61] | 48.15 | +19.48 |

| contrast | endpoint | CVQA jv/mn/ga [CI95] | xGQA-bn U [CI95] |
|---|---|---|---|
| P5 = C2 − C1 | Δ_ground | **−0.25 [−2.04, +1.49]**, LB5 −1.74, UB95 +1.23 | — |
| P5 = C2 − C1 | U | −0.53 [−2.13, +0.99] | **+0.13 [−0.40, +0.64]** |
| P6 = C3 − C1 | Δ_ground | +1.35 [−1.03, +3.81] | — |
| P6 = C3 − C1 | U | +2.25 [−0.21, +4.69] | **−4.48 [−5.36, −3.55]** |
| P7 = (C4−C3) − (C2−C1) | Δ_ground | +0.21 [−2.73, +3.13] | — |
| P7 | U | +0.86 [−2.13, +3.86] | −30.19 [−31.68, −28.69] |
| D8 = C1 − C5 | Δ_ground | −0.29 [−2.70, +2.01] | — |
| D8 | U | +0.86 [−1.63, +3.28], UB95 +2.95 | −1.31 [−2.04, −0.62] |

**G4 fails, on both halves.** The rule was LB95(Δ_ground(C2) − Δ_ground(C1)) > 0
**and** UB95(U(C1) − U(C2)) < 1.0. Measured: LB95 = **−1.74** with the point
estimate at **−0.25**, and UB95 on utility = **1.85**.

**G5 passes.** UB95(xGQA-bn U(C1) − U(C2)) = **0.31** < 1.0; the source task is
retained by the freeze, as C2's construction predicts.

**G1-T: unresolved**, and undecidable under Option 1, which defers the three
paired C5 seeds P8 requires. D8's utility UB95 (+2.95) exceeds δ = 1.0, so
"dispensable" cannot be declared; Δ_ground's LB95 (−2.32) is far below δ, so
"needed" cannot either.

What this establishes:

- **Refuted: stage-3 drift of the text mapping is not what limits transfer.**
  The prediction recorded before the run was P5 > 0 on Δ_ground *if that drift
  is causal*. The point estimate is zero (−0.25) and UB95 is +1.23, so a
  benefit larger than 1.23 points is excluded at 95% — a bounded null, not an
  underpowered one, sitting 0.23 above the substantive margin. Freezing
  `mapping_txt` through stage 3 buys jv/mn/ga nothing.
- **Utility retention is not claimed.** The frozen text anticipated that under
  equality the utility half can fail on CVQA power alone, and it did:
  U(C1) − U(C2) = +0.53 with UB95 = 1.85. The paper says "no utility loss above
  1.85 points was detected" and claims no retention. "Not materially inferior"
  is not accepted for G4.
- **C2 is free and useless.** It costs nothing on the source task (G5) and
  gains nothing on the targets (P5). It stays a discussed candidate, never a
  claimed method, exactly as Option 1 pre-declared.
- **The loss gate cannot pass.** G0 pass, G1-I inconclusive, **G2 fail**
  (09-12), **G4 fail**, G5 pass; the gate is the conjunction of all five. R0/R1
  and the confirmatory intervention evals are therefore not authorised. They
  were already future work under Option 1, so the plan does not change: the
  method section is Block B's functional decomposition, with Block C reported
  as an exploratory single-seed pilot.
- **Exploratory, not predicted: the factor that moves is vision, and it trades
  against the source task.** C3, with vision frozen and text trained, sits
  above C1 on CVQA by +2.25 utility [−0.21, +4.69] and +1.35 Δ_ground
  [−1.03, +3.81] — neither excludes zero two-sided, and P6 was registered
  two-sided with no prediction, so no claim is made — while losing **−4.48
  [−5.36, −3.55]** utility on xGQA-bn, which is unambiguous. Freezing the
  vision mapping in stage 3 costs the source task about 4.5 points.
- **Exploratory: the untrained composition is the best arm on the targets.**
  C4 (no stage-3 VQA training at all) scores CVQA U 40.43 and Δ_ground +6.42
  [+4.36, +8.55], above every trained arm, and collapses on the source task
  (xGQA U 12.29 against C1's 46.84). Stage-3 VQA supervision in Bengali buys
  the source task and does not buy target grounding. *(Corrected 2026-09-23 by
  the post-hoc paired contrast at the end of this file: the level comparison
  stands as written, but the tested difference in target grounding covers zero,
  +1.32 [−1.13, +3.93]. "Does not buy target grounding" is therefore a null, not
  a measured loss; the source-side gain is +12.39 grounding and +34.54 utility.)* Two limits on reading it:
  CVQA is multiple-choice, so an untrained arm can still answer while xGQA's
  open-ended format defeats it; and it is one seed, a Block B cell re-read
  here. No trainer boundary is crossed — all five arms share the same August
  `stage1` and `stage2_dc_llava` ancestors, the difference is whether stage 3
  ran today, and VQA was shown unaffected by the environment on 09-15.
- **Exploratory: removing the text branch during training does not hurt, and
  helps the source task.** C5 is indistinguishable from C1 on the primary panel
  and **above** it on xGQA-bn utility (D8 U −1.31 [−2.04, −0.62]); on CVQA-bn
  and si its grounding is higher (D8 Δ_ground −6.99 [−11.95, −2.23] and −4.59
  [−9.68, +0.42]). This echoes Block B, where removing the text branch from the
  id checkpoint raised grounding by +2.85. The point estimates are consistent
  with a branch that is dispensable in training too; the rule's verdict stays
  **unresolved** and neither this nor Block A rewrites G1-I.
- **Not run, and reported as not run**: the three paired C5 seeds of P8, the
  three-seed replication of C1/C2, and matched R0/R1.


### Paper framing changed by Santiago: Approach 1 is the method, S1 becomes the analysis — 2026-09-20

Recorded explicitly because CLAUDE.md forbids moving the frame silently. This
changes **what the paper proposes**, not the S1 question and not any S1 result.

**The decision.** With 22 days to ARR 10-12, the paper leads with Approach 1
(Maryam's NLLB → Qwen3-VL) as the proposed architecture. Approach 2
contributes the protocol-parity baselines, the controlled cross-architecture
comparison, and the analysis. Santiago's reason: he wants to present an
architecture, and Approach 1 is the line showing improvements.

**What S1 becomes.** Its answer stands as recorded — source-conditioned
connector co-adaptation is refuted on every arm tested (G2 fail 09-12, G3 not
promising 09-13, G4 fail 09-20, loss gate does not pass) — and moves from the
paper's spine to its analysis section. Nothing in SCIENCE.md is rewritten: a
question that was answered in the negative stays answered in the negative, and
the blocks are cited as pre-registered controls, which is what they are. They
are ablations and controls, not mechanistic interpretability.

**What cannot be claimed, whichever architecture leads.** Block A's A4 arm —
the English question straight into Gemma's prompt, no NLLB bridge — beats the
full Approach 2 pipeline (CVQA 36.90 vs 35.72, xGQA 50.20 vs 47.66), and A2
without the text branch is non-inferior. No paper of ours claims the NLLB text
bridge does work at inference.

**The number the paper now rests on, and it is not measured yet.** For an
Approach-1-led architecture paper the first question a reviewer asks is the
gain over its own backbone. What the record has, from D8 (2026-08-26, our port
of Maryam's `Baseline/evaluate.py`, reproducing her numbers to 0.04pp):

| | xGQA | CVQA |
|---|---|---|
| Qwen3-VL-8B zero-shot | 53.00 | 40.71 |
| M2RB (Approach 1) | 55.59 | 38.81 |
| v4 (Approach 2, frozen stack + 58M) | 49.66 | 43.22 |

*(Corrected the same day: this table first carried 47.73 / 44.02 for v4. Those
are **v3's** numbers, from the D9b round table. Recomputed from the files:
xGQA 49.66 over the 7 languages, each 12,578 items; CVQA 43.22 pooled over
2,943 items. The conclusions below are unchanged in sign and slightly smaller
in size.)*

So as last measured, Approach 1 adds **+2.59 on xGQA and −1.90 on CVQA over
its own zero-shot backbone**, while Approach 2 is +2.51 on CVQA over that
backbone and +4.41 over Approach 1, and −5.93 against Approach 1 on xGQA.
These are arm-level averages over different language sets; only the Approach 2
versus Qwen rows below are a paired test. **The blocking deliverable is the
paired, per-language, per-item comparison of the three arms with their blind
controls**, which needs Maryam's per-item outputs; ours exist
(`Approach2/results/qwen_{xgqa,cvqa}_<L>[_BLIND].jsonl`, 34 files, full 2×2,
same schema as our evaluator).

**The condition that sends the framing back.** If Approach 1's paired gain over
zero-shot Qwen3-VL is small on xGQA and negative on CVQA once measured on
identical items, "we propose this architecture" is not supportable and the
paper becomes the controlled comparison of the two routes, with each winning a
different benchmark. Recorded now so that outcome is a pre-declared branch and
not a late rescue. The same table decides either way, so no work is lost.

### Cross-architecture comparison, CVQA: the frozen stack beats its own reference VLM on identical items — 2026-09-20

First output of the framing above. `analysis/arch_compare.py` (+9 tests) takes
each arm as a filename template, so an arm from another approach plugs in
without editing it; report `audits/arch_compare_cvqa_qwen_v4.json`. Both arms
here were scored in August on the legacy CVQA image copy under transformers
4.x, so the pair is internally consistent and crosses neither boundary. 10
languages, **2,943 items over 1,370 image clusters**, blind control for every
cell, paired image-cluster bootstrap stratified by language, exact McNemar on
the discordant items.

| language | n | Qwen3-VL-8B zero-shot | v4 (frozen stack + 58M) | Δ full | Qwen dV | v4 dV |
|---|---|---|---|---|---|---|
| bn | 286 | 38.46 | 39.16 | +0.70 | +5.59 | +8.74 |
| ru | 200 | 41.00 | 42.00 | +1.00 | +6.00 | +5.50 |
| zh | 311 | 47.59 | 55.31 | +7.72 | +11.25 | +16.08 |
| pt | 284 | 46.83 | 45.77 | −1.06 | +10.92 | +11.97 |
| id | 412 | 41.50 | 40.29 | −1.21 | +7.04 | +8.74 |
| ko | 290 | 44.14 | 47.59 | +3.45 | +8.28 | +11.03 |
| jv | 297 | 38.72 | 40.07 | +1.35 | +5.39 | +10.10 |
| mn | 312 | 36.86 | 41.35 | +4.49 | +2.24 | +7.69 |
| si | 225 | 39.56 | 47.11 | +7.56 | +6.22 | +15.56 |
| ga | 326 | 32.82 | 35.58 | +2.76 | +6.75 | +7.36 |
| **pooled** | 2,943 | 40.71 | **43.22** | **+2.51 [+0.47, +4.51]** | +7.00 | **+10.23** |

Exact McNemar on full accuracy: 509 items only v4 gets, 435 only Qwen,
**p = 0.0175**. On the visual endpoint the gap is larger than on full accuracy,
**dV +3.23 [+1.23, +5.28]**, so it is not a trained answer-format prior: the
frozen stack extracts more from the image than the VLM it is measured against.
v4 wins 8 of 10 languages. This supersedes D8's "+1.8, pooled p = 0.135,
consistent trend, not significant": that was 10 languages without image
clustering and without the dV contrast, and it understated the effect.

**Consequence for the framing decided today.** The number an Approach-1-led
paper needs is the same table with Approach 1 as a third arm, which requires
Maryam's per-item outputs. As last measured (D8, arm-level averages) Approach 1
scores CVQA 38.81, below the 40.71 its own backbone gets zero-shot here, while
it leads xGQA at 55.59 against our 49.66. If that survives the paired
comparison, the pre-declared branch applies: the paper becomes the controlled
comparison of the two routes, each winning a different benchmark, and the
architecture claim is stated per benchmark rather than in general. xGQA needs
`--image-map` (its ids carry no image) and the script refuses without it, so
the xGQA half waits for a result file carrying `image_id`.

### Cross-architecture comparison, xGQA: the off-the-shelf VLM wins, and the gap is vision extraction — 2026-09-20

Same script and protocol as the CVQA table above; report
`audits/arch_compare_xgqa_qwen_v4.json`. 7 languages x 12,578 items =
88,046 items over 2786 image clusters, which is why the
interval is narrow. xGQA item ids are shared across languages and carry no
image, so the image map is read from a result file that does carry `image_id`;
only the id-to-image metadata is taken from it, no scores, so no environment
boundary is crossed.

| language | Qwen3-VL-8B zero-shot | v4 | Δ full | Qwen dV | v4 dV |
|---|---|---|---|---|---|
| bn | 50.62 | 47.66 | -2.96 | +27.45 | +16.83 |
| de | 55.02 | 51.52 | -3.51 | +31.25 | +18.57 |
| ru | 51.58 | 49.68 | -1.90 | +28.33 | +17.47 |
| zh | 53.16 | 48.75 | -4.40 | +30.96 | +16.04 |
| pt | 55.21 | 51.15 | -4.05 | +30.67 | +18.87 |
| id | 52.81 | 50.17 | -2.63 | +28.82 | +17.94 |
| ko | 52.62 | 48.66 | -3.95 | +31.10 | +15.98 |
| **pooled** | 53.00 | 49.66 | **-3.34 [-3.76, -2.92]** | +29.80 | +17.39 |

Exact McNemar p = 8.27e-83. The visual endpoint is where
the arms separate: **dV -12.41 [-12.91, -11.91]**, four times the full-accuracy
gap, which reproduces D8's diagnosis (−18.8 vision extraction partly offset by
a +9.2 trained format prior) with clustering and on identical items.

**The two benchmarks disagree, and that is the paper's central fact.** A frozen
58M connector on a text-only LLM beats a native VLM on culture-specific,
locally-sourced CVQA by +2.51 [+0.47, +4.51] and loses Western-sourced xGQA by
−3.34 [−3.76, −2.92]. Whichever architecture leads the paper, the claim is
stated per benchmark: no arm here is better in general.

### Merge proposal and the CVQA protocol split — 2026-09-20

Santiago asked for the two lines to be merged. The proposal, the stock-take and
the CVQA levers are in `JOINT_ARCHITECTURE.md` at the repo root, written in
English because Maryam reads it. Three findings from reading Approach 1's code
in this tree (current to 2026-08-11, so its September changes are not visible
here and the proposal says so):

- **Neither line trains its backbone.** `Stage3/model.py` freezes the NLLB
  encoder, Qwen3-VL's LLM *and* its native vision tower; there is no LoRA and
  no unfreezing anywhere in `Stage1–3`. Only the `Mapping` is trainable. The
  premise that Approach 2 is handicapped by a frozen backbone relative to
  Approach 1 does not hold; what differs is which backbone the mapping writes
  into, and therefore whether the visual pathway is inherited or built.
- **CVQA is scored two different ways in this repository.** `Baseline/` and
  `Stage3/` use a letter multiple-choice prompt with the generated letter
  parsed back (`classify_mc`); `Approach2/evaluate_cvqa.py` and our ported
  baseline score answer-choice log-likelihood. Approach 1's 38.81 is letter-MC,
  Approach 2's 43.22 is log-likelihood, so **the cross-approach CVQA comparison
  is not protocol-matched and no such claim may be made yet**. Approach 1's own
  −1.90 against its zero-shot backbone stays valid, both arms being letter-MC.
  Today's `arch_compare` tables are unaffected: each row's two arms come from
  the same scoring code.
- **Her August work was about the visual path, not the text bridge**
  (`42c5405` 2D positional encodings for visual tokens, `350afd9` visual tokens
  inside the chat template, `8b4ceb9` raw pixels so DeepStack fires). That is
  the same lever family as our D9 dense connector, which is an argument for
  keeping Qwen's native pathway in the merge rather than replacing it.

### Post-hoc contrast declared before it is computed: C4 − C1 on the CVQA targets — 2026-09-23

**Why this entry exists.** Block C's reading (09-20) quoted the arm table —
C4, the composition with no stage-3 training, at CVQA utility 40.43 and
Δ_ground +6.42 against C1's 37.86 and +5.10 — and that comparison was then used
in `JOINT_ARCHITECTURE.md` and in the discussion of Maryam's CVQA results as if
it were a result. It is not one yet. C4 − C1 is **not** among the frozen
contrasts (P5, P6, P7, D8), so it has no interval, and comparing two
separately-bounded levels is exactly what CLAUDE.md forbids: "A is significant,
B is not" is not "A > B". The difference has to be tested.

**What was added.** `POSTHOC_CONTRASTS = {"X_C4_minus_C1": {"C4": +1, "C1": −1}}`
in `analysis/block_c.py`, kept in a separate dictionary and reported only under
`--posthoc`, so the pre-registered report stays byte-identical; a test pins
that the frozen contrasts do not move when the extra one is requested. The
`X_` prefix marks it as exploratory so no reader mistakes it for a gate input.
It is written to `audits/s1_C_posthoc.json`, not over `audits/s1_C_analysis.json`.

**Reading fixed now, before the number is seen.**
- Exploratory and post-hoc. It passes and fails nothing, and it enters no gate.
  G4 has already failed and that does not change.
- One training seed per arm, so the bound is conditional on those trajectories
  and excludes training variance.
- If **LB5(C4 − C1) > 0 on Δ_ground**, the untrained composition grounds the
  CVQA targets better than the stage-3-trained one, and the claim "stage-3 VQA
  supervision in one language does not buy culture-specific grounding" is
  supported on our side, as exploratory evidence conditional on one seed.
- If the interval **covers zero**, no difference was detected: the "best arm"
  phrasing is removed from `JOINT_ARCHITECTURE.md` and from anything sent to
  Maryam, and what remains is only that stage-3 training is not *necessary* for
  the targets' grounding, which the levels alone do support.
- If **UB95 < 0**, the trained arm is better and the reading is a refutation of
  the claim we were about to make. It gets recorded as one.
- The xGQA-bn side is reported next to it in every case, because C4 collapses
  there (12.29 against C1's 46.84) and the trade is the whole point. C1 and C4
  share the same August `stage1` and `stage2_dc_llava` ancestors, so the only
  difference is whether stage 3 ran.

**Result, read against the rule fixed above — 2026-09-23.** Report
`audits/s1_C_posthoc.json`; the frozen gates printed identical to 09-20, so the
post-hoc flag left the pre-registered report untouched.

| panel | endpoint | C4 − C1 [CI95] | LB5 |
|---|---|---|---|
| primary jv/mn/ga | Δ_ground | **+1.32 [−1.13, +3.93]** | −0.72 |
| primary jv/mn/ga | U | +2.57 [−0.11, +5.26] | +0.32 |
| cvqa-jv | Δ_ground | −0.34 [−5.52, +4.99] | −4.65 |
| cvqa-mn | Δ_ground | +1.71 [−1.65, +5.14] | −1.15 |
| cvqa-ga | Δ_ground | +2.45 [−1.60, +6.53] | −0.99 |
| si-secondary | Δ_ground | −2.07 [−8.12, +4.07] | −7.10 |
| bn-control | Δ_ground | −0.47 [−5.27, +4.54] | −4.43 |
| xgqa-bn | Δ_ground | **−12.39 [−13.61, −11.10]** | −13.41 |
| xgqa-bn | U | **−34.54 [−36.09, −33.00]** | −35.82 |

**Verdict: the middle branch. No difference was detected on the declared
endpoint.** LB5(C4 − C1) on Δ_ground is −0.72, not above zero, and the interval
covers zero on the primary panel and on all five per-unit panels. So the claim
this contrast was computed to test — that the untrained composition *grounds the
CVQA targets better* than the stage-3-trained one — **is not supported**, and by
the rule it is removed from `JOINT_ARCHITECTURE.md`, from `SCIENCE.md` and from
anything sent to Maryam. It was never a gate and nothing else changes.

**What the contrast does establish, and it is the more useful statement.** The
asymmetry is enormous and one-sided: stage-3 VQA supervision in Bengali buys
**+12.39 [+11.10, +13.61]** of grounding and **+34.54 [+33.00, +36.09]** of
utility on the source benchmark, while its effect on culture-specific target
grounding is **indistinguishable from zero and bounded within about ±4 points**.
An arm that received no VQA supervision at all is statistically
indistinguishable from the trained arm on the targets while being 34.5 points
worse on the source task. That is the in-distribution reading, now with a paired
interval instead of a level comparison, and it is what transfers to Approach 1's
CVQA problem.

**Secondary, suggestive, not claimed.** Target utility favours C4 by +2.57 with
a one-sided lower bound of +0.32. Utility was not the declared endpoint, the
two-sided interval includes zero by 0.11, and an untrained arm's raw accuracy is
exactly where a language prior would show up, which is why this project reads
Δ_ground first. Mongolian's utility (+4.17, LB5 +0.61) is the only per-unit cell
with a lower bound above zero, out of twelve.

### Collaborator results: Approach 1 with matched resolution, open-ended CVQA, TTT and an English ceiling — 2026-09-23

Reported by Maryam in chat on 2026-09-23 (not from a file in this repo, so the
provenance is her message; her code is on the `parallel` branch). Every row
below reproduces the average she printed, so the transcription is verified;
what an average cannot verify is the per-language order, which is taken from her
own column headers. Three changes on her side: CVQA scored two ways
(open-ended average log-probability per option, and closed-ended logits over the
letters A–D), baseline and a1 evaluated at the **same** resolution after she
found `max_pixels` differed between them, and two new references —
translate-then-test with NLLB at inference, and an English upper bound (xGQA's
own `EN.jsonl`, CVQA's human-translated `Translated Question`).

| xGQA, 7 languages, macro | avg |
|---|---|
| direct (baseline, matched resolution) | 51.39 |
| translate-then-test | 51.26 |
| **a1** | **57.67** |
| English gold (ceiling) | 58.70 |

| CVQA open-ended, 10 languages, macro | avg | jv/si/mn/ga | other 6 |
|---|---|---|---|
| direct | 39.16 | 35.55 | 41.57 |
| translate-then-test | **42.73** | 37.77 | 46.04 |
| a1 | 38.53 | 35.51 | 40.55 |
| English (ceiling) | 44.48 | 40.44 | 47.18 |

| CVQA closed-ended (letters) | avg |
|---|---|
| direct | 66.89 |
| translate-then-test | 66.50 |
| a1 | 55.26 |

**Readings.**

- **xGQA is a result.** a1 is +6.28 over the matched baseline and +6.41 over
  translate-then-test, and sits 1.03 below the English ceiling: it recovers 86%
  of the language gap. TTT adds nothing there (−0.13). The claim this supports
  is that the encoder's continuous representation beats its own discrete
  translation output and nearly matches gold English.
- **CVQA is the crux.** a1 is −0.63 against its own matched baseline and −4.20
  against TTT; it recovers −12% of the gap to the ceiling. Per group it is
  **flat on jv/si/mn/ga** (35.51 against 35.55) and slightly negative on the
  other six, with the damage concentrated in bn (−3.14) and id (−5.58).
- **This is our Block C pattern on a different backbone.** The post-hoc C4 − C1
  contrast above puts stage-3 VQA supervision's grounding benefit entirely on
  the source benchmark (+12.39) with a null on culture-specific targets
  (+1.32 [−1.13, +3.93]). Her stage 3 trains on NLLB-translated GQA, so its
  supervision has xGQA's shape; it gains 6.28 there and is flat on CVQA. Two
  frozen-backbone systems, two connector designs, same asymmetry.
- **Closed-ended is a protocol effect, and a liability.** The baseline scores
  +27.73 higher under letters than under open-ended scoring (66.89 against
  39.16), so CVQA's apparent difficulty is substantially protocol. Under letters
  a1 is **−11.63** below its own baseline: the mapping does not merely fail to
  help, it removes a capability the frozen backbone has, which her explanation
  (stage 3 trains an open-ended format) accounts for but does not excuse. Both
  protocols go in the paper.
- **Why TTT is competitive on CVQA and useless on xGQA.** *(Corrected
  2026-09-26 — the original claim, kept visible: "xGQA's non-English questions
  are machine translations of English, so translating them back is translation of
  a translation". That is wrong. xGQA's questions were **manually** translated by
  fluent university students with independent spot-check verification, on GQA's
  balanced test-dev split, 12,578 questions over 398 images — verified in the
  paper, Pfeiffer et al., Findings ACL 2022.)* The corrected mechanism is
  translationese, not MT noise: xGQA's target questions are human translations
  **from English**, so they carry English-derived structure, while CVQA's are
  natively authored. TTT on xGQA is therefore a single NLLB pass over
  translationese and still loses 7.44 against the original English, whereas on
  CVQA it translates natural source text once and lands 1.75 from a
  human-translated ceiling. The substantive point survives — xGQA is friendlier
  to a method that recovers English-like structure, CVQA is not — but it is **not
  ours to claim as a finding**: translation artifacts in cross-lingual VQA and
  their effect on translate-test are the subject of Ahn et al., "Translation
  Deserves Better: Analyzing Translation Artifacts in Cross-lingual Visual
  Question Answering" (arXiv 2406.02331), which also proposes a data-augmentation
  remedy. We cite it and contribute the comparison it does not make: mapping
  versus translate-test versus the backbone itself, on identical items.

**Protocol status after her change.** Her open-ended CVQA scoring — average
log-probability per option — is exactly this project's convention
(`Approach2/evaluate_cvqa.py` scores length-normalized mean per-token
log-probability), so **her open-ended CVQA numbers and ours are now comparable**
and the concern recorded on 09-20 is resolved by her change, not by ours. The
letter numbers remain incomparable with anything of ours. What still differs is
the image copy and, for the Qwen arm only, the resolution.

| CVQA open-ended, 10 languages, macro | avg |
|---|---|
| **v4 (Approach 2, frozen stack + 58M)** | **43.42** |
| Qwen3-VL zero-shot, our port, default resolution | 40.75 |
| Qwen3-VL zero-shot, hers, matched to a1 | 39.16 |
| a1 | 38.53 |

| xGQA, macro | avg |
|---|---|
| **a1** | **57.67** |
| Qwen3-VL zero-shot (our port / hers) | 53.00 / 51.39 |
| v4 (Approach 2) | 49.66 |

**Her ask**: raise a1 on CVQA. The levers, with the measurement that predicts
each, are in `JOINT_ARCHITECTURE.md` §4. One fairness point to settle first: she
matched the baseline **down** to a1's resolution, and a reviewer will ask
whether the baseline was handicapped. We hold the baseline at the higher
resolution already (xGQA 53.00, CVQA 40.75); a1 still wins xGQA by +4.67 there,
which makes that claim robust, while CVQA becomes −2.22 instead of −0.63.
Reporting both resolutions is strictly better for the paper than reporting one.

### Environment guard: a library that imports but has no dist-info — 2026-09-23

Preparing the C1 seed-14 submission aborted with "no version recorded for
pillow" although the venv was active and the other four packages resolved. The
cause is metadata, not a missing library: the cluster venv's pillow
**9.5.0.post2** imports and works, and its dist-info is not discoverable, so
`importlib.metadata.version` reports it absent. Nothing was installed.
`_package_version` now falls back to the imported module's `__version__`, with
`pillow → PIL` as the one name whose import differs from the recorded name; a
package that is genuinely absent still reads None because the import fails too.
Preparation and the allocation resolve it identically, so the manifest
comparison that the guard exists to protect (job 20659537, 09-09) is unaffected.
Test: `tests/test_environment_record.py`.

**Environment drift found the same day, and it is not only metadata.** The C1
seed-13 submission froze **pillow 12.1.0+computecanada**; the venv today has
**9.5.0.post2**, installed without discoverable dist-info. So pillow was
downgraded at some point after 2026-09-14, and the missing metadata was only the
symptom that exposed it. Pillow decodes every image, which is the boundary this
project already pays attention to: re-encoding CVQA moved pixels by 11–28/255,
flipped near-tied items and moved one cell about a point (09-12). Training C1
seeds 14 and 15 under 9.5.0 would therefore vary the seed **and** the decoding
path, and no contrast may pair numbers across that boundary. Pillow is restored
to 12.1.0 before the seeds are prepared, so all three share one decoding path.
The same question applies to the separate `$SCRATCH/venvs/qwen` environment,
whose August runs are the reference for the new question-blind arm; its pillow
is checked before that arm's numbers are paired with them.

### Seed replication of the C4 − C1 contrast: grid and reader — 2026-09-23

The post-hoc contrast above rests on one C1 trajectory, which CLAUDE.md does not
accept for a recipe claim, so C1 is retrained at seeds 14 and 15 (jobs
**21652015** and **21652017**, submitted 2026-09-23) and read as a spread.

- **Grid**: `s1_plan.py --block C` gained `--arm-seed` and `--arms`, so one arm
  at one training seed can be planned on its own. C1 alone is 30 cells (CVQA
  jv/mn/ga/si/bn and xGQA-bn × correct, three shuffles, gray) against the
  block's 150, about 3 h instead of 15. The evaluator's own `--seed` stays 13
  whatever the arm seed is, because it generates the shuffled-image maps and a
  replicate must reuse the maps its reference cells were scored with; otherwise
  the contrast stops being paired. C4 needs no replication: it is untrained, so
  it contributes the same cells to every seed's contrast.
- **Reader**: `analysis/c1_seed_spread.py` (+7 tests) reports C4 − C1 per seed on
  both endpoints with its own image-cluster interval, then the mean, SD and
  range across seeds, and states in the artifact that each interval excludes
  training variance and that the across-seed spread with three fixed seeds is a
  range and not a population SD. It refuses a replicate whose item universe,
  assigned images or regenerated shuffle-map hashes differ from the reference's,
  which is the failure that would silently turn a replicate into a different
  experiment.
- The artifact carries `status: post-hoc and exploratory ... no gate input`, so
  the seeds cannot quietly promote the contrast to a confirmatory result.

**Four launcher gaps found while submitting the replicates, all of one kind.**
`c1_seed.sh` failed four times before it worked, each time because the new
launcher did not carry context the older ones did: no active venv; the Block A
gate read from the gitignored `outputs/` copy instead of the committed audit (the
example in `S1_IMPLEMENTATION.md` carried that wrong path since 09-14 and is now
corrected); an uncommitted audit file making the tree dirty; and a login shell
without `HF_HOME`, `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, which preparation
needs because it reads each frozen model's config to record its revision. All
four now live inside the script and fail with a one-line message instead of a
traceback. The dirty-tree stop is a consequence of removing the launchers'
auto-commit and works as intended: harvested files are committed by hand from a
login node.

### Intervention WC50, registered before the data exists — 2026-09-23

The first experiment of the joint line that could turn a diagnosis into a fix.
Block C located stage-3 supervision's grounding benefit entirely on the
benchmark that shares its shape (+12.39 on xGQA-bn, a null of +1.32
[−1.13, +3.93] on the CVQA targets), and Maryam's a1 reproduces the split on a
frozen VLM (+6.28 xGQA, flat CVQA). If the supervision's **distribution** is what
confines the gain, culturally grounded supervision should move CVQA.

**Arm WC50.** The C1 recipe with one thing changed: half the NLLB-translated GQA
rows are replaced by WorldCuisines task-1 rows in **Bengali**, the donor stage 3
already uses, with the total row count held fixed. `build_worldcuisines.py`
(+9 tests) builds them into the stage-3 schema, caching one image per dish and
capping questions per dish so a few foods cannot carry the sample.

**Zero-shot integrity, the reason that file has a guard.** WorldCuisines ships
native Javanese and Sinhala. jv/mn/ga/si are this project's zero-shot targets, so
one Javanese training row would end the zero-shot claim for Javanese and make
every transfer number incomparable with the record. `--lang` refuses those
languages outright; only donors with a recorded NLLB tag are accepted.

**Control.** C1 itself, seeds 13/14/15, already trained. WC50 and C1 share
stage 1, stage 2, the trainer, the environment and the item count.

**Prediction, and what refutes it.** Pass: LB5(Δ_ground(WC50) − Δ_ground(C1)) > 0
on CVQA jv/mn/ga pooled, **and** the source task retained, UB95(U(C1) − U(WC50))
on xGQA-bn < δ = 1.0. Refuted if the grounding interval covers zero. **A
refutation will not separate two causes**, and this is stated before the run:
either the supervision's distribution is not what confines the gain, or the food
domain is too narrow to reach CVQA's other categories. Distinguishing them needs
a second, non-food culturally grounded source, which does not exist with a
training split today.

**How the instrument could fail, at both ends.** It can bottom out: CVQA is
substantially answerable without the image (Qwen zero-shot ΔV +7.00 against
+29.80 on xGQA), so a prior-dominated benchmark can mask a real grounding gain —
the gray arm is what shows this. And it can saturate downwards: halving the GQA
rows may degrade the short-answer format enough to hide any gain, which xGQA-bn
utility detects, since a format collapse costs the source task too.

**Reading.** Exploratory, one seed, no gate. Same 30-cell grid as a C1 replicate
(CVQA jv/mn/ga/si/bn and xGQA-bn × correct, three shuffles, gray) and the same
paired image-cluster bootstrap. WC50 is not an S1 arm: the frozen Block C
contract is untouched, and the arm is trained through the legacy stage-3 launcher
with `DATA_PATH`, mirroring C1's flags exactly so the data is the only variable.

**WC50's launcher, and the one compromise in it.** `job-scripts/train_wc50.sh`
copies every flag `s1_train_submit.py` passes for arm C1 — `--s1`, the same two
warm-start checkpoints, `--vis-layers 9,18,-1`, two epochs, seed 13, batch 2,
grad-accum 16, lr 2e-5, `--save-steps 200` — so `--data-path` is the only
difference. The three frozen models are left at the trainer's defaults, which are
the same ids C1 records (`google/gemma-2-9b-it`,
`facebook/nllb-200-distilled-600M`, `google/siglip2-so400m-patch14-384`),
verified in the trainer's argument defaults rather than assumed. Like the S1
launcher it runs from a detached worktree of HEAD, so a pull cannot change a
queued job, and it prints the row counts per source before training and refuses a
file that carries only one source.

The compromise: the trainer takes **one** `--images-dir`, and WC50's rows draw on
two image sets. The WorldCuisines images are therefore cached into the GQA image
directory under a `wc_` prefix, which cannot collide with GQA's numeric ids and is
undone with `rm wc_*.jpg`. The alternative, a directory of symlinks to both sets,
would add ~700k inodes against a ~1M scratch quota.

### A job that evaluated nothing reported success — 2026-09-25

Jobs **21651431** (CVQA question-blind) and **21651721** (the 09-23 parity
re-measurement) both finished `COMPLETED 0:0`, in six seconds and one second,
having evaluated nothing. The cause was an edit that never landed: the
`BLIND_QUESTION` and `RUN_TAG` logic was added to `baseline_qwen.sh`'s header but
the matching change inside `run_one` silently failed to apply, so the suffix never
reached the output name, every cell found August's summary at the name it was
about to write, and the launcher's idempotence — which exists so a re-run only
fills gaps — skipped all twenty. Two days of queue time bought nothing.

Three changes, so this class of failure cannot repeat quietly:

- **A no-op run is now a failure.** The launcher counts cells evaluated and
  skipped, prints both, and exits non-zero when nothing ran, naming the knobs
  (`BLIND_QUESTION`, `RUN_TAG`, `MAX_PIXELS`) that may not have reached the output
  name. Success in `sacct` now means work happened.
- **Each skip prints the filename it matched**, so a wrong name is visible in the
  log instead of looking like completed work.
- **The launcher is dry-run before submission**, with a stubbed `python` and a
  temporary `DT`, checking the names it would write. Both paths were verified
  this way before resubmitting, and the exercise also found that
  `"${EMPTY[@]}"` under `set -u` aborts on bash 3.2, where these dry runs happen.

The two C1 seed replicates from the same evening are unaffected: 21652015 and
21652017 trained for 3 h 28 and 3 h 27 and wrote their completion markers.

**Harvest is one line now — 2026-09-26.** Removing the launchers' auto-commit
left a manual step after every job, and a dirty tree blocks the next S1
preparation, which cost two failed submissions on 09-23.
`job-scripts/harvest.sh` commits and pushes `Approach2/results` and
`Approach2/audits`, and only those: it refuses when anything else is
uncommitted, so an unfinished code change can never be swept into the commit a
submission then freezes. The message is built from the `slurm_job_id` each
summary carries, so the record names the runs rather than a date. Tested on a
scratch repository in four cases: results only, nothing new, a code file also
dirty, and an explicit message.

### CVQA's native question is a net distractor for the zero-shot VLM — 2026-09-26

Two runs, jobs **21809906** (question-blind) and **21809907** (a re-measurement
of the with-question arm on the same day and machine). Reports
`audits/arch_compare_cvqa_question_blind.json`; 10 languages, 2,943 items over
1,370 image clusters, blind control on every cell.

**First, the parity check passed exactly.** The with-question re-measurement
reproduces the August run in all 20 cells: **0 of 3,143 predictions differ,
score drift 0.000, identical accuracy per language**. The `$SCRATCH/venvs/qwen`
pillow question raised on 09-23 is therefore closed for this path, and the
question-blind arm is comparable with the August baseline as well as with today's.

| language | n | with question | question removed | Δ | ΔV with | ΔV without |
|---|---|---|---|---|---|---|
| bn | 286 | 38.46 | 41.26 | +2.80 | +5.59 | +11.89 |
| ru | 200 | 41.00 | 47.50 | +6.50 | +6.00 | +16.50 |
| zh | 311 | 47.59 | 49.20 | +1.61 | +11.25 | +12.54 |
| pt | 284 | 46.83 | 47.18 | +0.35 | +10.92 | +12.32 |
| id | 412 | 41.50 | 37.62 | −3.88 | +7.04 | +8.74 |
| ko | 290 | 44.14 | 45.86 | +1.72 | +8.28 | +11.38 |
| jv | 297 | 38.72 | 38.38 | −0.34 | +5.39 | +6.06 |
| mn | 312 | 36.86 | 38.46 | +1.60 | +2.24 | +5.77 |
| si | 225 | 39.56 | 42.22 | +2.67 | +6.22 | +12.44 |
| ga | 326 | 32.82 | 38.34 | +5.52 | +6.75 | +15.34 |
| **pooled** | 2,943 | 40.71 | **42.20** | **+1.50 [−0.03, +3.07]** | +7.00 | **+11.01** |

Exact McNemar on full accuracy: 300 items only the question-blind arm gets, 256
only the with-question arm, **p = 0.068**. On the visual endpoint the difference
is unambiguous: **ΔV +4.01 [+2.11, +5.90]**, and ΔV rises in **all ten**
languages. Removing the question helps full accuracy in 8 of 10; Indonesian
(−3.88) and Javanese (−0.34) are the exceptions.

**Reading.** Maryam predicted on 09-23 that four options plus an image might be
answerable without the native question. Measured, it is stronger than that: under
CVQA's open-ended protocol the question is a **net distractor** for the zero-shot
VLM, and the model uses the image *more* when the question is gone. The
mechanism this is consistent with is that without a question the model becomes a
plausibility ranker over the four choices given the image, and that strategy
beats reading a question it must also ground.

**What it does not say.** Our protocol never shows the choices in the prompt —
they are scored as continuations — so the question-blind prompt is a degenerate
`Question: ` with the content removed, the text-side twin of the gray canvas.
This is a statement about this protocol on this backbone, not about CVQA as a
dataset, and the letter protocol may behave differently; Maryam has those
numbers. It says nothing yet about a system *trained* to use the question.

**Consequence for the paper, and it is a large one.** A method whose selling
point is better multilingual question understanding has very little headroom to
demonstrate it on this benchmark, because the benchmark rewards ignoring the
question. That is a candidate explanation for a1 being flat on CVQA while gaining
+6.28 on xGQA, independent of anything about its architecture. Every CVQA number
in the paper is therefore reported with **two** blind arms, gray canvas and
question removed, which bound what the benchmark measures from both sides.

**The cheap follow-up that decides it:** run the same question-blind arm on a
trained system — v4 on our side, a1 on Maryam's. If a trained system also
improves without the question, the benchmark is not exercising the pathway either
method is built to improve, and the paper says so with numbers.

**The follow-up is implemented — 2026-09-26.** `eval_runtime.py` gained
`--blind-question`, which empties the question on **both** paths it takes in this
architecture, Gemma's prompt and the NLLB branch; blinding only one would
reproduce Block A's A2 or A3 rather than the control. The written row records the
empty question too, so a question-blind file cannot pass a parity check against a
real cell by claiming a question it never showed. The manifest records the flag
automatically (`arguments` is the full argument namespace), and the image
condition label is untouched, because what changed is the text, not the image.

`job-scripts/qblind_v4.sh` runs the arm: the Bengali donor checkpoint evaluated
zero-shot on jv/mn/ga/si, both question conditions and both image conditions, 16
cells in one allocation, about 1.5 h. Both question conditions run **today**
rather than pairing against the August with-question numbers, because CVQA's
real-image cells drift across that boundary and pairing today against today
avoids the question. Dry-run locally with a stubbed `python` before submission,
which is also how the bash 3.2 empty-array trap was caught again.

### Literature check before the framing hardens — 2026-09-26

Three of the things this line was about to present as findings are wholly or
partly published. Checked by reading abstracts and, where it mattered, the paper
itself, per the rule against asking a summarizer a leading question.

- **CVQA's own paper already warns about the option shortcut.** It states that
  annotators were instructed to make questions answerable *without* the multiple
  choices, and that its open-ended evaluation exposes models using the options as
  a shortcut instead of grounding the image and question. So the question-blind
  result of 2026-09-26 is not the discovery that the shortcut exists. **It is a
  quantification of it**: per language, with a gray-canvas control that separates
  image-driven from prior-driven answering, and with the finding that the
  shortcut score **exceeds** the with-question score (+1.50, and ΔV +4.01 in all
  ten languages). That reframing is strictly better for the paper, because it
  connects the measurement to the benchmark authors' own stated caveat rather
  than picking a fight with the benchmark.
- **Translation artifacts in cross-lingual VQA are established work** (Ahn et
  al., arXiv 2406.02331), including their effect on translate-test and an
  augmentation remedy. Cited, not claimed. Our contribution next to it is the
  comparison it does not make: a mapping into a frozen backbone versus
  translate-then-test versus the backbone itself, on identical items with two
  blind arms.
- **MERLIN** (arXiv 2509.08105) is the nearest architectural relative — a frozen
  multilingual encoder and a light connector into a frozen LLM, trained as a
  multi-stage curriculum — and it is already a checked-out baseline in this
  project. A 2025 survey of multilingual vision-language models (arXiv
  2509.22123) is the positioning source to mine before the related-work section
  is written.

What survives as ours, stated plainly so it can be attacked: the controlled
cross-architecture comparison on identical items; the benchmark-shape result that
stage-3 supervision buys the source-shaped benchmark and produces a null on
culture-specific targets, replicated on two different frozen backbones with a
paired interval; and the question-blind measurement on a *trained* system, which
is still running.

### Three papers Santiago brought, and what each does to the plan — 2026-09-26

- **Pangea** (arXiv 2410.16153): a fully open multilingual MLLM over 39
  languages, trained on a 6M instruction set mixing English, machine-translated
  and culturally relevant multimodal tasks, evaluated on its own 14-dataset
  PangeaBench across 47 languages. This is the well-resourced route, and it is
  the baseline that shows what scale buys. Cite as the contrast to a frozen stack
  with 58M trainable parameters and no target-language multimodal supervision;
  check whether PangeaBench already contains xGQA and CVQA, because if it does,
  aligning to it costs nothing and buys comparability.

- **CulturalGround / CulturalPangea** (arXiv 2508.07414, EMNLP 2025), and this
  one changes an experiment. They build **22M open-ended plus 8M multiple-choice
  culturally grounded VQA pairs over 42 countries and 39 languages**, from
  Wikidata entities with Wikimedia Commons images, and train CulturalPangea on
  it. Two consequences.

  **It supersedes WorldCuisines as the intervention's data.** The WC50
  registration of 2026-09-23 named its own weakness: WorldCuisines is food-only,
  so a null could mean either that the supervision's distribution is not the
  cause or that one domain is too narrow, and the two could not be separated.
  CulturalGround is broad-domain across 42 countries, which removes that
  ambiguity; it ships **per-country image archives**, so the Wikimedia
  thumbnail-width and rate-limit problems disappear along with the scraping; and
  it is public at `neulab/CulturalGround`. The intervention is rebuilt on it.

  **It also narrows what we may claim.** "Culturally grounded supervision helps
  culture-specific VQA" is their result, at 22M pairs with full instruction
  tuning. Ours cannot be that. What is still unasked is the dose-and-mechanism
  question our compute can actually answer: **does a small, fixed budget of
  culturally grounded supervision — on the order of 15k pairs, replacing an equal
  number of translated-GQA rows — move culture-specific transfer in a frozen
  stack whose only trainable part is a 58M connector?** That is an efficiency
  claim about a frozen architecture, not a scale claim, and it is the honest
  version of the experiment.

- **ANCHOR** (arXiv 2608.15085, August 2026, after the assistant's knowledge
  cutoff): argues that non-English visual reasoning degrades because of a
  **temporal misalignment** inside the model — text is mapped into an English
  semantic space in early layers while visual representations have not yet
  matured, leaving vision functionally invisible exactly when the translation
  happens — and proposes Proactive Visual Anchoring, with mechanistic
  interventions, evaluated on XMMMU, MaXM and **CVQA**.

  This is the closest thing to a mechanism for our largest result. If a text
  representation is injected early and vision is not yet available to constrain
  it, then removing the question should let vision dominate, which is what the
  question-blind arm measured (+1.50 accuracy, ΔV +4.01 in all ten languages).
  Our measurement corroborates an independently proposed mechanism, which is
  worth more than either alone — and it raises the bar: the paper must cite
  ANCHOR and say plainly which part is measurement and which part is mechanism
  borrowed from them. It also shares CVQA with us, so it is a direct comparison
  point.

**Net effect on the plan.** The intervention is rebuilt on CulturalGround with a
fixed small dose and re-registered before it runs; WorldCuisines stays as a
fallback and as an evaluation set Maryam already wired. Nothing about the
question-blind arms changes, and they remain the part of this work nobody has
measured.

### Intervention CG50, re-registered on CulturalGround before the data exists — 2026-09-26

Supersedes the WC50 registration of 2026-09-23, which stays in the record. Same
experiment, better data: WorldCuisines was food-only and its registration named
that as an unresolvable confound; CulturalGround is broad-domain over 42
countries, ships per-country image archives, and is Apache-2.0.

**Arm CG50.** The C1 recipe with one thing changed: half the NLLB-translated GQA
rows replaced by CulturalGround refined open-ended rows **in Bengali**, the donor
stage 3 already uses, with the total row count held fixed.
`build_culturalground.py` (+11 tests) selects them, extracts only the images it
needs with `extractfile()` — never `extractall()`, and a test pins that a
`../../` member does not escape — and emits the stage-3 schema with a `cg_`
prefix that cannot collide with GQA's numeric ids.

**Control.** C1 itself, seeds 13/14/15, already trained; CG50 and C1 share
stage 1, stage 2, the trainer, the environment and the item count.

**What this may claim, given CulturalPangea exists.** That culturally grounded
supervision helps culture-specific VQA is Nyandwi et al.'s result at 22M pairs
with full instruction tuning, and this arm cannot and does not restate it. The
question here is the one their scale leaves open: **whether a small fixed dose,
replacing rather than adding, moves culture-specific transfer when the only
trainable part is a 58M connector between three frozen models.** That is an
efficiency and mechanism claim about a frozen architecture.

**Prediction and refutation.** Pass: LB5(Δ_ground(CG50) − Δ_ground(C1)) > 0 on
CVQA jv/mn/ga pooled, **and** the source task retained, UB95(U(C1) − U(CG50)) on
xGQA-bn < δ = 1.0. Refuted if the grounding interval covers zero. Unlike WC50,
a refutation is now interpretable: with broad-domain supervision there is no
"the domain was too narrow" escape, so a null says the supervision's distribution
is not what confines the gain in this architecture.

**How the instrument could fail, at both ends.** It can bottom out, because CVQA
is substantially answerable without the image and, as of 2026-09-26, better
answered without the question; the gray and question-blind arms are what show
this. It can also saturate downwards if halving the GQA rows degrades the
short-answer format enough to hide a gain, which xGQA-bn utility detects.

**Leakage to check before the run, not after.** CulturalGround's images come from
Wikimedia Commons and CVQA's are contributed by its annotators, so file-level
overlap is unlikely but must be verified by hash over the built images against
the CVQA panel. Entity-level overlap — the same dish or landmark, a different
photograph — is not leakage but is a distribution match, and the paper states it.

**Reading.** Exploratory, one seed, no gate. Same 30-cell grid as a C1 replicate
and the same paired image-cluster bootstrap. CG50 is not an S1 arm; the frozen
Block C contract is untouched and it trains through `train_wc50.sh` with
`DATA_PATH` pointed at the mixed file.

### The proposal is the merged architecture, and the findings become its ablation — 2026-09-26

Santiago's decision, reaffirmed after the literature check. The paper proposes an
architecture. What changes from the 09-20 framing is **which** architecture: not
Approach 1 as it stands, because a frozen multilingual encoder with a light
connector into a frozen LLM is MERLIN (arXiv 2509.08105), and with Pangea and
CulturalPangea also on the table that claim does not survive review. Approach 1's
+6.28 on xGQA stays as a strong *result* whose method is not new.

**The proposal: two visual experts, complementary by image distribution, in a
fully frozen stack.** Frozen NLLB text bridge and frozen SigLIP2-so400m dense
layers 9/18/−1, each through its own trainable mapping, into a frozen Qwen3-VL
whose native tower and DeepStack are kept. The motivation is measured, not
argued:

| stream | ΔV on xGQA | ΔV on CVQA |
|---|---|---|
| Qwen3-VL native tower | **+29.80** | +7.00 |
| SigLIP2 dense 9/18/−1 (ours) | +17.39 | **+10.23** |

Each tower wins on a different image distribution — Qwen's on GQA's Western
imagery, ours on locally sourced culture-specific imagery — and the literature
check found no work combining them. The claim is therefore about **complementary
frozen visual experts for culturally grounded multilingual VQA**, and its
ablation is obvious: remove each stream and watch which benchmark falls.

**The three measured findings move from thesis to supporting role.** Supervision
buying the source-shaped benchmark with a null on culture-specific targets is the
*why* an architectural change is needed rather than more data of the same shape.
The two benchmarks disagreeing, each tower winning one, is the *why this*
architecture. The two blind arms, image and question, are *how* each stream is
shown to carry signal rather than a prior.

**Cost and the blocker.** Two new trainings, not four: `MLP_txt` warm-starts from
Maryam's Stage 2 checkpoint, so only the SigLIP2 vision mapping into Qwen's
embedding space has to be aligned from scratch, followed by the joint stage 3.
About 20–25 GPU-h plus evaluation, which fits the remaining 16 days **if her
checkpoints arrive this week**. They are already the first item of the message to
her.

**The risk, stated before the run.** If the merged system does not beat both
baselines on at least CVQA, the paper holds an architecture proposal with a null.
The fallback is then the controlled-comparison paper — the three findings as the
thesis rather than the ablation, plus the measurement protocol — which is weaker
but publishable, and COLING accepts evaluation and analysis work explicitly.

### The merged architecture's trainable half, both injection modes — 2026-09-26

`Approach2/merged/model.py`, with `tests/test_merged_model.py` (18 CPU tests, no
downloads) and `merged/verify_qwen_api.py`. Both modes Santiago asked for are
implemented, because where the second expert enters is then a measured variable
rather than a guess, and ANCHOR predicts the answer: if text is mapped into an
English semantic space before visual representations mature, early injection
should beat a prefix.

- **prefix**: the three SigLIP2 layers are concatenated, projected once to the
  decoder's hidden size, average-pooled from 27×27 to 12×12 and emitted as 144
  soft tokens plus a boundary. Qwen's forward is untouched, and removing the
  stream leaves **exactly** Approach 1, so that ablation is a single variable by
  construction. Pooling is parameter-free deliberately: a learned pooler would be
  a second thing to train and a second explanation for any gain.
- **early**: each SigLIP2 layer gets its own projection and is added into one of
  decoder layers 0/1/2 at the positions of Qwen's native visual tokens, after
  bilinear resampling from SigLIP2's fixed 27×27 onto Qwen's resolution-dependent
  merged grid. Shallow-to-early is the correspondence DenseConnector and DeepStack
  already use, so the pairing has a precedent rather than being arbitrary. The
  hooks live in a context manager: a pre-hook that outlived its forward pass would
  apply stale features to the next batch and still train to a plausible loss.
- **No gate on either path.** A trained zero-initialised prefix gate was measured
  and rejected here (D7, xGQA 19.41), so the streams are combined by plain
  addition and whether the LLM ignores a redundant stream is answered by the
  ablation instead of hidden behind a learned scalar.

**What is tested and what is not.** The tests cover pooling, resampling, that an
injection touches only the masked positions and adds rather than replaces, that a
mask disagreeing with the grid aborts, that hooks are removed, that only the
expert carries gradients, and every refusal. They run on CPU against a stub
decoder, so they validate the mechanics and **not** the two Qwen-specific
assumptions, which `verify_qwen_api.py` checks against the installed transformers
by counting image-pad ids against the merged grid the config predicts. Nothing
here has run on a GPU yet; the assistant has no torch locally, so the suite is
run on the cluster before any training.

### Qwen's layout verified, and three design decisions the verification forced — 2026-09-29

`verify_qwen_api.py` passed in the m2-align venv, after `AutoProcessor` turned out
to need torchvision and therefore sympy — a dependency the rest of this pipeline
never exercised, because our evaluators use the tokenizer and PIL directly. For a
448×448 image: `image_grid_thw = (1, 28, 28)`, `spatial_merge_size = 2`, merged
grid **14×14 = 196 tokens**, and the image-pad id appears exactly 196 times.
Decoder hidden size **4096**, 36 layers. Both assumptions hold, so early injection
lands where it is meant to.

Three decisions follow, all recorded before any training.

- **A prefix cannot be prepended to `inputs_embeds`.** Qwen builds its visual
  embeddings inside its own forward from `pixel_values` and scatters them at the
  image-pad positions, so handing it ready-made embeddings turns the native expert
  off — and the native expert is the other half of the architecture. The sequence
  therefore reserves placeholder tokens and their layer-0 embeddings are
  **replaced**. One mechanism now serves both modes: prefix replaces at reserved
  positions in layer 0, early adds at the native visual positions in layers 0/1/2.
  Positions and rope stay Qwen's own.
- **The processor runs at a fixed resolution.** Early injection resamples onto a
  grid that depends on the image's size, so a batch of differently sized images
  would need a different resample per example. Pinning `min_pixels == max_pixels`
  makes the grid constant and makes every comparison resolution-matched by
  construction, which is the fairness point Maryam raised on 09-23.
- **During vision alignment the native pathway gets a gray canvas.** If Qwen sees
  the real image through its own tower it can caption from that alone and the new
  mapping gets no gradient. Removing the image entirely is not an option for early
  mode, because the injection needs the native visual positions to exist. A gray
  canvas gives positions without content, so the new stream has to supply it — and
  doing it in both modes leaves exactly one difference between the two runs.

Sizes worth reporting: the prefix is 144 pooled tokens plus a boundary against
Qwen's own 196 at this resolution, so it roughly doubles the visual budget. That
is the cost an efficiency claim has to state. Pooling 27×27 → 12×12 is a new
decision, not inherited: our Gemma stack passes all 729 patches, which Qwen's
context cannot afford next to its own block. If the result is null, the obvious
sensitivity check is a larger prefix.

Code: `merged/bridge.py` composes the frozen pair with the expert and isolates the
third Qwen assumption in `resolve_decoder_layers`, which fails naming the model's
children rather than injecting into the wrong module. Tests:
`tests/test_merged_bridge.py`, on stub models, check that each mode writes only
where it should, that a reservation mismatch aborts, that only the expert is
trainable and only the expert is saved.

**The vision-alignment trainer — 2026-09-29.** `merged/align_vision.py` with
`tests/test_merged_align.py`. It trains the SigLIP2 expert alone on
LLaVA-Pretrain captions, reusing the `{"image_url", "target_caption"}` rows and
the `sha1(url).jpg` cache `build_llava_pretrain.py` already produces, and saves
only the expert. Three details that decide whether it trains the right thing:

- **The caption is appended to the prompt's ids** rather than passed through the
  chat template a second time, so the label mask is exactly the appended span and
  no template token is ever scored.
- **The expert is cast to the mapping's dtype at entry.** The frozen encoders run
  in bfloat16 and the mapping trains in float32 — the same split
  `Approach2/model.py` handles with an explicit `.float()`. Without it the first
  matmul raises, which was a real bug in the first draft of this file.
- **The placeholder is `<|vision_pad|>`, not the pad token.** Padding fills the
  batch, so a pad-token placeholder would make every padded position look like a
  reserved prefix position.

Tested on CPU with a stub processor: the reservation count, that only the caption
is scored, that a long caption truncates rather than disappears, that padding
never becomes a scored token, that each example keeps one image grid, and that the
split is reproducible. The loop needs a GPU and has not run.

**Both alignment runs submitted — 2026-09-29.** Jobs **22038737** (prefix) and
**22038738** (early), 40k LLaVA-Pretrain captions, one epoch, 448×448 pinned, the
gray canvas on Qwen's own tower throughout. Launched in parallel rather than
sequentially: queue time is not additive, a shared failure shows in both logs and
a mode-specific one in a single log, so running both is also the cheaper
diagnostic. What the first hour has to show is only that the loss falls; if the
mapping cannot learn to speak Qwen's embedding space, neither injection mode can,
and that is the merged architecture's one schedule risk.

### Refuted before it ran: the merged architecture is redundant by construction — 2026-09-29

A question passed to Santiago — doesn't Qwen-VL already have a SigLIP? — turned
out to be right, and further-reaching than asked. Read from our own cached
config, which is the primary evidence and cost one command:

```
Qwen3VLVisionConfig: hidden_size 1152 · depth 27 · intermediate_size 4304 ·
num_heads 16 · patch_size 16 · spatial_merge_size 2 · out_hidden_size 4096
deepstack_visual_indexes [8, 16, 24]
```

That geometry is **SigLIP2-so400m exactly**: same width, depth, MLP size and head
count as the encoder this project was going to add as a "second expert". And
`deepstack_visual_indexes [8, 16, 24]` means Qwen3-VL **already** takes three
intermediate ViT layers and injects them into its first LLM layers. The `early`
mode specified on 09-26 chose layers 9/18/−1 for the same destination: it is
DeepStack, reimplemented with a worse-aligned copy of the same encoder.

**The proposal of 09-26 is withdrawn as specified.** The original text stays in
the record. Its motivation was this table, read as evidence of complementary
towers:

| | ΔV xGQA | ΔV CVQA |
|---|---|---|
| Qwen native | +29.80 | +7.00 |
| ours | +17.39 | +10.23 |

Those arms do not differ only in the tower — they differ in the LLM, the
alignment data, the resolution and the answer format — so the per-benchmark
divergence was attributed to the encoder without isolating it. That was a
reasoning error, not a measurement error: the numbers stand, the inference from
them does not. The two alignment jobs (22038737, 22038738) were cancelled before
spending GPU on a duplicate of DeepStack. My prefix design would also have pooled
729 patches down to 144, discarding the one thing that does differ.

**What actually differs, and it is one thing.** At ~448² Qwen yields 196 merged
visual tokens while our path yields 729 unmerged: about **four times the visual
token density**, with a finer patch (14 against 16) and no spatial merge. That is
consistent with our advantage appearing on CVQA — culture-specific objects, fine
detail — and not on xGQA.

**The replacement, which is Santiago's proposal and needs no training.** Test
density directly by raising Qwen's `max_pixels`, and test it **across backbones**,
because one model's improvement is tuning while a property that holds across
frozen VLMs is a finding. Cross-backbone also decides the redundancy question
properly: if the effect is density, it should appear wherever the tower is
resolution-limited and be absent where it is not.

### Hypothesis: a culture adapter on the VLM's own visual features — 2026-09-29

Santiago's hypothesis, and the design rebuilt around it after the merged
architecture was withdrawn. It survives the redundancy objection because it is not
about a second encoder.

**The claim.** The VLM's own visual features carry more than its merger delivers
for culture-specific images, because that merger was trained jointly with the LLM
on the VLM's own distribution — English-heavy and Western-heavy — and compresses
2×2 patches into one token by design. A **second projection of the same features**,
trained on culturally grounded data and nothing else, can deliver what the merger
does not. Nothing in the VLM is unfrozen; the adapter is the only trainable part.

**Why the features are Qwen's own, not our SigLIP2.** The config settles it: their
tower has `patch_size 16` and `num_position_embeddings 2304` where
SigLIP2-so400m-384 is patch 14, so their tower **descends from** SigLIP2 and was
continuously trained with dynamic resolution and 2D-RoPE — the geometry is
identical, the weights are not. Taking their tower's features makes the encoder
identical by construction, lets the token count be matched exactly, leaves the
projection and its training data as the only difference, and costs no second
encoder. It also simplifies the code already written: the injection machinery and
its 38 tests survive; the SigLIP2 load does not.

**The arms, and what each isolates.**

| # | arm | isolates | cost |
|---|---|---|---|
| 1 | Qwen as shipped (its merger) | baseline | measured |
| 2 | Qwen at a raised `max_pixels` | **density alone**, no adapter | inference |
| 3 | adapter trained on general captions, tokens matched to 196 | does *any* second projection help? | small training |
| 4 | adapter trained on **CulturalGround**, tokens matched | **specialisation**, at matched density | small training |
| 5 | adapter cultural, unmerged | specialisation **and** density | small training |

**Predictions, fixed now.** *Specialisation*: arm 4 beats arm 1 on CVQA at matched
tokens while arm 3 does not, and the effect shrinks on a backbone already trained
on cultural data. *Density*: arm 2 captures most of the gain and arm 4 adds nothing
over it. *Neither*: both null, and the remaining difference lives in the LLM or its
alignment data, which inference cannot separate — stated as a limit, not explained
away.

**The cross-backbone test is what makes it a mechanism claim**, and it predicts a
gradient rather than a replication: larger where the backbone's training mixture is
more Western and English-heavy, smaller on CulturalPangea-7B, which trained on 22M
culturally grounded pairs. Flat everywhere means density. A gradient means
specialisation.

**Arm 2 starts with a measurement, not a job.** Raising `max_pixels` only tests
anything if there is headroom, and what the default already spends on CVQA has
never been measured — CVQA images are user photographs, often far larger than the
448 square the API check used, so the processor may already run them at high
resolution. `merged/visual_tokens.py` reports the merged token count per image at
the default and at each candidate cap, needs no GPU, and runs on a login node in
minutes. Arm 2's value comes from that table. If the default already spends on the
order of our 729, density is not the explanation and arms 3–5 carry the whole
hypothesis.

### Run plan to 10-12, all of it — 2026-10-01

Eleven days left, of which the writing needs most. Everything below is listed so
nothing is discovered missing on the last day, and each row says what blocks it.

**No dependencies, launchable now**

| # | experiment | what it isolates | cost |
|---|---|---|---|
| 1 | visual-token census on CVQA images | whether arm 2 has any headroom at all | 2 min, login node |
| 2 | `qblind_v4.sh` — question-blind on v4 | does a *trained* system also improve without the question | 1.5 h |
| 3 | Qwen CVQA at raised `max_pixels`, correct + gray | density alone | 2 h, gated by 1 |
| 4 | the same, question-blind | is the question still a distractor at higher detail | 2 h, gated by 1 |
| 5 | Qwen xGQA at raised `max_pixels` | control: density must not help everything | 3 h, gated by 1 |

3 and 4 complete a 2×2×2 for Qwen on CVQA: {default, raised} × {with question,
question-blind} × {correct, gray}; four of the eight cells are already measured.

**Needs a download first (login node, network)**

| # | experiment | what it isolates |
|---|---|---|
| 6 | CulturalPangea-7B zero-shot on CVQA, all three arms | the cross-backbone gradient: it trained on 22M cultural pairs |
| 7 | Pangea-7B, the same | its non-cultural sibling; the pair isolates the cultural data |

**Needs code not yet written**

| # | experiment | state |
|---|---|---|
| 8 | the culture adapter on Qwen's **own** tower features, arms 3/4/5 | hook moves from SigLIP2 to Qwen's tower; CulturalGround to build |
| 9 | CG50 on our own stack | registered 09-26; lower priority now that the adapter is the thesis |

**Blocked on Maryam**

| # | experiment | what is missing |
|---|---|---|
| 10 | a1's half of every comparison | her Stage 3 mapping checkpoints |
| 11 | the three-arm table at one resolution | her `min_pixels`/`max_pixels` |

**Why the census gates three jobs.** Qwen's processor default `max_pixels` is on
the order of a million pixels, which at 32 px per merged token is roughly 900–1000
visual tokens for a large photograph — *more* than the 729 our path spends. If CVQA
images already run there, density is not the explanation, arm 2 is a null by
construction, and 7 GPU-hours are saved by a two-minute measurement. Then the whole
hypothesis rests on specialisation, arms 3–5, which was the interesting half
anyway.

### Approach 1 can be trained here, with no downloads — 2026-10-01

An earlier conclusion in this file was wrong and is corrected: I searched for the
stage-1 data with `$DT` unset in Santiago's shell, found nothing, and concluded the
NLLB pairs had been purged. They had not. Searching by content from the literal
path, everything a1 needs is already on disk:

- **Stage 1**: `$DT/Stage1/data/<Language>_to_English.jsonl`, 11 languages in the
  `source`/`target` format her loader writes — Bengali and all four transfer
  targets included;
- **Stage 2**: `$DT/Stage2/data/<lang>/{wit,cc3m}_pairs.jsonl` for eleven
  languages, with the image caches, plus `cc3m/english.jsonl` and the LLaVA pairs;
- **Stage 3**: `$DT/Stage3/data/<lang>.jsonl`, which *is* her translated-GQA
  format — the same file our own stage 3 reads.

So the only cost is GPU time, and there is a scientific argument for paying it
rather than waiting: every comparison then lives in **one environment with one
trainer**. This project has lost weeks to environment boundaries and its own rules
forbid pairing numbers across them; an a1 trained here makes every contrast
internally valid without an asterisk. What it is not is *her* a1 — her +6.28 came
from her environment, so we would report ours and explain any gap.

`job-scripts/a1_train.sh` runs her three stages, one per submission, from a
**worktree** of `upstream/parallel` rather than a merge: our own Stage1-3 are an
older lineage and merging would conflict across her whole pipeline, while the
worktree also pins which commit of hers trained each checkpoint (printed and
logged). Her arguments are copied from her own launchers, with our data paths and
our output directories; wandb is dropped.

One dependency to settle before stage 1: her Stage 1 imports **deepspeed**, which
this venv does not have. The launcher checks for it and, if absent, says so and
names the alternative — her Stage 2 takes `--stage1-mapping-ckpt` as optional, so
stage 1 can be skipped, but then the text bridge never receives its text-only
alignment, which is the core of what a1 claims. That would have to be stated as a
recipe difference, not glossed.

**Stage 1 of a1 submitted — 2026-10-01.** Job **22216355**, Bengali, from a
worktree of her branch at commit `51e68b4` ("Cleaning up after incorporating
replay"). That hash is the provenance of every a1 checkpoint this line produces.
Stages 2 and 3 are queued behind it with `--dependency=afterok`, so a failure in
one does not waste the next.

The first attempt, job 22167968, died in one second on the launcher's own
deepspeed check — her Stage 1 imports it and this venv did not have it. Installed
from the Alliance wheelhouse (0.18.1, plus einops, hjson, ninja, msgpack and
py-cpuinfo); none of them are in the five packages the submission guard compares,
so no frozen S1 manifest is disturbed. The guard earned its keep: one second and
an exact message instead of a wasted allocation. A guess of mine that the failure
was a `LANG` name collision was wrong, and the rename to `A1_LANG` stands anyway,
because SLURM does re-export the shell's locale variable into the job.

**The a1 chain — 2026-10-01.** 22216355 (stage 1) → 22216717 (stage 2) →
22216731 (stage 3), Bengali, chained with `afterok` so a failure stops the rest
instead of wasting it. A duplicate stage 2 (22216715) was submitted and cancelled;
it mattered because both would have written into `outputs/a1_bn_stage2` and
clobbered each other. `squeue --format="%.10i %.10j %.30E"` is what disambiguated
them: the stage each job occupies is readable from what it waits on.

### Refuted in two minutes of CPU: density is not the explanation — 2026-10-01

The visual-token census (`merged/visual_tokens.py`, login node, no GPU) settles
arm 2 before it costs anything. On 200 CVQA images, median source size 1,437,501
pixels, Qwen3-VL at its **default** processor settings already spends:

| | median | p10 | p90 | max |
|---|---|---|---|---|
| merged visual tokens per CVQA image | **1400** | 300 | 2400 | 16224 |

Our SigLIP2 path spends a fixed **729**. So Qwen already gives the LLM roughly
**twice** the visual tokens we do on the same images, and raising `max_pixels` has
no headroom to add. **The density hypothesis is refuted**, and the direction is the
opposite of the one assumed on 09-29: the token-poor side is ours. Arms 2 and 5 of
the culture-adapter design are cancelled, neither having been submitted, and the
remaining rows of the census are moot — a higher cap only mattered if the default
were low.

**What this does to the hypothesis is make it stronger.** Qwen delivers twice the
visual information to its LLM on these images and still reaches a lower ΔV on CVQA
(+7.00 against our +10.23). The difference is therefore not *how much* visual
information arrives; it is what the projection does with it, or the LLM behind it.
The obvious confound is now excluded by measurement rather than argued away, which
is the best position a hypothesis can be in before it is tested.

It also simplifies the design. Because the adapter reads **Qwen's own tower
features**, the token count is matched by construction: there is no pooling choice
to defend and no arbitrary 144 or 196. The matched-token control, which was arm 3's
whole purpose, comes free.

Cost note for planning: a p90 of 2400 and a maximum of 16224 tokens per image make
CVQA evaluation on Qwen far more expensive and far more variable than on our fixed
729, which is worth stating next to any runtime comparison.

**The full census, and a second finding in it — 2026-10-01.** 200 CVQA images,
median source 1,437,501 pixels:

| processor setting | merged tokens, median | spread |
|---|---|---|
| Qwen default | **1400** | p10 300, p90 2400, max 16224 |
| `max_pixels=1204224` | 1156 | 1125–1224 |
| `max_pixels=602112` | 588 | 552–616 |
| `max_pixels=200704` | 187 | 180–192 |
| our SigLIP2 path | 729 | fixed |

The unexpected part is the **spread**. At the default, one CVQA image gets 300
visual tokens and another 2400, with an outlier at 16224, so a per-language CVQA
number mixes image sizes; every pinned cap is tight to about ±5%. That is a
measurement problem independent of any hypothesis, and it is Maryam's
resolution-matching point with numbers attached: the comparable arm is a pinned
one, and the default is the contaminated one.

So the density sweep becomes three **pinned** points — 187, 588 and 1156 — with our
729 falling between the last two, all inference. It buys the density curve for
CVQA, the resolution-matched baseline the three-arm table needs anyway, and a
closed answer to "did you tune the resolution?".

**Queued 2026-10-02.** Density sweep on CVQA: 22218180 and 22218181. The a1 chain,
relaunched after the CUDA fix: 22218332 → 22218333 → 22218334, stages 1/2/3,
Bengali. Question-blind on v4: 22218335.

Two failures preceded them, both instructive. **a1 stage 1 (22216355)** ran 6 min
and died in deepspeed's JIT build of `CPUAdam`: *"Installed CUDA version 12.2 does
not match the version torch was compiled with 13.2"*. Our launcher loaded
`cudacore/.12.2.2`, the convention of the Gemma pipeline, while her own launcher
loads `cuda/13.2` — the lesson being that **her code runs with her modules**, which
was visible in her launcher from the start and not copied. **Question-blind
(22216881)** died in zero seconds on `DT: set DT`, submitted from a shell that had
lost the variable; that has now cost four jobs, so `DT` defaults to
`/scratch/santimn/datatransfer` in all four of our launchers and is printed into
the log, which also records which path a run actually used.

**Density sweep queued properly — 2026-10-02.** 22219082 (187 merged tokens),
22219083 (588) and 22219084 (1156), CVQA, ten languages, correct and gray, paired
against August's default-resolution run (~1400, and variable). The first attempt,
22218180 and 22218181, died in two seconds on `DT: set DT`: when the default was
added on 10-01 it went into four launchers and `baseline_qwen.sh`, the one the
sweep uses, was not among them. It now applies to all seventeen.

What the sweep answers: whether CVQA accuracy and ΔV are flat between 187 and 1400
visual tokens. Flat would mean the benchmark does not reward visual detail, which
composes with the question-blind result into a single claim about what CVQA
measures. A slope would mean visual budget matters after all, and our fixed 729
would need reading against it.

**a1 stage 1, second failure and its fix — 2026-10-02.** Job 22218332 got past the
CUDA mismatch and died 8 minutes in, while DeepSpeed JIT-compiled `CPUAdam`:
`error: inlining failed in call to 'always_inline' '_mm512_slli_epi32': target
specific option mismatch`. The source needs AVX-512 and the toolchain compiles
with `-march=x86-64-v3`, which does not include it.

`CPUAdam` is only instantiated because her `get_train_ds_config` defaults to
`offload=True`, and `Stage1/train.py` calls it positionally, so no flag reaches it.
Turning the offload off is a fix and not a workaround: only the mapping is
trainable, so the optimizer state is small and there is nothing to gain from
keeping it in host memory, while the optimizer, its hyperparameters and the ZeRO
stage are unchanged — this moves *where* the state lives, not what training
computes.

`merged/a1_stage1_no_offload.py` does it without editing her worktree, which has
to stay as committed for the provenance to mean anything: it patches
`tools.deepspeed_config.get_train_ds_config` and then runs her `Stage1/train.py`
through `runpy` with `run_name="__main__"`, because her argparse and logging live
inside her `if __name__ == "__main__"` block and an import would execute none of
it. The launcher passes that file to `deepspeed` in place of hers, with the same
arguments, and the override prints itself into the log.

**Five jobs running — 2026-10-02.** a1 stages 1/2/3 as 22219792 → 22219793 →
22219794 with the offload wrapper; the density sweep as 22219082 (187 tokens),
22219083 (588) and 22219084 (1156); question-blind on v4 as 22218335. a1's stage 1
took three attempts and each died in a different layer of the environment —
deepspeed absent, then CUDA mismatched, then an AVX-512 kernel that will not build
here — and none in her code or the data, which is the reassuring part.

### CVQA is nearly flat in visual token budget — 2026-10-02

Jobs 22219082 (187 merged tokens, pinned) and 22219083 (588, pinned), read against
August's default-resolution run (~1400, variable). Ten languages, 2,943 items over
1,370 image clusters, gray arm on every cell, paired image-cluster bootstrap, exact
McNemar. Report `audits/arch_compare_cvqa_density.json`.

| visual tokens | CVQA accuracy | ΔV |
|---|---|---|
| ~1400, default and variable | 40.71 | +7.00 |
| 588, pinned | 40.40 | +6.69 |
| 187, pinned | 39.59 | +5.88 |

| contrast | Δ accuracy | p |
|---|---|---|
| 1400 − 187 (×7.5 in budget) | **+1.12 [+0.40, +1.88]** | 0.0043 |
| 1400 − 588 (×2.4) | +0.31 [−0.24, +0.86] | 0.34 |
| 588 − 187 (×3.1, both pinned) | **+0.82 [+0.17, +1.51]** | 0.018 |

**A 7.5-fold change in how much visual information reaches the LLM is worth about
one point of CVQA accuracy.** The cleanest statement is the pinned-against-pinned
contrast, because the default arm's budget varies per image: 3.1× buys 0.82
points. ΔV moves by exactly the same amounts as full accuracy in all three
contrasts, which is the internal check passing — the gray arm reads no image file,
so resolution cannot touch it, and the whole effect sits in the image condition.

**This buries density as the explanation of our CVQA advantage, from both
directions.** Our v4 beats Qwen by +2.51 [+0.47, +4.51] on CVQA, which is larger
than the entire 187-to-1400 density range. Qwen already spends roughly twice our
729 tokens (census, same day), and the budget barely matters anyway.

**And it composes with the question-blind result into one claim about CVQA.**
Removing the native question entirely is worth **+1.50** — it helps — while
multiplying visual detail by 7.5 is worth **+1.12**. The benchmark responds about
as much to deleting one of its two inputs as to a sevenfold change in the other,
and in the question's case it responds the wrong way. Whatever CVQA is measuring,
it is not sensitive to either input in the way a grounded-VQA benchmark is assumed
to be, and every claim built on it has to say so.

### Correction: the +2.51 CVQA "advantage" compares supervision, not architectures — 2026-10-02

Santiago asked where our CVQA gain comes from, and the answer is that we do not
have one measured. The number quoted since 2026-09-20 in this file and in
`JOINT_ARCHITECTURE.md` — v4 beating Qwen3-VL zero-shot by +2.51 [+0.47, +4.51]
over ten languages — reads `eval_cvqa_<L>_v4.jsonl` against
`qwen_cvqa_<L>.jsonl`. By this repository's own naming convention the first is
**each language's own supervised checkpoint** and the second is a model that never
saw VQA training. That is a comparison of supervision, not of architectures, and a
reviewer would say so in one line.

**Like against like, measured today** on jv/mn/ga/si with the Bengali donor
checkpoint, same image copy, same scoring convention:

| | with question | question-blind | the question's worth |
|---|---|---|---|
| v4, donor, zero-shot | 37.93 | 31.81 | **+6.12** |
| Qwen3-VL zero-shot | 36.72 | 39.14 | **−2.42** |
| our lead | +1.21 [−1.98, +4.50], p = 0.50 | **−7.33** [−10.44, −4.14], p = 5e-06 | |

**On equal footing we do not win on CVQA; we tie.** And the 2×2 says how: their
visual shortcut beats ours by 7.33 points, and we recover 6.12 by reading the
question. Two different routes to the same number.

**What the evidence does support**, and it is a better claim than a 2.5-point lead
that dies to its first control:

> The two architectures reach the same CVQA accuracy by different routes — theirs
> through visual plausibility over the answer choices, ours by actually using the
> native question. The question-blind arm is what separates them; without it the
> two look equivalent.

**What would establish an architectural gain** is our per-language supervised v4
against a1 trained on the same per-language data, which is now possible: the data
for eleven languages is on disk and a1 trains. That is the paper's central table
and it does not exist yet.

### The correction above was too broad: against a1 the comparison is valid — 2026-10-02

The entry immediately above is right that v4-supervised against Qwen **zero-shot**
measures supervision rather than architecture. It is wrong to leave the impression
that no architectural comparison exists. Her a1 is **also per-language
supervised**, on the same files: her stage 3 trains on
`Stage3/data/<lang>.jsonl`, the translated-GQA file our own stage 3 reads. Same
data, same supervision regime, different architecture.

The three comparisons, kept apart:

| comparison | macro over its languages | valid as architecture? |
|---|---|---|
| v4 supervised vs **Qwen3-VL zero-shot**, 10 langs | 43.42 vs 40.75 = **+2.67** | **No** — trained against untrained |
| v4 Bengali donor, zero-shot, vs Qwen zero-shot, jv/mn/ga/si | 37.93 vs 36.72 = **+1.21**, p = 0.50 | Yes, and it is a **tie** against the shared backbone |
| **v4 supervised vs a1**, 10 langs | 43.42 vs **38.53** = **+4.89** | **Yes** — same data, same supervision, different architecture |

So the number that belongs in a message to the team is **+4.89 over a1 on CVQA**,
with three caveats stated: it is not paired, because her per-item outputs are not
here; the two sides read different CVQA image copies; and her figure comes from her
environment, not ours. Enough to say out loud, not enough to put in a paper
without the paired run.

The +1.21 is **not** against a1. It is against Qwen3-VL zero-shot, which is a1's
backbone, not a1. Conflating the backbone with the system is what produced the
confusion in this file today.

For context next to it: a1 sits **0.63 below its own matched-resolution baseline**
on CVQA, and today's mechanism result is that our system uses the native question
(+6.12 when it is removed) while the backbone does not (−2.42).

### The question decides fewer than one CVQA item in ten — 2026-10-02

`analysis/question_necessity.py` splits CVQA by what the native question does for
a **reference** system, using Qwen3-VL zero-shot's two arms (with the question and
question-blind) over the ten languages, 2,943 items:

| for the zero-shot VLM | items | share |
|---|---|---|
| the question **decides** — right with it, wrong without it | 256 | **8.7%** |
| the **shortcut suffices** — right both ways | 942 | **32.0%** |
| wrong with the question | 1,745 | 59.3% |

**The native question is decisive on 8.7% of CVQA and the image with the four
choices suffices on 32%.** That is the quantitative reason a multilingual text
bridge cannot show itself in the pooled average, however good it is: fewer than
one item in ten lets it matter. It is the same story the other measurements tell —
removing the question is worth +1.50 to this model, a1 gains +6.75 on xGQA and
+0.15 on CVQA, and the across-language spread a1 compresses by 37% on xGQA it does
not compress at all on CVQA — now with the mechanism counted item by item.

**A design flaw in the split, found by reading its own output and fixed.** The
labels condition on the reference being correct, so the reference scores 100% on
both `necessary` and `shortcut` by construction. Comparing the reference against
anything on those subsets is meaningless — it can only lose — and the first run of
this script did exactly that. The script now refuses an arm whose template is the
reference's. The split is valid for comparing two systems that are **neither** the
reference, which means it needs a1 evaluated here before it can do the job it was
written for.

**Her evaluation runs at ~64 visual tokens — 2026-10-02.** Reading her
`Stage3/evaluate.py` to write our a1 evaluation turned up a default nobody had
looked at: `--visual-pixels 65536` (256×256), which her own launcher never
overrides. At 32 px per merged token that is roughly **64 visual tokens**, against
the processor's own default of ~1400 on CVQA images (census, 10-01) and our fixed
729. Her reported CVQA baseline over six languages, 36.33, sits about 1.7 below
our measurement of the same model on the same six (38.00), and the density sweep
measured 1.12 points over a 7.5-fold budget change — so the gap is the right size
for the cause. Her baseline and her a1 are internally consistent, both at 64, but
her absolute numbers are depressed relative to what that backbone can do, and
nothing of hers is resolution-matched to anything of ours.

`job-scripts/a1_eval.sh` runs her evaluator from the worktree on our data, writing
per-item results so a1 becomes a paired row in our tables rather than a number
quoted from a message. It exposes `VISUAL_PIXELS`, and the plan is two points: her
default, for comparability with her reported numbers, and a matched one, for
comparability with ours. Whether raising it lifts a1 is a result either way, and
it is hers to keep.

### The substitution signature replicates on xGQA and is absent on CVQA — 2026-10-02

Her a1 compresses the across-language spread on xGQA by 37% against its own
backbone (SD 1.60 → 1.00) and by 3% on CVQA, i.e. not at all. The same test on our
side, using Qwen as the reference distribution of per-language difficulty:

| | across-language SD | change |
|---|---|---|
| xGQA: Qwen 1.68 → ours 1.40 | | **−16%** |
| CVQA: Qwen 4.53 → ours 5.62 | | **+24%** |

**The direction replicates on xGQA in both systems and is absent from CVQA in
both** — hers flat, ours actively more unequal. That is what the mechanism
predicts: on an open-ended benchmark the bridge substitutes for the multilingual
competence the backbone lacks, lifting weak languages toward strong ones, and on
CVQA there is nothing to substitute for because the model is not reading the
question.

**The two tests are not equivalent and the difference matters.** Hers compares a1
against its *own* backbone, same LLM with the bridge added, so it isolates the
bridge. Ours compares our whole stack against a different system, so it carries
every difference between the two. The clean version does not exist on our side:
our backbone is a text-only Gemma that cannot do VQA at all, so there is no
"without the bridge" arm to compare against. Ours is suggestive; hers is the
measurement.

**Queued the same day:** 22300402 (a1 at her default ~64 visual tokens, comparable
with her reported numbers), 22300403 (a1 at ~588, comparable with ours), 22300405
(question-blind on our per-language supervised v4, ten languages, the arm that
leads a1 by about four points and whose mechanism is unknown).

### Training a1 the way she actually runs it now: pooled, and pooled + replay — 2026-10-02

The a1 we trained here is her **per-language** track, which she has replaced. Her
current system is one shared mapping over eleven languages (`train_pooled.sh` on
`upstream/parallel`), and her best CVQA result is that pool plus text replay
(+1.63 over pooled, her message 10-01). Comparing our v4 against our per-language
a1 therefore compares against her previous system, which is the same error as
quoting a number across environments: it flatters us by one revision.

`job-scripts/a1_train.sh` gains `POOLED=1` and, at stage 3, `REPLAY=1`. The three
stages mirror her own pooled launchers argument for argument — eleven languages
through her comma-separated `--nllb_languages` for stage 1 at 3 epochs and
English-free, every language's WIT and CC3M paired into her multi-valued
`--data-path`/`--image-cache-dir` for stage 2, and a directory of symlinks for
stage 3, where her trainer globs `*.jsonl`, with English in the pool by default as
she verified against MindMerger's `read_datasets.py`. Her code is still run
unedited from the worktree; what changed is the launcher. Dropping a language or
losing English now fails the job instead of quietly becoming a different recipe,
because a recipe that silently differs from the one being reproduced is worse than
no reproduction.

**Stage 1 pooled needs a whole node.** The pool is ~1.07M rows × 3 epochs; she
measured 13.5 h for one language on one A100-40, so one GPU puts this near 150 h.
Her launcher asks for 4 GPUs, and `train.py` derives grad-accum from
`train_batch_size 24 / n_gpus`, so 4 GPUs is the same effective batch, four times
faster. The SBATCH header cannot be conditional, so the pooled stage-1 submission
passes `--gres=gpu:4 --cpus-per-task=48 --mem=490G --time=2-00:00:00` on the
command line, and the job warns if it starts with fewer.

**Prediction, recorded before submission.** Our v4's CVQA lead over a1 shrinks
when a1 is her current system rather than her superseded one: the honest per-
language figure is +4.89 (43.42 vs 38.53, unpaired, cross-environment), and the
prediction is that paired pooled-with-replay a1 evaluated here closes part of it
but not all, leaving a lead whose one-sided LB5 stays above zero. **Refutation
condition:** if pooled or pooled+replay a1 ties or beats v4 on CVQA under the
image-cluster bootstrap (LB5 of a1 − v4 ≥ 0), the claim that our architecture
leads on CVQA is withdrawn, not reframed. On xGQA the prediction is the opposite
direction — a1 pooled at or above her per-language 56.96 and above our 48.78 —
because that is the benchmark where the bridge has something to substitute for.

### Her evaluator truncates the prompt from the left, and 512 is the real cap — 2026-10-02

The matched-resolution a1 arm (22300403) died on every item with "Mismatch in
`image` token count between text and `input_ids`. Got ids=[492] and text=[588]".
Not OOM: `--max-llm-seq-len` defaults to **512** and `tokenizer_llm.truncation_side
= "left"`, so at 588 visual tokens the truncation cuts into the image placeholder
run and the processor refuses. `a1_eval.sh` now derives the budget from the
resolution (32×32 px per merged token, plus 256 for the question and choices) and
exposes `MAX_LLM_SEQ_LEN`. Her default arm (22300402, ~64 tokens) is unaffected and
stays at her 512, so comparability with her reported numbers is preserved.

**The part that is not just an operational fix.** Left truncation is silent
whenever it does *not* reach the image tokens: a CVQA prompt over 512 tokens loses
its head — instruction and the start of the question — and still scores. At 64
visual tokens that budget is mostly text, so whether it ever binds is a question
about her reported numbers, not about ours, and it is answerable from the per-item
files 22300402 already wrote. To check before quoting anything of hers at the item
level.

### a1 trained here beats us on xGQA and ties us on CVQA — 2026-10-02

The first paired, same-environment, same-items comparison between the two
approaches. a1 is our own reproduction of her per-language pipeline (jobs
22219792/3/4, Bengali), evaluated with her evaluator on our data; v4 is our
Bengali supervised checkpoint. `analysis/arch_compare.py` gained `--full-only`,
because her evaluator has no gray canvas and so a1 has no ΔV — an arm whose blind
file is merely missing still fails closed, but an arm that genuinely has no blind
mode can now be named as such. It also accepts her `vg_image_id` as the xGQA image
map, the same Visual Genome id our files call `image_id`.

| benchmark | v4 | a1 | a1 − v4 | McNemar |
|---|---|---|---|---|
| CVQA bn (n=286) | 39.16 | 34.97 | **−4.20** [−10.95, +2.12] | p = 0.24 |
| xGQA bn (n=12,578, 398 images) | 47.66 | 52.11 | **+4.45** [+3.33, +5.53] | p = 6×10⁻²² |

**On CVQA there is no difference detected, and our lead is withdrawn as a claim.**
The +4.89 figure (43.42 vs 38.53) compared ten of our per-language checkpoints
against one of her numbers quoted from a message; paired on identical items in one
environment it is +4.20 on the one language where both systems are supervised, with
an interval that covers zero and p = 0.24. At n = 286 this panel cannot resolve
four points — exactly the underpowering CLAUDE.md warns about — so the honest
statement is "not distinguishable here", not "we lead".

**On xGQA a1 beats us, significantly, and that is the first time the two
architectures have been compared on identical items.** It is also consistent with
every mechanism result we have: xGQA is where a text bridge substitutes for
backbone multilingual competence, and a1's bridge feeds a backbone that can
already do VQA while ours feeds a text-only Gemma.

**The other four CVQA languages cannot be used, and the reason is the old error
in a new place.** Our v4 cells are per-language supervised (`stage3_jv_v4` and so
on) while a1 is one Bengali checkpoint applied to jv/mn/ga/si zero-shot. Pooling
those five languages gives a1 − v4 of −4.91 [−7.74, −2.06], p = 0.0012, and that
number is **not reportable**: it is supervised against zero-shot. Deleted nothing
and recorded it here so it cannot be rediscovered as good news. This is the second
reason the pooled a1 now in the queue matters: one checkpoint over every language
is comparable in every language, which turns 286 usable items into 1,446.

**Resolution is the remaining confound on CVQA only, and it is now bounded.**
a1 ran at her 64 visual tokens against our 729. Job 22302078 — the registered
density control — ran Qwen on xGQA at 200,704 px (187 merged tokens) against its
own ~1,400 default over seven languages: **+0.11 [−0.07, +0.28], p = 0.17, i.e.
nothing**, with ΔV equally flat (+0.11). So on xGQA the token budget buys nothing
and a1's +4.45 is not a resolution artefact. On CVQA the earlier sweep measured
about 1.12 points over a 7.5-fold change, so part of the CVQA gap could be budget
— which is what the matched-resolution rerun is for.

**Our xGQA reproduction of a1 is 4.85 below her reported 56.96** (52.11 here).
Candidate causes, untested: our stage 1 ran 1 epoch against her 3, ours is
per-language against her pooled, and her number may be from the pooled or the
pooled+replay checkpoint. Not a claim about her result; a gap to close before any
table prints both.

### Where CVQA's headroom actually is: 62% of items sit at chance — 2026-10-03

Qwen's CVQA baseline over bn/ga/jv/mn/si, at four visual budgets, against both
systems:

| arm | mean CVQA (5 langs) |
|---|---|
| Qwen, 187 tokens | 36.37 |
| Qwen, 588 | 36.74 |
| Qwen, 1176 | 37.04 |
| Qwen, ~1400 (its default) | 37.28 |
| **Qwen, question deleted** | **39.73** |
| a1, 64 tokens | 35.26 |
| v4, 729 tokens | 40.65 |

Two things follow immediately. **a1 is below its own backbone on CVQA** at every
resolution we measured, and the 64-token handicap (worth about 0.9 points over a
7.5-fold change, measured here) does not cover the gap. **Our v4 is above it**, by
3.37 against Qwen's own default — so "still below the CVQA baseline" is true of a1
and false of Approach 2.

**The question-necessity split, now run with Qwen as the reference and both
systems as arms (neither is the reference, so the split is valid):**

| subset | share | v4 | a1 |
|---|---|---|---|
| necessary (question decides) | 9.1% | 48.85 | 45.04 |
| shortcut (image + choices suffice) | 28.0% | 64.69 | 73.83 |
| other (baseline wrong with the question) | 62.9% | 28.13 | 16.81 |

On bn alone, where a1 is in-language and the arms are therefore comparable, the
`other` cell is **v4 25.0 and a1 17.05, against 25.0 for a four-way coin**. Neither
system has option-position bias (predicted indices are flat and match the answer
distribution), so this is not a scoring artefact: **on the 63% of CVQA that its
backbone gets wrong, our system is exactly at chance and a1 is below it.**

**What this says about the lever.** Those items are culture-specific facts — which
deity, which dish, which festival — and the benchmark already scores higher with
the question deleted (39.73, above every with-question arm). A text bridge improves
the pathway CVQA least rewards, which is why a1's bridge buys +0.15 there against
+6.75 on xGQA, and why no further work on the text mapping can be expected to move
CVQA. The levers that match the measurement are the visual budget (small, free, and
hers to collect) and **cultural knowledge injected as stage-3 data**
(`build_culturalground.py`, donor languages only — training a target ends its
zero-shot claim). Prediction to register before that run: the gain concentrates in
the `other` subset, and if it appears instead in `shortcut`, the arm learned the
benchmark's answer-choice prior rather than any knowledge, and is withdrawn.

### Her 64-token evaluation costs a1 3.35 CVQA points, and reverses its verdict — 2026-10-03

The matched-resolution arm (job 22355665, 588 merged tokens against her default
64) on the same five languages and the same items:

| | a1 @64 | a1 @588 | Δ | Qwen @588 | v4 @729 |
|---|---|---|---|---|---|
| bn | 34.97 | 37.76 | +2.80 | 39.16 | 39.16 |
| ga | 36.81 | 42.33 | +5.52 | 32.21 | 35.58 |
| jv | 35.35 | 40.74 | +5.39 | 36.36 | 40.07 |
| mn | 34.94 | 36.22 | +1.28 | 36.86 | 41.35 |
| si | 34.22 | 36.00 | +1.78 | 39.11 | 47.11 |
| **mean** | **35.26** | **38.61** | **+3.35** | 36.74 | 40.65 |

**Two corrections to yesterday's entry, both material.**

First, the resolution bound. I put a1's handicap at "about 0.9 points" from the
Qwen density slope (187 → ~1400 tokens, +0.91). The measured cost is **+3.35**,
nearly four times that. The slope was measured from 187 upward and her setting is
64, so the estimate was an extrapolation below the measured range and should not
have been offered as a bound. The lesson is specific: the density curve is flat
above ~187 tokens and steep below it, which is a fact about where the knee sits,
not about the benchmark's insensitivity.

Second, and more important: **"a1 is below its own backbone on CVQA" was an
artefact of her evaluation setting.** At matched resolution a1 is *above* its
backbone, +2.28 [0.00, +4.65], McNemar p = 0.079 over 1,446 items — suggestive
and not significant, with a lower bound sitting exactly on zero, but no longer
the negative result her own numbers show (+0.15 over baseline). Her reported CVQA
conclusion is depressed by her evaluation, not by her architecture.

**Against our v4 on bn, where both systems are supervised on bn:** a1 @588 37.76
vs v4 39.16, i.e. **−1.40 [−7.59, +4.48], p = 0.75**. The point estimate has
shrunk from −4.20 to −1.40 as the confound was removed, and the interval still
covers zero. Nothing distinguishes the two architectures on CVQA-bn, and the
honest reading of the sequence is that each time a confound is removed the gap
gets smaller, not that a lead is being confirmed.

**Consequence for the text-bridge story.** "A text bridge does nothing on CVQA"
now has to be stated more carefully: at her resolution it does nothing visible,
at matched resolution it is worth about two points with a one-sided lower bound
at zero. The question-necessity structure is unchanged — 63% of items at chance,
9% where the question decides — so the mechanism claim stands, but the magnitude
claim about CVQA was measured through an instrument set too coarse to see it.

Operational: the five empty `eval_cvqa_*_a1_matched.jsonl` stubs kept returning
to `results/` because the copy glob for `TAG=matched` also matched them; the
launcher now copies only non-empty files.

### Location-aware prompting: is the 63% missing knowledge or unretrieved knowledge? — 2026-10-03

CVQA's own evaluation is a 2×2 — {location-aware, location-agnostic} × {English,
local} (Romero et al., 2406.05967) — and **every CVQA number in this project is
the location-agnostic, local-language cell**. Their location-aware condition puts
the item's country in the prompt. We had never run it.

**Why it is a diagnostic and not a score.** 62.9% of CVQA items are ones the
backbone answers wrongly, and on those our system sits at chance (25.0 on bn,
against 25.0 for a four-way coin). Two different states of the world produce
that: the model does not hold the fact, or it holds it and the question does not
retrieve it. Stating the country separates them, and the answer picks the lever.
If the `other` subset lifts, the gap is retrieval and the fix is the prompt. If it
does not, the knowledge is absent and CulturalGround is the right spend.

**Prediction, recorded before the run.** The pooled CVQA gain from
location-aware prompting is positive but small, LB5 > 0 and under two points, and
it is **concentrated in the `other` subset**; `shortcut` moves by less than a
point because those items are already answered without the question. Refuted if
`other` does not move (interval covers zero) — which would say the knowledge is
not there to retrieve. Also refuted *as a diagnostic*, differently, if the gain
appears mostly in `shortcut`: that would mean the country is acting as a prior
over answer strings rather than as a retrieval cue, and the arm says nothing about
knowledge.

**How the instrument could fail, at both ends.** It can bottom out because the
country is already inferable from the image for many items, so there is nothing
to add; the gray-canvas arm bounds that. It can also mislead upwards: the country
narrows the plausible answer set, which raises accuracy without retrieving
anything, and the `shortcut` cell is what detects that.

**Both arms, same condition.** The baseline must get the same prompt or the
contrast measures the prompt and not the architecture, so `baseline_qwen.sh` and
`qblind_v4.sh` both gained `LOCATION_AWARE=1`, and the CVQA prompt moved into
`cvqa_prompt.py`, shared by both evaluators — until today each built
`Question: {question}` from its own f-string and could have drifted unnoticed.

**The country comes from the row, never from the language.** CVQA's `Subset` is
(language, country) and our rows carry it. This matters: **CVQA's Bengali subset
is India, not Bangladesh**; Chinese spans China and Singapore; Spanish spans seven
countries. `country_of` refuses a row without a subset rather than guessing. One
consequence for the CG50 arm already registered: its documented example builds
from `--country bangladesh` while the Bengali panel it would be evaluated on is
India's, so that country choice has to be revisited before the build.

### Ten CVQA cells reproduce byte-identically, and a launcher now refuses a stale tree — 2026-10-04

Jobs 22437673 and 22437674 were meant to be the location-aware arms. They were
submitted before the code that implements the condition was pulled, and SLURM
freezes only the batch script — the evaluator is read when the job runs — so they
ran the location-**agnostic** condition into files named `_loc`. A name that
claims a condition the file does not hold is worse than a crash, so all 80 files
were deleted, and both launchers now refuse `LOCATION_AWARE=1` when the evaluator
in the tree has no such flag.

**What the waste bought.** Those cells were exact re-runs of cells scored on
2026-09-26, and the per-item `correct` vectors are **byte-identical** on all ten:
v4/zsbn on ga/jv/mn/si in both question conditions, and the Bengali cell against
its own `1002` counterpart (same `stage3_bn_dcl` checkpoint), plus the five Qwen
baseline cells against their originals. Across eight days, three different nodes
and two job submissions, the evaluation path is deterministic to the bit. That is
the reproducibility claim the paper needs and we had never measured it directly.

Also corrected: `qblind_v4.sh`'s `ARM` defaults to `zsbn`, one Bengali checkpoint
applied to every language, and the per-language supervised arm needs `ARM=v4`.
The command issued on 10-03 omitted it, which would have put a zero-shot arm into
a comparison against per-language systems — the same error as the withdrawn
`+2.51`, caught here by the filename rather than by the reasoning.

### The country lives in the inventory, not in the legacy rows — 2026-10-05

Jobs 22448653 and 22448654 died in minutes: `country_of` refused because the
legacy CVQA copy stores `subset: "legacy"`, a placeholder, while only the S1
panels carry CVQA's own `(language, country)` per row. My check the day before
confirmed the field *existed* and never looked at its value — the refusal worked,
the claim behind it did not.

The country now comes from `audits/cvqa_inventory.json`, the committed record of
which CVQA subsets each language unit was built from, keyed by NLLB tag so the
chain inventory → tag → row is exact and nobody types a country by hand:
ben_Beng → India, gle_Latn → Ireland, jav_Latn → Indonesia, khk_Cyrl → Mongolia,
sin_Sinh → Sri Lanka. A row's own subset still wins when it has one, so the same
code serves the legacy copy and the S1 panels.

**Languages spanning several countries are refused, not resolved.** CVQA's Chinese
is China *and* Singapore and its Spanish is seven countries, so those map to
AMBIGUOUS and the run stops with a message saying the country must come from the
row, i.e. from an S1 panel. Our five target languages are single-country, so the
planned arm is unaffected.

Worth keeping in view for the paper: **CVQA's Bengali subset is India**. Every
Bengali number in this project is India-grounded, which is also why the CG50 arm's
documented `--country bangladesh` is the wrong country for the panel it would be
read on.

### Collaborator results: a1 pooled + replay, six languages — recorded 2026-10-05

Reported by Maryam in chat (provenance is her message, not a file in this repo).
Six languages, her current architecture: one pooled mapping plus text replay. Her
per-language columns, with every macro average recomputed here to verify the
transcription:

| CVQA open-ended | jv | si | mn | ga | bn | id | macro |
|---|---|---|---|---|---|---|---|
| direct | 34.68 | 39.11 | 35.90 | 32.52 | 37.41 | 38.35 | 36.33 |
| translate-then-test | 38.05 | 43.11 | 34.94 | 34.97 | 42.66 | 38.11 | **38.64** |
| a1 | 33.33 | 37.33 | 35.58 | 38.04 | 39.86 | 34.71 | 36.48 |
| English (ceiling) | 42.09 | 45.33 | 37.82 | 36.50 | 41.96 | 40.53 | 40.70 |

| CVQA closed-ended (letters) | macro | | xGQA | macro |
|---|---|---|---|---|
| direct | 62.57 | | direct | 51.44 |
| translate-then-test | 62.91 | | translate-then-test | 51.94 |
| a1 | **56.48** | | a1 | **58.19** |

MGSM 84.8 → 78.2 (−6.6); MSVAMP 83.4 → 78.5 (−4.9).

**Readings, and what is unchanged from her 09-23 table.** xGQA stands: **+6.75**
over its own baseline while translate-then-test adds +0.50, so the continuous
bridge beats its own discrete translation output. CVQA still fails in both
protocols: **+0.15** open-ended and **−6.10** closed-ended, and on open-ended
**translate-then-test beats a1 by 2.16** — the exact reversal of xGQA, and the
sharpest single statement of the mechanism we have from her side. The English
ceiling sits 4.22 above a1, so there is room that the bridge does not take.
Pooling with replay did **not** recover the reasoning loss: −6.6 MGSM and −4.9
MSVAMP against her own backbone.

**Why this matters for our message to her.** Her 09-23 note says she matched the
resolution between baseline and a1 after finding `max_pixels` differed. That made
the comparison internally valid; it did not make the level right, because both
arms sit at her `--visual-pixels 65536` default, about 64 merged tokens against
the processor's ~1400. Our matched-resolution rerun of a1 is worth **+3.35**
(2026-10-03), so the instrument, not only the architecture, is implicated in a
CVQA conclusion drawn at +0.15. The closed-ended deficit is the larger number and
we have never tested whether it survives the same correction — her evaluator has
the arm (`--benchmark cvqa_mcq`, lettered options scored by letter logits), so it
costs one short job on our side.

### Location-aware prompting works, and is not knowledge retrieval — 2026-10-08

Job 22517012: v4 with the item's country in the prompt, against its own agnostic
cells on identical items, five languages, 1,446 items over 683 image clusters.

| | agnostic | location-aware | Δ |
|---|---|---|---|
| accuracy, real image | 40.65 | 42.18 | +1.53 |
| accuracy, gray canvas | 30.76 | 34.18 | **+3.42** |
| paired contrast | | | **+1.66** [+0.42, +2.90], McNemar p = 0.0088 |
| ΔV (full − blind) | 9.54 | 7.75 | **−1.80** [−3.55, −0.07] |

| subset (Qwen agnostic as reference) | n | agnostic | location-aware | Δ |
|---|---|---|---|---|
| necessary — the question decides | 131 | 48.85 | 51.91 | +3.05 |
| shortcut — image + choices suffice | 405 | 64.69 | 68.40 | **+3.70** |
| other — backbone wrong | 910 | 28.13 | 28.68 | **+0.55** |
| all | 1446 | 40.25 | 41.91 | +1.66 |

**The prediction is refuted, in the second of the two ways registered on 10-03.**
The registered reading was: a gain concentrated in `other` means retrieval; a gain
concentrated in `shortcut` means "the country is acting as a prior over answer
strings rather than as a retrieval cue, and the arm says nothing about knowledge".
The gain is +3.70 on `shortcut` and +0.55 on `other`, and the gray-canvas arm
gains more than the real-image arm, so ΔV falls. Stating the country narrows the
plausible answer set; it does not make the model see or know more.

**The diagnostic still did its job, and the answer is the one that costs money.**
The 63% of CVQA where the backbone fails does not move when the country is
supplied — +0.55, against +3.70 where the image and choices already sufficed. So
that block is **absent knowledge, not unretrieved knowledge**, and the prompt is
not the lever. CulturalGround is, which makes the CG50 arm the next spend rather
than a lower-priority option.

**What may and may not be claimed from the +1.66.** It is a real, paired,
significant accuracy gain and it would raise every CVQA number in the paper. It is
**not** grounding, and reporting it without ΔV beside it would be exactly the
language-prior inflation CLAUDE.md's endpoint rule exists to prevent. If the paper
adopts CVQA's location-aware condition — and there is a case for it, since it is
the benchmark's own protocol — every row must carry ΔV, and the honest sentence is
that the country buys answer-set narrowing.

**Also an independent replication of the benchmark's own warning.** CVQA's authors
report that showing the options lifts LLaVA from 30 to 49.6. Our split says 28% of
items are answerable from image and choices alone, and those are precisely the
items a country hint helps. Two different interventions, the same shortcut.

### CG50 amended before the run: India, not Bangladesh, and two declared readings — 2026-10-08

The CG50 arm registered on 2026-09-26 documents its build as
`--country bangladesh --lang bn`. That is the wrong country for the panel it
would be read on: **CVQA's Bengali subset is `('Bengali', 'India')`** — Bengali
questions about India. Training on Bangladeshi entities and evaluating on Indian
ones matches the language and mismatches the culture, which is the one confound
this arm cannot afford: CVQA tests entity knowledge, so a null would not separate
"culturally grounded supervision does not help this architecture" from "we
supplied the wrong culture". The registration's own argument for preferring
CulturalGround over WorldCuisines was to remove exactly that class of escape.

**Amendment, recorded before building anything:** the build is
`--country india --lang bn`. Nothing else about the arm changes — 50% replacement
of the Bengali stage-3 rows, fixed row count, donor language only, same trainer,
same warm start, same 30-cell grid.

**Two readings, both declared now.** One training run answers two questions that
must not be conflated:

1. **In bn (country matched, language supervised).** Does the 63%-at-chance block
   move when the knowledge actually corresponds to the panel? Pass: Δ on the
   `other` subset with LB5 > 0, and the gain **not** concentrated in `shortcut`.
   This is the direct test of 2026-10-08's diagnosis, and it is the reading the
   country change exists to make interpretable.
2. **In jv/mn/ga (zero-shot, other cultures).** Does culturally grounded
   supervision in one donor language transfer to unseen languages whose countries
   differ? This is the originally registered endpoint — LB5(Δ_ground(CG50) −
   Δ_ground(C1)) > 0 on CVQA jv/mn/ga pooled, source task retained with
   UB95(U(C1) − U(CG50)) on xGQA-bn < δ = 1.0 — and it is unchanged.

Reading 2 can pass while reading 1 fails, and the reverse, and the paper must say
which it is claiming. A gain that appears only in `shortcut` is not knowledge, by
the same rule that refuted the location-aware diagnostic this morning.

Also fixed in the builder: the language filter matched only the code, so a file
writing `Bengali` where we pass `bn` would have failed on the cluster; it now
accepts the code or the recorded name, and still refuses loudly, naming the
language values the file actually carries.

### What CulturalGround's India file actually contains, and what the builder had wrong — 2026-10-08

`--probe --country india` (717,590 rows) says the registered builder would have
produced nothing usable. Three mismatches, all fixed before any build:

- **The question field is not `question`.** It is `reformulated_question` (natural
  phrasing) with `original_question` as the Wikidata-derived fallback. The
  registered FIELDS list matched none of them, so every row would have been
  dropped as "no question".
- **The image filename is in `media`, not `image`.** These rows spell `image` as
  the *string* `"None"`, which `str()` turns into the word None — a filename of
  "None" and, in the question path, the word itself inside a prompt. `pick` now
  treats "None"/"null"/"nan" as missing.
- **`label` is in the row's own language.** Our stage-3 rows are native question
  with **English** answer, which is the format CVQA is scored in and the one the
  translated-GQA rows use. Taking the Bengali label would change the output
  language as well as the knowledge, and the language change would dominate the
  contrast. India ships 100,191 English rows against 48,562 Bengali ones and the
  Wikidata entity id is shared, so the English answer is joined on
  **(entity, property_id, question_type)** — not on the entity alone, which would
  pair a property answer with an entity question. An entity carrying two
  conflicting English answers is dropped rather than resolved. `--native-answers`
  keeps the old behaviour as a labelled ablation.

`--probe` now also counts what the build depends on — rows in the donor language
with a question, an image and a joinable English answer — so the next failure of
this kind costs a probe rather than a build. Bengali is a donor language, India
is 48,562 rows before filtering, and the row id now hashes the property and
question type so two questions about one entity cannot collide.

### CG50 built and training: 15,000 India/Bengali rows, no image leakage — 2026-10-08

Built on a login node from `neulab/CulturalGround`, India, Bengali, seed 13,
`--sample 20000 --per-image 4`, English answers joined on (entity, property,
question type):

- 20,000 Bengali rows selected; **19,994** survived (1 image absent from the
  2.40 GB country archive, 2 rows without an unambiguous English answer)
- mixed into `bn.jsonl` at `--fraction 0.5`: **15,000 CulturalGround + 15,000
  translated GQA = 30,000**, the same total as the unmixed file, so the contrast
  is distribution and not volume
- **14,636 distinct images**, written into the shared images directory under the
  `cg_` prefix
- leakage audit `audits/cg_leakage.json`: 19,378 training images against 2,943
  CVQA panel images, SHA-256 over contents, **no file-level overlap**. Entity-level
  overlap is not leakage and the paper states it rather than testing it.

Training is job **22749753** (`train_wc50.sh`, `DATA_PATH=bn_cg50.jsonl`).

### CG50, third failure: CulturalGround ships images that do not decode — 2026-10-09

Job 22777617 trained for **three hours** and died in a DataLoader worker on
`cg_Q19666712_Dr._Mayilvahanan_Natarajan_receiving_the_award_at_Pharma_Leaders_2018.jpg`.
The file was present, had a loadable extension, and was **exactly 5,242,880 bytes
— 5 MiB — and stops mid-scan**: truncated in the source archive, not by our
extraction, which writes the member's declared size. `Image.open` succeeds on it;
`image.load()` is what fails, and the trainer's `convert("RGB")` triggers that
load, which is why the failure arrives at the first batch that touches the row
rather than at startup.

The builder now **decodes every image it extracts** — the trainer's own criterion
— deletes the ones that do not and drops their rows, counted in the output. The
`cg_` namespace is ours, so a broken file is removed rather than left as a
landmine for the next build.

**The pattern across the three failures of this arm is one mistake repeated.**
The field names, then the extensions, then the bytes: each time the builder
trusted a property of the data that had not been checked, and each time the cost
was paid by a GPU job rather than by a probe. Deciding by the consumer's own
criterion — what does `_load_image` actually accept — is what ends the class,
instead of enumerating the formats that have burned us so far. The test archive
now carries real encoded images for the same reason: a fixture of `b"jpegbytes"`
could not have caught any of this.

### The English pool exists under another name — 2026-10-10

a1's pooled stage 3 (job 22425413) died in two seconds on
`ERROR: missing $DT/Stage3/data/en.jsonl`, the guard added on 10-02 doing its
job: her pooled stage 3 includes English, verified against MindMerger's
`read_datasets.py`, and running without it is a different recipe from the one
being reproduced.

Our mirror has those rows, as **`english.jsonl`** — 30,000 of them, and the same
sample: both it and our `bn.jsonl` begin at vg_image_id 2375767, "Is there a bread
to the right of the soup?". What it does not have is the schema. It is the
*source* the eleven languages were translated from, `{question, answer,
vg_image_id}`, while her trainer reads `row["query"]` and `row["nllb_lang_tag"]`.
Pooling it as it stands would have raised a KeyError at the first English batch —
or, worse, silently trained English through whatever tag a default supplied.

`build_stage3_english.py` does the rename and adds `eng_Latn`, refusing a row
with a missing field and refusing ids that collide. It is deterministic and
idempotent, so re-running it is a no-op, and the stage-3 guard now prints the
exact command instead of only the missing path.

Stage 2 pooled finished the same night (job 22425412, 3 h 34), so the chain
resumes at stage 3 once the English file exists.

### The country helps our system twice as much as its backbone, and only ours pays ΔV — 2026-10-10

The baseline half of the location-aware experiment (job 22517011, five languages,
1,446 items), beside the v4 half read on 10-08:

| | accuracy | ΔV | country effect | ΔV effect |
|---|---|---|---|---|
| Qwen agnostic | 37.07 | 5.19 | | |
| Qwen location-aware | 37.90 | 5.74 | **+0.83** [−0.35, +2.01], p = 0.21 | **+0.55** |
| v4 agnostic | 40.65 | 9.54 | | |
| v4 location-aware | 42.18 | 7.75 | **+1.66** [+0.42, +2.90], p = 0.009 | **−1.80** |

**Stating the country is worth twice as much to our system as to the model ours is
built on, and only ours loses grounding for it.** For the backbone the effect is
not distinguishable from zero and ΔV is flat. That makes the 10-08 reading
sharper rather than weaker: the country is not a property of the benchmark that
any model would exploit, it is something our pipeline is unusually ready to
exploit — a text prior reaching the frozen LLM through a connector trained on
short English answers. Our ΔV is also the higher of the two to begin with (9.54
against 5.19), so the 1.80 it gives up is a real loss of the thing we claim.

For the record, the five cells that died in the 10-06 run (id/pt/ru/ko/zh, before
the inventory supplied the country) left zero-byte files that the launcher's copy
glob carried into `results/` and harvest committed. Deleted, and the copy now
takes only non-empty files — the same fix `a1_eval.sh` got on 10-03, in the
second launcher that needed it. The skip rule keys on the summary file, which is
written last, so those cells remain retryable.

### a1 pooled, paired on 1,858 items: the CVQA lead is re-established — 2026-10-13

The comparison the pooled checkpoint was trained for, with its prediction and
refutation condition recorded 2026-10-02 before the training was submitted. a1
here is her current system reproduced on our cluster — one shared mapping over
her eleven languages plus English, her code unedited at `51e68b4`, three epochs
with val_loss 0.4558 → 0.4163 → 0.3772 and the best checkpoint saved at the
third — scored by her own `Stage3/evaluate.py` on our CVQA panel at matched
resolution (602,112 px, ~588 merged visual tokens) against our per-language v4
checkpoints. Six languages, 1,858 items over 869 image clusters, one image copy,
one environment.

| arm | CVQA | ΔV |
|---|---|---|
| a1 pooled | 36.11 [33.87, 38.40] | — (her evaluator has no gray canvas) |
| v4 | 40.26 [38.04, 42.55] | 9.36 [7.37, 11.44] |
| **a1 − v4** | **−4.14 [−6.62, −1.74]** | — |

McNemar on identical items: 240 a1-only against 317 v4-only, p = 0.0013.

**The refutation condition is not met, and the lead withdrawn on 10-02 is
re-established.** The rule fixed before the run was that a tie or a win for a1
(LB5 of a1 − v4 ≥ 0) withdraws the claim that our architecture leads on CVQA.
The whole interval sits below zero and the one-sided UB95 is −2.09. The 10-02
withdrawal was correct for what it had — one language, n = 286, an interval
covering zero — and what changed is comparability rather than the statistic: a
pooled a1 is supervised in every language we score, so all six panels count
instead of one, and the supervised-against-zero-shot error that made the
five-language pooling unreportable does not recur.

**The prediction was right in direction and nearly exact in size.** It said the
lead would shrink from the honest cross-environment +4.89 and survive with its
lower bound above zero. Paired, same environment, same items: +4.14.

**Two things the number does not cover, and both belong in the paper's text.**
Her best arm is pooled + replay, which by her own measurement (her message
10-01) is +1.63 above pooled on CVQA, and it is not in this comparison; it can
be trained from the stage 2 that already exists. Granting her offset at face
value the lead is about 2.5 points, and at the conservative end of our interval
it is 1.74 − 1.63 = 0.11 — so the lead survives the replay offset at the point
estimate and not robustly at the bound, and the text says so rather than
leaving the reader to do the subtraction. Second, the two systems spend capacity
differently: six per-language checkpoints of ours against one shared mapping of
hers. That is each system as its authors actually run it, which is the
comparison worth reporting, but the symmetric arm — our stage 3 trained pooled
— does not exist, and a reviewer will ask for it. The only pooled evidence we
have is X3/D12, where a joint stage-1 mapping *lost* 1.18 CVQA points, which
argues the asymmetry flatters us less than it appears.

**Per language, descriptive only** (n = 225–412; pooled group tests only at this
scale): bn +0.35, ga −0.92, id −3.88, jv −5.72, mn −7.37, si −8.44. The deficit
is smallest on Bengali and largest on the three lowest-resource targets, the
shape a shared mapping would produce. Not tested here, and not a claim.

Accuracy only: her evaluator has no blind arm, so `--full-only a1` applies and
this contrast carries no grounding statement. One seed per system. Read by
`analysis/read_a1_pooled.sh`, which exists because the `arch_compare` invocation
is five template arguments long and the terminal splits it on paste; report
`audits/arch_compare_cvqa_v4_a1_pooled_matched.json`, results harvested in
`c35671e`. The xGQA half of the 10-02 prediction — a1 pooled at or above her
per-language 56.96 and above our 48.78 — is still unread.

### The other half of the 10-02 prediction: a1 pooled leads xGQA by 7.95, and the reproduction gap closes — 2026-10-20

The same pooled checkpoint read on 10-13, her code unedited, her own
`--visual-pixels 65536` rather than a matched budget: the registered density
control (job 22302078) measured +0.11 [−0.07, +0.28] on xGQA, so the token
budget buys nothing there and the cheap setting costs no validity. Seven
languages, 88,046 items over 2,786 image clusters.

| arm | xGQA | ΔV |
|---|---|---|
| a1 pooled | 57.61 | — (her evaluator has no gray canvas) |
| v4 | 49.66 | 17.39 |
| **a1 − v4** | **+7.95 [+7.53, +8.36]** | — |

McNemar 16,184 a1-only against 9,184 v4-only. a1 leads in every language and
almost uniformly: bn +8.75, zh +8.31, ko +8.22, ru +8.06, id +7.66, pt +7.58,
de +7.07.

**The 10-02 prediction is met on both halves, in opposite directions.** It said
a1 pooled would reach or pass her reported 56.96 on xGQA and beat our arm there,
while our CVQA lead would shrink and survive. xGQA: 57.61 macro against her
56.96. CVQA: +4.14 in our favour, 10-13. The two benchmarks disagree about which
architecture wins, by 8 points and 4 points, paired on identical items in one
environment. That double dissociation is the sharpest form of the mechanism
claim this project has: the text bridge pays where the backbone lacks the
language, and does not pay where the question needs cultural knowledge the
backbone does not hold.

**The reproduction gap of 10-02 was ours, and the recipe explains it.** Our
per-language a1 scored 52.11 on xGQA-bn against her reported 56.96, and three
causes were named as untested: one stage-1 epoch against her three, per-language
against pooled, and her figure possibly coming from a pooled checkpoint. Trained
her way, the same panel reads **56.42** — 4.31 of the 4.85 recovered — and the
seven-language macro sits 0.65 above her own number. So her system reproduces
here, and a table may now print both architectures without a provenance
asterisk.

Read by `analysis/read_a1_pooled.sh` with `BENCH=xgqa`; report
`audits/arch_compare_xgqa_v4_a1_pooled_her_default.json`, results harvested in
`1d1b735`. Accuracy only, `--full-only a1`, one seed per system. The
pooled + replay arm finished training and its evaluation has not been launched.

### Her replay arm is a two-job chain, and its pool has a prerequisite nothing built — 2026-10-21

Job 23145191 died in two seconds on
`missing $DT/Stage3/data/replay/translation_bn.jsonl`. The pooled arm needs only
the VQA pool; the replay arm also needs the text replay pool her
`Stage3/load_replay_data.py` writes, and nothing in our tree had ever built it.
Her own `load_replay_data.sh` cannot be used as it stands — it writes under
/scratch/tajm and reads an NLLB snapshot from her home — so
`job-scripts/a1_replay_pool.sh` is her argument list with our paths, her python
still run unedited from the worktree, and `job-scripts/a1_replay.sh` submits the
chain (pool, then stage 3 with `afterok`) in one line.

**Two decisions in that launcher, both recorded because they are deviations.**
It builds four languages rather than her eleven: her builder writes a file per
pooled language, but `train_pooled_replay.sh` opens only `REPLAY_LANGS`, which
is `bn de ru zh` in her launcher and in ours, plus `math_en`. The seven the
trainer never opens would cost NLLB time and change nothing about the
checkpoint. And a missing **NLLB-3.3B** snapshot is a hard failure rather than a
fall back to the 600M model our own pipeline runs: 3.3B is what translated her
Stage 3 VQA data and her math questions, and quietly substituting a smaller
translator is the same class of error as comparing numbers across environments.
The snapshot is discovered by glob rather than pinned, since its hash differs
per download, and `MT` overrides it.

Stages 1 and 2 are shared with the no-replay arm and are not retrained; the fork
is at stage 3 and writes to `a1_pooled_replay_stage3`, so the checkpoint read on
10-13 and 10-20 is untouched.

**CG50's fourth failure was not the data.** Job 23195176 stopped at 1 m 55 on the
resume guard: `outputs/cg50_seed13/training_run.json` recorded `data_path`
sha256 `dbea4fb8…` and the file on disk is `982f0705…`. That is the guard added
on 10-10 working as intended, and it also answers the open question about the
pool — the sha differs from the one the 10-08 run trained on, so the current
`bn_cg50.jsonl` is the post-fix rebuild, and the launcher's own check printed the
mix exactly: 15,000 translated GQA and 15,000 CulturalGround. Resolved by moving
the stale output directory aside. `verify_cg_images.py` (committed 10-14) re-runs
the trainer's own decode criterion over a pool that already exists, for the case
the sha cannot settle.

### A path inferred from `__file__` refused all 60 CG50 cells — 2026-10-21

CG50 trained clean (job 24760613, 3 h 25, `complete.json` written) and its
evaluation died in 20 seconds on
`s1_C_cvqa_jv_C1_correct: changed after submission: arguments`.

The arm was not the problem and neither was the data. `--cvqa-inventory`,
added with the location-aware work on 10-05, defaults to a path derived from
`eval_runtime.__file__`. A submission is prepared in the clone and the
allocation runs from a worktree of its own commit, so the two namespaces
disagreed on that one string while pointing at byte-identical files, and
`make_manifest` freezes `vars(a)` whole — correctly, since it cannot know which
paths are allowed to move.

**Corrected 2026-10-22.** The sentence above first said the xGQA cells have no
such flag. They do: `parser()` builds one argument list and differs only in
`set_defaults(benchmark=...)`, so an xGQA namespace carries `cvqa_inventory`
too. The first fix passed the path for CVQA cells only, and job 24898780 then
died on `s1_C_xgqa_bn_C1_correct` — the same refusal one benchmark later. The
plan now states the path for every cell.

`s1_plan.py` now passes `--cvqa-inventory` resolved against the planner's
`ROOT`, like the shuffle registries and every other path it hands a cell, and
`tests/test_s1_plan_paths.py` holds the invariant the manifest comparison
depends on: re-parsing a frozen plan from a different working directory yields
an identical namespace. Planning is deterministic, so re-running `cg50_eval.sh`
after the commit produces the same 60 cells.

**The lesson is the 10-09 one in a new place.** The worktree design says every
path in a submission is absolute and points at the main clone; a default
computed from the module's own location silently violates that, and it violated
it for sixteen days before a job touched the code path. A guard that compares
everything is worth more than one that is told what may vary — it found this —
but a plan that infers a path it could state is where the defect lives.

### The pooled a1 is not above its own backbone either, and the 10-03 reading was the per-language arm — 2026-10-22

The 10-03 entry withdrew "a1 is below its own backbone on CVQA" as an artefact
of her 64-token evaluation and put the matched-resolution figure at **+2.28
[0.00, +4.65]**, p = 0.079. That number is the **per-language** checkpoint. Her
current system is the pooled one, and it had never been scored against Qwen.
Both arms on the same panel, the same 602,112-pixel budget and the same backbone
files:

| a1 arm vs Qwen @588 | panel | Δ | p |
|---|---|---|---|
| per-language (10-03) | jv/mn/ga/si/bn | **+2.28** [0.00, +4.65] | 0.079 |
| pooled | jv/mn/ga/si/bn | **−0.48** [−2.97, +2.08] | 0.752 |
| pooled | + id, 1,858 items | **−1.13** [−3.34, +1.15] | 0.357 |

Per language, pooled: ga +2.45, bn +0.35, si −0.44, jv −2.02, mn −2.88,
id −3.40. McNemar 225 a1-only against 246 Qwen-only.

**What stands and what does not.** The instrument artefact stands: scoring a1 at
64 merged visual tokens depresses it by 3.35 points on CVQA and that is where
"below its own backbone" came from. What cannot be claimed is the reverse. The
+2.28 was never significant — its lower bound sits exactly on zero — and it
belongs to a checkpoint she has replaced; the pooled arm's point estimate is
slightly negative and its interval covers zero on both panels. The defensible
sentence is that **at matched resolution neither a1 arm is distinguishable from
its own backbone on CVQA**, and that the earlier negative result was the
evaluation rather than the architecture.

This also sharpens the pooling pattern already visible against our v4: pooling
helps a1 where it is supervised and costs it where it has to transfer. Against
Qwen the only clear per-language gain is Irish; Mongolian, Javanese and
Indonesian all move the other way.

Reports `audits/arch_compare_cvqa_a1pooled_vs_qwen.json` and
`..._5lang.json`, from `analysis/arch_compare.py` with `--full-only a1p`, so no
grounding statement travels with these numbers: her evaluator has no blind arm,
while Qwen's gray-canvas ΔV on the same panel is 4.79.

### The number an architecture paper rests on: a1 pooled over its own backbone — 2026-10-22

Every comparison so far was a1 against *us*. For a paper that proposes a1, the
load-bearing number is a1 against the backbone it is built from, paired on
identical items. Both now exist on the same panels:

| a1 pooled − Qwen3-VL | panel | Δ | p |
|---|---|---|---|
| xGQA | 7 languages, 88,046 items, 2,786 clusters | **+4.61 [+4.22, +5.00]** | 2e-168 |
| CVQA | 6 languages, 1,858 items | **−1.13 [−3.34, +1.15]** | 0.357 |

**The xGQA gain is a conservative bound, not a matched contrast.** a1 ran at her
64-token budget and Qwen at its own ~1,400 default, so the instrument favours
the backbone and a1 wins anyway. It is not a clean apples-to-apples number and
must not be printed as one: the density control only ever measured 187 → 1,400,
and the 10-03 correction was precisely about extrapolating below the measured
range. Scoring Qwen's xGQA panel at 64 tokens, or a1 at matched, closes it.

**What this does to the stated CVQA weakness.** The weakness as carried until now
was "a1 loses performance on CVQA". The loss is withdrawn — it was the
instrument, worth 3.35 points — but no gain replaces it: the pooled arm is
indistinguishable from its backbone on CVQA at matched resolution. The claim that
survives is scoped rather than negative: the architecture buys transfer where the
bottleneck is language and moves nothing where the bottleneck is cultural
knowledge the backbone does not hold, and the mechanism for the second half is
measured (the question decides 8.7% of CVQA items, 62% sit at chance, and the
country prompt located the gap in absent knowledge).

**The open risk is the closed-ended panel.** Her largest reported CVQA deficit is
−6.10 on the lettered variant, and it has never been scored at matched
resolution; her evaluator has the arm (`--benchmark cvqa_mcq`). If that deficit
survives the resolution correction, "moves nothing on CVQA" is false and the
paper needs a different sentence. One short job decides it, and it should be run
before the claim is written, not after a reviewer asks.

Report `audits/arch_compare_xgqa_a1pooled_vs_qwen.json`, `--full-only a1p`;
Qwen's own gray-canvas ΔV on that panel is 29.80 against our 17.39.

### CG50 read: culturally grounded supervision works where the culture matches, and does not transfer — 2026-10-22

Job 24900531, 60 cells, both readings declared on 2026-10-08 before the arm was
built, reported by `analysis/cg50.py` into `audits/s1_CG50_analysis.json`.

**Reading 1 (bn, country matched) passes.** CG50 − C1 on CVQA-bn, 286 items:
utility **+15.03 [+9.06, +21.05]**, grounding **+12.00 [+5.82, +18.14]**. By the
question-necessity split, the gain is largest on `other`, the block the reference
answers wrongly: **+18.18 [+10.86, +25.86]**, LB5 +11.96, against +10.11
[−2.15, +22.22] on `shortcut` and +9.52 on the 21 `necessary` items. The declared
condition is met. One limit on how far that can be pushed: `other` minus
`shortcut` is +8.07 [−6.35, +21.99], so the subsets do not separate — the block
moved, but the gain is not shown to be specific to it.

**Reading 2 (jv/mn/ga zero-shot) fails.** Grounding gain **+1.35 [−1.32, +4.00]**,
LB5 −0.85 where LB5 > 0 was required; utility +0.75 [−1.69, +3.24]. Source
retention on xGQA-bn is U(C1) − U(CG50) = +0.45 with **UB95 +1.04** against
δ = 1.0, so non-inferiority is missed by 0.04 of a point and is not claimed.
Culturally grounded supervision in one donor language does not reach languages
whose cultures differ.

**The answer-set objection, measured rather than declared.**
`analysis/cg_entity_overlap.py` compares CVQA's English choices with
CulturalGround's English answers: **10.49%** of CVQA-bn gold answers sit in
CG50's 15,000 cultural rows, against 0.0% jv, 0.0% si, 0.31% ga, 0.32% mn. The
share bounds what memorisation can contribute and does not measure it, so the bn
gain is split:

| CVQA-bn | Δ U | Δ grounding | n |
|---|---|---|---|
| answer seen in training | +30.00 [+14.29, +46.43] | +16.67 [+2.30, +30.30] | 30 |
| answer never seen | **+13.28 [+6.72, +20.00]** | **+11.46 [+4.92, +18.13]** | 256 |
| difference | +16.72 [+0.35, +33.94] | | |

0.1049 × 30.00 + 0.8951 × 13.28 = 15.03, the full panel, so the decomposition is
exact. **The effect survives**: on items whose answer the arm never saw the gain
is +13.28 with LB5 +7.72, and grounding rises there too, so this is not an answer
prior. **Exposure is also real**: the gain more than doubles where the answer was
seen and that difference excludes zero. The number to report as the effect is
therefore **+13.28**, with +15.03 given as the full panel and the split beside it.

**What the overlap does not explain is the contrast between the two readings.**
If exposure drove reading 1, bn's clean-item gain should sit near the zero-shot
targets, whose overlap is ~0%. It is +13.28 against +1.35. What separates bn from
jv/mn/ga is that the supervised culture is the panel's own — which is what the
10-08 amendment from Bangladesh to India was for, and without it this contrast
could not have been read at all.

**The confound that remains.** bn carries language supervision and country match
together, and nothing we ran separates them: a reviewer may say bn gains because
the rows are Bengali, not because they are Indian. The arm that separates them is
the one the amendment discarded — Bengali rows built from Bangladesh — and it is
one 3 h 25 training plus its 30-cell evaluation. It should be run before the claim
is written as a claim about culture.

### CG50 on a1, registered before the run — 2026-10-25

If the paper proposes a1, then a1's CVQA weakness is the paper's weakness, and
the intervention that moved our own stack by +13.28 is the obvious thing to try
on it. The swap is mechanically free: `build_culturalground.py` writes `query`,
`vg_image_id` and `nllb_lang_tag`, which is exactly what her `Stage3/train.py`
reads, and the `cg_` images already sit in the directory `a1_train.sh` passes as
`--images-dir`. `a1_train.sh` gains `DATA_PATH` for the per-language stage 3,
with `ARM_TAG` required alongside it so the arm cannot overwrite the control, and
it prints the row counts by source so a run fed the unmixed file is not mistaken
for the arm.

**Design.** Per-language bn, not pooled: replacing half of one file in an
eleven-language pool changes about 1/24 of the rows, too diluted to measure. The
control is the per-language a1-bn arm already trained and already scored at 588
tokens (CVQA-bn 37.76), stages 1 and 2 are shared and not retrained, and
`--data-path` is the only difference. The arm is scored on bn and on jv/mn/ga/si,
whose controls are also already scored, so the matched-culture reading and the
transfer reading both come out of one job.

**Prediction, recorded before submission.** A gain materially smaller than ours.
The mechanism we measured is visual as much as lexical — on bn's unseen-answer
items our grounding rose +11.46 [+4.92, +18.13], not just utility — and in our
stack the vision mapping is trainable and feeds a text-only Gemma, so culturally
grounded pairs can teach it to surface entity-relevant features. In a1 the vision
path is Qwen3-VL's own frozen tower and the only trainable mapping carries the
question, so there is much less for the same rows to change.

**Refutation conditions, both directions.**
- If a1's gain on unseen-answer items reaches our +13.28 with LB5 > 0, the
  reading that the effect lives in the trainable vision connector is **refuted**,
  and the mechanism is elicitation of knowledge the frozen model already holds.
  That outcome rewrites the mechanism section rather than weakening it.
- If a1's gain has LB5 ≤ 0 where ours was +7.72, the effect is
  architecture-specific, which is the predicted outcome and the one that lets an
  architecture paper claim it.

**The reading needs the same split as ours, and that is not built yet.** The
10.49% answer overlap on CVQA-bn applies identically to a1's panel, so an
all-items contrast is not comparable with our +13.28, which is the clean-item
figure. `arch_compare.py` has no subset facility; the labels already exist in
`audits/cg_overlap_labels.json`. That reader is to be written while the job runs,
and the number quoted for a1 must be the clean-item one.

### CG50 on a1: smaller where the culture matches, and it transfers — 2026-11-02

Jobs 25134384 (44 min) and 25134385 (12 min), per-language bn, `--data-path` the
only difference from the control a1-bn arm, both scored at 588 merged tokens on
the same items. The prediction and both refutation conditions were recorded on
10-25, before submission.

| CG50 − control, CVQA | all items | answer never seen | answer seen |
|---|---|---|---|
| **bn** (country matched) | +8.74 [+2.78, +14.29] | **+6.64 [+0.83, +12.41]** (n=256) | +26.67 [+6.90, +46.43] (n=30) |
| **jv/mn/ga/si** (zero-shot) | +4.05 [+1.84, +6.24] | **+4.06 [+1.81, +6.26]** (n=1158) | — (n=2) |

Per language: si +10.22, bn +8.74, ga +5.52, mn +1.60, jv +0.34. McNemar on the
pooled five, 175 CG50-only against 103 control-only, p = 1.9e-05.

**The registered prediction holds on bn and neither refutation condition fired.**
It said the gain would be materially smaller than our stack's; on unseen-answer
items a1 gains **+6.64** against our **+13.28**, about half, with a lower bound of
+0.83 that barely clears zero. It did not reach +13.28, so the reading that part
of the effect lives in the trainable vision connector survives; and its LB5 is
above zero, so the effect is not architecture-specific either. Both doors the
10-25 entry left open stayed shut.

**What was not predicted, and is the most interesting thing here: a1 transfers
and we do not.** Our stack's zero-shot panel gave +1.35 [−1.32, +4.00], a null.
a1's gives **+4.06 [+1.81, +6.26]**, and in a1 the transfer gain is of the same
order as its own matched-culture gain (+4.06 against +6.64), where in ours the
matched culture was ten times the transfer. The same rows do different things to
the two architectures: ours concentrates on the culture it was given, with
instance-specific grounding rising +11.46 there, while a1 spreads roughly evenly
across cultures it never saw. Sinhalese, with 0.0% answer overlap, gains the most
of any language (+10.22).

**A hypothesis, labelled as one.** In a1 the vision path is Qwen's own frozen
tower and the only trainable mapping carries the question, so what culturally
grounded pairs can teach there is how to pose and format, not what to look at —
and format transfers across cultures while knowledge does not. This is not
measured: **her evaluator has no blind arm**, so no grounding statement can be
made for any a1 arm, and the question of whether a1's gain is visual at all is
not answerable with her code as it stands. The methodological gap now blocks a
specific scientific question rather than only a reporting convention.

**What it does to the paper.** Against its own backbone at matched resolution,
plain a1 was indistinguishable on CVQA (−0.48 [−2.97, +2.08] pooled, +2.28
[0.00, +4.65] per-language). With CG50 the same comparison is **+7.26 [+4.70,
+9.87]**, p = 7e-08, over 1,446 items. The CVQA weakness stops being a weakness
to explain and becomes an intervention to report.

**The caveat that bounds the claim.** This is the **per-language** track. Her
current system is pooled, and mixing cultural rows into one language of an
eleven-language pool changes about 1/24 of the rows — too diluted to expect the
same effect. Claiming the intervention for her current system needs either
cultural pools for several donor languages or the result stated for the
per-language track and labelled as such. Reports
`audits/arch_compare_cvqa_a1cg50_vs_a1{,_bn,_zeroshot}.json` and
`..._a1cg50_vs_qwen.json`.

### The pooled cultural arm, registered before anything is built — 2026-11-02

CG50 is one language and one country. Six of the seven pooled donors have their
own CVQA unit, each with its own country, from `audits/cvqa_inventory.json`:

| donor | language | country | panel items |
|---|---|---|---|
| bn | Bengali | India | 286 |
| zh | Chinese | **China 311, Singapore 212** | 523 |
| id | Indonesian | Indonesia | 412 |
| ko | Korean | South Korea | 290 |
| pt | Portuguese | Brazil | 284 |
| ru | Russian | Russia | 200 |

German is the one donor with no CVQA unit. Matched-culture items rise from 286 to
**1,995**, and each language is an independent replication rather than more items
of the same one.

**Chinese separates language from culture, in the same run.** The confound the
10-22 entry had to declare — bn carries language supervision and country match
together — is removed here without an extra training job: build Chinese rows from
**China**, train on them, and read both the China subset and the **Singapore**
subset, which is never trained on. Same language, same supervision, two cultures.
This is a weaker separation than it looks, because Singapore's Chinese culture is
adjacent to China's, so a null there is not proof of a language effect; but a
*gain* on Singapore as large as China's would be decisive against the cultural
reading.

**Design, and whose pool it is.** The pooled recipe is **a1's**, not ours: our
stack has no pooled stage 3, which is the symmetric arm that still does not
exist. So this arm is a1 pooled with cultural rows in six of its eleven
languages, and the six-fold replication of reading 1 is measured on a1 rather
than on Approach 2, where CG50 remains a per-language bn result. One pooled
stage 3, 50% replacement per donor file at a fixed row count, the four zero-shot
targets untouched because the builder refuses them, so the zero-shot claim
survives. About 90,000 cultural rows in a 360,000-row pool,
25% against the 4% a single donor would give. Read on: the six matched panels,
the Chinese-Singapore hold-out, jv/mn/ga/si for transfer, and xGQA-bn for cost.
Every panel gets the answer-overlap split; the number quoted is the clean one.

**Predictions, with their refutation conditions.**
1. *Replication.* At least four of the six donors show a positive clean-item gain
   with LB5 > 0 on their own matched panel. **Refuted if only bn does**, in which
   case 10-22 was a property of Bengali or of CulturalGround's India file and not
   of culturally grounded supervision, and the paper says so.
2. *Culture, not language.* The clean gain on the China subset exceeds the gain on
   the held-out Singapore subset. **Refuted if Singapore gains as much as China**,
   and then every "cultural" claim becomes a language-supervision claim.
3. *Cost.* xGQA-bn retention no worse than the single-language arm's, where
   U(control) − U(CG50) was +0.45 with UB95 +1.04. That arm already missed the
   δ = 1.0 margin by 0.04, so this is the prediction most likely to fail, and if
   it does the trade is reported rather than buried: culturally grounded rows
   replace translated-GQA rows, and what they cost is a result too.

**Gate before building: `job-scripts/cg_probe_donors.sh`.** The country spellings
and the per-language row counts inside each country file are not guessable, and
the usable count per pair is the real dose rather than the 20,000 the build asks
for. This arm has lost three GPU jobs to unchecked properties of this dataset;
the probe is minutes on a login node.

### The two regimes of a1: pooling helps breadth and damages the low-resource targets — 2026-11-03

Santiago's framing proposal is two regimes of one architecture rather than two
architectures, and the contrast it rests on is already measurable from committed
results: both a1 arms are scored on the same CVQA panel at 588 merged tokens.

**Per-language minus pooled, 1,446 items: +2.77 [+0.62, +4.96]**, McNemar 159
against 119, p = 0.019. Per language: **ga +7.67, jv +6.40, mn +2.24, bn −1.75,
si −2.67**.

The pattern is the finding, not the average. On **bn**, where both regimes are
supervised, pooled wins by 1.75. On **ga, jv and mn** the per-language arm wins
by up to 7.67 — and there it is the Bengali checkpoint applied **zero-shot**,
while the pooled arm was **trained on those languages**. A mapping that never
saw Irish beats one that did. Pooling over eleven languages damages the
low-resource targets by more than supervision in them helps.

**Same direction in the other architecture.** X3/D12 (2026-09-14) found a joint
multilingual stage-1 mapping lost 1.18 CVQA points on jv/mn/ga, Javanese worst at
−4.04. Two architectures, one sign, so this is not an implementation quirk.

**The confound runs against the winner, which is why the direction survives it.**
The per-language arm trained one stage-1 epoch against the pooled arm's three
(DESIGN 2026-10-20). On ga/jv/mn the finding holds despite that handicap. On bn
and si, where pooled wins, the confound favours it, so those two cells are the
ones a retrain can move.

**What the frame requires.** (1) Retrain a1-bn per-language with three stage-1
epochs, which removes the confound cheaply. (2) For a claim about regimes rather
than about Bengali, per-language arms for several donors: six chains of stage 1,
2 and 3, which is the real price and the decision to make. (3) Failing that, the
clean contrast is bn alone after (1), with the supervised-against-zero-shot
contrast on the targets reported and labelled as such rather than folded into an
average. Report
`audits/arch_compare_cvqa_a1_perlang_vs_pooled.json`; accuracy only, both arms
`--full-only`, since her evaluator has no blind arm.

**What it does to the paper's claim.** It stops being "a new architecture" and
becomes the training-regime trade-off inside one: shared capacity buys
multilingual breadth where languages share structure, and costs the per-language
specificity that culture-specific entity questions need. That is the decision
Maryam already made when she replaced the per-language track with the pooled one,
and the paper would answer it with numbers.

### Reading the pooled cultural arm: three outcomes, fixed before the data — 2026-11-03

Jobs 25535463/64/65 are queued and the concern raised is that pooling may cost
the cultural gain. Two questions were being conflated, and only the first is in
flight: **A**, does the intervention still work under pooling, which is
(pooled+CG) − (pooled) with the plain pooled arm as control; and **B**, which
regime is better overall, which is per-language+CG against pooled+CG. The jobs
answer A.

Levels already measured on the five-language CVQA panel at 588 merged tokens:
per-language 38.80, per-language + CG50 **43.78** (+4.98), pooled 36.03.

**The two effects compose rather than compete**, and that is what makes A worth
reading on its own: pooling costs per-language specificity (+2.77 for the
per-language regime, today's entry) and culturally grounded supervision buys
specificity. The question is therefore whether the intervention *repairs what
pooling broke*, at a fixed row count.

**Reading, fixed now.**
1. If (pooled+CG) − (pooled) is near the per-language +4.98 with LB5 > 0, the
   intervention is regime-independent: the pooling cost and the cultural gain are
   separable, and pooled + cultural is the configuration to recommend because it
   is the scalable one.
2. If it is positive but materially smaller, there is an interaction: part of the
   gain needs dedicated capacity. The trade-off becomes the result and both
   regimes are reported with it.
3. If it is null (LB5 ≤ 0), culture-specific knowledge requires per-language
   capacity and a shared mapping cannot hold it. This is the strongest mechanism
   claim of the three and it is **not** a failure: it localises the effect and it
   makes the per-language regime the one to recommend, with its cost stated.

No outcome here is a null result in the sense that matters. The answer-overlap
split applies to every panel as before, and the number quoted is the clean one.

### The pooled cultural arm: six of six replicate, pooling strengthens the effect, and the transfer is not cultural — 2026-11-09

Ten CVQA panels per arm at 588 merged tokens, control and arm scored on identical
items. The reading was fixed on 2026-11-03 before the data existed.

**Reading 1 passes on all six matched donors**, where four of six was the bar:

| donor | control | +CG | Δ (all items) | p |
|---|---|---|---|---|
| ru | 41.00 | 61.00 | **+20.00 [+13.13, +26.87]** | 2e-8 |
| zh | 49.52 | 64.31 | **+14.79 [+9.06, +20.60]** | 7e-7 |
| ko | 43.79 | 57.59 | **+13.79 [+8.39, +19.52]** | 2e-6 |
| id | 36.41 | 49.51 | **+13.11 [+8.25, +18.11]** | 2e-7 |
| bn | 39.51 | 51.40 | **+11.89 [+6.33, +17.83]** | 1e-4 |
| pt | 47.54 | 56.69 | **+9.15 [+3.24, +14.84]** | 0.003 |

**Outcome 1 of the registered reading, and beyond it: pooling strengthens the
intervention.** On bn's unseen-answer items the per-language arm gained +6.64 and
the pooled arm gains **+9.77 [+3.97, +15.51]**, LB5 +4.94; the transfer panel goes
from +4.06 to **+10.52 [+7.82, +13.26]**, p = 5e-14. The concern that pooling
would cost the cultural gain is answered in the opposite direction. bn reaches
51.40, which all but matches Approach 2's 51.75 — across the image-copy boundary,
so not a paired comparison.

**The transfer is not culture-specific, and the design caught it.** Javanese's
CVQA country is **Indonesia**, and Indonesian cultural rows were built from
Indonesia, so jv is not a held-out culture in this arm; mn, si and ga are.

| target | country | trained? | Δ |
|---|---|---|---|
| ga | Ireland | no | **+19.94** |
| si | Sri Lanka | no | +12.00 |
| jv | Indonesia | **yes, via id** | +6.40 |
| mn | Mongolia | no | +3.53 |

The one language whose culture is in the training data ranks third of four, and
Irish — whose culture appears nowhere in it — gains twice as much as any other.
A culture-knowledge account predicts the opposite order, so that account is out
for the transfer.

**What the order does track is prior grounding.** Block A measured
instance-specific grounding per target as ga +8.69, jv +4.15, mn −1.39 (none at
all). The gains come in nearly that order, which reads as the intervention
amplifying grounding where there is grounding to amplify and doing little where
there is none — consistent with E4 and with Mongolian's absent grounding. Four
points, so this is descriptive and not a test; it is the hypothesis to design
against, not a claim.

**Not yet reportable, and both are gaps rather than results.** The clean-item
figures exist only for bn: `cg_entity_overlap.py` was run against the CG50
submission, whose panels were bn/jv/mn/ga/si, so its labels cover 286 of 1,783
scored items and `arch_compare` refused the split — correctly. The audit has to
be re-run against the **union** of the six cultural pools, because the pooled arm
trains on all of them and any panel's exposure is now that union. And the
Chinese Singapore subset is absent from the local mirror (`zh.jsonl` is 311 rows,
the China subset only), so **prediction 2, the language-versus-culture
separation, has no data** and the amendment is recorded here rather than
discovered later.

### Literature check before the frame hardens, second pass — 2026-11-09

The 09-26 check cost two novelty claims ("text-side DenseConnector" to
Puranegedara et al. `2508.09091`, "no instance of two bridges into one frozen
LLM" to X-LLM). This pass was run on the claims rather than on the leaderboard,
by a web-search agent with instructions to cite venue, year and arXiv id and to
say so when it found nothing. **Agent output is not a source**: the two
load-bearing numbers below must be confirmed in the original before they are
printed, under the same rule that forbids quoting a baseline from memory.

**Position on xGQA, if mBLIP's numbers verify.** mBLIP mT0-XL (`2307.06930`,
ALVR @ ACL 2024) is reported at 47.71 averaged over the seven non-English xGQA
languages, with a frozen ViT and a frozen mT0-XL **plus trained LoRA**, under
English-GQA-only supervision. Our v4 is 49.66 on the same seven and higher in
every one of them (bn +2.45, de +1.20, id +3.37, ko +2.38, pt +2.03, ru +0.74,
zh +1.47); on the six where ours is genuinely zero-shot, 49.99 against 48.12.
The agent found **no strictly-frozen-LLM xGQA number at all**, so the
positioning is "first strictly frozen" rather than "best overall" — Pangea-7B
(60.4 non-English) and Centurio (54.8) are higher and neither is frozen.

**Claims that survive.** No work maps a multilingual text encoder into a frozen
LLM or frozen VLM **generatively** for multilingual VQA; the near misses are
text-only (LLINK `2510.27254`; XBridge, ACL 2026, `2603.17512`, which also uses
NLLB; `2508.09091`) or at the retrieval/embedding level with English-only
training (M2M, Findings EACL 2026, `2601.10096`).

**The two-bridges claim narrows a second time.** X-InstructBLIP (ECCV 2024,
`2311.18799`) trains one instruction-aware connector **per modality**, each on
its own data, into one **frozen** LLM, and reports emergent cross-modal
reasoning; DAMC (ACL 2024, `2024.acl-long.606`) composes such connectors
training-free. Neither pairs a multilingual-**text** connector with a vision
connector, so the claim is admissible only in that narrowed form, with
X-InstructBLIP cited as the precedent.

**Pooled against per-language is the cleanest gap of the three**, which is the
frame proposed on 11-03. Nothing found measures it for a connector into a frozen
model in any modality. The reference frame to position against is machine
translation: Escolano et al. (EACL 2021, `2021.eacl-main.80`) found
language-specific encoder-decoders beat shared ones by +2.92 BLEU on seen pairs
while shared transferred better zero-shot. Our pattern is adjacent and not
identical — per-language wins CVQA even where it is applied zero-shot — and
stating that against an established result is stronger than stating it alone.

**A constraint on every comparison table.** Centurio and Pangea xGQA/CVQA
numbers are **not** zero-shot cross-lingual: their training mixes contain
NLLB-translated GQA and machine-translated multilingual instructions. Any table
putting our numbers beside theirs needs a protocol column, which is the same
discipline the instrument work has demanded since 10-02.

**An opening worth taking.** WorldCuisines (NAACL 2025 best theme paper,
`2410.12705`) has **no frozen-backbone entry** and nobody has trained on the 1M
split its authors released. Her evaluator already scores it and
`build_worldcuisines.py` exists, so this is cheap first-mover territory.

Still open: the cultural-supervision novelty check, whose agent had not reported
when this entry was written.

### Cultural-supervision novelty check: the dose survives, the transfer claim does not — 2026-11-09

Second half of today's check, same rules: agent output with citations, to be
confirmed at source before anything is printed.

**The dose-controlled design survives.** No work replaces a fixed fraction of
translated VQA rows with culturally grounded rows at a **constant total row
count**. The nearest prior art is CultureVLM (`2501.01282`), which sweeps
fine-tuning data size 5–100% on one corpus; Multimodal Cultural Safety (TMLR
2025, `2505.14972`), which fine-tunes on ~1.6K country-overlapping against ~2.4K
country-exclusive CVQA examples with budgets not equalised; and Pangea (ICLR
2025), which holds the total at 500K while sweeping the **English** ratio. And
CulturalGround itself has **no budget ablation at all** — "ablation" and "budget"
do not occur in either its arXiv v2 or its camera-ready.

**The transfer claim is already published, and by CulturalGround itself.**
"Grounding Multilingual Multimodal LLMs With Cultural Knowledge" (EMNLP 2025
main, `2025.emnlp-main.1232`, §4.3) reports CulturalPangea improving on 17
ALM-Bench languages absent from CulturalGround, and CultureVLM reports
continent-to-continent transfer plus +7 on CVQA. So "cultural supervision
transfers" is not ours to claim.

**What today's result does instead is contradict the explanation.**
CulturalGround's hypothesis for its transfer is cross-lingual alignment of
representations per cultural entity. Our 11-09 breakdown is incompatible with
that: Irish, whose culture appears nowhere in the training pools, gains +19.94,
while Javanese — whose CVQA country is Indonesia and whose culture **is** in the
pools via Indonesian — gains +6.40 and ranks third of four. An entity-alignment
account predicts the opposite order. And Multimodal Cultural Safety reports the
opposite phenomenon outright: gains "contingent on country or region overlap",
absent for non-overlapping countries. So the transfer finding is a **measured
disagreement with two published results**, which is a stronger position than a
fresh claim and tells us what the paper has to argue against.

**The quotable contrast, protocols permitting.** CulturalPangea uses 18M cultural
samples with the connector **and the LLM** trainable for **+2.2** on CVQA (56.9 →
59.1). This arm uses **90,000** cultural rows with every large model frozen and
gains +9.15 to +20.00 per donor language. The protocols differ — theirs is MCQ
averaged over 31 country-language pairs, ours is per-language panels at 588
merged tokens against a matched control — so the deltas are not a paired
comparison and must be labelled. The claim worth making is not that cultural
supervision helps but that **the budget was never the binding constraint**.

**Our overlap audit is novel in kind, and their audit has a stated gap.** The
CulturalGround **camera-ready** carries a contamination analysis the arXiv v2
omits (Appendix F, Tables 5–6): 10 images shared with CVQA, 0.6% overlap,
accuracy 57.1 → 56.6 when overlapping items are removed. Its footnote 7 says the
figure was computed on an early 2.3M-sample, 6-language CulturalGround, not the
released 22M/39-language corpus. And no **answer-string-level** overlap audit
against CVQA exists anywhere, which is what `cg_entity_overlap.py` does.

**Read before writing**: the EMNLP camera-ready, `2025.emnlp-main.1232`, §4.3 and
Appendix F. The arXiv version has neither, so the two sections that speak
directly to our claims are the easiest ones to miss.

### EMNLP 2026 workshops, swept by venue: our modelling is unchallenged and the blind-arm claim is gone — 2026-11-10

The claim-targeted check of 11-09 could not answer "is anyone working on our
tasks", because searching by claim finds competitors and misses everything else.
This pass was scoped by venue, and it reports its own coverage: **28 of 28
co-located workshops, 1,525 titles read, all 1,491 abstracts regex-searched**,
proceedings fully indexed two weeks after the conference. So "nothing found"
here means nothing, not "not online yet".

**Zero occurrences of CVQA, xGQA or WorldCuisines** in 1,491 abstracts. And the
two modelling topics are empty: no workshop paper trains a connector from a
multilingual text encoder into a frozen LLM or VLM, and none does zero-shot
cross-lingual multimodal transfer without target-language multimodal
supervision. The only structural analogue is `2026.oracle-main.32`, a trained
graph-to-LLM projection that transfers zero-shot to Portuguese.

**The question-blind claim is published, and more sharply than ours.**
`2026.groundlm-1.83` reaches **0.8475 answer accuracy with no visual input at
all** on GoldenViewVQA and states that the benchmark "permits substantial
performance without image access"; `2026.groundlm-1.90` reports **0.95 with no
image**, concluding that "option phrasing alone largely solves the answer head";
`2026.luhme-1.24` leaves **68% of HellaSwag predictions unchanged** under a
lorem-ipsum question and releases BenCheck, a package for auditing
multiple-choice benchmark validity; `2026.arabicnlp-sharedtasks.94` beats a
GPT-4-as-judge baseline with an image-blind frequency prior. And
`2026.docinsights-1.6` is the template for the paper we were planning: one
prompt suffix moves DocVQA ANLS from **94.2 to 7.5**, and two suffixes
`lmms-eval` ships for the same task differ by **28.8 points**.

**What survives is the axis we actually measured.** In 1,491 papers **nobody
reports that the visual token budget changes a VQA conclusion**. The nearest are
`2026.docinsights-1.34` (dpi and a 1568 px provider cap in document QA) and
`2026.docinsights-1.20` (512x512 against 64x64 flips which typographic layer is
read). So the short paper's novelty moves from "nobody runs blind controls on
VQA" — now false — to **the visual-token-budget axis, and the fact that neither
control has been applied to a multilingual, culturally grounded VQA benchmark**.
That is the same conclusion the 10-12 overlap analysis reached from the other
direction: the resolution result is the only piece the main paper does not
consume.

**Worth citing in the main paper**: `2026.mrl-1.27` (language-specific features
are recoverable throughout a multilingual LLM, against the edge-layer story) and
`2026.mrl-1.19` (no shared, causally transferable refusal direction), both of
which bear on the pooled-against-per-language frame; `2026.mrl-1.20` (63.4% of a
machine-translated dialect benchmark flagged by native speakers) and
`2026.oracle-main.24` (tokenization sets the measurement scale, and one in five
significant associations reverses sign when units are made comparable), the
genre our instrument work belongs to; `2026.wslp-1.24`, a matched visual
intervention reported honestly as directional (+3.17, CI [-0.17, 6.50],
p = 0.082) — the model for how to report our own marginal cells; and
`2026.arabicnlp-sharedtasks.89`, which measures a **9% answer-flip rate between
identical runs at temperature 0**, directly relevant to CLAUDE.md's standing note
that no measured noise floor exists.

**A venue correction.** C3NLP, ALVR, Eval4NLP, LoResLM, LoResMT and SIGTYP were
**not** co-located with EMNLP 2026; of the priority list only MRL, BlackboxNLP
and Insights were. `2026.c3nlp-1` is a 2026 volume at another venue, so C3NLP
needs its own sweep — it is where culturally grounded multimodal work would land
and it is the venue recommended for the short paper.

### EMNLP 2026 main and Findings: our thesis is published in speech, and her backbone is current — 2026-11-10

Coverage, stated by the sweep: **5,182 papers** (2,704 main, 2,478 Findings), all
abstracts parsed from the Anthology volume HTML, plus **699 full-text PDFs**
grepped for our benchmark names, cross-checked against the official programme at
99.4%. Residual gap declared: the other ~4,483 papers were read at
title-and-abstract level only.

**Across 5,182 abstracts, CVQA, xGQA and WorldCuisines appear zero times**, and
only one paper in the volume reports a number on any of them.

**The finding that changes our positioning: `2026.emnlp-main.2427`,
"Text4Speech"** (Sterz, Korhonen, **Vulić**, Glavaš). Two-stage alignment into an
LLM: align a **multilingual text encoder** to the LLM using abundant text, then
align the other modality's encoder with limited data, training only the alignment
parameters, by self-distillation on the LLM. 90 languages, up to +6% on
Fleurs-SIB over an ASR cascade. Its headline claim is that **text-based alignment
is what makes aligning the other modality sample-efficient** — which is this
project's architectural bet, run in speech, by a group that includes an author of
the original xGQA paper that anchors our research question. It does not touch the
cultural intervention or the grounding measurement, but the mechanism claim is no
longer ours to make first. It must be cited prominently rather than left for a
reviewer to supply.

**Maryam's ask, answered from the data.** Backbone census over 5,182 abstracts:
**Qwen3-VL 37 mentions against Qwen2.5-VL's 29** — Qwen3-VL has become the
default open multimodal base, and it is the one a1 already uses, so her backbone
is current and nothing needs changing. New frozen multilingual dual-encoder bases
are **MetaCLIP-2 Worldwide-Huge** and **SigLIP-2 SO400M**. And **Pangea,
Centurio, mBLIP and Aya Vision received zero abstract mentions each**, which cuts
both ways: mBLIP is the frozen-backbone number the 11-09 check said we beat, and
nobody at this venue is citing it any more.

**Useful to the frame.** `2026.emnlp-main.2625` gives the theory for the
pooled-against-per-language result: cross-lingual generalisation **factorises
into language-specific encoding layers and language-agnostic composition
layers**, composition being the more influential and needing no target-language
data. `2026.findings-emnlp.320` (OmniFusion) is a gated connector into a frozen
multimodal base and reports that early and middle layers transfer better than
late ones. `2026.emnlp-main.840` is the only paper with CVQA numbers — frozen
multilingual VL encoders with a trainable front-layer trunk, scored by cosine
similarity over four candidate texts rather than generatively — and it excludes
CVQA from its headline mean for having "a higher noise floor".

**Two more open axes confirmed.** Of roughly eight visual-token-budget papers,
all are efficiency-motivated and **none measures the effect of resolution or
token budget on a multilingual or cultural benchmark score**. And of 34
contamination and leakage papers, **none audits a multilingual or multimodal
benchmark** for train-test overlap. Both of our instrument contributions survive
at main and Findings as they did at the workshops.

### Her replay arm measured: the CVQA lead does not survive against her best system — 2026-11-16

The arm trained on 2026-10-23 (job 24900567, 20 h, `arm=pooled_replay`, eleven
languages plus English, no cultural rows) sat unevaluated for three weeks. Scored
now on all ten CVQA panels at 588 merged tokens, one job per language.

**Her replay claim holds, and is larger here than she reported.** pooled+replay
minus pooled is **+2.38 [+1.17, +3.60]**, p = 0.0002, over 2,943 items; her own
figure was +1.63. Level 39.72 to 42.10. Per language: ga +6.44, ru +6.00,
si +3.56, bn +3.15, ko +2.41, jv +2.36, id +1.94, zh +0.96, pt +0.70, and
**mn −2.24**, the only loss and again the target Block A found to have no
instance-specific grounding.

**Our CVQA advantage does not survive the comparison against her best arm.**

| contrast | Δ | p |
|---|---|---|
| v4 − a1 pooled | **+4.14 [+1.74, +6.62]** | 0.0013 |
| v4 − a1 pooled+replay | **+1.67 [−0.79, +4.20]** | 0.198 |

McNemar 287 v4-only against 256 replay-only, 1,858 items. Per language we lead
mn +9.62, si +4.89, jv +3.37, id +1.94 and lose bn −3.50, ga −5.52.

**This is the 10-13 concession, measured.** That entry granted her offset at face
value and computed a lead of about 2.5 points, with 1.74 − 1.63 = 0.11 at the
conservative end. The offset is 2.38 rather than 1.63, and what remains is +1.67
with an interval covering zero.

**What the paper may and may not say.** It may say that v4 leads her **current**
system on CVQA by 4.14, significant and paired on identical items. It may **not**
say that our architecture leads on CVQA, because against her best arm the
difference is not detectable. The scoped version is the one that survives review,
and it is also the more useful statement for her: the replay arm is worth running.

Nothing else moves. CG50's +7.26 over a1's own backbone is a within-architecture
result and does not depend on beating v4; the per-language against pooled regime
contrast is unaffected; and the xGQA direction (a1 ahead by 7.95 over v4, and by
4.61 over its own backbone) is untouched. Reports
`audits/arch_compare_cvqa_a1replay_vs_pooled.json` and `..._vs_v4.json`;
accuracy only, her evaluator has no blind arm.

### CulturalGround camera-ready read: they ran our audit, on another benchmark — 2026-11-16

The 11-09 entry left reading the camera-ready as an open action because the
arXiv carries neither §4.3 nor Appendix F. Read now from the Anthology PDF
(`2025.emnlp-main.1232`, 46 pages): §4.3 on page 6, "Contamination Analysis" with
Tables 5 and 6 on page 17.

**Correction to the 11-09 entry.** It recorded that no answer- or name-level
overlap decomposition exists in their work and that ours was novel in kind. That
is wrong. **Table 6 is exactly that analysis**: MERLIN at the entity-name level,
46% of items contaminated, Pangea-7B 69.3 contaminated against 62.4 clean,
CulturalPangea-7B 87.0 against 76.4, so the gain is +15.7 overall, +17.7 on
contaminated items and **+14.0 on the clean subset**, with 3.7 points attributed
to the overlap advantage. Same clean/contaminated split, same purpose.

**What is actually ours, stated narrowly.** Three things, all verified in the
PDF:

1. **They never audit CVQA at the answer or name level.** Their CVQA audit is
   Table 5, **image-level only**: a small image overlap and under 0.53% absolute
   accuracy change. Answer strings are never compared for CVQA.
2. **Their CVQA audit is not of the released corpus.** Footnote 7 and the Table 5
   caption both state that CVQA and ALM-Bench contamination was computed on an
   early model trained on an early CulturalGround of **2.3M samples in six
   languages: English, Hindi, Vietnamese, Japanese, Indonesian, Tamil**. The
   released corpus is 22M over 39. Table 6's MERLIN numbers use the final model;
   the CVQA ones do not.
3. **Five of our six donors are outside their six.** Only Indonesian is shared.
   Their CVQA contamination result is silent on bn, zh, pt, ru and ko, which are
   five of the six languages our cultural numbers rest on.

**This improves our position rather than weakening it.** We no longer have to
argue the design: we apply **their own** decomposition, citing Table 6 as the
protocol, to the benchmark and corpus version where they did not apply it. A
reviewer who accepts Table 6 accepts our audit by construction.

**And the mechanism contradiction stands, now with their wording.** §4.3 says
CulturalPangea transfers to 17 ALM-Bench languages absent from CulturalGround,
and hypothesises that "most entities are accompanied by QA examples in multiple
languages, which encourages the model to align semantic representations". Our
per-country ordering is incompatible with that: Irish, whose culture appears in
no pool, gains +19.94, while Javanese, whose culture is present through the
Indonesian pool, gains +6.40 and ranks third of four. Entity-level alignment
predicts the opposite ordering.

Unchanged: the dose design is still absent from their paper. Neither "ablation"
nor "budget" occurs in it, and no arm holds total row count fixed.

### Three seeds for the cultural recipe, registered before the runs — 2026-11-17

Audit of what the cultural claims actually rest on: **one checkpoint each.**
`a1_bn_cg50` (scored on bn/ga/jv/mn/si) and `a1_pooled_cg` (scored on all ten)
are single training runs, and no cultural arm anywhere in the project has a seed
replicate. CLAUDE.md requires three seeds for a recipe claim, and "replace half
the stage-3 rows with culturally grounded ones" is exactly that. The +7.26 over
a1's own backbone is therefore one draw, and how wide the distribution is behind
it is unmeasured.

Two more seeds of the pooled arm, 13 and 7, launched by
`job-scripts/a1_cg_pooled_seeds.sh`. Seed 42 is the arm already scored as
`a1_pooled_cg_matched`. `SEED` is new in `a1_train.sh`: it defaults to her
trainer's own 42 so every earlier arm reproduces at its existing path, it is
appended to the slug only when it differs, and it reaches **stage 3 only** --
the stage-1/2 trainer takes no such flag.

**Scope, which must travel with the number.** All three seeds warm-start from
the same `a1_pooled_stage2` checkpoint. What this measures is the spread of the
intervention's stage-3 training, not of the whole pipeline, so any CI over the
three is conditional on that shared warm start and on these three trajectories.
It bounds the smaller of the two variances; a wider claim needs stage 1 and 2
retrained per seed, which is about 150 h and is not planned.

**Prediction.** The three-seed mean stays above the control with a lower bound
clear of zero, and the across-seed SD is small next to +7.26.

**Refutation.** An SD comparable to the effect. That would mean the single-seed
number was a draw from a wide distribution, and no cultural claim in the paper
survives without many more runs -- including the six-donor replication, whose
six arms are six languages of one checkpoint, not six independent draws.

Still to write: the across-seed reader in `analysis/`. Each seed reads against
the control with `arch_compare.py` today; the mean/SD/range form CLAUDE.md asks
for has no script yet, and it will be written against the real files rather than
against a guess at their shape.

### The cultural recipe holds at three seeds — 2026-11-18

Seeds 13 and 7 of the pooled cultural arm trained and scored on all ten panels
(20 files, harvest `eb92846`). Read against the plain pooled control with
`arch_compare.py` per seed, then across seeds by the new
`analysis/cg_seed_spread.py` (8 tests). **The prediction registered on 11-17
holds, and by a wide margin.**

| panel | seed 42 | seed 13 | seed 7 | mean | SD | range | SD/mean |
|---|---|---|---|---|---|---|---|
| six matched donors | +13.46 | +12.39 | +13.63 | **+13.16** | 0.67 | 1.23 | 5.1% |
| four zero-shot targets | +10.52 | +9.74 | +8.28 | **+9.51** | 1.14 | 2.24 | 12.0% |
| all ten | +12.30 | +11.35 | +11.52 | **+11.72** | 0.51 | 0.95 | 4.3% |

The refutation condition was an SD comparable to the effect. On all ten items it
is 4.3% of the mean. **Eighteen of eighteen donor-seed cells improve**, and the
donor ordering is stable at both ends: ru and ko are top two in every seed, bn
and pt bottom two in every seed.

**The mechanism contradiction replicates, which is the load-bearing check.** The
argument against CulturalGround's §4.3 explanation rests on a per-language
zero-shot ordering, the noisiest number here, so it was tested before being
relied on:

| target | s42 | s13 | s7 | mean | SD | rank per seed |
|---|---|---|---|---|---|---|
| ga (culture in no pool) | +19.94 | +17.79 | +16.87 | **+18.20** | 1.57 | 1/1/1 |
| si | +12.00 | +11.56 | +11.56 | +11.70 | 0.26 | 2/2/2 |
| jv (culture present via id) | +6.40 | +4.71 | +3.70 | +4.94 | 1.36 | 3/4/3 |
| mn | +3.53 | +4.81 | +1.28 | +3.21 | 1.78 | 4/3/4 |

Irish ranks first in all three seeds and beats Javanese in all three. Entity-level
cross-lingual alignment predicts the opposite ordering, so that explanation stays
refuted on replicated data rather than on one run. jv and mn swap ranks between
seeds and are not separable; nothing in the argument needs them to be.

**Scope, which must travel with every SD above.** All three seeds warm-start
from one shared `a1_pooled_stage2`, so this bounds the **stage-3** training
variance of the intervention, not the pipeline's. It is conditional on these
three trajectories and is not a population CI over training randomness.
`cg_seed_spread.py` writes that sentence into every report it emits, and a test
asserts it is there.

**What this does not fix.** Every number above is **all-items**. The
answer-overlap audit has still not been run: `audits/cg_entity_overlap.json` is
the single-pool bengali version from 10-23, and `cvqa_subset_labels.json` does
not exist. Seeds answer "is the effect real given this training run"; the audit
answers "is the effect memorisation". Both are required and only one is done.

Reports: `audits/arch_compare_cvqa_cg_s{42,13,7}_{donors,zeroshot,all}.json` and
`audits/cg_seed_spread_{donors,zeroshot,all}.json`.

### Answer overlap across all ten panels: exposure does not predict gain — 2026-11-18

`read_cg_overlap.sh` run over the union of the six donor pools (180,000 rows,
90,000 cultural, 65,354 distinct answers, 80,013 distinct entity labels) against
the ten scored panels of the pooled cultural arm. The launcher now reads panels
from the scored result files rather than an S1 submission, because the pooled arm
has none and the result files carry `id`, `choices` and `answer_index` — so the
audited universe is exactly the one scored.

Gold-answer share, against the three-seed mean gain over the plain pooled
control:

| target | overlap | gain |
|---|---|---|
| ko | 27.9% | +15.40 |
| id | 18.9% | +13.19 |
| jv | 16.2% | +4.94 |
| bn | 10.8% | +10.37 |
| zh | 9.3% | +13.18 |
| ru | 9.0% | +18.50 |
| pt | 8.5% | +9.86 |
| mn | 1.3% | +3.21 |
| si | 0.9% | +11.70 |
| ga | 0.6% | +18.20 |

**Spearman ρ = +0.055, Pearson r = +0.112, r² = 0.012 over ten targets.**
Exposure accounts for about one per cent of the variance in gain. Ten points
cannot exclude a modest correlation and the test is underpowered by
construction, so the claim is the point estimate and the extremes, not an
absence of relationship: the least exposed target, ga at 0.6%, has the **largest**
gain at +18.20, and jv at 16.2% has one of the smallest at +4.94. Memorisation
predicts the opposite ordering at both ends.

This also sharpens the earlier five-panel reading, which lacked the donors. The
donor side is not monotone either: ko at 27.9% gains +15.40 while ru at 9.0%
gains +18.50.

**Still pending, and it is the citable half.** A share only bounds the
contribution. The decomposition — gain on overlapping against clean items, the
form of CulturalGround's own Table 6 — needs the per-item labels
(`audits/cg_overlap_labels_pooled.json`), which exist on the cluster and have
not been harvested. `arch_compare.py --subset-labels` consumes them directly.

### The audit closes: 91% of the cultural gain is on items never seen — 2026-11-18

Per-item labels harvested (`faebbb9`), and the decomposition run on all three
seeds with `arch_compare.py --subset-labels`, then across seeds with
`cg_seed_spread.py --subset` (new flag, 10 tests). This is the form of
CulturalGround's own Table 6, which their paper applies to MERLIN and never to
CVQA.

Three-seed means over the plain pooled control:

| panel | items | full | clean | overlap |
|---|---|---|---|---|
| all ten | 2943 / 2626 / 317 | **+11.72** | **+10.65** | +20.61 |
| six donors | 1783 / 1522 / 261 | +13.16 | **+11.54** | +22.61 |

Every seed's clean-subset CI clears zero (all ten: +11.16 [+9.3, +13.0],
+10.28 [+8.5, +12.1], +10.51 [+8.7, +12.4]). Across-seed SD on the clean subset
is 0.45, tighter than on the full arm.

**Exposure does help where it happens, and it is rare.** Overlapping items gain
roughly twice as much, +20.61 against +10.65, so there is a real memorisation
component rather than none. But they are 317 of 2943 items, so in their own
terms the overlap advantage accounts for **1.07 of the 11.72 points, about 9%**,
and the weighting checks out: (2626 × 10.65 + 317 × 20.61) / 2943 = 11.72.

**By their metric our intervention is the less contaminated one.** CulturalGround
reports 3.7 of 15.7 points, about 24%, attributable to overlap on MERLIN. Ours is
9%. Protocols differ and the benchmarks differ, so this is a comparison of
decomposition shares and not of methods, and it must be labelled that way.

**Consequence: the six cultural numbers are citable.** The claim the paper makes
is the clean-subset figure, **+10.65 over the plain pooled control across ten
panels, three seeds, SD 0.45**, with the full-arm figure and the overlap share
reported beside it. Nothing here rests on a single training run or on all-items
accuracy any more.

Both concerns registered against this arm are now answered: seeds (11-18) say
the effect is not a draw from a wide distribution, and this says it is not
memorisation. Reports `audits/arch_compare_cvqa_cg_s{42,13,7}_{donors,all}_split.json`
and `audits/cg_seed_spread_{donors,all}_{clean,overlap}.json`.

### Epoch-matched per-language arm, registered before the run — 2026-11-18

`job-scripts/a1_perlang_epochs.sh` chains stage 1 at three epochs, stage 2 and
stage 3 for a1-bn per-language, then the CVQA eval on bn/jv/mn/ga/si at 588
tokens. `RUN_TAG=e3` is new in `a1_train.sh` and lands in all three stage paths,
so the one-epoch arm stays on disk and the existing contrast stays reproducible.
Stage 1 asks 24 h because one language at three epochs is ~13.5 h by her own
measurement; the other two take the 12 h partition.

This closes item (1) of the three the 11-03 entry said the frame requires. The
+2.77 compares one stage-1 epoch against three, and while the confound runs
against the winner on ga/jv/mn, bn and si are the cells where pooled wins and
the confound favours it.

**Prediction.** The per-language arm improves. The question is whether it
improves enough to flip bn or si. If the pooled lead on those two survives
matched epochs, the regime trade-off is real and the frame holds as written.

**Refutation of the frame, not of the arm.** Per-language ahead on all five
panels. That would mean pooling never helps, the trade-off does not exist, and
the two-regimes story needs rewriting rather than renumbering.

Item (2), per-language arms for several donors, is still unfunded: six chains of
three stages. Item (3) remains the fallback — bn alone, with the
supervised-against-zero-shot contrast reported separately rather than averaged.

### The venv was on $SCRATCH and Alliance purged it mid-chain — 2026-11-19

The epoch-matched chain lost stage 2 four seconds in, job 27170006, exit 1:
`ModuleNotFoundError: No module named 'torch._utils_internal'`, with
`distutils-precedence.pth` failing on `_distutils_hack.add_shim`. Stage 1 had
imported the same torch nine hours earlier and ran to completion.

**The cause is the filesystem, not the code.** `_utils_internal.py` is gone from
the installed package while `pip check` reports "No broken requirements found":
pip's metadata is intact and the files underneath it are not. That is a purge,
not a failed install or an interrupted upgrade. The venv lived at
`$SCRATCH/venvs/m2-align`, and Alliance purges scratch by file age regardless of
use, so a venv installed months ago qualifies however often it is activated.

**Why it was invisible.** Nothing reports a purge. `pip check` passes, the
activation succeeds, `python` starts, and the first symptom is an ImportError
inside a job that has already waited in the queue and consumed an allocation. In
this chain the cost was the 8 h 52 m of stage 1 held hostage behind a four-second
failure, and stages 3 and the eval silently dropped on `afterok`.

**Three changes.** (1) The 35 job scripts that activated the venv now take
`${VENV:-$HOME/venvs/m2-align}`, off the purged filesystem and overridable in one
place. (2) Each one hard-fails on `import torch` immediately after activation,
so a damaged venv costs seconds instead of a stage; the error names the rebuild
command. (3) `env.sh` checks torch too, and the `qwen` venv's default moved off
scratch as well — it was exposed identically and had not yet been bitten.

**The repo had no requirements file**, so a rebuild was guesswork at the moment
pip's metadata was the only surviving record of what was installed. Captured to
`job-scripts/requirements.txt` while that metadata was still readable. Anything
reconstructing this environment installs from Alliance wheels with
`pip install --no-index -r`, never from PyPI.

Stage 1's checkpoint survived at `outputs/a1_bn_e3_stage1`; only stages 2 and 3
and the eval need resubmitting.

### Protocol P1: the pooled recipe, frozen — 2026-12-03

The main table's protocol, fixed so that every later experiment is defined by it
rather than negotiated against it. **Pooled, not per-language**, decided on the
evidence in the entry below this one's date: xGQA shows no regime effect at all
(a1 pooled over v4 by 7.07 to 8.75 in all seven languages, mean 7.95, flat
enough to be the backbone's vision tower and not the training regime), and on
CVQA the cultural intervention on pooled buys more than per-language did on
three of the four zero-shot targets (ga +18.20 against +7.67, si +11.70 against
−2.67, mn +3.21 against +2.24; jv is the one loss, +4.94 against +6.40).
Per-language becomes a reported ablation, not the protocol.

**Architecture.** Frozen NLLB-200-600M encoder, one trainable mapping
(MLP + `end_boundary`), frozen Qwen3-VL-8B-Instruct with its vision tower frozen
too (verified in `Stage3/model.py:528–543`).

**Stages, all three at 3 epochs, lr 2e-5, batch 4, grad-accum 8,
max_seq_len 256, max_gen_len 16.**

| stage | data | languages |
|---|---|---|
| 1 | text alignment, `<Language>_to_English.jsonl` | the eleven: bn ru de zh pt id ko jv mn si ga |
| 2 | captions, warm-start from stage 1 | the same eleven |
| 3 | VQA, warm-start from stage 2 | the eleven **plus English** |

**Intervention (CG50).** In stage 3, for each of the six donors
**bn zh id pt ru ko**, half that language's translated-GQA rows are replaced by
CulturalGround rows from that language's own CVQA country, 15,000 cultural rows
per donor, **total row count held fixed**. The four zero-shot targets
jv mn si ga are never touched, and the builders refuse them, because training on
a target ends its zero-shot claim.

**Evaluation.** CVQA on ten languages and xGQA on seven, per-item records
(`id`, `choices`, `answer_index`, `correct`). CVQA at the matched visual budget
**602112 px (588 merged tokens)**, never at her 65536 default; the resolution
correction is what the October CVQA gap turned out to be.

**Statistics.** Paired on identical items, exact McNemar for a single pair,
image-cluster bootstrap stratified by target for every interval. Three stage-3
seeds (42, 13, 7) off one shared stage-2 checkpoint; every SD so derived bounds
stage-3 variance and says so.

**Lineage.** Everything measured to date is `parallel` at `51e68b4`. Her active
branch is `restructure`, which is a rewrite of the same architecture, and
`DESIGN`'s own rule forbids pairing numbers across a trainer boundary on the
assumption that two implementations agree.

**The bridge decides the re-run list, and it is one job.** Train the pooled
control on `restructure` and score it on CVQA ×10 and xGQA ×7. If it lands
within the seed spread of the `parallel` control, the branches are declared
equivalent for this architecture and the existing arms stand; if it does not,
every arm is retrained on `restructure`. One chain against roughly 120 GPU-hours
of blind retraining is the cheapest decisive test available, and it is the same
shape as every other call in this record.

**Cells the protocol exposes as missing**, independent of the bridge:

| cell | state |
|---|---|
| xGQA ×7 for the cultural arm | **only bn exists** — the headline intervention has no xGQA evidence beyond Bengali |
| xGQA ×7 for the replay arm | absent entirely |
| CVQA closed-ended (`cvqa_mcq`) ×10 | implemented in `restructure`, never run |
| per-language epoch-matched arm | stage 1 done (job 27170005), stages 2–3 pending the venv rebuild |

The first is the one that can embarrass the paper: a claim that cultural
supervision buys CVQA without costing xGQA currently rests on one language.

**What `restructure` still lacks.** Per-item records are fine
(`src/evaluate.py:341` merges the source row into each record, so pairing works),
`--seed` is plumbed, `VISUAL_PIXELS` is overridable since our PR #1 merged, and
`cvqa_mcq` is implemented. Two gaps: no blind mode of any kind (no `blind`,
`gray` or `shuffle` in `evaluate.py`), which blocks every grounding statistic,
and no cultural hook in `data/build_stage3.py`, which only takes
`download|translate --langs`. Neither blocks P1's accuracy table; the first
blocks the grounding claims and is the one to build next.

### Correction: "pooling damages low-resource targets" is a hypothesis — 2026-12-03

The 11-03 entry states that "pooling over eleven languages damages the
low-resource targets by more than supervision in them helps". The comparison
behind it is sound; the label on it is not, and it has been repeated since.

**What the data supports.** Stage 3 is about 360,000 rows over twelve (the
eleven plus English), so roughly **30,000 rows per language, uniform** — Irish
carries exactly the supervision Bengali does. A Bengali-only mapping trained on
its 30,000 rows and never shown Irish beats, on Irish, a pooled mapping trained
on 360,000 rows that include Irish's own 30,000, by **+7.67**. The effect is
therefore not a data-volume effect; the shared mapping fails to exploit
supervision that is present in equal measure. Same direction on jv (+6.40) and
mn (+2.24).

**Why the label does not follow.**

1. **Confounded by construction.** The four targets where the Bengali mapping
   wins are precisely the four held out of per-language training. No
   per-language arm exists for de, ru, zh, pt, id or ko, so nothing here tests
   whether a German-only mapping would also beat pooled on Russian. In this
   data "low-resource" and "held out of per-language training" name the same
   four languages.
2. **Sinhala contradicts it.** Pooled wins si by 2.67, and Sinhala is as
   low-resource as Irish. Three of four, with the exception unexplained.
3. **The stage-1 epoch confound** (one against three) still sits under all
   four cells.

**What may be claimed**: for three of the four languages held out of
per-language training, a Bengali-only mapping outperforms a pooled mapping
trained on those same languages at equal row counts. Interference of the shared
mapping's capacity, not thin supervision. Whether low-resource status is the
variable is **untested**.

**The test, and it is cheap.** One per-language chain for a high-resource
language (de or ru), scored zero-shot on the other high-resource languages. If a
German-only mapping also beats pooled on ru/zh/pt, the interference is general
and the finding gets stronger and stranger: pooling loses to any monolingual
mapping. If it does not, the low-resource reading survives as a measured result
rather than an assumed one. Three stages, about 25 h, and both outcomes are
publishable — which is why it is worth running.

Until it runs, no text may say pooling damages low-resource languages. It may
say pooling loses to monolingual transfer on three of four held-out targets
despite equal supervision.

### The China-against-Singapore control, registered before the run — 2026-12-03

Prediction 2 of the 11-02 registration has had no data because the Chinese
panel we score is China's 311 items and Singapore's 212 were in no panel at all.
Built now, and it needs **no retraining**: the control and the three cultural
seeds already exist, and the CVQA parquet carries its images embedded, so the
whole control is one login-node build and four short evals.

**Why Chinese and only Chinese.** The inventory, read from `afaji/cvqa` itself,
gives each language exactly one country except Chinese: China (311) and
Singapore (212). The cultural rows are built from China alone. So Singapore is a
culture the arm never trained on, **in a language it was fully supervised in** —
the only cell in the design where language and culture come apart. Every other
contrast confounds them.

**Prediction.** If the gain is cultural, the Singapore panel gains clearly less
than the China panel; the China cell is +13.18 over the plain pooled control as
a three-seed mean. If the gain is a language effect, Singapore gains about the
same.

**Refutation, and it cuts both ways.** Singapore gaining as much as China refutes
"the matched culture did the work" and the intervention becomes a language-side
effect that cultural framing merely describes. Singapore gaining nothing refutes
the transfer story instead, because ga/jv/mn/si gain while never being trained in
either language or culture, and a within-language culture swap losing everything
would make that transfer hard to explain.

**Reading rule, fixed before the data.** Three seeds on both panels, the
clean-subset split applied to each, and the quoted number is Δ(China) − Δ(Singapore)
with its own interval — not two separately significant deltas compared by eye.
Singapore's 212 items at CVQA scale carry roughly ±3 points of binomial noise
alone, so a difference under about 4 points is not resolvable and the entry will
say so rather than read a direction into it.

**Two code changes, both tested.** `build_cvqa_s1.py` takes
`--unit Language/Country`, narrowing a unit to one country subset while keeping
the parent's `language` and `nllb` tag and recomputing `items`, under a distinct
name so the full-language panel is never overwritten. `a1_eval.sh` takes
`code@panel` entries in `LANGS`, because her evaluator resolves the NLLB tag
from `--lang` through its own map and ignores the tag the panel carries, so
`zh_Singapore` must borrow `zh`'s. Launcher: `job-scripts/cg_singapore.sh`.
