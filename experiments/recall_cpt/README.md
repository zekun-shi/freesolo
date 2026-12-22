# Recall-oriented continued pretraining: synthetic recall data and a model-based loss mask

Experiments on top of the released FreeSolo checkpoints and the repository's continued-pretraining (CPT) recipes.
Nothing here changes the model, the attention operator or inference. Two training-side changes were tested:
(a) replacing a fraction of the training chunks by natural text with synthetic facts and questions spliced in, and
(b) replacing the text-derived far-recall mask by a model-based one (thresholded long-context weighting, "TLCE").

A separate, architectural experiment that grew out of section 5.1 is in `experiments/carried_selection/`.

Contents of this directory:

| Path | What |
|---|---|
| `README.md` | this document |
| `train_cpt_synth.py` | wrapper around `experiments/scaling/train_dist.py` (env `SYNTH_P`, `SYNTH_MODULE`, `TLCE_THRESH`) |
| `synth_recall.py`, `synth_recall_sep.py`, `synth_confusable.py`, `synth_aggregation.py`, `synth_chains_tables.py`, `synth_mix_recall_agg.py`, `synth_mix3.py`, `synth_mix_ck.py` | data generators |
| `scripts/cpt_fsb_743m.sh`, `scripts/cpt_fsl_743m.sh` | the two reference CPT scripts, run through the wrapper |
| `results/ruler_per_task.{csv,md}` | all 13 RULER tasks for every run and length (253 rows) |
| `results/multifact.{csv,md}`, `results/longbench.{csv,md}` | multi-fact summaries; LongBench-E four-task subset |
| `results/longbench13.{csv,md}` | LongBench-E, all 13 English tasks: per-task scores, differences with intervals, with / without document, SAMSum newline-first counts |
| `longbench13/` | the 13-task evaluator (`eval_longbench13.py`, `prepare_longbench13.py`, `tabulate_longbench13.py`) and its change list against the repository's scripts (`CHANGES.md`) |
| `data_examples.md` | decoded examples from every generator except `synth_mix_ck` |
| `test_synth.py` | generator checks (length, determinism, placement, separators) |
| `tools/tabulate_ruler.py`, `tools/make_data_examples.py` | table and example helpers |

Later architecture work: `../carried_selection/README.md`; status board with the negative results: `../architecture_pilots/README.md`.

## 1. Summary

- Tried: mixing 10-40% synthetic recall chunks into the two-stage FS-B recipe (`scripts/cpt_freesolo_b_743m.sh`) and
  into the FS-L recipe at 743M, with two versions of the recall generator; the TLCE mask in place of the far-recall
  mask; both together; a loss weight of 3 instead of 9; a training-only soft gate on the router. All from
  FreeSolo-743M.
- **Main data result: the FS-B recipe with 20% separator-varied recall chunks (`synth_recall_sep`; 4.12), two
  seed pairs, FS-B launcher.** RULER mean 8k 31.9 -> 36.4, 16k 29.4 -> 33.5 (per pair +4.9 / +3.9 and +4.2 / +4.3).
  Multi-fact accuracy under FS (2 / 4 / 8 facts): 46.5 / 27.3 / 13.3 % -> 68.0 / 49.8 / 29.5 %. Held-out cost,
  LongBench-E, all 13 English tasks (4.8): mean 12.65 and 12.56 against 12.72 and 12.99 for the controls, pooled
  difference -0.25 [-0.59, +0.09]. Per task the interval excludes zero for MFQA -1.97 [-3.44, -0.58], 2WikiMQA -1.50
  [-2.53, -0.48], SAMSum -2.30 [-3.70, -0.87] and TriviaQA -2.87 [-4.84, -0.84] (down), and for TREC +4.83 [+1.75,
  +7.92] and PassageCount +0.73 [+0.12, +1.41] (up; no correction for 13 tasks, and TREC differs by +7.33 [+3.00,
  +11.83] between the two controls, so its gain is not interpretable). So: a gain on the task family the data
  resembles, no reliable change of the held-out mean, and four held-out tasks lower.
- The first generator (`synth_recall`, every question on a new line; 4.1) gave 34.5 / 32.6 at 8k / 16k and taught the
  model to open an answer with a newline: SAMSum 8.9 / 6.2 against 15.2 / 16.7 for the controls, first generated
  token a newline in 191 / 248 of 300 examples (controls 0). With varied separators SAMSum is 14.1 / 13.2 and the
  counts are 110 / 151: the habit is halved, not removed. The evaluations that exist only for the first generator
  (32k: 27.2 -> 30.9; FS-L launcher at 16k: 23.7 -> 29.6; multi-fact under FS-B: 56.5 / 30.0 / 16.8 % -> 69.5 / 52.3
  / 38.4 %; 40% dose; data variants) are reported as before and were not repeated with the new one.
- **The same 20% data with loss weight 3 instead of 9** (two seed pairs; 4.13): RULER 35.9 / 32.8, and a
  LongBench 13-task mean +0.08 [-0.29, +0.46] against the weight-9 control. Against the weight-3 control it is -0.35
  [-0.75, +0.06], so the recall data probably still costs a little and the lower weight offsets it.
- Loss weight 3 instead of 9 without synthetic data (control arm, two seed pairs, both stages on one corpus; 4.11): RULER
  unchanged (32.0 / 29.7 against 31.9 / 29.4) and the 13-task LongBench mean higher, 13.27 and 13.30 against 12.72 and 12.99,
  pooled +0.43 [+0.10, +0.76] (without SAMSum +0.34 [-0.01, +0.68]); no task reliably down.
- Dose: 10% separator-varied recall, now two seed pairs, gives 35.3 / 31.6 and +0.10 [-0.28, +0.47] on LongBench (4.13).
- Mixed data with confusable keys and dense blocks of facts (`synth_mix_ck`, 4.13): at weight 9 it is 36.7 / 34.0 on two pairs that differ a
  lot, with a reliable LongBench cost, -0.45 [-0.86, -0.04]. **At weight 3 it is the best arm measured**: 37.8 / 34.6, multi-fact 70 /
  54 / 32 %, LongBench -0.00 [-0.39, +0.38] against the weight-9 control.
- TLCE without any synthetic data (two seed pairs, FS-B launcher; 4.4): 16k 32.8 and 31.5 vs controls 29.6 and 29.2
  (mean +2.8). It is the only change that moves frequent-word extraction (35 and 33 vs 11 and 3 at 16k); outside
  FWE it is within about a point of control. The 8k gain of the first pair is not reproduced by the second; under
  the FS-L launcher only the FWE gain carries over; no multi-fact gain (37% vs 44% at two facts, first pair). On
  LongBench it is a redistribution: -0.57 [-1.04, -0.11] on the 13-task mean, with GovReport +5.2, MultiNews +2.8,
  PassageCount +2.7 up and TREC -7.7, TriviaQA -3.5, RepoBench-P -2.5, PassageRetrieval -2.0, MFQA -1.5 down. The
  summarisation gain is use of the document, not output style: without the document the TLCE arms are below the
  controls (GovReport 4.38 / 3.46 vs 6.44 / 5.51; MultiNews 0.003 / 0.003 vs 6.93 / 7.40; the near-zero MultiNews
  outputs were not inspected).
- Does not move with any data tried: variable tracking, MK-2, MK-3 and CWE at 16k. Diagnosis (5.1; teacher-forced
  probes, n = 100, one checkpoint): the paper's dense baseline is near zero on the same cells; for MK-2 / MK-3 a few
  heads find the right cell at the question's key tokens but the answer positions do not select it, and reading
  more cells does not help; VT and CWE fail inside the dense local window too. The follow-up, with frozen-weight
  gains on RULER and open problems, is `experiments/carried_selection/`.
- Synthetic data gives up "next-token pretraining on natural text only"; TLCE and the weight change keep it.
- Inside the recipe (one seed pair; 4.10, 4.11, section 5): the end of stage 1 already gives the RULER result
  (control 31.7 / 30.4 at 8k / 16k, against 31.8 / 29.6 after stage 2; +20% recall 34.6 / 32.5 against 35.6 / 32.9).
  With loss weight 3 the first-generator recall arm keeps its RULER level (36.2 / 32.4) and TLCE loses most of its
  FWE gain (both on a mixed corpus, one pair). The soft gate is negative.
- Deviations from the reference protocol are material and listed in section 2: a different training corpus file
  (the 40BT file was not available), 4 GPUs instead of 8 / 16, a newer software stack, multi-fact prompts generated
  by us, a 13-task LongBench evaluator extended by us from the repository's four-task script. Our replication of
  the FS-B recipe scores 29.6 / 29.2 at 16k against 30.7 for the released checkpoint, and 12.72 / 12.99 against
  13.65 on the 13-task LongBench mean.
- Cost: no change at inference. Training cost is unchanged for synthetic data (generation is in the dataloader);
  TLCE adds one forward pass without gradient per micro-batch.
- Prior art: synthetic needle data in training and LongCE-style weighting are both published (section 6).

## 2. Setup and deviations from the reference protocol

Read this before the tables.

**Base checkpoints.** Released `FreeSolo-743M` (and `FreeSolo-341M` for the background runs in 4.9), from the Hub.

**Recipes.** 743M arms use the flags of `scripts/cpt_freesolo_b_743m.sh` (two stages of 800 steps, 262,144
tokens per step, lr 4e-5 -> 4e-6, warmup 20, `cell_topk 16`, far-recall beta 9, switch beta 9 then 49, stage 2
warm-started from stage 1 weights) or of `scripts/cpt_freesolo_l_743m_2node.sh` (3000 steps, 524,288 tokens per step,
lr 4e-4 -> 4e-5, warmup 300, `cell_topk 4`, `FS_PRUNE_KERNEL=1`, pool 64 / window 8 / blkchunk 16). The control arm is
the recipe with nothing added. Our launch line additionally passed `--log_every 10` (logging only).

**Training corpus (the main deviation).** The 40BT file (77,960,195,380 bytes) was not available to us. What each run
was trained on (also a column of `results/ruler_per_task.csv`):

| Runs | Corpus |
|---|---|
| FS-B recipe: control and +20% recall (both seed pairs), 10%, 40%, confusable, recall+aggregation (seeds 42/43), three-way mix; separator-varied recall (`zb_synthsep`, `zb2_synthsep`, `zb_synthsep_p10`; 4.12); weight-3 controls `zb_ctrl_b3k`, `zb2_ctrl_b3k` (4.11), both stages | the first 16 GB (about 8 billion tokens) of the canonical 100BT file `fineweb_edu_llama32k_100bt.bin` (SHA256 `a22c79ba...` for the full file) |
| FS-L recipe: control and +20% recall | the full canonical 100BT file |
| TLCE and TLCE + 20% recall (seeds 42/43) | stage 1 on the full canonical 100BT file, stage 2 on the 16 GB prefix (the runs were moved between machines) |
| TLCE, seeds 52/53 (`zb2_tlce`) | the 16 GB prefix, both stages |
| end-of-stage-1 checkpoints (4.10) | the stage-1 checkpoints of `zb_ctrl` and `zb_synthdiv`: the 16 GB prefix |
| loss weight 3, first runs: `zb_ctrl_b3`, `zb_synthdiv_b3`, `zb_tlce_b3` (4.11) | stage 1 on another machine, on a partial copy of a 100BT build with the shards in plain sorted order (same tokens, non-canonical order; the corpus of `zb2_aggmix`); stage 2 on the 16 GB prefix. Not the corpus of the weight-9 arms they are compared with; `zb_ctrl_b3` is superseded by `zb_ctrl_b3k` |
| soft gate: `zb_sas`, `zb_sas_synthdiv` (section 5) | stage 1 on the full canonical 100BT file up to step 600, steps 600-800 and stage 2 on the 16 GB prefix (moved between machines) |
| recall+aggregation, seeds 52/53 (`zb2_aggmix`) | a partial copy of a 100BT build with the shards in plain sorted order (same tokens, non-canonical order); treat this run as a weaker replicate |
| plain-CPT 743M runs (4.5): `m743k_*` | the 16 GB prefix; `m743_*`: the full canonical 100BT file |
| 341M runs (4.9) | a 341M corpus rebuilt with `tokenize_fineweb_llama.py`: 13,400,000,878 bytes. It is NOT byte-identical to the reference file (13,400,004,440 bytes per `scripts/train_rebuttal.py` on the rebuttal branch): ours is 3,562 bytes shorter |

How the 16 GB prefix of the 100BT file relates to the 40BT file is unknown to us. For the same reason FS-B tau was
calibrated from the 16 GB prefix (`FSB_CALIB_DATA`), not from the 40BT file.

**GPU topology.** All 743M runs: one node, 4 GPUs x per-GPU batch 1 x accumulation 16 = 262,144 tokens per step for
the FS-B recipe (reference: 8 x 1 x 8), and 4 x 1 x 32 = 524,288 for the FS-L recipe (reference: 16 x 1 x 8). The
tokens per step are the same; the data order is not, because the dataset shards and seeds by process rank.

**Software.** 743M training and evaluation: torch 2.11.0, triton 3.6.0, CUDA 12.9 (reference: torch 2.5.1+cu121,
triton 3.1.0). The 341M runs were trained on a reference-version stack (torch 2.5.1, triton 3.1.0). Code: main at
`0b060b2`; where stated, the evaluation code is the rebuttal branch (`zekun/iclr-rebuttal-20261107`).

**Two environment facts.**

1. On torch 2.11 / triton 3.6, the FS-B launcher on main crashes for the 743M models (head_dim 96) in
   `_sr_kv_and_decode`: `index_copy_` out of bounds, because the fused short-range decode refuses `half = 48` and the
   eager fallback is captured in the decode graph. The rebuttal-branch commit "Support 96-channel heads in fused
   short-range decode" fixes it; `FSB_DECODE_GRAPH=0` on main is a workaround. The two paths agree: released
   FreeSolo-B-743M at 16k scores 30.72 (main, `FSB_DECODE_GRAPH=0`) and 30.39 (rebuttal tree, graph on), at 4k 38.99
   and 39.03; our `zb_synthdiv` at 16k 32.89 and 33.05. In the tables, the FS-B rows of `zb_ctrl`, `zb_synthdiv` (4k /
   8k / 16k), the released checkpoints and all `m743*` runs used main with `FSB_DECODE_GRAPH=0`; all other FS-B rows
   (second seed pair, dose and variant arms, separator-varied recall, TLCE, end-of-stage-1, all weight-3 and soft-gate
   arms, every 32k row of the `zb*` runs) used the rebuttal tree with the graph on. The first-seed and second-seed
   FS-B numbers therefore come from different decode paths, and so do the end-of-stage-1 rows and the final `zb_ctrl`
   / `zb_synthdiv` rows they are compared with in 4.10.
2. All 341M FS-B launcher runs used the Triton fallback of the FS-B kernels, because the torch build on that machine
   has no bundled NVRTC. They reproduce the paper within about a point (4.7).

**Evaluation.**

- RULER: `scripts/eval_ruler_{fs,fsl,fsb}.sh`, unchanged, 100 examples, 13 tasks, inputs from
  `scripts/gen_ruler_data.sh`. `qa_2` cannot be generated below 8k, so 2k and 4k means cover 12 tasks. For our own
  checkpoints FS-B tau is calibrated per checkpoint by the launcher (`FSB_CALIB_DATA`, default quantile 0.5); the
  released FS-B checkpoints use their shipped `union_calibration.json`.
- Multi-fact: `eval_multifact.py --protocol rebuttal800` from the rebuttal tree, `--cell_topk 4`, on prompts **we
  generated** with `experiments/scaling/gen_multifact_data.py` (50 prefixes, `distinct`, target length 3800, seed
  1234; 100 / 200 / 400 questions for 2 / 4 / 8 facts). They are not the reference data files: the hashes recorded in
  `experiments/rebuttal/eval_multifact_swan.py` could not be reproduced from any setting we tried, and files generated
  at the default length 4096 are rejected by the evaluator's length gate. SHA256 of our files: f2 `f4cfa42e...`,
  f4 `eb47a06d...`, f8 `c95b5241...`. Operator FS unless a row says FS-B (the FS-B launcher's settings).
  On these prompts the released FreeSolo-743M scores 50% at two facts.
- LongBench-E, four-task subset (multifieldqa_en, hotpotqa, 2wikimqa, repobench-p): `eval_longbench.py` from the
  rebuttal tree, defaults (full test sets, 32,768-token input limit).
- LongBench-E, all 13 English tasks: **our extension** of that script, `longbench13/eval_longbench13.py`, on data
  from `longbench13/prepare_longbench13.py`. The repository's `prepare_longbench.py` prepares four tasks and its
  evaluator hard-codes two metrics; the paper's 13-task harness is not in the repository. The extension adds the
  nine other task files and takes the remaining official metrics, the task-to-metric table and the first-line rule
  (trec, triviaqa, samsum) from the pinned official `metrics.py` / `eval.py`; model settings, truncation and
  generation are unchanged. Every change is listed in `longbench13/CHANGES.md`. For the released FreeSolo-B-743M it
  reproduces the four subset tasks exactly (identical generated tokens and scores), and its 13-task mean is 13.65
  against 13.27 in the paper (per task in 4.8). One known deviation from the official LongBench procedure, shared
  with the repository's evaluator: generation has no rule against a newline or EOS as the first token, which the
  official `pred.py` applies to SAMSum. This matters only for our synthetic-data arms (4.8), and much less for
  those trained with the separator-varied generator.
- Seeds: stage 1 / stage 2 seeds 42 / 43 (the reference) and 52 / 53 (second pair). "One seed" below means the
  42 / 43 pair only.

**How close is our replication of the recipe?** Control (recipe unchanged) vs the released FreeSolo-B-743M under the
FS-B launcher: 8k 31.8 / 32.0 vs 32.0; 16k 29.6 / 29.2 vs 30.7; 32k 27.0 / 27.4 vs 27.6. The largest per-task gap is
S-NIAH-1 for the first seed pair (81 vs 100 at 16k; the second pair has 98). On the 13-task LongBench mean our
controls are 0.80 below the released checkpoint (95% interval [-1.23, -0.37]; 12.72 / 12.99 vs 13.65), almost all
of it on the two code tasks (LCC 16.1 / 15.6 vs 20.5, RepoBench-P 21.9 / 21.3 vs 25.0). Plain CPT on the same
corpus prefix shows the same RepoBench-P level (21.8; 4.8), so this looks like a property of continued training on
our corpus prefix rather than of the far-recall recipe. So every comparison below is between arms that share these deviations;
none of our arms is a faithful reproduction of the released FS-B checkpoint.

## 3. Methods

### 3a. Synthetic recall data

A training chunk (4097 tokens as the trainer cuts it) is turned into a synthetic chunk with probability `SYNTH_P`:

1. Draw F in 2..12 facts. A fact is (key, attribute word, value). One key style and one value style are drawn per
   chunk; in 70% of chunks all facts share the attribute word.
   Key styles (5): "the ADJ NOUN", "the NOUN at PLACE", "FIRST LAST", "the ADJ NOUN of PLACE", "NOUN 2..998"
   (32 adjectives, 32 nouns, 16 places, 20 first names, 16 surnames). Value styles (6): integer of 5-8 digits;
   5-9 characters from a 31-symbol alphabet; "Surname-number"; 2-4 groups of 4 hex digits joined by "-";
   dotted triple "a.b.c"; "ADJ PLACE". Attribute words: 24 ("code", "serial", "access key", ...).
2. Each fact is rendered with one of 16 statement templates and spliced into the chunk's own natural text at a
   random token position (the positions are token offsets, so a statement can land inside a word).
3. 2..5 of the facts (not more than F) are asked for at the end, each with one of 14 question templates followed
   directly by the value; the question block overwrites the tail of the chunk. Sequence length is unchanged.
   All 14 question templates begin with a newline, and one more newline precedes the block. A model trained on
   this data tends to open an answer with a newline (4.8, SAMSum). `synth_recall_sep` (below) removes that
   regularity and is the generator to use.
4. Every inserted statement ends at least 640 tokens before the question block (checked in `test_synth.py`), so the
   answer is outside the 512-token window. The loss is the ordinary LM loss over the whole chunk (with the recipe's
   far-recall weights where the recipe has them); the wrapper adds no weight of its own. The recipe's n-gram
   far-recall mask does, however, mark the repeated key and value tokens of the question block: on 64 chunks of
   a sample file, `far_recall_masks` (defaults) marks 32% of the question-block tokens of `synth_recall` chunks,
   against 2% of the same span in the unmodified chunks (switch mask: 3%). So under the FS-B recipe the synthetic
   questions and answers are up-weighted by the recipe's own rule.

The decision and the generator use a random generator seeded from (`--seed`, process rank, worker id), separate from
the trainer's chunk shuffling: the natural chunks and their order are the same with and without synthetic data.

**Separator-varied version, `synth_recall_sep`.** Identical to `synth_recall` except for how the question block
is laid out: each question keeps its template's leading newline with probability 1/2 and otherwise continues the
current line after one of four separators (one space, two spaces, ` | `, ` ... `), in which case a newline inside
the template (two templates have one before the answer part) becomes a space; the extra newline in front of the
block is kept with probability 1/2; the block is tokenized as one string. So half of the questions no longer start
on a new line, and the block itself starts with a newline in 3/4 of the chunks instead of all. Facts, keys, values,
statement templates, placement and the 640-token gap are unchanged, and for the same generator state both modules
draw the same facts and questions. The module imports its word lists and templates from `synth_recall`; its output
was compared with the script that produced the reported runs on 400 corpus chunks (identical token sequences).
We did not measure the far-recall mask coverage of item 4 on its chunks.

Variants:

| Module | Result tag | Content |
|---|---|---|
| `synth_recall` | `synthdiv` | as above (first generator) |
| `synth_recall_sep` | `synthsep` | `synth_recall` with varied separators before the questions |
| `synth_confusable` | `synthconf` | half plain `synth_recall`; half chunks whose keys share most tokens (same noun / adjective / first name / place, nearby numbers) and one attribute |
| `synth_aggregation` | (only in mixes) | 3-8 made-up tags with strictly ordered counts, scattered as marker lines or given as one list; questions: most frequent, top two, count of one |
| `synth_chains_tables` | (only in mixes) | chains "a is set to v; b copies a; ..." with questions for the value of a later name; or one block of 20-119 rows with opaque hex keys, 2-5 rows asked |
| `synth_mix_recall_agg` | `aggmix` | 1/2 recall, 1/2 aggregation |
| `synth_mix3` | `mix3` | 1/3 recall, 1/3 aggregation, 1/3 chains + tables |

Relation to the evaluation sets. The wording is disjoint: no "special magic number / uuid" phrasing, no RULER
templates or instructions, none of the key adjectives / nouns of `gen_multifact_data.py`. The value formats are not
disjoint: 5-8 digit integers include RULER's and the multi-fact probe's 7-digit numbers, the hex-group style
resembles UUID fragments, and two of the 32 syllables of the aggregation tags ("fen", "ulm") also occur in the
multi-fact generator's entity syllables. The task family (find a stated value for a key, answer at the end) is the
same as RULER's needle tasks; this is the point of the data and the reason the held-out results in 4.8 matter.

Dose: `SYNTH_P` 0.1, 0.2, 0.4 for `synth_recall`; 0.1, 0.2 for `synth_recall_sep`; 0.2 for confusable and for the
recall+aggregation mix; 0.3 for the three-way mix (so about 10% recall in both mixes). The confusable-key module
and the two mixes build on `synth_recall`, i.e. on the newline-first question layout; they were not rerun with
varied separators. Examples: `data_examples.md`.

### 3b. TLCE weighting

In the far-recall weighted loss `w_t = 1 + beta f_t + beta_sw chi_t`, the n-gram masks are replaced by a model-based
mask, following thresholded LongCE:

- For each micro-batch, one extra forward pass without gradient is run with the long-range branch disabled
  (`set_long_range_disabled(model, True)`: the 512-token window only), in the same autocast context and train mode.
- `key_t = [ log p_full(y_t) - log p_local(y_t) > 1 nat ]`, where `p_full` is taken from the training forward pass.
- `w_t = 1 + beta key_t` with beta 9, loss `sum w l / sum w` via `far_recall_loss`. The switch term is off
  (`beta_sw = 0` in both stages), so the two stages differ only in seed and initial weights.
- No other change: same two-stage schedule, `cell_topk 16`, learning rates.

The n-gram masks are still computed and discarded; the trainer's `[far_recall]` log line then reports the key
fraction. We did not log the key fraction of the 743M runs. For orientation only, from an earlier probe on the frozen
FreeSolo-341M (not on these runs): the n-gram far mask covers 0.88% of tokens and 9.6% of the TLCE weight mass.

### 3c. Held fixed

Model, operator, selection (`cell_select score`), all optimiser settings and schedules of the respective reference
script, stage structure, tokens per step, base checkpoint, evaluation launchers and their settings. Within a seed
pair, control and treatment see the same natural chunks in the same order.

## 4. Results

RULER numbers are means over 13 tasks unless a task count is given. Per-task scores are rounded to integers in this
document (means are computed from the unrounded scores); the exact values are in `results/ruler_per_task.md`. Run identifiers (`zb_ctrl`, ...) are the keys of the result files; `zb` = FS-B recipe,
`zb2` = its second seed pair, `zl` = FS-L recipe.

Order of this section: 4.1-4.7 and 4.9-4.10 are the experiments with the first recall generator (`synth_recall`)
and with TLCE, as reported before; 4.8 is the held-out evaluation of all arms; 4.11 is the loss weight; 4.12 is the
separator-varied generator, i.e. the current recipe. Where a statement about "synthetic recall" in 4.1-4.7 has been
re-measured with the new generator, 4.12 says so.

Reference numbers from the paper, used below (not our measurements): RULER mean at 2k / 4k / 8k / 16k for 743M:
FS-B 42.1 / 37.7 / 31.8 / 30.4 (32k 26.8), FS-L 37.2 / 32.0 / 25.6 / 22.3, FS 39.4 / 34.0 / 27.6 / 23.1,
**SWAN-GPT 45.7 / 37.2 / 32.0 / 30.5 (32k 28.6); SWAN-GPT two-fact accuracy 72-74%.** The SWAN-GPT model was trained
without synthetic data and we have not evaluated it ourselves, on our prompts or otherwise.

### 4.1 FS-B recipe, control vs +20% synthetic recall, two seed pairs

Recall data from the first generator (`synth_recall`). The same comparison with the separator-varied generator,
at 8k and 16k only, is in 4.12.

RULER mean:

| Launcher | Length | control 42/43 | control 52/53 | mean | +20% recall 42/43 | +20% recall 52/53 | mean | difference | released checkpoint (ours) | paper FS-B / SWAN-GPT |
|---|---|---|---|---|---|---|---|---|---|---|
| FS-B | 4k (12 tasks) | 38.57 | not run | - | 43.83 | not run | - | +5.3 (one seed) | 38.99 | 37.7 / 37.2 |
| FS-B | 8k | 31.79 | 31.95 | 31.87 | 35.64 | 33.32 | 34.48 | +2.6 | 31.99 | 31.8 / 32.0 |
| FS-B | 16k | 29.64 | 29.17 | 29.41 | 32.89 | 32.40 | 32.65 | +3.2 | 30.72 | 30.4 / 30.5 |
| FS-B | 32k | 27.03 | 27.40 | 27.22 | 30.87 | 30.83 | 30.85 | +3.6 | 27.61 | 26.8 / 28.6 |
| FS-L | 8k | 26.97 | 24.79 | 25.88 | 31.26 | 29.91 | 30.59 | +4.7 | 26.02 (FS-L ckpt) | 25.6 (FS-L) / 32.0 |
| FS-L | 16k | 24.31 | 23.04 | 23.68 | 30.05 | 29.12 | 29.59 | +5.9 | 23.16 (FS-L ckpt) | 22.3 (FS-L) / 30.5 |

The 8k gain is +3.8 for the first seed pair and +1.4 for the second; the 16k and 32k gains are within 0.6 of each
other across pairs. The FS-L rows run checkpoints trained with the FS-B recipe under the FS-L launcher; their S-NIAH-1
is low for control (54 / 56 at 16k) and still below the FS-L checkpoint with synthetic data (79 / 69 vs 85).

Per task under the FS-B launcher, mean of the two seed pairs (S = S-NIAH, MQ = multi-query, MV = multi-value):

| Length | Arm | mean | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8k | control | 31.87 | 93.5 | 93.5 | 86.0 | 31.5 | 1.5 | 1.0 | 31.1 | 28.4 | 0.6 | 8.1 | 9.2 | 16.5 | 13.5 |
| 8k | +20% recall | 34.48 | 100.0 | 97.0 | 93.5 | 35.0 | 2.5 | 0.5 | 38.0 | 35.2 | 0.6 | 11.2 | 7.7 | 12.0 | 15.0 |
| 8k | released FS-B-743M | 31.99 | 99 | 97 | 86 | 29 | 2 | 0 | 30 | 27 | 1 | 10 | 6 | 15 | 14 |
| 16k | control | 29.41 | 89.5 | 88.5 | 86.5 | 25.5 | 1.0 | 0.0 | 26.9 | 25.5 | 0.1 | 3.8 | 7.0 | 12.0 | 16.0 |
| 16k | +20% recall | 32.65 | 99.5 | 93.5 | 89.0 | 40.5 | 2.0 | 0.0 | 34.9 | 32.9 | 0.2 | 4.3 | 6.2 | 9.5 | 12.0 |
| 16k | released FS-B-743M | 30.72 | 100 | 91 | 86 | 33 | 1 | 0 | 25 | 25 | 1 | 4 | 8 | 12 | 14 |
| 32k | control | 27.22 | 87.5 | 76.5 | 76.0 | 35.5 | 0.5 | 0.0 | 26.5 | 22.9 | 0.1 | 1.5 | 6.8 | 7.5 | 12.5 |
| 32k | +20% recall | 30.85 | 99.5 | 89.5 | 79.5 | 37.0 | 0.0 | 0.0 | 36.8 | 31.5 | 0.0 | 2.0 | 3.3 | 7.5 | 14.5 |
| 32k | released FS-B-743M | 27.61 | 100 | 82 | 77 | 30 | 0 | 0 | 23 | 21 | 0 | 2 | 7 | 5 | 12 |

The gain is on single needles, MK-1, multi-query and multi-value. About 1.2 of the 3.2-point 16k difference comes
from S-NIAH-1 and S-NIAH-2, where our control is below the released checkpoint. VT, MK-2, MK-3, CWE do not move; FWE and
QA are flat or slightly lower (at 100 examples per task these small differences are within noise).

Multi-fact accuracy, % (questions: 100 / 200 / 400 for 2 / 4 / 8 facts):

| Operator | Arm | 2 facts | 4 facts | 8 facts |
|---|---|---|---|---|
| FS | control 42/43, 52/53 | 44, 49 | 29, 25.5 | 12.5, 14 |
| FS | +20% recall 42/43, 52/53 | 66, 67 | 48, 46 | 26.25, 28 |
| FS | released FreeSolo-743M | 50 | 27 | 11.25 |
| FS | released FreeSolo-B-743M weights | 49 | 26.5 | 12.25 |
| FS-B | control 42/43, 52/53 | 58, 55 | 30.5, 29.5 | 16.25, 17.25 |
| FS-B | +20% recall 42/43, 52/53 | 69, 70 | 51.5, 53 | 37.75, 39 |
| FS-B | released FreeSolo-B-743M | 57 | 32.5 | 15.5 |

Most wrong answers are another fact's value in every arm (for example 41 of 56 wrong answers for the first control at
two facts, 31 of 34 for the matching synthetic arm). With plain low-LR CPT instead of the far-recall recipe (400
steps, 4.5) the same data moved two-fact accuracy only from 52% to 55%, so the effect on this probe appears with the
far-recall-weighted recipe; we have not separated the weighting from the longer schedule (1600 vs 400 steps) and
`cell_topk 16`. With loss weight 3 instead of 9 the two-fact accuracy is 61% (4.11 b; one run, different stage-1
corpus), which points at the schedule or `cell_topk 16` more than at the size of the weight.

### 4.2 Dose and data variants (FS-B recipe, seeds 42/43 unless noted, FS-B launcher)

All arms of this subsection use the first generator or modules built on it.

Columns: RULER mean at 8k and 16k, the 13 tasks at 16k, multi-fact under FS (2 / 4 / 8 facts, %), and the mean of
the LongBench four-task subset ("LB-4"; see 4.8 for what this subset does and does not measure, and for the 13-task
results of control, 20% recall and confusable keys). The 8k per-task rows are in `results/ruler_per_task.md`.

| Arm (run id) | 8k | 16k | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 | multi-fact | LB-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control (`zb_ctrl`) | 31.79 | 29.64 | 81 | 90 | 90 | 28 | 1 | 0 | 27 | 26 | 0 | 5 | 11 | 12 | 14 | 44 / 29 / 12.5 | 12.72 |
| 10% recall (`zb_synthdiv_p10`) | 35.50 | 32.89 | 100 | 94 | 90 | 37 | 2 | 0 | 36 | 31 | 4 | 5 | 5 | 11 | 13 | 66 / 44 / 28.25 | 12.03 |
| 20% recall (`zb_synthdiv`) | 35.64 | 32.89 | 99 | 93 | 91 | 37 | 2 | 0 | 35 | 34 | 0 | 6 | 9 | 9 | 13 | 66 / 48 / 26.25 | 11.79 |
| 40% recall (`zb_synthdiv_p40`) | 36.92 | 33.90 | 99 | 95 | 93 | 37 | 1 | 0 | 36 | 41 | 2 | 5 | 8 | 7 | 16 | 70 / 51.5 / 28.75 | 11.83 |
| 20% confusable keys (`zb_synthconf`) | 36.75 | 34.13 | 100 | 95 | 90 | 46 | 2 | 1 | 38 | 33 | 1 | 4 | 11 | 7 | 16 | 65 / 52.5 / 31.25 | 12.44 |
| 20% recall + aggregation (`zb_aggmix`) | 35.64 | 33.13 | 100 | 94 | 93 | 35 | 3 | 0 | 33 | 34 | 0 | 4 | 13 | 10 | 12 | 65 / 46.5 / 25.5 | 11.85 |
| same, seeds 52/53, other corpus file (`zb2_aggmix`) | 36.58 | 33.41 | 100 | 93 | 85 | 37 | 3 | 0 | 42 | 31 | 0 | 4 | 20 | 7 | 12 | 52 / 34.5 / 20.5 | not run |
| 30% three-way mix (`zb_mix3`) | 36.49 | 34.30 | 100 | 95 | 90 | 34 | 4 | 0 | 40 | 37 | 1 | 4 | 17 | 9 | 15 | 70 / 54 / 31 | 11.60 |

Reading, with the caveat that every row except control and 20% recall is a single seed pair and seed-to-seed
differences of 1-2 points in the mean exist (4.1, 8k):

- 0 / 10 / 20 / 40% recall: 8k 31.8 / 35.5 / 35.6 / 36.9, 16k 29.6 / 32.9 / 32.9 / 33.9. Most of the gain is in at 10%.
- Confusable keys and the three-way mix have the highest means (34.1, 34.3 at 16k); the differences to plain 20%
  recall are about the size of the seed spread.
- Aggregation data: FWE at 16k is 13 and 20 in the two recall+aggregation runs and 17 in the three-way mix, against
  11 (control) and 9 (20% recall); CWE stays at 4. The second recall+aggregation run was trained on a different
  corpus file and its multi-fact accuracy (52 / 34.5 / 20.5) is far below the first (65 / 46.5 / 25.5); we do not
  know whether that is the corpus or the seed.
- Chains and dense tables (in the three-way mix) do not move VT (1) or MK-2 / MK-3 (4 / 0).

### 4.3 FS-L recipe with and without synthetic recall (one seed, full 100BT corpus, FS-L launcher)

| Run | Length | mean | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control (`zl_ctrl`) | 4k (12) | 32.93 | 92 | 97 | 68 | 34 | 1 | 1 | 29 | 29 | 0 | 15 | 1 | 28 | - |
| control | 8k | 23.48 | 69 | 88 | 45 | 25 | 1 | 1 | 24 | 23 | 0 | 8 | 2 | 7 | 12 |
| control | 16k | 21.32 | 75 | 82 | 33 | 26 | 2 | 0 | 18 | 20 | 0 | 4 | 0 | 5 | 12 |
| +20% recall (`zl_synthdiv`) | 4k (12) | 36.00 | 95 | 98 | 87 | 41 | 3 | 0 | 27 | 25 | 1 | 21 | 9 | 26 | - |
| +20% recall | 8k | 29.62 | 87 | 94 | 74 | 24 | 2 | 1 | 30 | 26 | 0 | 10 | 13 | 9 | 15 |
| +20% recall | 16k | 26.87 | 91 | 91 | 66 | 33 | 2 | 0 | 24 | 20 | 0 | 3 | 3 | 6 | 11 |
| released FreeSolo-L-743M | 4k (12) | 32.45 | 93 | 98 | 80 | 33 | 2 | 0 | 20 | 22 | 1 | 12 | 1 | 27 | - |
| released FreeSolo-L-743M | 8k | 26.02 | 83 | 90 | 55 | 32 | 2 | 1 | 16 | 20 | 0 | 8 | 2 | 10 | 19 |
| released FreeSolo-L-743M | 16k | 23.16 | 85 | 87 | 40 | 30 | 1 | 0 | 12 | 15 | 1 | 2 | 0 | 11 | 17 |

Synthetic recall adds +3.1 / +6.1 / +5.6 at 4k / 8k / 16k over its control. Our control is 2.5 / 1.8 below the
released FS-L checkpoint at 8k / 16k (S-NIAH-1, S-NIAH-3, QA), a larger replication gap than for the FS-B recipe.
Multi-fact (FS operator, 2 / 4 / 8 facts): 44 / 23 / 10.25 % -> 53 / 31 / 17 %: a smaller gain than under the FS-B
recipe (which has the far-recall weighting and reads 16 cells in training).

### 4.4 TLCE (FS-B recipe skeleton; two seed pairs for TLCE alone, one for TLCE + recall)

FS-B launcher. Corpus caveat for the first pair: stage 1 on the full 100BT file, stage 2 on the prefix (section 2).

| Arm | Length | mean | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control, n-gram mask (`zb_ctrl`) | 8k | 31.79 | 87 | 93 | 87 | 35 | 0 | 0 | 30 | 30 | 1 | 9 | 15 | 15 | 12 |
| TLCE (`zb_tlce`) | 8k | 34.33 | 99 | 95 | 89 | 35 | 0 | 0 | 30 | 30 | 1 | 7 | 30 | 18 | 12 |
| n-gram mask + 20% recall (`zb_synthdiv`) | 8k | 35.64 | 100 | 97 | 97 | 34 | 2 | 0 | 36 | 36 | 1 | 16 | 13 | 15 | 16 |
| TLCE + 20% recall (`zb_tlce_synthdiv`) | 8k | 35.62 | 100 | 97 | 95 | 42 | 1 | 0 | 38 | 36 | 2 | 4 | 20 | 14 | 14 |
| control, n-gram mask | 16k | 29.64 | 81 | 90 | 90 | 28 | 1 | 0 | 27 | 26 | 0 | 5 | 11 | 12 | 14 |
| TLCE | 16k | 32.82 | 97 | 89 | 84 | 40 | 1 | 0 | 27 | 30 | 0 | 4 | 35 | 9 | 12 |
| n-gram mask + 20% recall | 16k | 32.89 | 99 | 93 | 91 | 37 | 2 | 0 | 35 | 34 | 0 | 6 | 9 | 9 | 13 |
| TLCE + 20% recall | 16k | 33.52 | 100 | 95 | 90 | 38 | 1 | 1 | 36 | 32 | 2 | 3 | 22 | 9 | 7 |
| control, seeds 52/53 (`zb2_ctrl`) | 8k | 31.95 | 100 | 94 | 85 | 28 | 3 | 2 | 32 | 27 | 0 | 7 | 4 | 18 | 15 |
| TLCE, seeds 52/53 (`zb2_tlce`) | 8k | 31.78 | 100 | 94 | 69 | 32 | 1 | 0 | 30 | 26 | 0 | 10 | 24 | 13 | 13 |
| control, seeds 52/53 | 16k | 29.17 | 98 | 87 | 83 | 23 | 1 | 0 | 27 | 24 | 0 | 3 | 3 | 12 | 18 |
| TLCE, seeds 52/53 | 16k | 31.53 | 100 | 88 | 82 | 27 | 0 | 0 | 27 | 26 | 0 | 5 | 33 | 10 | 11 |

Multi-fact (FS operator, 2 / 4 / 8 facts, %): control 44 / 29 / 12.5; TLCE 37 / 25 / 11.5; n-gram + 20% recall
66 / 48 / 26.25; TLCE + 20% recall 61 / 52.5 / 29.5.

- TLCE alone: +2.5 at 8k and +3.2 at 16k over the control. Of the 16k difference, 1.8 is FWE (11 -> 35), 1.2 is
  S-NIAH-1 (81 -> 97, where this control seed is low) and 0.9 is MK-1; S-NIAH-3 is lower (84 vs 90).
- It does not help multi-fact accuracy (37% vs 44% at two facts, n = 100).
- With synthetic recall on top, the mean is about that of the n-gram mask with synthetic recall; FWE keeps part of
  the TLCE gain (22 vs 9 at 16k).
- Under the FS-L launcher (both seed pairs, 8k / 16k): 27.11 / 23.03 and 26.70 / 23.44 against 26.97 / 24.31 and
  24.79 / 23.04 for the controls; two-pair means 26.9 vs 25.9 and 23.2 vs 23.7. The FWE gain carries over (43 / 23
  and 43 / 27 vs 15 / 7 and 5 / 3) and by itself is worth 2.6 / 1.6 points of the mean, so the other twelve tasks
  are on balance lower than control under this launcher (S-NIAH-1 42 and 46 vs 54 and 48 at 8k; S-NIAH-3 42 and 39
  vs 56 and 50). No gain there apart from FWE.
- Second seed pair (52/53; both stages on the 16 GB prefix, like its control): +2.4 at 16k (31.53 vs 29.17), of
  which 2.3 is FWE (3 -> 33); -0.2 at 8k (31.78 vs 31.95), where S-NIAH-3 is lower (69 vs 85) and FWE higher
  (24 vs 4). Two-pair means: 8k 33.1 vs 31.9, 16k 32.2 vs 29.4. So the 16k gain and the FWE gain reproduce; the 8k
  gain of the first pair does not. Outside FWE the TLCE arms are within about a point of their controls.
- For the first pair, stage 1 saw a different corpus file than the control (section 2).
- Held-out behaviour (LongBench-E, both pairs) is in 4.8: a redistribution across tasks, with a small negative mean.
  Its gain on the two summarisation tasks disappears when the document is removed (4.8), so it is use of the
  document.
- With beta 3 instead of 9 most of the FWE gain is gone (4.11 b).

### 4.5 Earlier plain-CPT pairs at 743M (three seeds, background)

Before the FS-B recipe was used, control and +20% recall were compared with plain low-LR CPT (400 steps, 262,144
tokens, lr 4e-5 -> 4e-6, `cell_topk 4`, no far-recall weighting; 16 GB prefix). Seeds 42 / 43 / 44:

| Launcher | Length | control | +20% recall |
|---|---|---|---|
| FS | 8k | 27.38 / 27.34 / 27.85 | 32.75 / 31.90 / 32.80 |
| FS | 16k | 23.42 / 22.41 / 22.66 | 30.08 / 28.64 / 29.24 |
| FS-B | 8k | 28.65 / 28.80 / 31.58 | 34.76 / 32.90 / 34.73 |
| FS-B | 16k | 25.03 / 25.66 / 27.22 | 31.76 / 30.06 / 31.18 |

Seed 42 also has FS 4k (35.75 vs 38.44, 12 tasks), FS-L 4k / 8k / 16k (32.68 / 24.23 / 20.25 vs 37.69 / 31.88 /
29.49) and FS-B 32k (23.32 vs 29.63). This control is not the FS-B recipe and is well below the released FS-B
checkpoint under FS-B; the like-for-like comparison is 4.1. Multi-fact (FS, 2 / 4 / 8): 52 / 25.5 / 11.5 vs
55 / 28 / 14.

### 4.6 Position against the paper's SWAN-GPT numbers

Paper SWAN-GPT 743M: 37.2 / 32.0 / 30.5 / 28.6 at 4k / 8k / 16k / 32k, two-fact 72-74%. FS-B recipe + 20% recall under
the FS-B launcher (two-seed mean): 34.5 / 32.6 / 30.9 at 8k / 16k / 32k (4k: 43.8, one seed), two-fact 66.5% (FS) and
69.5% (FS-B). With the separator-varied generator (4.12): 36.4 / 33.5 at 8k / 16k, two-fact 68% (FS); 4k, 32k and the
FS-B-operator multi-fact were not run for it. This is a comparison between a model trained with synthetic recall data
and a published number for a model trained without it, on our corpus prefix and our multi-fact prompts. It is not a
matched comparison and should not be reported as one.

### 4.7 Released checkpoints on our stack next to the paper

| Checkpoint, launcher | 2k | 4k | 8k | 16k | 32k | paper |
|---|---|---|---|---|---|---|
| FreeSolo-B-743M, FS-B (main, `FSB_DECODE_GRAPH=0`) | not run | 38.99 | 31.99 | 30.72 | 27.61 | 42.1 / 37.7 / 31.8 / 30.4 / 26.8 |
| FreeSolo-B-743M, FS-B (rebuttal tree, graph on) | not run | 39.03 | not run | 30.39 | not run | same |
| FreeSolo-L-743M, FS-L | not run | 32.45 | 26.02 | 23.16 | - | 37.2 / 32.0 / 25.6 / 22.3 |
| FreeSolo-743M, FS-B operator, our tau | not run | 36.96 | 31.71 | 27.36 | - | (not a paper configuration) |
| FreeSolo-B-341M, FS-B | not run | 31.58 | 27.58 | 19.28 | - | 34.2 / 31.1 / 26.6 / 20.2 |
| FreeSolo-L-341M, FS-L | not run | 22.11 | 14.99 | 9.70 | - | 32.4 / 21.6 / 15.5 / 10.7 |
| FreeSolo-341M, FS (main, torch 2.14) | 28.33 | 23.80 | 16.99 | 11.44 | - | 30.8 / 23.2 / 16.5 / 11.8 |
| FreeSolo-341M, FS (reference stack) | 28.49 | 23.85 | 16.87 | 11.29 | - | same |
| FreeSolo-341M, FS (commit `8f59a12`) | 28.59 | 24.08 | not run | not run | - | same |

4k-32k agree with the paper within about a point (4k means are over 12 tasks). The 2k value for FreeSolo-341M is
2.2-2.5 below the paper on three code / stack combinations (S-NIAH-2 86-88 vs 100 in the paper per our notes,
S-NIAH-3 44); see the questions in section 8. We have no local result for FreeSolo-743M under the plain FS launcher.

### 4.8 Held-out check: LongBench-E (743M)

Two evaluations: (a) all 13 English LongBench-E tasks under FS-B (thirteen checkpoints here, six more in 4.13), with our extended evaluator
(section 2); (b) the four-task subset that the repository's script prepares, for more arms and operators. (a) is
the result to read; (b) was run first and its mean is not representative of (a).

**(a) All 13 tasks, FS-B.** Full official test sets, score = 100 x mean over the examples of a task, "mean 12" leaves
out SAMSum. `results/longbench13.md` has the per-pair differences as well. "Varied separators" is the
`synth_recall_sep` generator (4.12); "weight 3" is the control with loss weight 3 on one corpus (4.11).

| Checkpoint | Qasper | MFQA | Hotpot | 2Wiki | GovRep | MNews | SAMSum | TREC | Trivia | PCount | PRetr | LCC | Repo | mean 13 | mean 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paper, FS-B-743M (Table 33) | 6.7 | 14.8 | 6.8 | 7.2 | 15.6 | 13.6 | 15.1 | 21.3 | 19.5 | 1.6 | 5.7 | 20.4 | 24.2 | 13.27 | 13.12 |
| released FreeSolo-B-743M | 6.57 | 14.64 | 7.37 | 8.40 | 13.87 | 13.12 | 14.52 | 22.50 | 22.36 | 2.42 | 6.32 | 20.45 | 24.95 | 13.65 | 13.58 |
| control 42/43 | 6.28 | 13.75 | 7.11 | 8.10 | 14.61 | 13.69 | 15.23 | 18.83 | 21.92 | 1.50 | 6.26 | 16.12 | 21.93 | 12.72 | 12.51 |
| control 52/53 | 6.63 | 14.77 | 6.29 | 7.83 | 14.55 | 11.98 | 16.66 | 26.17 | 21.26 | 0.85 | 4.93 | 15.61 | 21.32 | 12.99 | 12.68 |
| +20% recall 42/43 | 6.33 | 12.09 | 6.74 | 7.54 | 14.69 | 13.76 | 8.95\* | 28.17 | 20.75 | 1.92 | 4.75 | 17.04 | 20.79 | 12.58\* | 12.88 |
| +20% recall 52/53 | 6.90 | 11.53 | 6.50 | 6.78 | 14.88 | 12.62 | 6.25\* | 25.00 | 22.66 | 1.34 | 5.05 | 16.75 | 19.74 | 12.00\* | 12.48 |
| +20% recall, varied separators 42/43 | 6.58 | 12.56 | 5.95 | 6.21 | 15.08 | 13.29 | 14.05 | 27.17 | 19.09 | 1.72 | 4.71 | 16.53 | 21.51 | 12.65 | 12.53 |
| +20% recall, varied separators 52/53 | 5.79 | 12.02 | 6.36 | 6.73 | 14.45 | 12.42 | 13.24 | 27.50 | 18.36 | 2.10 | 5.06 | 16.87 | 22.44 | 12.56 | 12.51 |
| +10% recall, varied separators 42/43 | 6.82 | 12.06 | 6.50 | 7.24 | 14.32 | 13.47 | 14.67 | 28.50 | 20.00 | 1.09 | 5.41 | 16.70 | 21.94 | 12.98 | 12.84 |
| TLCE 42/43 | 6.76 | 12.94 | 7.19 | 7.26 | 20.15 | 15.98 | 14.14 | 13.00 | 17.70 | 4.02 | 2.58 | 17.30 | 19.94 | 12.23 | 12.07 |
| TLCE 52/53 | 6.41 | 12.66 | 6.00 | 7.80 | 19.40 | 15.32 | 15.96 | 16.67 | 18.58 | 3.80 | 4.69 | 14.79 | 18.42 | 12.35 | 12.04 |
| +20% confusable 42/43 | 6.24 | 12.74 | 6.99 | 7.37 | 15.34 | 13.62 | 9.58\* | 23.67 | 19.31 | 2.40 | 5.10 | 16.87 | 22.65 | 12.45\* | 12.69 |
| control, weight 3, 42/43 | 6.79 | 14.71 | 6.99 | 7.71 | 15.03 | 13.56 | 16.62 | 21.50 | 21.46 | 1.04 | 6.02 | 17.96 | 23.09 | 13.27 | 12.99 |
| control, weight 3, 52/53 | 6.63 | 15.57 | 6.60 | 7.70 | 13.78 | 12.14 | 18.30 | 24.50 | 22.59 | 1.38 | 5.79 | 16.67 | 21.25 | 13.30 | 12.88 |
| released, without the document | 3.89 | 12.80 | 5.00 | 7.90 | 4.29 | 8.52 | 13.19 | 0.67 | 21.09 | 4.89 | 6.48 | 17.31 | 24.60 | 10.05 | 9.79 |

\* SAMSum is not scored faithfully for these three arms (see the reading below); compare them on "mean 12".

Without the document, the two summarisation tasks only (run to test where TLCE's gain comes from):

| Checkpoint | GovReport, no document | MultiNews, no document | GovReport, with | MultiNews, with |
|---|---|---|---|---|
| control 42/43 | 6.44 | 6.93 | 14.61 | 13.69 |
| control 52/53 | 5.51 | 7.40 | 14.55 | 11.98 |
| TLCE 42/43 | 4.38 | 0.003 | 20.15 | 15.98 |
| TLCE 52/53 | 3.46 | 0.003 | 19.40 | 15.32 |

Differences with 95% intervals (paired bootstrap over examples clustered by document, 5000 resamples; the means
resample the tasks independently; \* = interval excludes 0; no correction for testing 13 tasks):

| Difference | Qasper | MFQA | Hotpot | 2Wiki | GovRep | MNews | SAMSum | TREC | Trivia | PCount | PRetr | LCC | Repo | mean 13 | mean 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| +20% recall - control, two pairs pooled | +0.16 [-0.44, +0.79] | -2.45 [-3.83, -1.12]\* | -0.08 [-0.82, +0.70] | -0.81 [-1.80, +0.13] | +0.21 [-0.36, +0.78] | +0.35 [-0.29, +1.02] | -8.35 [-9.66, -7.03]\* | +4.08 [+1.25, +7.08]\* | +0.11 [-1.94, +2.09] | +0.46 [-0.13, +1.04] | -0.70 [-1.84, +0.33] | +1.03 [-0.17, +2.30] | -1.36 [-2.59, -0.22]\* | -0.56 [-0.93, -0.22]\* | +0.08 [-0.29, +0.45] |
| +20% recall, varied separators - control, two pairs pooled | -0.27 [-0.90, +0.36] | -1.97 [-3.44, -0.58]\* | -0.55 [-1.26, +0.18] | -1.50 [-2.53, -0.48]\* | +0.19 [-0.37, +0.74] | +0.03 [-0.55, +0.61] | -2.30 [-3.70, -0.87]\* | +4.83 [+1.75, +7.92]\* | -2.87 [-4.84, -0.84]\* | +0.73 [+0.12, +1.41]\* | -0.71 [-1.63, +0.22] | +0.83 [-0.24, +1.92] | +0.35 [-0.74, +1.45] | -0.25 [-0.59, +0.09] | -0.07 [-0.43, +0.28] |
| varied separators - first generator (both +20%), two pairs pooled | -0.43 [-1.10, +0.17] | +0.48 [-0.48, +1.47] | -0.47 [-1.14, +0.19] | -0.69 [-1.51, +0.11] | -0.02 [-0.60, +0.57] | -0.33 [-0.88, +0.24] | +6.05 [+4.94, +7.14]\* | +0.75 [-2.42, +3.92] | -2.98 [-4.85, -1.14]\* | +0.27 [-0.39, +0.99] | -0.01 [-1.03, +1.06] | -0.20 [-1.44, +1.01] | +1.71 [+0.70, +2.74]\* | +0.32 [-0.02, +0.66] | -0.16 [-0.53, +0.21] |
| +10% recall, varied separators - control, 42/43 | +0.54 [-0.21, +1.39] | -1.69 [-3.26, -0.10]\* | -0.60 [-1.56, +0.37] | -0.86 [-2.03, +0.36] | -0.29 [-1.10, +0.51] | -0.22 [-1.01, +0.59] | -0.55 [-2.38, +1.35] | +9.67 [+5.67, +14.00]\* | -1.91 [-5.01, +1.18] | -0.41 [-1.27, +0.37] | -0.85 [-2.40, +0.58] | +0.58 [-0.91, +2.09] | +0.01 [-1.64, +1.65] | +0.26 [-0.25, +0.79] | +0.33 [-0.19, +0.88] |
| TLCE - control, two pairs pooled | +0.13 [-0.51, +0.74] | -1.45 [-2.82, -0.13]\* | -0.11 [-0.93, +0.78] | -0.44 [-1.68, +0.75] | +5.19 [+4.48, +5.92]\* | +2.81 [+2.16, +3.48]\* | -0.89 [-2.24, +0.47] | -7.67 [-11.67, -3.83]\* | -3.45 [-5.77, -1.11]\* | +2.74 [+1.83, +3.66]\* | -1.96 [-3.55, -0.52]\* | +0.18 [-1.22, +1.61] | -2.45 [-3.86, -1.05]\* | -0.57 [-1.04, -0.11]\* | -0.54 [-1.04, -0.05]\* |
| +20% confusable - control, 42/43 | -0.03 [-0.83, +0.77] | -1.01 [-2.38, +0.42] | -0.12 [-1.07, +0.85] | -0.73 [-1.97, +0.52] | +0.73 [-0.12, +1.57] | -0.06 [-0.86, +0.73] | -5.65 [-7.48, -3.80]\* | +4.83 [+0.67, +9.17]\* | -2.61 [-5.19, +0.00] | +0.91 [+0.06, +1.77]\* | -1.16 [-2.75, +0.27] | +0.75 [-1.06, +2.57] | +0.72 [-1.00, +2.47] | -0.26 [-0.75, +0.23] | +0.19 [-0.33, +0.70] |
| control weight 3 - control weight 9, 42/43 | +0.51 [-0.20, +1.31] | +0.96 [-0.37, +2.39] | -0.12 [-1.06, +0.83] | -0.39 [-1.60, +0.79] | +0.42 [-0.42, +1.29] | -0.13 [-0.93, +0.63] | +1.39 [-0.19, +2.99] | +2.67 [-1.33, +6.67] | -0.46 [-3.11, +2.02] | -0.46 [-1.27, +0.40] | -0.24 [-1.41, +0.86] | +1.84 [+0.06, +3.65]\* | +1.16 [-0.49, +2.82] | +0.55 [+0.08, +1.02]\* | +0.48 [-0.01, +0.98] |
| control weight 3 - control weight 9, two pairs pooled | +0.26 [-0.35, +0.86] | +0.88 [-0.15, +1.93] | +0.10 [-0.57, +0.78] | -0.26 [-1.20, +0.56] | -0.18 [-0.75, +0.38] | +0.01 [-0.53, +0.55] | +1.51 [+0.37, +2.70]\* | +0.50 [-2.58, +3.67] | +0.43 [-1.50, +2.39] | +0.04 [-0.50, +0.62] | +0.31 [-0.41, +1.02] | +1.45 [+0.38, +2.60]\* | +0.54 [-0.59, +1.59] | +0.43 [+0.10, +0.76]\* | +0.34 [-0.01, +0.68] |
| seed noise: control 52/53 - control 42/43 | +0.35 [-0.54, +1.25] | +1.02 [-0.48, +2.45] | -0.81 [-1.72, +0.10] | -0.27 [-1.45, +0.91] | -0.06 [-0.87, +0.77] | -1.71 [-2.45, -0.95]\* | +1.44 [-0.21, +3.04] | +7.33 [+3.00, +11.83]\* | -0.66 [-3.51, +2.21] | -0.65 [-1.44, +0.06] | -1.33 [-2.44, -0.16]\* | -0.51 [-2.15, +1.18] | -0.61 [-2.46, +1.35] | +0.27 [-0.23, +0.79] | +0.17 [-0.35, +0.72] |
| controls (two pairs) - released | -0.11 [-0.85, +0.61] | -0.38 [-1.59, +0.73] | -0.67 [-1.44, +0.08] | -0.43 [-1.55, +0.66] | +0.71 [-0.02, +1.42] | -0.29 [-1.02, +0.47] | +1.42 [+0.02, +2.79]\* | +0.00 [-3.75, +3.75] | -0.77 [-3.47, +1.80] | -1.25 [-2.14, -0.40]\* | -0.73 [-2.11, +0.61] | -4.58 [-6.07, -3.16]\* | -3.32 [-4.90, -1.71]\* | -0.80 [-1.23, -0.37]\* | -0.99 [-1.44, -0.53]\* |
| released: with - without the document | +2.68 [+1.76, +3.64]\* | +1.84 [+0.37, +3.38]\* | +2.37 [+1.41, +3.34]\* | +0.49 [-0.84, +1.85] | +9.58 [+8.88, +10.33]\* | +4.60 [+3.85, +5.38]\* | +1.33 [-0.36, +3.05] | +21.83 [+17.17, +26.67]\* | +1.27 [-1.87, +4.44] | -2.47 [-3.67, -1.34]\* | -0.16 [-1.94, +1.76] | +3.14 [+1.68, +4.61]\* | +0.34 [-1.25, +2.00] | +3.60 [+3.08, +4.13]\* | +3.79 [+3.23, +4.37]\* |

Reading:

- **The evaluator.** It reproduces the four subset cells of the released checkpoint exactly. Against the paper's row
  the released checkpoint is at 13.65 vs 13.27; per task within 1.2 points except GovReport (-1.7) and TriviaQA
  (+2.9). We do not know the paper's harness, so this agreement is the only validation we have of the nine added
  tasks.
- **Which tasks use the document at this scale** (released checkpoint, with minus without the document): TREC +21.8
  (the few-shot examples are the document), GovReport +9.6, MultiNews +4.6, LCC +3.1, Qasper +2.7, HotpotQA +2.4,
  MFQA +1.8. Not distinguishable from zero: 2WikiMQA, SAMSum, TriviaQA, RepoBench-P, PassageRetrieval. PassageCount
  is lower with the document (-2.5) and, like PassageRetrieval (6.3), close to its floor. So about half of the tasks
  are informative about long-range use; measured on the released checkpoint only.
- **Synthetic recall, first generator, mean.** -0.56 [-0.93, -0.22] on 13 tasks, all of it SAMSum (-8.35); +0.08
  [-0.29, +0.45] on the other 12 (per pair +0.37 [-0.16, +0.89] and -0.20 [-0.73, +0.32]). No task improves except
  TREC (+4.08), and that is seed noise: the two pairs give +9.33 and -1.17, and control-to-control is +7.33 [+3.00,
  +11.83].
- **Synthetic recall, first generator, what remains negative.** MFQA -2.45 [-3.83, -1.12] (both pairs: -1.66, -3.23);
  RepoBench-P -1.36 [-2.59, -0.22] (pairs -1.14, -1.58; RepoBench-P does not use the document here, and -1.02 of it is
  present with the document removed, table (b), so it is a text / code quality cost, not a retrieval one); and the
  newline-first habit.
- **SAMSum scoring caveat.** The official scoring keeps the first line of the prediction, and the official
  `pred.py` does not allow a newline or EOS as the first generated token for this task. The repository's generator
  has no such rule and we did not add one. The first generated token is a newline in 191 and 248 of 300 examples
  for the two +20% recall arms and in 190 for the confusable-key arm (0, 0, 0, 0 and 2 for the released checkpoint,
  the controls and the TLCE arms); the scored first line is empty in 129, 185 and 132 of the 300 examples. With the
  official first-token rule these arms would score differently; we have not measured by how much. The habit is a
  side effect of the first generator's templates, which all start a question on a new line (3a), and is a defect
  of that data.
- **Separator-varied recall: SAMSum and the newline habit.** With `synth_recall_sep` the first generated token is a
  newline in 110 and 151 of 300 SAMSum examples (20%, the two pairs) and 89 (10%), against 191 and 248 with the first
  generator and 0 for the controls: the habit is roughly halved, not removed. The scored first line is now empty in
  only 10, 6 and 2 examples (the scoring strips leading newlines, so a newline-first answer is lost only when nothing
  but whitespace follows on its first line), so SAMSum is scored close to faithfully: 14.05 and 13.24 against 8.95 and
  6.25 with the first generator (+6.05 [+4.94, +7.14]) and 15.23 and 16.66 for the controls (-2.30 [-3.70, -0.87];
  pairs -1.17, -3.43). A deficit of about two points remains.
- **Separator-varied recall, mean.** -0.25 [-0.59, +0.09] on 13 tasks (pairs -0.07 [-0.55, +0.42] and -0.42 [-0.91,
  +0.07]), -0.07 [-0.43, +0.28] without SAMSum. Not distinguishable from the controls, and not distinguishable from
  the first generator either (+0.32 [-0.02, +0.66] on 13 tasks, -0.16 [-0.53, +0.21] on 12).
- **Separator-varied recall, per task.** Intervals that exclude zero, pooled (per pair in brackets): MFQA -1.97
  [-3.44, -0.58] (-1.19, -2.74), 2WikiMQA -1.50 [-2.53, -0.48] (-1.89, -1.10), SAMSum (above), TriviaQA -2.87 [-4.84,
  -0.84] (-2.83, -2.90) down; TREC +4.83 [+1.75, +7.92] (+8.33, +1.33) and PassageCount +0.73 [+0.12, +1.41] (+0.22,
  +1.25) up. TREC is not interpretable (control-to-control +7.33 [+3.00, +11.83]); PassageCount is near its floor
  (0.85-2.10). No correction for 13 tasks. Against the first generator: the MFQA deficit is unchanged (+0.48 [-0.48,
  +1.47]); RepoBench-P is no longer below control (+0.35 [-0.74, +1.45]; +1.71 [+0.70, +2.74] against the first
  generator); TriviaQA is lower than with the first generator (-2.98 [-4.85, -1.14]), where it was at control level.
  TriviaQA is one of the three tasks scored on the first line; we have not looked at whether the new deficit is a
  formatting effect of the separators or a real one. 2WikiMQA does not use the document at this scale (row "released:
  with - without").
- **10% separator-varied recall** (one pair): +0.26 [-0.25, +0.79] on 13 tasks, +0.33 [-0.19, +0.88] on 12; MFQA -1.69
  [-3.26, -0.10] and TREC +9.67 [+5.67, +14.00] are the only intervals that exclude zero.
- **Loss weight 3** (control arms; details in 4.11): first pair +0.55 [+0.08, +1.02] on 13 tasks; pooled over both
  pairs +0.43 [+0.10, +0.76]; SAMSum +1.51 [+0.37, +2.70] and LCC +1.45 [+0.38, +2.60], no other single task excludes
  zero.
- **TLCE.** -0.57 [-1.04, -0.11] on 13 tasks, -0.54 [-1.04, -0.05] on 12; a redistribution. Up: GovReport +5.19,
  MultiNews +2.81, PassageCount +2.74 (each in both pairs). Down: TREC -7.67 (pairs -5.83, -9.50; but note the
  control seed noise on this task), TriviaQA -3.45, RepoBench-P -2.45, PassageRetrieval -1.96 (pairs -3.68, -0.24),
  MFQA -1.45. The two summarisation tasks, which use the document, gain; the few-shot classification task, which
  uses it most, loses.
- **TLCE's summarisation gain is use of the document, not output style.** Without the document (table above) the TLCE
  arms are below the controls on both tasks: GovReport 4.38 and 3.46 against 6.44 and 5.51 (-2.06 [-2.17, -1.95]
  pooled), MultiNews 0.003 and 0.003 against 6.93 and 7.40. If the gain with the document (+5.19, +2.81) were a matter
  of producing summary-like text, it would persist without the document; it reverses. The near-zero MultiNews score of
  both TLCE arms without the document (the same value for both seed pairs, with 512 generated tokens per example and
  no empty prediction) was not inspected further; we do not know what these outputs are, and the MultiNews half of
  this statement rests on them.
- **Confusable keys** (one pair): -0.26 [-0.75, +0.23] on 13 tasks, +0.19 [-0.33, +0.70] on 12; same SAMSum problem.
- **Controls against the released checkpoint**: -0.80 [-1.23, -0.37], from LCC (-4.58) and RepoBench-P (-3.32).

**(b) Four-task subset** (multifieldqa_en, hotpotqa, 2wikimqa, repobench-p; `eval_longbench.py`; full test sets).
This subset contains the two tasks on which synthetic recall is negative and, by the row above, two tasks that
barely use the document (2WikiMQA, RepoBench-P); its mean overstates the held-out cost. It is kept because more
arms have it. All recall arms in this table use the first generator (`synth_recall`); the subset values of the
separator-varied arms and of the weight-3 controls on one corpus can be read from table (a). Details and the
remaining intervals: `results/longbench.md`.

| Run | Operator | MFQA | HotpotQA | 2WikiMQA | RepoBench-P | mean of 4 | mean without the document |
|---|---|---|---|---|---|---|---|
| released FreeSolo-B-743M | FS-B | 14.64 | 7.37 | 8.40 | 24.95 | 13.84 | 12.58 |
| released FreeSolo-743M (base), our tau | FS-B | 15.31 | 7.04 | 8.45 | 23.53 | 13.58 | not run |
| plain CPT control, 400 steps (`m743k_ctrl`, 4.5) | FS-B | 14.95 | 6.60 | 7.92 | 21.80 | 12.82 | not run |
| control 42/43 | FS-B | 13.75 | 7.11 | 8.10 | 21.93 | 12.72 | 11.90 |
| control 52/53 | FS-B | 14.77 | 6.29 | 7.83 | 21.32 | 12.55 | 11.67 |
| +20% recall 42/43 | FS-B | 12.09 | 6.74 | 7.54 | 20.79 | 11.79 | 11.38 |
| +20% recall 52/53 | FS-B | 11.53 | 6.50 | 6.78 | 19.74 | 11.14 | 11.31 |
| +10% recall | FS-B | 12.48 | 6.64 | 7.52 | 21.49 | 12.03 | not run |
| +40% recall | FS-B | 11.70 | 6.55 | 7.81 | 21.25 | 11.83 | not run |
| +20% confusable | FS-B | 12.74 | 6.99 | 7.37 | 22.65 | 12.44 | not run |
| +20% recall + aggregation | FS-B | 11.68 | 6.51 | 6.95 | 22.27 | 11.85 | not run |
| +30% three-way mix | FS-B | 11.18 | 6.12 | 6.67 | 22.41 | 11.60 | not run |
| TLCE 42/43 | FS-B | 12.94 | 7.19 | 7.26 | 19.94 | 11.83 | not run |
| TLCE 52/53 | FS-B | 12.66 | 6.00 | 7.80 | 18.42 | 11.22 | not run |
| TLCE + 20% recall 42/43 | FS-B | 11.74 | 6.65 | 7.43 | 18.20 | 11.00 | not run |
| control, end of stage 1 (4.10) | FS-B | 14.61 | 7.49 | 7.50 | 22.05 | 12.91 | not run |
| +20% recall, end of stage 1 (4.10) | FS-B | 11.93 | 6.45 | 7.11 | 19.62 | 11.28 | not run |
| control, loss weight 3, mixed corpus (4.11 b; superseded) | FS-B | 15.53 | 8.13 | 7.37 | 21.22 | 13.06 | not run |
| +20% recall, loss weight 3, mixed corpus (4.11 b) | FS-B | 13.17 | 7.08 | 7.24 | 20.02 | 11.88 | not run |
| TLCE, beta 3, mixed corpus (4.11 b) | FS-B | 13.92 | 6.33 | 7.86 | 20.16 | 12.07 | not run |
| control 42/43, 52/53 | FS-L | 13.51, 13.93 | 6.63, 6.19 | 7.58, 7.63 | 22.22, 21.34 | 12.49, 12.27 | not run |
| +20% recall 42/43, 52/53 | FS-L | 12.11, 12.45 | 6.16, 6.31 | 8.48, 8.23 | 20.91, 20.08 | 11.91, 11.77 | not run |

+20% recall minus control on the subset, two seed pairs pooled, same bootstrap:

| Operator | MFQA | HotpotQA | 2WikiMQA | RepoBench-P | four-task mean |
|---|---|---|---|---|---|
| FS-B | -2.45 [-3.83, -1.12] | -0.08 [-0.82, +0.70] | -0.81 [-1.80, +0.13] | -1.36 [-2.59, -0.22] | -1.17 [-2.26, -0.13] |
| FS-B, question only | -0.97 [-1.68, -0.30] | -0.14 [-0.53, +0.23] | +0.38 [-0.33, +1.11] | -1.02 [-1.99, -0.09] | -0.44 [-1.13, +0.24] |
| FS-L | -1.44 [-2.51, -0.39] | -0.17 [-0.85, +0.52] | +0.75 [-0.18, +1.72] | -1.29 [-2.43, -0.17] | -0.54 [-1.49, +0.42] |

- The four-task difference of -1.17 for +20% recall is real for these four tasks and is the same data as the MFQA
  and RepoBench-P columns of (a); it does not extend to the other nine tasks. Control-to-control seed noise on the
  four-task mean is -0.17 [-1.53, +1.20]. Part of the deficit is present without the document (-0.44 of -1.17 on
  the mean; RepoBench-P -1.02 of -1.36). MFQA is lower than control in every synthetic arm.
- Dose and variants on the subset: 10% 12.03, 20% 11.79, 40% 11.83 against control 12.72 (one pair each); the
  confusable-key arm (12.44) is within seed noise of the controls (12.72, 12.55).
- TLCE on the subset: -0.89 and -1.33 against its controls (11.83 vs 12.72, 11.22 vs 12.55), mostly RepoBench-P
  (-2.0, -2.9) and MFQA; none of the tasks on which TLCE gains is in the subset. TLCE + 20% recall is the lowest
  arm (11.00; RepoBench-P 18.2). No interval was computed for these single-pair subset differences.
- The far-recall weighting itself costs nothing on the subset relative to plain CPT: 12.72 (FS-B recipe control)
  vs 12.82 (plain CPT control, 400 steps, `cell_topk 4`, no weighting; one seed each, and the two differ in
  schedule length as well). Both are about 0.8 below the weights they start from (released FreeSolo-743M under
  FS-B with our tau: 13.58), mostly on RepoBench-P (21.9 and 21.8 vs 23.5). In (a) the same shows as LCC and
  RepoBench-P. So continued training on our corpus prefix costs code-task quality whatever the loss weighting.
- Paper value for the released FS-B on these four tasks: 13.25 (ours 13.84).
- The plain FS operator ran out of memory on 48 GB GPUs at 32k input; those runs are incomplete and not reported.
- Natural-text validation loss was only recorded for the plain-CPT runs: 341M, 800 steps: control 2.5171,
  single-template recall 2.5183, `synth_recall` 2.5188; 743M, 400 steps: control 2.2401, single-template recall 2.2409.

### 4.9 341M background (plain low-LR CPT, 800 steps, no far-recall weighting)

From FreeSolo-341M, flags of the low-LR recipe (262,144 tokens, lr 4e-5 -> 4e-6, warmup 20, `cell_topk 4`), on the
rebuilt 341M corpus (not byte-identical to the reference, section 2). "Router gradient" is the
straight-through term of section 5; "single-template recall" is an earlier generator with one fact and one question
template, not packaged here. RULER mean; three numbers are seeds 42 / 43 / 44.

| Arm | FS 4k (12) | FS 8k | FS 16k | FS-B 8k / 16k (seed 42) | FS-L 8k / 16k (seed 42) |
|---|---|---|---|---|---|
| control | 24.14 / 23.21 / 23.88 | 18.32 / 17.15 / 18.79 | 11.48 / 11.09 / 12.08 | 28.19 / 18.09 | 14.82 / 7.43 |
| router gradient | 25.44 / 23.58 / 24.65 | 21.61 / 19.00 / 20.81 | 14.58 / 13.62 / 14.36 | 28.83 / 18.94 | 19.04 / 11.40 |
| single-template recall, 20% | 29.45 / 29.07 / 28.22 | 24.93 / 26.02 / 27.16 | 19.02 / 19.51 / 21.07 | 30.71 / 24.56 | not run |
| `synth_recall`, 20% (seeds 42 / 43) | 29.48 / 28.89 | 25.66 / 25.28 | 19.95 / 19.79 | 30.22 / 24.50 | 24.30 / 19.04 |
| released FreeSolo-341M / -B / -L | 23.80 | 16.99 | 11.44 | 27.58 / 19.28 (FS-B ckpt) | 14.99 / 9.70 (FS-L ckpt) |

2k values and all per-task numbers: `results/ruler_per_task.md`, groups E and F.

### 4.10 Stage 1 vs stage 2 of the FS-B recipe (seed 42, one run per arm)

The checkpoint at the end of stage 1 (step 800, switch beta 9; before the 800 steps with switch beta 49) evaluated
like the final one. FS-B launcher; per-task columns at 16k; "LB-4" is the four-task LongBench subset mean (4.8 b).

| Checkpoint | 8k | 16k | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 | LB-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control, end of stage 1 | 31.74 | 30.44 | 100 | 89 | 84 | 28 | 1 | 0 | 26 | 26 | 0 | 5 | 8 | 16 | 12 | 12.91 |
| control, final (`zb_ctrl`) | 31.79 | 29.64 | 81 | 90 | 90 | 28 | 1 | 0 | 27 | 26 | 0 | 5 | 11 | 12 | 14 | 12.72 |
| +20% recall, end of stage 1 | 34.60 | 32.53 | 100 | 95 | 84 | 43 | 2 | 0 | 38 | 30 | 0 | 6 | 2 | 9 | 14 | 11.28 |
| +20% recall, final (`zb_synthdiv`) | 35.64 | 32.89 | 99 | 93 | 91 | 37 | 2 | 0 | 35 | 34 | 0 | 6 | 9 | 9 | 13 | 11.79 |

- Control: stage 2 adds nothing on the RULER mean (8k +0.05, 16k -0.80) or on the LongBench subset (-0.19). S-NIAH-1
  is 100 / 100 at 8k / 16k after stage 1 and 87 / 81 after stage 2, so the low S-NIAH-1 of this control seed (4.1)
  arises in stage 2. The second control pair has 100 / 98 after stage 2; we have no stage-1 evaluation for it.
- +20% recall: stage 1 already has 34.6 / 32.5 of the final 35.6 / 32.9 (stage 2: +1.0 at 8k, +0.4 at 16k), and
  the subset deficit against control is already there (11.28 vs 12.91; MFQA 11.93 vs 14.61).
- The synthetic-minus-control difference is +2.9 / +2.1 at 8k / 16k after stage 1 and +3.8 / +3.3 after stage 2;
  the growth at 16k is no larger than the control's S-NIAH-1 loss in stage 2 (19 points = 1.5 on the mean).
- Caveats: one seed, 100 examples per task; the stage-1 rows were evaluated from the rebuttal tree with the decode
  graph on and the final rows from main with `FSB_DECODE_GRAPH=0` (section 2; the two paths differed by at most
  0.3 on the mean where we ran both); tau was calibrated per checkpoint. We did not evaluate stage 1 at 32k, under the
  FS-L launcher, on multi-fact or on the 13 LongBench tasks.

### 4.11 Loss weight 3 instead of 9

Far-recall beta 3 with switch beta 3 (stage 1) then 16 (stage 2), in place of 9 with 9 then 49; for TLCE, beta 3
in place of 9. Everything else as the weight-9 arms. There are two sets of runs: (a) the control at weight 3 on two
seed pairs with both stages on the 16 GB prefix, i.e. on the corpus of the weight-9 controls; (b) the first
weight-3 runs (one seed pair: control, +20% recall, TLCE), whose stage 1 was trained on a different corpus copy.
FS-B launcher; per-task columns at 16k; multi-fact under FS (2 / 4 / 8 facts, %).

**(a) Control at weight 3 against weight 9, two seed pairs, one corpus.** "LB-13" is the 13-task LongBench mean
(4.8 a).

| Arm | 8k | 16k | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 | multi-fact | LB-13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control, weight 9, 42/43 (`zb_ctrl`) | 31.79 | 29.64 | 81 | 90 | 90 | 28 | 1 | 0 | 27 | 26 | 0 | 5 | 11 | 12 | 14 | 44 / 29 / 12.5 | 12.72 |
| control, weight 3, 42/43 (`zb_ctrl_b3k`) | 32.51 | 30.12 | 100 | 89 | 84 | 30 | 1 | 0 | 24 | 23 | 0 | 5 | 9 | 14 | 12 | 47 / 23 / 12.75 | 13.27 |
| control, weight 9, 52/53 (`zb2_ctrl`) | 31.95 | 29.17 | 98 | 87 | 83 | 23 | 1 | 0 | 27 | 24 | 0 | 3 | 3 | 12 | 18 | 49 / 25.5 / 14 | 12.99 |
| control, weight 3, 52/53 (`zb2_ctrl_b3k`) | 31.43 | 29.35 | 99 | 87 | 81 | 33 | 1 | 0 | 25 | 24 | 0 | 4 | 7 | 11 | 10 | 50 / 25 / 13.75 | 13.30 |

- RULER: two-pair mean 31.97 / 29.74 at weight 3 against 31.87 / 29.41 at weight 9 (8k / 16k). The differences
  (+0.1, +0.3) are below the seed spread. Per task at 16k (two-pair means) S-NIAH-1 is 99.5 against 89.5, which is
  the low first weight-9 seed; multi-query and multi-value are 24.6 / 23.4 against 26.9 / 25.5 and QA-2 11 against
  16; MK-1 31.5 against 25.5. With 100 examples per task and two pairs none of these is established.
- S-NIAH-1 is 99 / 100 and 100 / 99 at 8k / 16k in the two weight-3 controls.
- Multi-fact accuracy is unchanged (47 / 23 / 12.75 and 50 / 25 / 13.75 against 44 / 29 / 12.5 and 49 / 25.5 / 14).
- LongBench, first pair (13 tasks): 13.27 against 12.72, +0.55 [+0.08, +1.02]; without SAMSum +0.48 [-0.01, +0.98].
  LCC +1.84 [+0.06, +3.65] is the only single task whose interval excludes zero.
- LongBench, second pair: 13.30 against 12.99, +0.31 [-0.18, +0.78]. SAMSum +1.64 [+0.15, +3.09] and PassageRetrieval +0.86
  [+0.18, +1.58] are up, GovReport -0.77 [-1.56, -0.01] is down.
- LongBench, both pairs pooled, 13 tasks: +0.43 [+0.10, +0.76]; without SAMSum +0.34 [-0.01, +0.68]. SAMSum +1.51 [+0.37, +2.70] and
  LCC +1.45 [+0.38, +2.60]; no other interval excludes zero and none is reliably negative (GovReport -0.18 [-0.75, +0.38]).
  The gap to the released checkpoint on the code tasks (section 2) narrows in the first pair only (LCC 17.96 and 16.67,
  RepoBench-P 23.09 and 21.25, against 20.45 and 24.95).
- Reading: lowering the weight from 9 to 3 leaves the recipe's RULER result unchanged and is slightly better on the
  held-out tasks (the pooled 13-task interval excludes zero; the second pair alone has the same sign but does not).
  Two seed pairs, our corpus prefix and topology, control arm only. We did not try other weights. The combination with
  the separator-varied recall data is in 4.13.

**(b) The first weight-3 runs (seeds 42/43, mixed corpus).** Stage 1 of these three runs was trained on another
machine on a partial copy of the 100BT build in plain sorted shard order, stage 2 on the 16 GB prefix (section 2).
"LB-4" is the four-task LongBench subset mean (4.8 b).

| Arm | 8k | 16k | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 | multi-fact | LB-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control, weight 9 (`zb_ctrl`) | 31.79 | 29.64 | 81 | 90 | 90 | 28 | 1 | 0 | 27 | 26 | 0 | 5 | 11 | 12 | 14 | 44 / 29 / 12.5 | 12.72 |
| control, weight 3, mixed corpus (`zb_ctrl_b3`; superseded by `zb_ctrl_b3k`) | 27.38 | 24.92 | 24 | 94 | 87 | 25 | 1 | 1 | 26 | 21 | 1 | 6 | 9 | 14 | 16 | 48 / 23.5 / 12.75 | 13.06 |
| +20% recall, weight 9 (`zb_synthdiv`) | 35.64 | 32.89 | 99 | 93 | 91 | 37 | 2 | 0 | 35 | 34 | 0 | 6 | 9 | 9 | 13 | 66 / 48 / 26.25 | 11.79 |
| +20% recall, weight 3, mixed corpus (`zb_synthdiv_b3`) | 36.16 | 32.39 | 100 | 94 | 85 | 38 | 2 | 0 | 36 | 31 | 0 | 4 | 9 | 8 | 14 | 61 / 43 / 25.5 | 11.88 |
| TLCE, beta 9 (`zb_tlce`) | 34.33 | 32.82 | 97 | 89 | 84 | 40 | 1 | 0 | 27 | 30 | 0 | 4 | 35 | 9 | 12 | 37 / 25 / 11.5 | 11.83 |
| TLCE, beta 3, mixed corpus (`zb_tlce_b3`) | 33.53 | 30.71 | 99 | 90 | 87 | 25 | 1 | 0 | 25 | 28 | 1 | 6 | 13 | 14 | 11 | 36 / 23.5 / 13.5 | 12.07 |

- **The S-NIAH-1 collapse of `zb_ctrl_b3` is not an effect of the weight.** That run has S-NIAH-1 35 at 8k and 24
  at 16k with every other task at the usual level (mean of the other twelve tasks at 16k: 25.0, against 25.4 for
  the weight-9 control). With both stages on one corpus the weight-3 control has 99-100 on two seed pairs (a), so
  the collapse belongs to that run, whose two stages saw different corpus copies. We did not isolate the mechanism:
  `zb_synthdiv_b3` and `zb_tlce_b3` were trained with the same corpus switch and have S-NIAH-1 99-100, so the
  switch alone does not always produce it. The `zb_ctrl_b3` rows are kept in the result tables, labelled as
  superseded; do not use them.
- Synthetic recall (first generator) keeps its RULER level at weight 3 (36.16 / 32.39 vs 35.64 / 32.89). Its
  multi-fact accuracy is slightly lower (61 / 43 / 25.5 vs 66 / 48 / 26.25; n = 100 / 200 / 400) and its LongBench
  subset mean is the same (11.88 vs 11.79), i.e. the MFQA / RepoBench-P deficit does not shrink with the weight.
- TLCE with beta 3 loses most of the FWE gain (8k 15 vs 30, 16k 13 vs 35; weight-9 control 15 and 11) and with it
  the 16k advantage (30.71 vs 32.82); MK-1 at 16k is also lower (25 vs 40). Multi-fact is unchanged.
- One seed pair, and the corpus differs from the weight-9 arms, so the weight and the corpus are confounded in
  the recall and TLCE rows of (b). They have no weight-3 control on their own corpus; (a) is on the prefix.

### 4.12 Separator-varied recall data (`synth_recall_sep`): the current recipe

The FS-B recipe with `synth_recall_sep` (3a) in place of `synth_recall`: 20% on both seed pairs (`zb_synthsep`,
`zb2_synthsep`) and 10% on the first (`zb_synthsep_p10`). Both stages on the 16 GB prefix, loss weight 9, everything
else as in 4.1. It was written to remove the newline-first habit of 4.8. FS-B launcher (rebuttal tree, decode graph
on), 8k and 16k.

| Length | Arm | mean | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8k | control, mean of two pairs | 31.87 | 93.5 | 93.5 | 86.0 | 31.5 | 1.5 | 1.0 | 31.1 | 28.4 | 0.6 | 8.1 | 9.2 | 16.5 | 13.5 |
| 8k | +20% first generator, mean of two pairs | 34.48 | 100.0 | 97.0 | 93.5 | 35.0 | 2.5 | 0.5 | 38.0 | 35.2 | 0.6 | 11.2 | 7.7 | 12.0 | 15.0 |
| 8k | +20% varied separators, 42/43 | 36.64 | 99 | 98 | 99 | 49 | 5 | 0 | 44 | 36 | 1 | 10 | 9 | 16 | 10 |
| 8k | +20% varied separators, 52/53 | 36.13 | 100 | 100 | 94 | 56 | 5 | 0 | 41 | 36 | 1 | 9 | 2 | 10 | 15 |
| 8k | +20% varied separators, mean of two pairs | 36.39 | 99.5 | 99.0 | 96.5 | 52.5 | 5.0 | 0.0 | 42.5 | 36.5 | 0.7 | 9.7 | 5.7 | 13.0 | 12.5 |
| 8k | +10% varied separators, 42/43 | 36.03 | 88 | 100 | 95 | 40 | 4 | 0 | 41 | 39 | 1 | 13 | 15 | 16 | 16 |
| 16k | control, mean of two pairs | 29.41 | 89.5 | 88.5 | 86.5 | 25.5 | 1.0 | 0.0 | 26.9 | 25.5 | 0.1 | 3.8 | 7.0 | 12.0 | 16.0 |
| 16k | +20% first generator, mean of two pairs | 32.65 | 99.5 | 93.5 | 89.0 | 40.5 | 2.0 | 0.0 | 34.9 | 32.9 | 0.2 | 4.3 | 6.2 | 9.5 | 12.0 |
| 16k | +20% varied separators, 42/43 | 33.52 | 100 | 95 | 93 | 41 | 3 | 0 | 38 | 37 | 0 | 5 | 9 | 5 | 10 |
| 16k | +20% varied separators, 52/53 | 33.51 | 100 | 98 | 92 | 44 | 2 | 0 | 36 | 35 | 0 | 3 | 1 | 9 | 15 |
| 16k | +20% varied separators, mean of two pairs | 33.51 | 100.0 | 96.5 | 92.5 | 42.5 | 2.5 | 0.0 | 36.9 | 36.1 | 0.1 | 4.2 | 4.8 | 7.0 | 12.5 |
| 16k | +10% varied separators, 42/43 | 31.86 | 90 | 94 | 90 | 35 | 3 | 0 | 37 | 32 | 0 | 4 | 8 | 8 | 13 |

Multi-fact accuracy under FS, % (2 / 4 / 8 facts): 20% varied separators 69 / 48.5 / 31 and 67 / 51 / 28; 10%
59 / 42 / 25.5; controls 44 / 29 / 12.5 and 49 / 25.5 / 14; 20% first generator 66 / 48 / 26.25 and 67 / 46 / 28;
10% first generator 66 / 44 / 28.25.

- **RULER.** 20%, two pairs: +4.5 at 8k and +4.1 at 16k over the controls (first pair +4.9 / +3.9, second +4.2 /
  +4.3). The gain is on the same tasks as in 4.1: MK-1 (+21 / +17 points, i.e. 1.6 / 1.3 of the mean), multi-query
  and multi-value (together 1.5 / 1.6), the single needles (1.7 / 1.9, of which S-NIAH-1 0.5 / 0.8 where the first
  control seed is low). QA-1 is lower at 16k (7 against 12) and FWE slightly lower; VT, MK-3 and CWE do not move;
  MK-2 is 5 at 8k and 2.5 at 16k against 1.5 and 1.0.
- **Against the first generator.** The two-pair mean is 1.9 higher at 8k (36.4 against 34.5) and 0.9 higher at 16k
  (33.5 against 32.6). At 8k most of that is MK-1 (52.5 against 35.0) and it is partly a property of the second
  first-generator run, which is low at 8k (33.32; 4.1). The comparison is between different data in the same seed
  pairs, and the first-generator rows of the first pair were evaluated through the other decode path (section 2).
  We read it as "at least as good", not as an improvement.
- **Multi-fact.** 68.0 / 49.8 / 29.5 % (two-pair mean) against 46.5 / 27.3 / 13.3 % for the controls and 66.5 / 47.0 /
  27.1 % for the first generator. Not run under the FS-B operator for these arms.
- **Held-out tasks** (4.8 a): 13-task LongBench mean 12.65 and 12.56 against 12.72 and 12.99, pooled difference
  -0.25 [-0.59, +0.09]; MFQA, 2WikiMQA, SAMSum and TriviaQA lower, TREC and PassageCount higher, with the caveats
  given there. SAMSum recovers from 8.95 / 6.25 to 14.05 / 13.24 (controls 15.23 / 16.66); the newline-first count
  falls from 191 / 248 to 110 / 151 of 300.
- **10% dose** (one pair): 36.03 / 31.86 on RULER, i.e. the 8k level of 20% and 1.7 below it at 16k. Its S-NIAH-1 is
  88 / 90, against 99-100 in both 20% runs and 100 in the 10% run of the first generator (4.2); with that task at
  100 its means would be 37.0 / 32.6. Multi-fact is lower than at 20% (59 / 42 / 25.5), unlike the first generator,
  where 10% and 20% were equal (66 / 44 / 28.25 against 66 / 48 / 26.25). LongBench 13-task mean 12.98, +0.26
  [-0.25, +0.79] against its control; newline-first count 89 of 300. The second pair is in 4.13.
- **Not run for these arms:** 4k and 32k, the FS-L launcher, multi-fact under the FS-B operator, the
  without-document LongBench control, the four-task subset through `eval_longbench.py` (its four tasks are part of
  the 13-task run: subset means 11.56, 11.89 and 11.94 for the three arms, against 12.72 and 12.55 for the
  controls), 40% dose, the confusable-key and mixed variants on top of the new layout, and the end of
  stage 1. Loss weight 3 is in 4.13.

### 4.13 Weight 3 with recall data, the second 10% pair, and mixed data

Same recipe and corpus prefix as 4.12, FS-B launcher, multi-fact under FS. "LB-13" is the 13-task LongBench mean. `synth_mix_ck` is
separator-varied recall with confusable keys in half of the chunks and, in one chunk of three, 24-64 facts of one template
in a single block. It was written as the data for the trained arm of `experiments/carried_selection/`.

| Arm | 8k | 16k | multi-fact 2 / 4 / 8 | LB-13 | SAMSum | newline first (of 300) |
|---|---|---|---|---|---|---|
| +20% separator recall, weight 3, 42/43 (`zb_synthsep_b3`) | 36.34 | 32.42 | 64 / 44.5 / 27.75 | 12.84 | 14.45 | 131 |
| +20% separator recall, weight 3, 52/53 (`zb2_synthsep_b3`) | 35.41 | 33.10 | 60 / 41.5 / 26.5 | 13.04 | 14.47 | 144 |
| +10% separator recall, weight 9, 52/53 (`zb2_synthsep_p10`) | 34.52 | 31.37 | 66 / 43.5 / 27.25 | 12.92 | 15.27 | 88 |
| +10% separator recall, weight 3, 42/43 (`zb_synthsep_p10_b3`) | 35.99 | 33.06 | not collected | 12.90 | 14.25 | 103 |
| +20% mixed, weight 9, 42/43 (`zc_mixck`) | 37.65 | 35.70 | 74 / 63 / 35.75 | 12.36 | 12.19 | 161 |
| +20% mixed, weight 9, 52/53 (`zc2_mixck`) | 35.70 | 32.27 | 68 / 53.5 / 33.75 | 12.45 | 12.26 | 202 |
| +20% mixed, weight 3, 42/43 (`zc_mixck_b3`) | 38.53 | 35.14 | 72 / 53.5 / 31.25 | 12.62 | 13.93 | 176 |
| +20% mixed, weight 3, 52/53 (`zc2_mixck_b3`) | 37.15 | 33.97 | 68 / 55 / 32.25 | 13.08 | 12.85 | 187 |

Two seed pairs pooled:

| Arm | 8k | 16k | LongBench mean against control, weight 9 |
|---|---|---|---|
| control, weight 9 | 31.87 | 29.41 | reference |
| control, weight 3 | 31.97 | 29.74 | +0.43 [+0.10, +0.76] |
| +20% separator recall, weight 9 | 36.39 | 33.51 | -0.25 [-0.59, +0.09] |
| +20% separator recall, weight 3 | 35.88 | 32.76 | +0.08 [-0.29, +0.46] |
| +10% separator recall, weight 9 | 35.28 | 31.62 | +0.10 [-0.28, +0.47] |
| +20% mixed, weight 9 | 36.68 | 33.98 | -0.45 [-0.86, -0.04] |
| +20% mixed, weight 3 | 37.84 | 34.56 | -0.00 [-0.39, +0.38] |

- **Weight 3 with recall** keeps most of the RULER gain (+4.0 / +3.4 over the weight-9 control) and loses a few points of multi-fact
  accuracy. Single tasks still lose against the weight-9 control: 2WikiMQA -1.15 [-2.10, -0.16] and SAMSum -1.48 [-2.83, -0.13], offset
  mainly by TREC +5.17 [+2.08, +8.33], the task on which the two controls differ by 7 points.
- **10%** is one to two points below 20% on RULER.
- **Mixed data** raises multi-fact accuracy, but its first seed pair does not replicate on RULER (the second is 2.0 / 3.4 lower), MK-2 and MK-3
  stay at 0-6, and the held-out cost is reliable: SAMSum -3.72 [-5.05, -2.34], MFQA -1.91 [-3.58, -0.33], PassageRetrieval -1.38
  [-2.50, -0.45], 2WikiMQA -1.24 [-2.28, -0.20]. 
- **Mixed data at weight 3** has the highest RULER means of all arms (+6.0 / +5.2 over the weight-9 control) with no change of the
  held-out mean. Single tasks still move: SAMSum -2.56 [-3.97, -1.06], 2WikiMQA -1.20 [-2.30, -0.11], GovReport -0.64 [-1.24, -0.05],
  TREC +5.75 [+2.58, +9.00], LCC +1.30 [+0.14, +2.50]. Its pairs differ less than at weight 9 (1.4 / 1.2). MK-2 and MK-3 stay at 0-6.
- The newline-first habit (4.8) persists in every arm.

## 5. What does not work

- **Best-token ("max-token") selection in training** (the cell score in training is the best token score instead of
  the mean key; inference with the released FS-B kernels). Worse under the FS-B launcher with or without the norm
  prior. 341M, 16k: without prior 14.26, prior kept 14.56, control 18.09; with 20% recall 22.88 / 21.79 against 24.50
  for recall alone. 743M (400 steps, full corpus), 16k: prior kept 25.93 vs control 27.10. Not on the fast path.
- **Straight-through router gradient** (add `score - stopgrad(score)` to the selected tokens' logits in training;
  forward pass and inference unchanged). 341M: positive on three seeds under FS (16k mean 14.2 vs 11.6, every seed
  above every control seed; table 4.9), and under FS-L (11.40 vs 7.43, one seed); not additive with synthetic recall
  (16k 19.07 vs 19.95). 743M, one seed, plain CPT: lower under FS (4k / 8k / 16k 32.44 / 26.78 / 20.77 vs
  35.75 / 27.38 / 23.42), higher under FS-B (8k / 16k 29.34 / 27.03 vs 28.65 / 25.03). Not consistent across scale;
  not recommended. A related published result (SAS) reports a forward-identical straight-through estimator as worse
  than soft gating (arXiv 2609.13141 as we recorded it).
- **Training-only soft gate on the router**, in the style of SAS (arXiv 2609.13141 as we recorded it): during
  training the log-softmax of the cell scores over all readable cells is added to the logits of the selected cells'
  tokens, so the LM loss reaches the scores of unselected cells; inference is the unchanged hard top-k operator.
  743M, FS-B recipe otherwise unchanged, seeds 42/43, FS-B launcher 8k / 16k: 33.67 / 28.87 against 31.79 / 29.64
  for the control. The 8k difference is S-NIAH-1 (100 vs 87, where this control seed is low) and FWE (24 vs 15); at
  16k S-NIAH-2 (78 vs 90) and multi-query (23 vs 27) are lower. With 20% recall: 34.81 / 31.22 against 35.64 /
  32.89 for recall alone. Multi-fact (FS, 2 / 4 / 8 facts): 50 / 27 / 13.75 vs control 44 / 29 / 12.5; with recall
  60 / 41 / 26.75 vs 66 / 48 / 26.25. No gain alone, negative with synthetic data. One seed pair; stage 1 ran on
  the full 100BT file up to step 600 and on the 16 GB prefix afterwards (section 2); no LongBench run.
- **Learned per-head long-range temperature** (zero-initialised log-temperature per head, trained 800 steps with 20%
  recall at 341M): the learned values stay mild (per-layer mean 0.94-1.21) and do nothing on a two-fact probe of
  ours: 59% right / 37.75% wrong with the learned temperature, 58.5 / 37 with it switched off (n = 400).
- **Retention rule for the FS-L pool** (emulated on the released FreeSolo-L-341M, teacher-forced, 8k, 39 examples
  x 2 alignments, value-token exact match): S-NIAH-2 no pool 43.6, norm rule 43.6, read-history 41.0, history + norm
  46.2, recency 29.5; S-NIAH-3 31.2 / 30.0 / 21.2 / 31.2 / 15.0. The norm rule loses nothing against no pool on needle
  tasks and a read-history rule does not beat it. Small n; the emulation is ours, not the FS-L kernel.
- **Aggregation data barely moves counting**: FWE 11 -> 13-20 at 16k, CWE unchanged (4.2).
- **Not moved by any data tried** (16k, FS-B recipe arms): variable tracking 0-4, MK-2 1-4, MK-3 0-1, CWE 3-6, QA-1
  5-12, QA-2 7-18; the released FS-B checkpoint has 1 / 1 / 0 / 4 / 12 / 14. A diagnosis of the first four is in 5.1.
- **Held-out tasks**: neither synthetic recall nor TLCE improves the LongBench-E mean. Synthetic recall is lower on
  MFQA with both generators; the first generator is also lower on RepoBench-P and teaches a newline-first habit with
  which SAMSum is not scored faithfully for those arms; the separator-varied generator halves that habit, restores
  most of SAMSum and RepoBench-P, and is lower on 2WikiMQA and TriviaQA. TLCE trades TREC, TriviaQA and RepoBench-P
  for the summarisation tasks (4.8).

The soft-gate, learned-temperature and retention experiments used a research harness that patches the long-range
branch; it is not part of this package. The soft-gate numbers are in `results/ruler_per_task.md` and
`results/multifact.md` (`zb_sas`, `zb_sas_synthdiv`); the learned-temperature and retention numbers are from our
notes, not from result files shipped here.

### 5.1 Diagnosis of the tasks that do not move (probes; a direction being tested, not a result)

What follows are teacher-forced probes on frozen weights: 100 examples per cell, one checkpoint (`zb_synthsep`,
final; `zb_ctrl` where a control number is given), RULER prompts at 4k and 16k. The operator is a re-implementation
of the full-prefix FS operator as a masked dense softmax (every cell scored with the mean key and the norm prior,
top-4 cells read), checked against the kernels but not bit-exact; it is not the FS-B launcher. "Correct" means that
every answer token is the top prediction under teacher forcing, so the percentages are not comparable with the
RULER tables. This is the diagnosis only; what was built on it is in
`experiments/carried_selection/`.

1. **The dense baseline does not do these tasks either.** Paper Table 4, 800M scale, 2k / 4k / 8k / 16k: SWAN-GPT
   has VT 0.4 / 0.0 / 0.2 / 1.2, MK-2 11 / 1 / 2 / 0, MK-3 5 / 1 / 0 / 0 and CWE 1.4 / 22.1 / 2.7 / 0.6 (FS-B: VT 3.8 /
   1.4 / 1.0 / 0.6, MK-2 9 / 4 / 1 / 2, MK-3 2 / 1 / 0 / 0, CWE 7.8 / 26.4 / 8.9 / 4.4). So on VT, on MK-2 beyond 2k,
   on MK-3 and on CWE at 16k the quadratic baseline is near zero as well: there is no dense level to catch up to.
2. **MK-2 / MK-3: reading more cells does nothing; the right cell does.** Percent of prompts correct:

   | Selection per head | MK-2 4k | MK-2 16k | MK-3 4k | MK-3 16k |
   |---|---|---|---|---|
   | native top-4 cells | 8 | 3 | 0 | 1 |
   | top-16 cells | 8 | not run | 0 | not run |
   | top-64 cells | 10 | 4 | 0 | 0 |
   | every readable cell (quadratic, diagnostic only) | 8 | 4 | 1 | 0 |
   | native top-4 plus the gold cell forced into every head (oracle) | 46 | 55 | 33 | 39 |
   | control checkpoint, native top-4 | 2 | 2 | 0 | 0 |
   | control checkpoint, same oracle | 14 | 9 | 22 | 31 |

   At the answer positions the gold cell is already among the top 4 of at least one head in 98% (4k) and 88% (16k)
   of the MK-2 prompts and in all MK-3 prompts, but on average only 6-39 of the 384 layer-heads select it and it
   carries more than half of the read mass in 1-2 of them. With the right cell supplied, the
   same weights answer 46-55% (MK-2) and 33-39% (MK-3). The control checkpoint reaches much less under the same
   oracle on MK-2 (14 / 9%) and somewhat less on MK-3 (22 / 31%): synthetic recall raised what the model can do
   with the right cell, and the selection hides it in RULER.
3. **A few heads find the cell, at the question's key tokens, not where it is needed.** Rank of the gold cell among
   all readable cells (about 117 at 4k, 490 at 16k), per layer-head. At the answer position no head has it in its top
   4 in more than 26% of prompts at 4k or 18% at 16k, with the native mean-key score, with a best-token score (the
   cell scored by its best-matching token instead of its mean key) or with a native shortlist reranked by best token.
   At the question's key tokens, with the best-token score (norm prior kept), 6 to 12 heads rank it first in at least
   80% of prompts and the best head in 96-100% (MK-2 and MK-3, 4k and 16k; best key token of the question); the native
   score at the same positions gives 10-57% for its best head. They are largely the same heads for both tasks and
   lengths (in layers 7-10 and 13). Forcing the gold cell only at the answer positions gives 33% / 27% (MK-2, 4k /
   16k) and 29% / 28% (MK-3); only at the key tokens 4% / 1% and 0% / 0%.
4. **Carrying that selection to the answer positions, on frozen weights, no oracle.** The cell that 8 of these
   heads (chosen on 8k prompts) rank first at the key tokens is added to every head's selection at the answer
   positions: MK-2 8% -> 31% at 4k and 3% -> 19% at 16k (16-22% depending on whether following cells are added);
   MK-3 0% -> 27% at 4k and 1% -> 27% at 16k, when the two cells that follow are carried as well (the needle spans
   three cells; 0-9% without them). The control checkpoint gets 10% (MK-2) and 15% (MK-3) at 4k. Caveats: the probe
   is told which positions are the key tokens and which are the answer; when the vote is taken over the whole
   question instead, the matching configurations give 10% / 8% (MK-2) and 16% / 17% (MK-3), much weaker; carrying
   more cells lowers the result (MK-2 at 4k: 17% with 4 cells, 15% with 8). A usable mechanism would have to learn
   when to emit and when to accept a carried cell, and we have not shown that this can be trained.
5. **VT and CWE fail inside the dense local window as well.** VT is 0% in every configuration, including the
   oracle, every cell read, and a version with the whole chain inside the 512-token window (0 of 100 teacher-forced,
   at most 1 of 100 by generation). CWE is 0% at 4k in every configuration; with top-k selection the first answer
   slot is a word of the one-shot example in 75-94% of prompts; a reduced version inside the window with three
   words to find is solved by generation in 19-34% of prompts. These two are a matter of capability at this size
   and training, not of sparse access.

Status: this direction was followed up in `experiments/carried_selection/`. A version that is not told where the key tokens are, with
heads and constants chosen without RULER, raises the 13-task mean on frozen weights, including the released ones. It
has a held-out cost in one form, and the first trained version captured only part of the gain. No novelty claim is made.

## 6. Prior art: what is and is not new

From a full-text check of the closest papers (arXiv ids as we recorded them; please verify before citing):

- **Synthetic needle data mixed into LM training is published.** HiLS (2607.02980) converts 5% of training samples
  into RULER-style needle tasks, in a sparse chunk-selection LM trained at 8K and evaluated far beyond it;
  HSA-UltraLong (2511.23319) does so at 1%; MERLIN (2610.37645) uses 10% with "artificial keys and values scattered
  throughout regular ... sequences" and the query at the end, the description closest to ours; RecSA (2611.07232)
  uses a mostly synthetic retrieval stage. In these papers the data is present in every arm; we found no row
  without it.
- **LongCE and its thresholded variant are published** (LongCE, 2410.23771; a thresholded variant compared with a
  model-free repeated-n-gram up-weighting on 340M models in 2611.32969, which we did not re-read in full).
- **Not found in print** (confidence about 70%, limited by search coverage): (i) a with / without and dose ablation
  of mixed-in synthetic recall data measured beyond the training length in a sparse-read LM; (ii) its interaction
  with a recall-weighted loss (4.1: the multi-fact gain appears with the far-recall recipe, +3 points without it;
  4.11 b: it is nearly as large at weight 3);
  (iii) TLCE-style weighting inside a hard-top-k sparse-read model, compared against an n-gram mask.
- These are ablations of published ingredients, not a new method.
- **Framing consequence.** Adopting synthetic data gives up the paper's "next-token pretraining only" position
  (the related-work section uses it to decline comparison with RAMba), and comparisons with HiLS-style models would
  then belong under their protocol. TLCE keeps natural text only.

## 7. Reproduction

Variables: `$REPO` this repository; `$CKPT_BASE` the FreeSolo-743M checkpoint directory; `$DATA` the pretokenized
corpus; `$RUNS` output root; `$RULER` RULER inputs from `scripts/gen_ruler_data.sh` (add `LENGTHS=32768` for 32k);
`$OUT` result root. The tokenizer `fla-hub/transformer-1.3B-100B` must be in the local Hub cache for `SYNTH_P > 0`.

Checks:

```bash
cd $REPO
python experiments/recall_cpt/test_synth.py          # or pytest; skips if the tokenizer cannot be loaded
python experiments/recall_cpt/tools/make_data_examples.py --tokens $DATA --out /tmp/data_examples.md
```

Training, FS-B recipe (reference topology 8 x 8; add `NPROC=4 ACCUM=16` for ours; `CORPUS_BYTES=0` if `$DATA` is not
the 40BT file):

```bash
S=experiments/recall_cpt/scripts/cpt_fsb_743m.sh
export INIT_FROM=$CKPT_BASE DATA=$DATA RUNS=$RUNS
RUN=zb_ctrl                                                              bash $S   # control = scripts/cpt_freesolo_b_743m.sh
RUN=zb_synthsep      SYNTH_P=0.2 SYNTH_MODULE=synth_recall_sep           bash $S   # current recipe (4.12)
RUN=zb_synthsep_p10  SYNTH_P=0.1 SYNTH_MODULE=synth_recall_sep           bash $S
RUN=zb_synthdiv      SYNTH_P=0.2 SYNTH_MODULE=synth_recall               bash $S   # first generator (4.1)
RUN=zb_synthdiv_p10  SYNTH_P=0.1 SYNTH_MODULE=synth_recall               bash $S
RUN=zb_synthdiv_p40  SYNTH_P=0.4 SYNTH_MODULE=synth_recall               bash $S
RUN=zb_synthconf     SYNTH_P=0.2 SYNTH_MODULE=synth_confusable           bash $S
RUN=zb_aggmix        SYNTH_P=0.2 SYNTH_MODULE=synth_mix_recall_agg       bash $S
RUN=zb_mix3          SYNTH_P=0.3 SYNTH_MODULE=synth_mix3                 bash $S
RUN=zb_tlce          TLCE_THRESH=1.0                                     bash $S
RUN=zb_tlce_synthdiv TLCE_THRESH=1.0 SYNTH_P=0.2 SYNTH_MODULE=synth_recall bash $S
RUN=zb2_ctrl         SEED1=52 SEED2=53                                   bash $S   # second seed pair, same for the other arms
RUN=zb_ctrl_b3k      BETA=3 BETA_SW1=3 BETA_SW2=16                       bash $S   # loss weight 3 (4.11)
RUN=zb_synthdiv_b3   BETA=3 BETA_SW1=3 BETA_SW2=16 SYNTH_P=0.2 SYNTH_MODULE=synth_recall bash $S
RUN=zb_tlce_b3       BETA=3 TLCE_THRESH=1.0                              bash $S
# final checkpoint of an arm: $RUNS/${RUN}_s2/${RUN}_s2_step800; end of stage 1 (4.10): $RUNS/${RUN}_s1/${RUN}_s1_step800
# the soft-gate arms of section 5 cannot be reproduced from this package
```

Training, FS-L recipe (reference 2 nodes x 8 GPUs x accumulation 8; ours on one node):

```bash
S=experiments/recall_cpt/scripts/cpt_fsl_743m.sh
RUN=zl_ctrl     NNODES=1 GPUS_PER_NODE=4 ACCUM=32 SAVE_EVERY=500                                      bash $S
RUN=zl_synthdiv NNODES=1 GPUS_PER_NODE=4 ACCUM=32 SAVE_EVERY=500 SYNTH_P=0.2 SYNTH_MODULE=synth_recall bash $S
# final checkpoint: $RUNS/$RUN/${RUN}_step3000
```

Runtime on 4 GPUs at 743M: about 2.5 h per 800-step stage of the FS-B recipe (about 5 h per arm); the FS-L recipe
reached step 1840 of 3000 after 8.3 h. We did not time the TLCE overhead separately.

RULER (the launchers unchanged; `CKPT` = an arm's final checkpoint):

```bash
export CONFIG=800m GPUS="0 1 2 3" RULER_DATA=$RULER LIMIT=100
CKPT=$CKPT TAG=fsb_$RUN OUT=$OUT/fsb_$RUN LENS="32768 16384 8192 4096" FSB_CALIB_DATA=$DATA bash scripts/eval_ruler_fsb.sh
CKPT=$CKPT TAG=fsl_$RUN OUT=$OUT/fsl_$RUN LENS="16384 8192 4096"                             bash scripts/eval_ruler_fsl.sh
CKPT=$CKPT TAG=fs_$RUN  OUT=$OUT/fs_$RUN  LENS="16384 8192 4096"                             bash scripts/eval_ruler_fs.sh
# released FS-B checkpoint: FSB_TAU_FILE=$CKPT/union_calibration.json instead of FSB_CALIB_DATA
# main on torch >= 2.11 at 743M: prefix the FS-B line with FSB_DECODE_GRAPH=0, or run it from the rebuttal branch
python experiments/recall_cpt/tools/tabulate_ruler.py $OUT/fsb_$RUN $OUT/fsl_$RUN
```

Multi-fact (rebuttal branch; `$MF` a new directory):

```bash
for F in 2 4 8; do
  python experiments/scaling/gen_multifact_data.py --out $MF/L3800_f$F --num-prefixes 50 --facts $F \
    --length 3800 --similarity distinct --seed 1234
  FS_STRICT_CAUSAL=1 FS_PRUNE_KERNEL=0 python eval_multifact.py --arch FS --protocol rebuttal800 --ckpt $CKPT \
    --config 800m --data $MF/L3800_f$F/cap_distinct_f${F}_L3800.jsonl --output $OUT/mf_${RUN}_f$F.jsonl \
    --max_seq_len 4096 --window_size 512 --cell_topk 4 --use_rope --fs_uniform_sr --fs_nope_longrange
done
# FS-B operator: --arch FS-B --fsb --fsb_policy fixed --fsb_width 16 --fsb_delta 0 --fsb_node_score bound
#   --fsb_bound_radius_coef 8 --fsb_tau_override 0 --fsb_tree forest --fsb_route_adapter none --fsb_route_alpha 0
#   --fsb_read_top 4 --fsb_rerank_score lse_pos --fsb_rerank_query raw --fsb_union_width 16
#   --fsb_union_tau_quantile 0.5 and either --fsb_union_tau_file $CKPT/union_calibration.json (released) or
#   --fsb_tau_calib_data $DATA --fsb_tau_cache_dir $OUT/tau_$RUN
```

Without `--use_rope` the evaluator runs and scores 0% for every checkpoint.

LongBench (rebuttal branch; `$LB` prepared by `experiments/scaling/prepare_longbench.py`, `$WHEEL` the pinned
fuzzywuzzy 0.18.0 wheel). FS-B needs a portable threshold file for our checkpoints; we exported it from the cache the
RULER launcher had written for the same checkpoint:

```bash
python -m experiments.scaling.fsb_release --cache $OUT/fsb_$RUN/tau_cache/fsb_tau_<sha>_q0.5_n8_l4096_s1234.pt \
  --output $OUT/${RUN}_union_calibration.json
for T in multifieldqa_en hotpotqa 2wikimqa repobench-p; do
  python eval_longbench.py --architecture FS-B --fsb-union-tau-file $OUT/${RUN}_union_calibration.json \
    --checkpoint $CKPT --config 800m --data $LB --task $T --scorer-wheel $WHEEL --output $OUT/lb_${RUN}_FS-B_$T.json
done        # add --without-context for the question-only control; --architecture FS-L needs no threshold file
```

LongBench, all 13 tasks (`$TREE` = a checkout of the rebuttal branch, from which the model and generation code is
imported; `$LB13` a new data directory; `$ROUGE` the wheel from `pip download rouge==1.0.1 --no-deps`; threshold file
and `$WHEEL` as above; the preparer downloads the official data and protocol files):

```bash
D=experiments/recall_cpt/longbench13
python $D/prepare_longbench13.py --output $LB13
for T in qasper multifieldqa_en hotpotqa 2wikimqa gov_report multi_news samsum trec triviaqa passage_count \
         passage_retrieval_en lcc repobench-p; do
  LB13_FS_TREE=$TREE python $D/eval_longbench13.py --architecture FS-B \
    --fsb-union-tau-file $OUT/${RUN}_union_calibration.json --checkpoint $CKPT --config 800m --data $LB13 --task $T \
    --scorer-wheel $WHEEL --rouge-wheel $ROUGE --output $OUT/lb13/${RUN}_FS-B_$T.json
done        # question-only control: add --without-context and write to ..._${T}_nocontext.json
python $D/tabulate_longbench13.py $OUT/lb13     # tables and bootstrap; edit NAMES and the comparison list in the script
```

The output file must not exist (the evaluator opens it exclusively). For the released FS-B checkpoint pass its
`union_calibration.json`. `longbench13/CHANGES.md` lists every difference from `eval_longbench.py`; on the four
subset tasks the two evaluators give identical generated tokens and scores for the released checkpoint.
`eval_longbench13.py` and `prepare_longbench13.py` are byte-identical to the files that produced the reported
numbers; they were byte-compiled but not rerun from this directory. `tabulate_longbench13.py` was rerun from here
on our result files and reproduces the tables and intervals of 4.8 and `results/longbench13.md`, including the
comparisons that cover fewer than 13 tasks (it prints means only for complete comparisons).

The wrapper was checked against the script that produced the results by running both for 6 steps on one GPU
(341M, `SYNTH_P=0.5`, `TLCE_THRESH=1.0`, same seed): identical loss and mask statistics at the first logged step,
later steps equal within run-to-run nondeterminism of the same script. The two launch scripts in `scripts/` were
run end to end for 2 steps on one GPU with `--config 340m` substituted (both stages and their hand-over, TLCE with
synthetic data, the single-node FS-L path). They were not run at 743M, on several GPUs or on two nodes in this
form: the reported runs used equivalent command lines with the flags listed in section 2, and the two-node branch
is the reference script's.

## 8. Open items and questions

Done since the first version of this document: the second TLCE seed pair under both launchers (4.4); the LongBench
subset for every arm listed in 4.8 (b); the 13-task LongBench evaluation for nineteen checkpoints
(4.8 a, 4.13);
end-of-stage-1 checkpoints (4.10); loss weight 3, including the control on one corpus for two seed pairs (4.11); the
soft gate (section 5); the separator-varied recall generator at 20% and 10% on two seed pairs each, with RULER, multi-fact and
the 13-task LongBench (4.12, 4.13); weight 3 combined with it, and the mixed data (4.13); the without-document control for TLCE's summarisation gain
(4.8 a); a first diagnosis of the tasks that data does not move (5.1).

Running or not collected:

- Multi-fact accuracy of `zb_synthsep_p10_b3`.
- Everything listed in section 8 of `experiments/carried_selection/README.md`.

Open, in the order we would do them:

1. The remaining evaluations of the current recipe (4.12, last bullet): 32k and 4k, the FS-L launcher, multi-fact
   under the FS-B operator, the without-document LongBench control.
2. Why TriviaQA and 2WikiMQA are lower with the separator-varied generator, and whether the remaining SAMSum
   deficit and newline-first answers (110 / 151 of 300) go away with a generator that never puts a newline before
   a question; also an evaluation with the official first-token rule for SAMSum.
3. The 13-task LongBench for the arms that only have the subset (first-generator 10% and 40%, mixes, TLCE +
   recall, stage-1 and the mixed-corpus weight-3 checkpoints), and the without-document control on the tasks where
   it is missing (it exists for the released checkpoint on all 13, for the controls on six and for TLCE on two).
4. A look at the TLCE outputs on MultiNews without the document (score 0.003 on both seed pairs; 4.8 a).
5. A second seed pair for stage 1 vs stage 2 (4.10), on one corpus.
6. TLCE mask and the n-gram mask together (key OR far; switch term kept), and a small threshold / beta sweep. The
   key fraction of TLCE at 743M should be logged.
7. Rerun control, +10% recall and TLCE on the real 40BT corpus with the reference topology (8 x 1 x 8), to remove
   the two largest deviations in section 2.
8. A matched comparison against the SWAN-743M checkpoint: same RULER launcher inputs, the reference multi-fact data
   files, and LongBench.
9. The tasks that data does not fix (variable tracking, MK-2 / MK-3, CWE). The cheap diagnostic proposed earlier,
   evaluation with more read cells, is done and negative for MK-2 / MK-3 (5.1): more cells do not help, the right
   cell does. What follows from 5.1 is in
   `experiments/carried_selection/`.
10. Separating the far-recall weighting from schedule length in the multi-fact effect of synthetic data (4.1); the
    weight-3 arm (61% at two facts against 66% at weight 9 and 55% for plain CPT with the same data) suggests the
    schedule or `cell_topk 16` matters more than the weight, but it is one run on a different corpus.

Questions:

1. Corpus files: can the 40BT file (or the exact way it was cut from the 100BT build) be shared, and are these the
   right references: 341M corpus 13,400,004,440 bytes, SHA256 `5a387c0c...`; 40BT 77,960,195,380 bytes, SHA256
   `9ae37aba...`? Our 341M rebuild is 3,562 bytes shorter, so something in the build differs.
2. Multi-fact data: can the files `f1..f16` used for the rebuttal be shared? We could not regenerate them (default
   settings give f2 SHA256 `f290051e...` at length 4096, not `7124bfdc...`).
3. SWAN checkpoint: can `swan743_32b_s42_final_step61035` be shared, for item 8?
4. FreeSolo-341M at 2k: we get 28.3-28.6 (main, commit `8f59a12`, and the reference stack) against 30.8 in the
   paper, with S-NIAH-2 at 86-88. 4k-16k match. Is there a difference in the 2k inputs or settings we should know?
5. Is the head_dim 96 decode fix planned for main? On torch 2.11 the 743M FS-B launcher does not run there without
   `FSB_DECODE_GRAPH=0`.
6. Is stage 2 of the FS-B recipe (switch beta 49) known to matter? Our control is no better after it than at the
   end of stage 1 on RULER 8k / 16k or on the LongBench subset, and its S-NIAH-1 drops from 100 to 81 at 16k during
   it (one seed, our corpus prefix and topology; 4.10). If you have the stage-1 checkpoint of the released
   FreeSolo-B-743M, its launcher numbers would settle this.
7. Was a lower loss weight tried for the released FS-B recipe, in particular beta 3 (with switch beta 3 then 16)
   instead of 9 (9 then 49)? In our replication the control at weight 3 has the same RULER means as at weight 9 on
   two seed pairs and a slightly higher LongBench mean (4.11). If weight 9 was chosen on evidence we do not have
   (other lengths, 1.3B, the 40BT corpus), we would like to know which.
8. The 13-task LongBench harness of the paper is not in the repository. How did it handle SAMSum: was a newline /
   EOS excluded as the first generated token (as the official `pred.py` does), and was the first-line rule applied
   to trec, triviaqa and samsum? Our extension (`longbench13/`) applies the first-line rule and leaves generation
   unchanged; it gives 13.65 against your 13.27 for the released checkpoint, with GovReport -1.7 and TriviaQA +2.9
   as the largest per-task differences. If the harness can be shared we would rerun with it.
9. Would synthetic data be acceptable for the paper at all, given the "natural text only" position? With the
   separator-varied generator it changes the 13-task LongBench mean by -0.25 [-0.59, +0.09], with MFQA, 2WikiMQA,
   SAMSum and TriviaQA lower (4.8), for +4.5 / +4.1 on RULER at 8k / 16k. If it is not acceptable, the
   natural-text-only options are the weight change of 4.11 (no RULER gain, slightly better held-out) and TLCE, with
   the caveats of 4.4 and 4.8: 16k and FWE gains on two seed pairs, no 8k gain on the second, no gain under FS-L,
   and on LongBench a gain on summarisation paid for on TREC, TriviaQA and RepoBench-P.
