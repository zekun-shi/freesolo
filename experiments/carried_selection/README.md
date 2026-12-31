# Carried selection: handing a long-range hit from the heads that find it to the heads that need it

An experimental change to the FS long-range selection at 743M. Most results come from a research operator in PyTorch; sections 3c and 3d
have an implementation in the real FS-B path, scored by `scripts/eval_ruler_fsb.sh` from 8k to 128k and timed. Background and
the diagnosis that led here: `experiments/recall_cpt/README.md`, section 5.1.

Status: work in progress, shared so that you can see it and object early. Section 8 lists what is missing.
A status board of everything tried around this, including the negative results, is in `../architecture_pilots/README.md`.

## 1. Summary

- **Idea.** On RULER MK-2 / MK-3 about a dozen heads find the right cell while reading the question's key tokens, if
  cells are scored by their best-matching token; the heads that write the answer do not select it. The rule: when
  enough of 8 fixed "origin" heads name the same cell at a position, offer that cell and the two after it to all heads
  of the higher layers for the next 64 positions.
- **Frozen weights, no training.** 13-task RULER mean, native -> rule, same operator and generation limits: released
  FreeSolo-743M 28.5 -> 33.5 (8k) and 23.0 -> 31.1 (16k); gains of +3.5 to +8.4 on all five checkpoints tried
  (section 3). Offered cells replace native ones, so the number of cells read is unchanged.
- **It is not just reading more.** Giving every head of the upper layers 3 extra cells of its own choice adds 0.3 points on the
  released weights at 8k and 1.5 on recall-trained weights; the rule, reading no extra cells, adds about 5 (section 4).
- **It works in the real FS-B path** (sections 3c, 3d), under `scripts/eval_ruler_fsb.sh` with no retraining: released FreeSolo-B-743M
  31.99 -> 34.52 (8k), 30.72 -> 33.24 (16k), 27.61 -> 31.70 (32k), 24.44 -> 28.98 (64k), 20.33 -> 22.54 (128k); released FreeSolo-743M
  31.71 -> 33.98 (8k) up to 20.15 -> 25.71 (64k); recall-trained weights 36.01 -> 39.20 and 33.90 -> 38.12. Decode is about 10% slower
  (replacing). LongBench-E on FreeSolo-B-743M loses about half a point (-0.55 [-1.02, -0.08]).
- **It adds to FS-B's selection.** With FS-B's own selection rule reproduced in the research operator, 13-task mean: released weights 30.9 -> 33.9
  at 8k and 26.9 -> 32.0 at 16k; recall-trained weights 37.9 -> 41.0 and 34.4 -> 37.7 (section 3b). Against the
  FS-B launcher, a different code path, the 13-task gain of the FS version is +1.8 to +6.4 (section 3).
- **Held-out check passed for the adding form.** LongBench-E, 10 tasks: replacing cells costs -1.63 [-2.84, -0.45]. Adding the 3
  cells instead was tested on examples and weights fixed in advance: +0.16 [-0.39, +0.75], inside the pass mark we had set
  (interval above -1.0). The adding form gains +2.2 to +4.6 on RULER on five sets of weights (section 3), less than
  replacing.
- **Training it has not helped yet.** The first trained arm, with a learned accept gate per head, captures part of the gain
  (37.1 -> 38.3 at 8k; 41.0 with its gates forced open), and the untrained rule does as well on weights that never saw the
  mechanism. A second design, with a gate that sees the offered cell's score, gave the same outcome (section 6).
- **It does not fix everything.** Multi-query and multi-value get worse on the recall-trained checkpoints. MK-2 stays at
  1-4 on the released and control weights. Variable tracking and CWE do not move.

## 2. The rule

Notation as in the paper: 32-token cells, top 4 cells per head, 384 layer-heads, cell score = mean key + norm prior.

1. **Hit.** At every position each origin head names one cell: the best cell by (best-matching token + norm prior) within its
   own native top-64 cells. Scoring every cell instead is stronger but adds a term linear in context length.
2. **Agreement.** A cell counts at a position only if at least `agree` origin heads name it (4 or 5 of 8). Cells that have
   already drawn more than a `habit` share of all hits (2% or 5%) are ignored.
3. **Offer.** A later position is offered the cell with the most counted hits in the previous 64 positions, plus the next two
   cells, since a needle can span cells.
4. **Read.** Each head replaces its lowest-ranked native cells with the offered ones, or reads them in addition.
5. **One pass.** A layer sees only hits from itself and lower layers, so offers start at the layer where enough origin heads
   have spoken (layer 10; 9 for the released weights). No second pass over the prompt, no look-ahead.

The origin heads and the two constants are chosen per checkpoint on 40 + 40 synthetic prompts and 4 windows of natural
text, **without any RULER prompt**; the limit that at most 25% of natural-text positions receive an offer is our choice. The
files are in `rules/`. The heads are nearly the same for every checkpoint, all in layers 7-10 and 13.

**Cost, counted and not timed.** 16,384 key products per generated token, independent of context length: about 3.7% of
FS's attention key products at 16k, 1.6% at 64k, 0.5% at 256k. Adding the cells instead of replacing costs at most 8.75% more
attention reads. State: 8 cell ids per position for the last 64 positions and one counter per cell.

## 3. RULER on frozen weights

13 tasks, greedy generation, repository scorer and generation limits, every column from the same research operator.
n = 100 per task, 50 where marked *. Rule: one pass, shortlist of 64, replacing. "FS-B launcher" is the repository's
launcher on the same weights with our tau (n = 100), taken from `recall_cpt`: a different operator and code path.

| Weights | Length | native FS | rule | FS-B launcher | rule - native | rule - FS-B |
|---|---|---|---|---|---|---|
| released FreeSolo-743M | 8k | 28.49 | 33.47 | 31.71 | +4.98 | +1.76 |
| released FreeSolo-743M | 16k | 23.02* | 31.07* | 27.36 | +8.05 | +3.71 |
| control, FS-B recipe, 42/43 | 8k | 29.81 | 38.19 | 31.79 | +8.38 | +6.40 |
| control, FS-B recipe, 42/43 | 16k | 27.68* | 35.88* | 29.64 | +8.20 | +6.24 |
| control, FS-B recipe, 52/53 | 8k | 28.94 | 34.41 | 31.95 | +5.47 | +2.46 |
| control, FS-B recipe, 52/53 | 16k | 27.15* | 33.79* | 29.17 | +6.64 | +4.62 |
| +20% `synth_recall_sep`, 42/43 | 8k | 35.38 | 40.42 | 36.64 | +5.04 | +3.78 |
| +20% `synth_recall_sep`, 42/43 | 16k | 33.28 | 38.60 | 33.52 | +5.32 | +5.08 |
| +20% `synth_recall_sep`, 52/53 | 8k | 34.95 | 38.74 | 36.13 | +3.79 | +2.61 |
| +20% `synth_recall_sep`, 52/53 | 16k | 32.36 | 35.89 | 33.51 | +3.53 | +2.38 |

**Is the native column right?** On the fourth set of weights the repository's FS launcher gives 36.06 / 32.60 against our
35.38 / 33.28, within 0.7 on the mean and 4 points on any task at 8k. For reference, the released FreeSolo-B-743M, which has
its own weights, gives 31.99 / 30.72 under the FS-B launcher on our stack.

Per task:

| Weights, length | | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| released, 8k | native | 95 | 92 | 50 | 31 | 1 | 1 | 22.5 | 23.0 | 0.4 | 14.1 | 10.3 | 13 | 17 |
| released, 8k | FS-B launcher | 93 | 94 | 79 | 31 | 0 | 0 | 29.0 | 25.2 | 0.4 | 19.2 | 8.3 | 14 | 19 |
| released, 8k | rule | 97 | 95 | 75 | 50 | 1 | 11 | 25.2 | 22.5 | 0.2 | 12.8 | 11.3 | 18 | 16 |
| recall 42/43, 16k | native | 99 | 93 | 72 | 47 | 3 | 1 | 46.0 | 40.0 | 0.2 | 4.1 | 3.3 | 8 | 16 |
| recall 42/43, 16k | FS-B launcher | 100 | 95 | 93 | 41 | 3 | 0 | 38.0 | 37.0 | 0.0 | 5.1 | 8.7 | 5 | 10 |
| recall 42/43, 16k | rule | 99 | 95 | 90 | 58 | 18 | 37 | 29.5 | 29.8 | 0.0 | 4.5 | 11.0 | 16 | 14 |

- Against native FS the gains are on S-NIAH-3, MK-1 and MK-3 everywhere, and on MK-2 clearly only for the recall-trained weights.
- Against FS-B the S-NIAH-3 gain disappears in the rows shown: FS-B already solves it. What remains is MK-1, MK-3 and, on recall-trained weights, MK-2.
- Multi-query and multi-value fall by 6 to 17 points on the recall-trained weights at both lengths, and not on the others.
  The origin heads agree on one key only: at the first generated token 1.2 of the 4 queried needles have been counted for
  multi-query and 0.5 of 4 for multi-value. The other needles are then pushed out by the offered cell.

**Forms, on the recall 42/43 weights (n = 100):**

| Form | 8k | 16k |
|---|---|---|
| native | 35.38 | 33.28 |
| two passes over the prompt, hits over every cell, replacing | 43.02 | 43.54 |
| two passes, every cell, adding 3 cells | 40.98 | 41.00 |
| two passes, shortlist 64, replacing | 41.74 | 39.31 |
| one pass by layers, every cell, replacing | 42.41 | 42.14 |
| **one pass by layers, shortlist 64, replacing** (the tables above) | 40.42 | 38.60 |
| one pass by blocks of 128, every cell, replacing | lost | 38.37 |
| one pass by blocks of 128, shortlist 64, replacing | 38.44 | 36.74 |
| one pass by layers, shortlist 64, adding 3 cells | 39.75 | 36.63 |

**The adding form on five sets of weights** (one pass, shortlist 64; the form whose LongBench check passed, section 5; plain FS, n = 100):

| Weights | 8k native | 8k adding | 16k native | 16k adding |
|---|---|---|---|---|
| released FreeSolo-743M | 28.54 | 32.53 (+3.99) | 22.95 | 27.51 (+4.56) |
| recall 42/43 | 35.74 | 39.75 (+4.01) | 32.89 | 36.63 (+3.74) |
| recall 52/53 | 34.91 | 37.25 (+2.34) | 32.69 | 35.42 (+2.73) |
| recall at loss weight 3, 42/43 | 33.94 | 36.62 (+2.68) | 32.23 | 34.46 (+2.23) |
| control 52/53 | 28.54 | 32.94 (+4.40) | 26.38 | 30.93 (+4.55) |

The block form is worse because the origin heads then read a stream that already contains offered cells. One 8k cell was
lost to a file-name error of ours and not rerun.

## 3b. On top of FS-B's selection

`research_lr.py` has an option `selector="fsb"` that reproduces FS-B's selection with exact beams: the top 16 cells by the native score,
joined with the top 16 among the cells whose key-norm ceiling is at least the head's threshold (the median over 8 windows of
text), re-ranked by the log-sum-exp token score plus the prior, top 4 read. It is not the tree search and not the kernels. Its
13-task means are within 0.5-1.3 of the FS-B launcher on the same weights.

13 tasks, n = 100, same prompts in every column of a row; differences are against the research-operator FS-B column:

| Weights | Length | FS-B launcher | FS-B selection, research operator | + rule, replacing | + rule, adding 3 cells |
|---|---|---|---|---|---|
| released FreeSolo-743M | 8k | 31.71 | 30.91 | 33.86 (+2.95) | 32.07 (+1.16) |
| released FreeSolo-743M | 16k | 27.36 | 26.91 | 32.04 (+5.13) | 29.32 (+2.41) |
| recall 42/43 | 8k | 36.64 | 37.90 | 40.97 (+3.07) | 39.22 (+1.32) |
| recall 42/43 | 16k | 33.52 | 34.40 | 37.65 (+3.25) | 36.44 (+2.04) |

On the released weights at 16k, 121 prompts improve and 45 get worse with the rule replacing; adding, 73 and 39.

| Weights, length | | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| released, 16k | FS-B selection | 97 | 94 | 60 | 26 | 2 | 0 | 24.5 | 17.5 | 0.2 | 4.3 | 4.33 | 10 | 10 |
| released, 16k | + rule, replacing | 99 | 96 | 80 | 52 | 2 | 9 | 25.25 | 19.25 | 0 | 4.3 | 4.67 | 12 | 13 |
| released, 16k | + rule, adding | 94 | 96 | 75 | 35 | 2 | 3 | 26.25 | 19 | 0 | 3.3 | 4.67 | 13 | 10 |
| recall 42/43, 8k | FS-B selection | 100 | 98 | 94 | 60 | 3 | 0 | 45 | 44 | 1.2 | 12.2 | 4.33 | 14 | 17 |
| recall 42/43, 8k | + rule, replacing | 100 | 98 | 96 | 55 | 23 | 30 | 36.25 | 33.25 | 0.2 | 10.6 | 10.33 | 22 | 18 |
| recall 42/43, 8k | + rule, adding | 100 | 98 | 96 | 54 | 13 | 18 | 45.25 | 38.25 | 0.2 | 8.2 | 7 | 15 | 17 |

- On the released weights the gain is S-NIAH-3, MK-1 and MK-3, with nothing lost elsewhere.
- On the recall-trained weights the rule also moves MK-2, and it costs multi-query and multi-value when it replaces cells; adding
  costs less there and gains less on the multi-key tasks.
- A third form, where the offered cells only join the candidates of FS-B's token rerank and the rerank decides, loses most of the gain:
  13-task mean at 8k 31.39 on the released weights (30.91 without the rule, 33.86 replacing) and 38.81 on the recall weights (37.90, 40.97).
  The reading position's own score does not prefer the carried cell, as in the diagnosis.

**LongBench-E under this selection** (10 tasks, first 100 examples, paired against the FS-B selection alone, 95% intervals):

| Weights | replacing | adding 3 cells | candidates only |
|---|---|---|---|
| released FreeSolo-743M | -0.40 [-1.35, +0.56] | -0.60 [-1.31, +0.10] | -0.18 [-0.47, +0.10] |
| recall 42/43 | -0.93 [-2.18, +0.29] | -0.00 [-0.84, +0.87] | not run |

No mean interval excludes zero. Replacing moves single tasks on the recall weights: TREC -11.0, MFQA -1.5, and up on
PassageRetrieval +4.7 and LCC +3.4 (each interval excludes zero); on the released weights its largest change is TREC -4.0, inside noise.
Adding changes no task reliably on either set of weights.

## 3c. In the real FS-B path, under the repository launcher

`fsb_path/` holds an implementation inside the FS-B inference code: `fsb_carry.py` (a new module for `src/fsattn/`, plain PyTorch, no
new kernels), `hooks.patch` (48 added lines in `fsb_prefill.py`, `fsb_tree.py`, `decode_graph.py`, `kv_cache.py`, `eval_ruler.py`; against
`zekun/iclr-rebuttal-20261107` at `1263ffc`) and `test_fsb_carry.py`. Options: `--fsb_carry_rule <rule json> --fsb_carry_mode replace|add`.
Without them nothing changes.

Released FreeSolo-743M, `scripts/eval_ruler_fsb.sh`, our tau, 13 tasks, n = 100, same prompts; 95% paired bootstrap intervals:

| Length | decode | rule off | replacing | adding |
|---|---|---|---|---|
| 8k | eager | 31.71 | 33.98 (+2.27 [+0.96, +3.64]) | 33.02 (+1.31 [+0.06, +2.58]) |
| 16k | eager | 27.36 | 30.75 (+3.38 [+2.18, +4.58]) | 29.34 (+1.98 [+0.76, +3.20]) |
| 8k | captured graph (launcher default) | 30.68 | 34.07 | 32.81 |
| 16k | captured graph (launcher default) | 27.74 | 31.44 | 29.57 |

| | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8k off | 93 | 94 | 79 | 31 | 0 | 0 | 29.0 | 25.2 | 0.4 | 19.2 | 8.3 | 14 | 19 |
| 8k replacing | 95 | 98 | 85 | 45 | 1 | 9 | 27.2 | 24.8 | 0.0 | 11.4 | 10.3 | 18 | 17 |
| 8k adding | 91 | 98 | 86 | 40 | 1 | 3 | 26.8 | 24.8 | 0.4 | 15.7 | 9.7 | 17 | 16 |
| 16k off | 85 | 91 | 78 | 21 | 2 | 0 | 23.8 | 19.8 | 0.2 | 3.7 | 6.3 | 13 | 12 |
| 16k replacing | 92 | 93 | 80 | 47 | 2 | 3 | 26.2 | 22.2 | 0.0 | 2.9 | 6.3 | 13 | 12 |
| 16k adding | 84 | 93 | 80 | 39 | 1 | 1 | 25.8 | 20.2 | 0.2 | 2.9 | 7.3 | 12 | 15 |

- The gain is MK-1 (+14 / +26), S-NIAH-3 at 8k and MK-3. The cost is CWE at 8k: 19.2 -> 11.4 replacing, 15.7 adding.
- With the options off the generated tokens are identical to the unmodified branch on 10 of 10 prompts (graph off and on), and the
  rule-off scores equal our earlier launcher run on every task.
- Causality of the prefill: replacing the prompt after position t changes no hidden state before t (12 pairs, 8k and 16k). Decode was
  not tested this way.
- Against the research operator of 3b the offered cell is identical at 89-98% of positions, by layer. Fed the same queries and keys in
  fp32 the two agree at every position, so the difference is the real beam and tau against the emulation, and bf16 scoring.

Speed, one L40S, batch 1, 64 new tokens after a single-needle prompt, warm:

| | 8k off | 8k replacing | 8k adding | 16k off | 16k replacing | 16k adding |
|---|---|---|---|---|---|---|
| prefill, tokens/s | 14.8k | 13.5k | 13.5k | 22.5k | 20.0k | 19.5k |
| decode, captured graph, tokens/s | 142.7 | 120.0 | 108.8 | 141.7 | 118.8 | 107.8 |

That is 9-13% slower prefill and 16-24% slower decode, for an implementation written for correctness. The decode step leaves the fused
`decode_read_fused` kernel to edit the cell list, which costs nothing measurable by itself (142.8 tokens/s); the time is in the origin
heads' scoring in PyTorch.

Limits of this implementation: batch size 1; the native shortlist of 64 is computed exactly, which is linear in the number of cells,
and the prefill uses a matrix product that is quadratic in prompt length up to 32k, so both need a sparse form before 64k-256k;
only the released weights were run; no LongBench or multi-fact options; `GraphedPrefiller`, the per-layer decode graph and
`fsb_tree=rebuild` are untested.

Two things we noticed in the branch while doing this: with the captured decode graph the unmodified tree's tokens differ from eager decode on
3 of 10 prompts (13-task mean 30.68 against 31.71 at 8k, 27.74 against 27.36 at 16k), though a comment in `eval_ruler.py` says replay is
bit-identical; and the fused decode readout accepts at most 4 cells at head_dim 96, so a 7-cell read falls back to an eager path at about
12 tokens/s unless it gets its own readout, which is why `fsb_carry.py` contains one.

## 3d. Real path, second round: FreeSolo-B-743M, recall-trained weights, 32k to 128k, LongBench-E

Same implementation as 3c with a faster decode step (below). Rule file for the released FreeSolo-B-743M: `rules/rule_FreeSolo-B-743M.json`,
made by the same RULER-free calibration (origin heads 8.11, 13.9, 9.10, 7.15, 10.5, 10.15, 8.2, 13.14; agree 6; habit 0.1).
`scripts/eval_ruler_fsb.sh`, 13 tasks, n = 100 (n = 50 at 128k), eager decode, same prompts; difference to rule off with a 95% paired
bootstrap interval.

| Weights | Length | rule off | replacing | adding |
|---|---|---|---|---|
| released FreeSolo-B-743M | 8k | 31.99 | 34.52 (+2.53 [+1.31, +3.81]) | 34.56 (+2.57 [+1.43, +3.77]) |
| | 16k | 30.72 | 33.24 (+2.51 [+1.39, +3.67]) | 31.83 (+1.11 [+0.06, +2.19]) |
| | 32k | 27.61 | 31.70 (+4.09 [+2.90, +5.34]) | 30.63 (+3.02 [+1.90, +4.16]) |
| | 64k | 24.44 | 28.98 (+4.55 [+3.23, +5.85]) | 28.42 (+3.98 [+2.64, +5.25]) |
| | 128k | 20.33 | 22.54 (+2.21 [+0.62, +3.79]) | 22.72 (+2.39 [+0.91, +3.93]) |
| released FreeSolo-743M | 32k | 25.45 | 28.58 (+3.13 [+1.85, +4.47]) | 27.47 (+2.02 [+0.72, +3.30]) |
| | 64k | 20.15 | 25.71 (+5.56 [+4.22, +6.97]) | 24.76 (+4.61 [+3.37, +5.90]) |
| | 128k | 16.04 | 21.89 (+5.84 [+3.86, +7.88]) | +5.35 [+3.40, +7.31] on 12 tasks |
| recall-trained (`zb_synthsep`) | 8k | 36.01 | 39.20 (+3.20 [+1.74, +4.69]) | 37.19 (+1.18 [+0.01, +2.40]) |
| | 16k | 33.90 | 38.12 (+4.22 [+2.72, +5.74]) | 35.76 (+1.86 [+0.51, +3.14]) |

- The rule-off rows for FreeSolo-B-743M equal the reference runs (31.99 / 30.72 / 27.61). With the captured decode graph the same
  comparison gives 32.22 -> 34.88 / 34.13 at 8k and 30.39 -> 33.02 / 32.19 at 16k for FreeSolo-B-743M, and 36.64 -> 39.53 / 37.55 and
  33.52 -> 38.36 / 36.46 for the recall-trained weights.
- For reference, the paper's SWAN-GPT 743M row is 32.0 / 30.5 / 28.59 / 26.88 at 8k / 16k / 32k / 64k; FreeSolo-B-743M with replacing
  is 34.52 / 33.24 / 31.70 / 28.98. We have not run SWAN-GPT on these prompts ourselves.
- The gain on FreeSolo-B-743M is mostly MK-1 (29 -> 57 at 8k, 33 -> 62 at 16k). On the recall-trained weights MK-2 goes 4 -> 26
  and MK-3 1 -> 21 at 8k, and multi-query and multi-value fall by 4 to 12.
- No code change was needed for 64k and 128k; peak memory with the rule is 17.7 GiB at 64k and 34.3 GiB at 128k (16.5 / 28.8 without).

**LongBench-E, 13 tasks, full sets, FreeSolo-B-743M** (`fsb_path/eval_longbench13_carry.py`; rule off reproduces our stored run on
3668 of 3668 generations):

| | Qasper | MFQA | Hotpot | 2Wiki | GovRep | MNews | SAMSum | TREC | Trivia | PCount | PRetr | LCC | Repo | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule off | 6.57 | 14.64 | 7.37 | 8.40 | 13.87 | 13.12 | 14.52 | 22.50 | 22.36 | 2.42 | 6.32 | 20.45 | 24.95 | 13.65 |
| replacing | 6.17 | 14.12 | 6.78 | 6.89 | 15.22 | 13.63 | 15.51 | 17.67 | 20.58 | 2.84 | 5.98 | 20.80 | 24.20 | 13.11 |
| adding | 6.43 | 14.21 | 6.45 | 7.69 | 14.95 | 13.39 | 14.87 | 20.00 | 21.10 | 2.45 | 6.30 | 20.16 | 23.98 | 13.23 |

Replacing is -0.55 [-1.02, -0.08] and adding -0.42 [-0.79, -0.04] on the 13-task mean: a small loss that the interval separates
from zero, mostly TREC (-4.8 replacing) and 2WikiMQA (-1.5), with GovReport up by 1.1 to 1.3. So on FS-B the rule is a RULER gain with a
measurable LongBench cost, in both forms.

**Decode causality.** 18 prompt pairs at 8k that agree up to a cut inside a teacher-forced decode of 192 tokens: the largest logit
difference before the cut is 0.0 in 18 of 18 pairs for off, replacing and adding, eager and captured graph, with offers active before
the cut in every rule-on pair. At 16k only two pairs were run, in a region without offers.

**Speed** (released FreeSolo-743M, one L40S, batch 1, median decode step, captured graph):

| | off | replacing | adding |
|---|---|---|---|
| 8k, tokens/s | 142.7 | 128.4 (was 120.0) | 115.4 (was 108.8) |
| 16k, tokens/s | 141.7 | 126.9 | 114.5 |

The origin layers now only store their heads' queries, and one batched pass at the last origin layer computes all hits and the next
position's offers; the generated tokens are identical to the first version on 1300 of 1300 examples in each of four full 8k runs.
Prefill is unchanged (10-16% slower than off). Batch size above 1 is still missing and is not a small change: every state table
needs a batch dimension.

One more observation on the unmodified evaluator: when a LongBench task is split into shards, some rule-off generations differ from
the unsharded run (4 of the first 6 of multi_news), so the output for a prompt depends on what the process handled before it; and with
`fs_fused_attn=0` the graph capture fails for every generation and decode runs on the eager fallback.

## 3e. Real path at 341M (partial)

Same code, no change needed for the smaller model. Rule files from the same calibration: `rules/rule_FreeSolo-B-341M.json` and
`rules/rule_FreeSolo-341M.json` (origin heads 9.14, 9.5, 9.4, 11.12, 5.15, 7.4, 3.3, 10.13; agree 5). The 743M head list scores near
zero at 341M, so the heads have to be found per checkpoint. `scripts/eval_ruler_fsb.sh`, n = 100, same prompts; complete rows only
unless marked:

| Weights | Length, decode | tasks | rule off | replacing | adding |
|---|---|---|---|---|---|
| released FreeSolo-B-341M | 8k, captured graph | 13 | 26.94 | 31.87 (+4.93 [+3.73, +6.22]) | 29.85 (+2.91 [+2.00, +3.82]) |
| | 16k, eager | 13 | 19.75 | 26.34 (+6.59 [+5.32, +7.88]) | 22.71 (+2.95 [+1.96, +3.92]) |
| | 16k, captured graph | 13 | 20.28 | 26.88 (+6.59 [+5.28, +7.89]) | 22.78 (+2.49 [+1.48, +3.56]) |
| | 32k, eager | 10 so far | | +7.61 [+6.11, +9.08] | +4.29 [+3.03, +5.62] |
| | 64k, eager | 10 so far | | +1.59 [+0.74, +2.47] | incomplete |
| released FreeSolo-341M | 16k, eager | 13 | 17.60 | 20.85 (+3.25 [+2.28, +4.27]) | 19.41 (+1.81 [+1.12, +2.52]) |

At 16k on FreeSolo-B-341M the gain is S-NIAH-2 62 -> 81, S-NIAH-3 24 -> 48, MK-1 20 -> 50 and multi-query 11.0 -> 20.0. At 64k the
341M model is near its floor with or without the rule (S-NIAH-2 11, MK-1 6 without it) and the gain is small. The rule-off 8k score
is 26.94 where an earlier launcher run of ours on the main branch gave 27.58 (paper 26.6); with the options off this tree equals the
unmodified rebuttal branch on 15 of 15 prompts, so the difference is not the rule's, but its cause is not established. Eager 8k, 32k to
128k, FreeSolo-341M at the other lengths and LongBench-E at 341M were still running when this was written. No checkpoint above 743M
is released, so the rule has not been tried at 1.3B; a FreeSolo 1.3B is being trained from scratch for that.

## 4. Control: is it only more reading?

"+3 own cells" gives every head of layers 10-23 its top 7 cells by its own score instead of 4, at every position; the rule offers cells
only where the origin heads agree. 13-task mean, n = 100:

| Weights | Length | native | native, +3 own cells | rule, replacing (no extra cells) |
|---|---|---|---|---|
| released FreeSolo-743M | 8k | 28.54 | 28.84 | 33.47 |
| recall 42/43 | 8k | 35.74 | 37.28 | 40.42 |
| recall 42/43 | 16k | 32.89 | 34.34 | 38.60 |

Per task on the released weights at 8k:

| | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | CWE | FWE | QA1 | QA2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 94 | 92 | 50 | 33 | 1 | 1 | 24.0 | 22.2 | 0.6 | 14.2 | 11.0 | 13 | 15 |
| native, +3 own cells | 95 | 93 | 54 | 33 | 1 | 1 | 25.0 | 24.5 | 0.8 | 12.6 | 9.0 | 13 | 13 |
| rule, no extra cells | 97 | 95 | 75 | 50 | 1 | 11 | 25.2 | 22.5 | 0.2 | 12.8 | 11.3 | 18 | 16 |

The control and the rule come from different batches of runs; the native score was 28.49 in the rule's batch and 28.54 in the
control's. On the recall weights the extra cells help multi-query and multi-value, which the rule hurts. The released weights at
16k are 8 of 13 tasks done.

## 5. Held-out check: LongBench-E

Recall 42/43 weights, first 100 examples of 10 tasks, prompts, truncation and scorers of
`recall_cpt/longbench13/eval_longbench13.py`, paired by example, 95% bootstrap intervals over documents. GovReport, MultiNews and
PassageCount were not run. These scores come from our operator and are not comparable with `recall_cpt` section 4.8.

| Task | native | replacing: difference | adding: difference |
|---|---|---|---|
| TREC | 31.00 | -11.50 [-20.00, -3.50] | -3.00 [-11.00, +5.00] |
| TriviaQA | 19.10 | -5.02 [-9.95, -0.65] | -1.73 [-5.65, +1.85] |
| SAMSum | 16.25 | -2.60 [-5.35, -0.18] | +0.39 [-1.33, +2.14] |
| HotpotQA | 6.84 | -0.10 [-1.81, +1.56] | -1.01 [-2.14, -0.02] |
| 2WikiMQA | 8.52 | +0.70 [-1.21, +2.59] | +0.89 [-0.36, +2.28] |
| Qasper | 6.29 | -0.03 [-1.61, +1.80] | +1.34 [-0.14, +3.08] |
| MFQA | 11.34 | +0.54 [-0.84, +2.03] | +1.10 [-0.30, +2.53] |
| PassageRetrieval | 8.27 | +0.34 [-2.90, +3.09] | -0.07 [-1.61, +1.38] |
| LCC | 17.97 | +0.64 [-1.90, +3.45] | -0.14 [-2.27, +2.12] |
| RepoBench-P | 22.53 | +0.74 [-1.45, +3.04] | +0.61 [-1.27, +2.58] |
| **mean of 10** | | **-1.63 [-2.84, -0.45]** | **-0.16 [-1.25, +0.93]** |

The adding form was chosen after seeing results on these examples, so we fixed a confirmation before running it: the same method on
other weights and on examples not used before, counted as "no material cost" only if the pooled 95% interval of the 10-task mean
lies above -1.0.

| Fresh set | adding - native, mean of 10 tasks |
|---|---|
| recall 52/53, examples 0-99 | -0.01 [-0.97, +0.95] |
| recall at loss weight 3, 42/43, examples 0-99 | +0.27 [-0.54, +1.10] |
| recall 42/43, examples 100-199 | +0.20 [-0.59, +0.98] |
| **pooled** | **+0.16 [-0.39, +0.75]** |

It passes. Per task, pooled: MFQA +0.88 [+0.04, +1.82] is the only interval that excludes zero; TREC is -0.33 [-4.38, +3.73] and
SAMSum -0.51 [-1.61, +0.60]. The first two sets reuse example positions on which the form was chosen, on other weights; only the
third has examples never looked at. The RULER half of this confirmation is the adding-form table in section 3.

## 6. Training the mechanism

**First arm** (`zc_carry_sl64`): the FS-B recipe's two stages, seeds 42/43, 20% `synth_mix_ck` data, replacing, with one learned
accept gate per head starting at exactly 0. Scored with 4 cells per head:

| Same weights | 8k | 16k |
|---|---|---|
| gates forced closed | 37.12 | 34.25 |
| gates as learned | 38.31 | 36.79 |
| gates forced open | 41.00 | 38.07 |
| weights trained on the same data without the mechanism (`zc_mixck`), native | 37.54 | 34.75 |
| those weights with the untrained rule | 42.13 | 36.27 |

The gates opened to 0.16 on average over layers 10-23, 13 of 224 heads above 0.5. Multi-value still falls from 46.0 to 34.5 and
multi-query from 47.5 to 38.8 at 8k. The untrained rule on weights that saw the same data without the mechanism does as well as the trained
arm with its gates forced open (42.1 / 36.3 against 41.0 / 38.1), so training has not added anything measurable. On LongBench the
trained arm with learned gates is +0.16 [-0.70, +1.03] against those weights (10 tasks, n = 100). Scored with 16 cells per head, as in
training, the learned gates do nothing on MK-2 / MK-3 (5 / 2 against 3 / 0 closed). Two design faults may contribute: it trained with `--cell_topk 16` and is scored with 4, and the learned
emission weights drifted until three heads could trigger an offer instead of five. One seed pair.

**Second design** (`zd_content`): both faults fixed (cells added, 4 cells per head in training, fixed emission weights), and the gate is per
head and position, seeing how the offered cell's best token score compares with the head's own best (`carry_content`). Seeds 42/43:

| | 8k | 16k |
|---|---|---|
| trained with the gate, gates forced closed | 38.61 | 34.29 |
| trained with the gate, gates as learned | 39.36 | 34.78 |
| trained with the gate, gates forced open | 39.14 | 35.02 |
| trained on the same data without the mechanism (`zd_ctrl4`), native | 39.00 | 34.50 |
| those weights with the untrained rule, adding | 40.01 | 34.88 |

Again the learned gate is no better than the untrained rule, and it does not avoid the cost: multi-query 50.5 -> 44.5 and multi-value
47.0 -> 41.5 at 8k with the learned gates. We have stopped training gates. On these stronger weights the untrained rule itself adds only
+1.0 / +0.4: training at 4 cells raises multi-query and multi-value (50.8 / 48.2 at 8k, against 47.0 / 44.0 when trained at 16), and the
rule takes most of that back while it adds MK-2, MK-3 and S-NIAH-3.

**Third attempt: train with the rule always on** (no gate; `ze_on_*`). Same recipe and data as `zd_ctrl4`, with the rule applied to every
upper-layer head throughout training: cells added, cells replaced, and a two-slot version that carries the two strongest cells with one
follower each (`carry_slots`). 13 tasks, n = 100, scored with the rule each was trained with:

| | 8k | 16k | MQ (8k) | MV (8k) |
|---|---|---|---|---|
| `zd_ctrl4`, native | 39.00 | 34.50 | 48.2 | 50.8 |
| `zd_ctrl4` with the untrained rule, adding | 40.01 | 34.88 | 41.8 | 47.8 |
| trained with the rule on, adding | 39.89 | 36.31 | 40.5 | 44.5 |
| trained with the rule on, replacing | 37.82 | 34.31 | 34.5 | 35.5 |
| `zd_ctrl4` with the untrained rule, two slots | 39.73 | 35.14 | 45.0 | 42.2 |
| trained with the rule on, two slots | 41.17 | 34.79 | 41.8 | 45.8 |

We had set the mark at one point above the untrained rule at both lengths with multi-query and multi-value within 3 of the native control;
no arm reaches it. Continued pretraining with the mechanism present does not teach these weights to use it better than they do untrained,
and the multi-query / multi-value cost stays. Against its own untrained form the two-slot arm is +1.44 at 8k and -0.35 at 16k, so it misses the mark as well; untrained, two slots are no better than one (39.73 / 35.14 against 40.01 / 34.88; a rerun of the one-slot row on other hardware gave 40.13 / 35.06). What remains untested is training
from scratch with the mechanism present.

`test_gate.py` passes for the content gate on FreeSolo-743M: with closed gates the logits equal the default research operator's exactly, changing
tokens after a position does not change logits before it, and gate and slope receive gradients.

## 7. Files and how to run

| Path | What |
|---|---|
| `research_lr.py` | the operator: the FS long-range branch in PyTorch with switchable options; only the `carry*` and `origin*` options matter here, the others are earlier experiments |
| `gen_rlr.py` | RULER and LongBench generation through that operator, with the repository's scorer |
| `train_carried.py` | `train_dist.py` with the operator patched in (`RLR_OPTS`) and synthetic data (`SYNTH_P`, `SYNTH_MODULE`) |
| `strip_gates.py` | copies a trained checkpoint without the gate parameters, which the repository's loader rejects |
| `fsb_path/` | the implementation in the FS-B inference path: module, patch against the rebuttal branch, tests, and the LongBench evaluator with the two options (sections 3c, 3d) |
| `test_gate.py` | exactness, causality and gradient checks; needs one GPU |
| `confirm_longbench.py` | the pooled statistic of the LongBench confirmation in section 5 |
| `rules/` | origin heads and constants per checkpoint, with the calibration grid |
| `results/ruler_carried.csv`, `results/longbench_carried.csv` | per-task numbers of sections 3 to 6 (research operator) |
| `results/ruler_fsb_path_341m.csv` | per-task numbers of section 3e (rows with fewer than 13 tasks are incomplete) |
| `results/ruler_fsb_path_round2.csv`, `results/ruler_trained_rule_on.csv` | per-task numbers of section 3d and of the third training attempt in section 6 |

```bash
cd $REPO; D=experiments/carried_selection; export PYTHONPATH=$REPO:$REPO/$D
# the rule on released weights, replacing; set "carry_replace":false to add cells, OPTS='{}' without --rule_json for native
OPTS='{"carry":1,"origin_selector":"maxsim","origin_shortlist":64,"carry_accept":1.0}'
python $D/gen_rlr.py --ckpt_dir $CKPT --config_json $CKPT/config.json --ruler $RULER_DATA --probes $REPO/$D \
  --opts "$OPTS" --rule_json $REPO/$D/rules/rule_rel743.json --lengths 8192 --limit 100 --name rule --out rule_8k.json
# FS-B's selection rule: add "selector":"fsb" to OPTS and pass --fsb_tau_text TOKENS_U16.bin
# read-budget control
#   --opts '{"topk":7,"topk_layers":[10,11,12,13,14,15,16,17,18,19,20,21,22,23]}'
```

For training, use `train_carried.py` in place of `train_cpt_synth.py` with the arguments of `recall_cpt/scripts/cpt_fsb_743m.sh`, plus
`RLR_OPTS` (or `RLR_SKIP=1` for the unmodified kernels). The operator trains roughly 3 times slower than the kernels, by estimate.
To score a trained arm: `strip_gates.py CKPT OUT`, then `gen_rlr.py --ckpt_dir OUT --carry_from CKPT/model.safetensors`.
These files ran from our own directory layout; the commands here have not been rerun from this folder.

The operator is close to the kernels but not bit-exact: on five inputs the largest logit difference is 1.9-4.4 and the top token
agrees at 95-99% of positions. Its generation cache gave the same greedy output as the uncached path on 18-19 of 20 prompts.

## 8. Missing, and questions

Missing, in the order we would do it:

1. The FS-B path version (3c, 3d): batches, the origin heads' scoring in a kernel, and the LongBench cost (TREC, 2WikiMQA). FS-B's token rerank could supply the hits with almost no new scoring,
   but its score is `lse_pos`, not our best-token score, and that pairing has not been measured.
2. The cost on multi-query and multi-value, which grows as the weights get better at those tasks (section 6). Two learned gates
   did not solve it.
3. The read-budget control at 16k on the released weights (8 of 13 tasks done).
5. Kernel versions and real latency. FS needs one extra rerank call for 8 heads. FS-L also needs somewhere to keep an offered
   cell that the receiving head has already evicted.
6. The rest of 341M through the real path (3e, running); 2k and 4k; 1.3B (no released checkpoint; one is being trained).

**Prior art.** 27 papers were checked from extracted text; of the nearest, LessIsMore has had a second reading and HySparse, SnapKV and LServe
still need one. We did not find this combination, but the parts exist: one selection shared by all heads at one position
(LessIsMore, 2508.07101), selections passed between layers (HySparse, 2602.03560; Kascade, 2512.16391), and a head's own selection
kept across positions (SnapKV, 2404.14469; LServe, 2502.14866; FlexiCache, 2511.00868; LouisKV, 2510.11292). Coarse Semantic Blocks
(2611.04313) reports that sharing one selection across 64 neighbouring queries lowers MK-3 from 92.7 to 26, so naive carrying
hurts. We make no novelty claim.

Questions:

1. Given 3b, would you want this as an option of FS-B, and in which form (replacing or adding)?
2. Would you accept a fixed list of origin heads per checkpoint in the released model, or must they be learned?
3. Where in the FS-B decode step would you put a small buffer shared across layers?
