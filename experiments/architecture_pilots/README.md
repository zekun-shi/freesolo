# Architecture pilots at 743M and from scratch: what worked, what did not, what is still running

Status board for the architecture ideas tried after the recipe work (`../recall_cpt/README.md`) and around carried selection
(`../carried_selection/README.md`). Negative results are listed with their numbers so that nobody repeats them by accident.
All RULER numbers are 13-task means, n = 100, greedy, same prompts within a comparison; intervals are 95% paired bootstrap.
Last updated 27 December 2026.

The bar we use: an idea that stays at FreeSolo's inference cost counts if it is better or equal; an idea that costs more (dense reads)
counts only if it beats the dense state of the art, i.e. SWAN-GPT (paper, 743M: 45.7 / 37.2 / 32.0 / 30.5 / 28.59 at 2k / 4k / 8k / 16k / 32k).

## 1. Status board

| Idea | Cost class | Outcome | Where |
|---|---|---|---|
| Carried selection, untrained, real FS-B path | FS-B + about 10% decode time | **Works on RULER**: FreeSolo-B-743M +2.5 / +2.5 / +4.1 / +4.6 at 8k / 16k / 32k / 64k; LongBench-E -0.55 [-1.02, -0.08] | `../carried_selection`, 3c, 3d |
| Carried selection at 341M, real FS-B path | same | **Works on RULER**: FreeSolo-B-341M +4.9 at 8k, +6.6 at 16k; FreeSolo-341M +3.3 at 16k; other lengths and LongBench running | `../carried_selection`, 3e |
| FreeSolo 1.3B from scratch (12.5B tokens), then the rule on it | FS | training | section 4 |
| Learned accept gate per head | same | no gain over the untrained rule | `../carried_selection`, 6 |
| Content-dependent gate | same | no gain over the untrained rule | `../carried_selection`, 6 |
| Continued pretraining with the rule always on (adding, replacing, two slots) | same | no gain over the untrained rule; multi-query / multi-value cost stays | `../carried_selection`, 6 |
| Candidate form (offered cell competes in the rerank) | same | weaker than replacing or adding | `../carried_selection`, 3b |
| Dense long-range read in layers 7-13, continued pretraining | quadratic | **fails**: below SWAN-GPT at 8k, and collapses beyond the training length | section 2 |
| Cells of other documents as distractors in training | FreeSolo | **does not help**: under FS-B's selection +0.8 / -0.7 (pair 1) and -2.4 / -3.4 (pair 2) at 16k / 32k; plain reader about +1 at one length per pair | section 3 |
| From scratch at 150M / 341M: shared working set, router heads, dense band, dense-then-top-4, SWAN-GPT on the same ladder | mixed | queued, no result yet | section 4 |
| SWAN-GPT 743M trained by us (32B tokens) | quadratic baseline | trained, but 3-4 points below the paper's row at 8k-32k: **not a validated baseline** | section 4b |

Not moved by anything above: variable tracking, CWE at 16k, and MK-2 / MK-3 on weights that were not trained on recall data.

## 2. Dense long-range read in a band of layers (quadratic cost)

Question: FS reads 4 cells per head. If the heads of layers 7-13, where the origin heads of carried selection sit, read every readable
token through the position-free branch instead, does a short continued pretraining beat SWAN-GPT? Recipe: FreeSolo-743M, the FS-B
continued-pretraining skeleton (2 x 800 steps, far-recall 9 / 9 then 9 / 49, seeds 42 / 43), natural text only, `--cell_topk 4`
outside the band; option `{"dense_read":true,"topk_layers":[7,...,13]}` of `../carried_selection/research_lr.py` (one masked softmax
over all readable tokens; numerically equal to the rebuttal branch's `--lr_dense_control` read when applied to all layers).

| Weights, reader | 2k (12 tasks) | 4k (12 tasks) | 8k | 16k | 32k |
|---|---|---|---|---|---|
| control (top-4 trained), top-4 reader | 42.10 | 37.63 | 29.87 | 27.69 | 25.99 |
| band-trained, band reader | 44.95 | 39.21 | 31.24 | 22.25 | 15.32 |
| band-trained, top-4 reader | 42.20 | 38.75 | 30.41 | 27.07 | - |
| control, band reader (no training for it) | 37.68 | 31.55 | 21.25 | 10.36 | - |
| SWAN-GPT 743M (paper) | 45.7 | 37.2 | 32.0 | 30.5 | 28.59 |

- Band reader against the control: +1.37 [-0.19, +2.86] at 8k, -5.43 [-6.99, -3.84] at 16k, -10.67 [-12.31, -9.07] at 32k. A dense
  position-free read trained at 4k does not extrapolate: its gain is inside two training lengths and it falls apart beyond.
- It is below SWAN-GPT at 2k and 8k and far below at 16k and 32k, so it fails the bar for a quadratic method.
- Dense training does not make a better sparse reader either: band-trained weights read with top-4 are +0.54 [-0.83, +1.95] at 8k and
  -0.62 [-2.04, +0.76] at 16k against the control, with a higher held-out loss (+0.016 nats).
- LongBench-E (10 tasks, n = 100): control 14.72, band reader 15.44, band-trained with top-4 15.12.
- Held-out loss (512 chunks of 4096): released weights 2.2979, control 2.3022, band reader 2.2984.
- The all-layer dense arm of the same pilot has not finished. One seed pair. The from-scratch version (section 4) is the remaining test.

## 3. Cells of other documents as distractors (FreeSolo cost)

Question: the selector is never punished for picking a plausible wrong cell, because within one 4k training document there are few.
Option `xbatch`: during training each head may also select cells of the other sequences in its micro-batch, under the same positional
rule as its own cells, so unrelated text competes for the 4 slots. Inference is unchanged. Same recipe as section 2, per-GPU batch 4.

Before training, the released weights pick foreign cells at chance (0.48 of reads at batch 2, 0.73 at batch 4; chance 0.50 / 0.75)
and lose only 0.002 / 0.006 nats, so the base selector does not separate its own document from unrelated text and is barely hurt by
that: the training signal on natural text is small.

First seed pair (42 / 43):

| Reader | Length | control | with foreign cells | difference |
|---|---|---|---|---|
| top-4 | 8k | 29.52 | 30.11 | +0.59 [-0.46, +1.71] |
| top-4 | 16k | 25.55 | 27.06 | +1.50 [+0.35, +2.62] |
| FS-B selection (emulated) | 16k | 28.27 | 29.09 | +0.82 [-0.21, +1.87] |
| FS-B selection (emulated) | 32k | 26.27 | 25.57 | -0.69 [-1.83, +0.46] |

Second seed pair (52 / 53):

| Reader | Length | control | with foreign cells | difference |
|---|---|---|---|---|
| top-4 | 8k | 28.64 | 29.91 | +1.27 [+0.24, +2.40] |
| top-4 | 16k | 25.84 | 25.87 | +0.03 [-1.06, +1.16] |
| FS-B selection (emulated) | 16k | 28.14 | 25.72 | -2.42 [-3.75, -1.08] |
| FS-B selection (emulated) | 32k | 28.04 | 24.61 | -3.43 [-4.67, -2.14] |

**Verdict: does not help.** The mark was +1.5 at 16k and 32k under FS-B's selection on both seed pairs. Under FS-B's selection the first
pair is inside noise and the second is significantly worse, almost all of it on the easiest task (S-NIAH-1 95 -> 63 at 16k and
97 -> 58 at 32k), so these weights and FS-B's token rerank disagree about a needle the plain reader still finds. For the plain top-4 reader the two pairs each show a gain of about one
point, but at different lengths (16k in one, 8k in the other), which is what seed noise around a small effect looks like. Held-out loss
is +0.002 nats against the control in both pairs, and training is twice as slow as the control at this batch layout. We are not
pursuing it; the from-scratch version in the idea list was never queued.

## 4. Running or queued, no numbers yet

- **From scratch, scaling-law launcher, canonical 100BT corpus, 150M and 341M**, trunk plus cooldowns at 3.75B and 7.5B tokens, each
  variant against an FS baseline trained the same way. Baselines are trained (held-out loss 150M: 2.865 / 2.867 at 3.75B, 2.710 / 2.711
  at 7.5B for seeds 42 / 43; 341M: 2.703 and 2.546); their RULER runs are queued. Variants queued: shared working set (carried selection
  with two slots, present from the first update), token-level scoring in 8 router heads only, dense read in the middle third of the
  layers, dense read in all layers, dense trunk with top-4 cooldowns, and SWAN-GPT on the same ladder as the dense reference.
- **FreeSolo 1.3B** (`1.3b_fs` of the scaling launcher, seed 42, 12.5B-token endpoint first): no checkpoint of that size is released, so
  this is the base for testing carried selection above 743M. RULER and the rule's evaluation run on the endpoint checkpoint.
- **SWAN-GPT 743M** through the rebuttal launcher (61,035 updates) on the canonical corpus with the batch plan of the 40BT geometry:
  finished, see section 4b.

## 4b. SWAN-GPT 743M trained by us: it does not reproduce the paper's row

Final validation loss 2.289. Repository RULER launcher, n = 100, the same prompt files as every FS-B run in `../carried_selection` 3d
(file hashes equal):

| | 2k (12 tasks) | 4k (12 tasks) | 8k | 16k | 32k |
|---|---|---|---|---|---|
| SWAN-GPT 743M, ours | 39.12 | 32.95 | 28.34 | 26.66 | 25.57 |
| SWAN-GPT 743M, paper | 45.7 | 37.2 | 32.0 | 30.5 | 28.59 |
| released FreeSolo-B-743M | | | 31.99 | 30.72 | 27.61 |
| FreeSolo-B-743M + carried selection, replacing | | | 34.52 | 33.24 | 31.70 |

Our copy is 3 to 4 points below the paper's at 8k to 32k (2k and 4k lack QA-2 here, so they are not comparable with the paper's 13-task
means). Known differences from the paper's run: the canonical 100BT corpus in place of the 40BT file (which we do not have and which is
not a prefix of it), 2 GPUs with the same batch plan, and a training that was interrupted and resumed 21 times. S-NIAH-3 is very low
(33 / 9 / 7 / 11 / 7). We have not found which of these explains the gap, so **this checkpoint is not a validated SWAN-GPT baseline**
and the paper's row stays the reference. For the record, against our copy on identical prompts: released FreeSolo-B-743M is
+3.64 [+1.92, +5.28] / +4.06 [+2.43, +5.65] / +2.04 [+0.40, +3.67] at 8k / 16k / 32k, and with carried selection (replacing)
+6.17 [+4.42, +7.87] / +6.57 [+4.90, +8.20] / +6.13 [+4.40, +7.80]. These differences overstate the margin over a properly reproduced
SWAN-GPT by about the size of the gap above.

## 5. Files

`results/ruler_swan743_ours.csv` has the per-task numbers of section 4b. `results/ruler_pilots_743m.csv` has the per-task numbers of sections 2 and 3 (arm and reader in the first column: `_own` is the reader
the arm was trained with, `_top4` the plain reader, `_fsb` the emulated FS-B selection, `p5_ctrl4_band` the control read with the band).
The operator with `dense_read` and `xbatch` is `../carried_selection/research_lr.py`; training goes through
`../carried_selection/train_carried.py` with `RLR_OPTS`.
