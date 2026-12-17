# Carried selection: handing a long-range hit from the heads that find it to the heads that need it

An experimental change to the FS long-range selection at 743M. It is written as a research operator in PyTorch, not in
the Triton kernels, so there are no timings and it cannot yet be scored by `scripts/eval_ruler_*.sh`. Background and
the diagnosis that led here: `experiments/recall_cpt/README.md`, section 5.1.

Status: work in progress, shared so that you can see it and object early. Section 8 lists what is missing.

## 1. Summary

- **Idea.** On RULER MK-2 / MK-3 about a dozen heads find the right cell while reading the question's key tokens, if
  cells are scored by their best-matching token; the heads that write the answer do not select it. The rule: when
  enough of 8 fixed "origin" heads name the same cell at a position, offer that cell and the two after it to all heads
  of the higher layers for the next 64 positions.
- **Frozen weights, no training.** 13-task RULER mean, native -> rule, same operator and generation limits: released
  FreeSolo-743M 28.5 -> 33.5 (8k) and 23.0 -> 31.1 (16k); gains of +3.5 to +8.4 on all five checkpoints tried
  (section 3). Offered cells replace native ones, so the number of cells read is unchanged.
- **It is not just reading more.** On the released weights at 8k, 3 extra cells per head chosen by the head's own score
  give S-NIAH-3 54, MK-1 33, MK-3 1 against 75, 50, 11 with the rule (native 50, 33, 1) (section 4).
- **Compared with FS-B the gain is smaller** than compared with FS, because FS-B's token rerank already fixes part of the
  same problem: +1.8 to +6.4 at 8k and +2.4 to +6.2 at 16k, across two different harnesses (section 3). On the released
  weights it is +1.8 and +3.7. We have not run the rule on top of FS-B. This is the comparison that matters most.
- **Held-out cost.** LongBench-E, 10 tasks, one checkpoint: replacing cells costs -1.63 [-2.84, -0.45]; adding the 3 cells
  instead shows -0.16 [-1.25, +0.93]. The RULER score of the adding form in this one-pass shape is not finished, so the
  RULER gains above and the clean LongBench result belong to two different variants.
- **Training it has not helped yet.** The first trained arm, with a learned accept gate per head, captures only part of the
  gain (37.1 -> 38.3 at 8k; 41.0 with its gates forced open). Three new runs are queued (section 6).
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
| one pass by layers, shortlist 64, adding 3 cells | not finished | not finished |

The block form is worse because the origin heads then read a stream that already contains offered cells. One 8k cell was
lost to a file-name error of ours and not rerun.

## 4. Control: is it only more reading?

Released FreeSolo-743M, 8k, n = 100. "+3 own cells" gives every head of layers 10-23 its top 7 cells instead of 4.

| | S1 | S2 | S3 | MK1 | MK2 | MK3 | MQ | MV | VT | QA1 | QA2 | mean of these 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native (same batch of runs) | 94 | 92 | 50 | 33 | 1 | 1 | 24.0 | 22.2 | 0.6 | 13 | 15 | 31.4 |
| native, +3 own cells | 95 | 93 | 54 | 33 | 1 | 1 | 25.0 | 24.5 | 0.8 | 13 | 13 | 32.1 |
| rule, no extra cells (earlier run) | 97 | 95 | 75 | 50 | 1 | 11 | 25.2 | 22.5 | 0.2 | 18 | 16 | 37.4 |

CWE and FWE of the second row, and all of 16k, are still running, and the rule is being rerun in the same batch. One checkpoint
and one length so far.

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

The adding form was chosen after seeing results on these same examples, so its row is a hypothesis, not a confirmation, and
its interval still allows a loss of 1.25. We fixed the confirmation in advance: other weights plus examples not used before,
and "no material cost" only if the pooled interval of the 10-task mean lies above -1.0. It has not been collected yet.

## 6. Training the mechanism

**First arm** (`zc_carry_sl64`): the FS-B recipe's two stages, seeds 42/43, 20% `synth_mix_ck` data, replacing, with one learned
accept gate per head starting at exactly 0. Scored with 4 cells per head:

| Same weights | 8k | 16k |
|---|---|---|
| gates forced closed | 37.12 | 34.25 |
| gates as learned | 38.31 | 36.79 |
| gates forced open | 41.00 | 11 of 13 tasks scored |

The gates opened to 0.16 on average over layers 10-23, 13 of 224 heads above 0.5. Multi-value still falls from 46.0 to 34.5 and
multi-query from 47.5 to 38.8 at 8k. The untrained rule on the arm that saw the same data without the mechanism (`zc_mixck`) does
about as well on MK-2 / MK-3 at 8k (34 / 21, against 32 / 33 with the trained gates forced open), so training has not added
anything measurable. Two design faults may contribute: it trained with `--cell_topk 16` and is scored with 4, and the learned
emission weights drifted until three heads could trigger an offer instead of five. One seed pair.

**Queued, no results:** three arms with both faults fixed (cells added, 4 cells in training, fixed emission weights):
(a) a gate per head and position that also sees how the offered cell's best token score compares with the head's own best,
from logits that are computed anyway (`carry_content`); (b) the gate per head only; (c) the same data with no mechanism. If (a)
does not beat the untrained rule we will drop the learned gate and keep the rule.

`test_gate.py` passes for (a) on FreeSolo-743M: with closed gates the logits equal the default research operator's exactly, changing
tokens after a position does not change logits before it, and gate and slope receive gradients.

## 7. Files and how to run

| Path | What |
|---|---|
| `research_lr.py` | the operator: the FS long-range branch in PyTorch with switchable options; only the `carry*` and `origin*` options matter here, the others are earlier experiments |
| `gen_rlr.py` | RULER and LongBench generation through that operator, with the repository's scorer |
| `train_carried.py` | `train_dist.py` with the operator patched in (`RLR_OPTS`) and synthetic data (`SYNTH_P`, `SYNTH_MODULE`) |
| `strip_gates.py` | copies a trained checkpoint without the gate parameters, which the repository's loader rejects |
| `test_gate.py` | exactness, causality and gradient checks; needs one GPU |
| `rules/` | origin heads and constants per checkpoint, with the calibration grid |
| `results/ruler_carried.csv`, `results/longbench_carried.csv` | every number above, per task |

```bash
cd $REPO; D=experiments/carried_selection; export PYTHONPATH=$REPO:$REPO/$D
# the rule on released weights, replacing; set "carry_replace":false to add cells, OPTS='{}' without --rule_json for native
OPTS='{"carry":1,"origin_selector":"maxsim","origin_shortlist":64,"carry_accept":1.0}'
python $D/gen_rlr.py --ckpt_dir $CKPT --config_json $CKPT/config.json --ruler $RULER_DATA --probes $REPO/$D \
  --opts "$OPTS" --rule_json $REPO/$D/rules/rule_rel743.json --lengths 8192 --limit 100 --name rule --out rule_8k.json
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

1. **The rule on top of FS-B**, against FS-B alone. FS-B's existing token rerank could supply the hits with almost no new
   scoring, but its score is `lse_pos`, not our best-token score, and that pairing has not been measured.
2. RULER for the adding form in one pass, then the fixed LongBench confirmation.
3. The rest of the read-budget control, and a second checkpoint for it.
4. The three queued training runs.
5. Kernel versions and real latency. FS needs one extra rerank call for 8 heads. FS-L also needs somewhere to keep an offered
   cell that the receiving head has already evicted.
6. 2k, 4k, 32k and longer; 341M and 1.3B.

**Prior art.** 27 papers were read closely with automated assistance, from extracted text, and we have not yet checked the
nearest ones by hand. We did not find this combination, but the parts exist: one selection shared by all heads at one position
(LessIsMore, 2508.07101), selections passed between layers (HySparse, 2602.03560; Kascade, 2512.16391), and a head's own selection
kept across positions (SnapKV, 2404.14469; LServe, 2502.14866; FlexiCache, 2511.00868; LouisKV, 2510.11292). Coarse Semantic Blocks
(2611.04313) reports that sharing one selection across 64 neighbouring queries lowers MK-3 from 92.7 to 26, so naive carrying
hurts. We make no novelty claim.

Questions:

1. Is the +1.8 / +3.7 over FS-B on the released weights enough to interest you, or does this only matter if it also adds to FS-B?
2. Would you accept a fixed list of origin heads per checkpoint in the released model, or must they be learned?
3. Where in the FS-B decode step would you put a small buffer shared across layers?
