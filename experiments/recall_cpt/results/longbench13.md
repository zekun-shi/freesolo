# LongBench-E, 13 English tasks (`longbench13/eval_longbench13.py`, held out)

743M, FS-B operator, full official `_e` test sets (qasper 224, multifieldqa_en 150, multi_news 294, the other ten 300 examples), inputs truncated in the middle to 32,768 tokens, greedy generation, no chat template. Score = 100 x mean over all examples of the task (not the official per-length buckets); `mean_13` is the unweighted mean of the 13 task scores, `mean_12` leaves out SAMSum. The evaluator is our extension of the repository's `eval_longbench.py` (which prepares and scores four of these tasks); the changes are listed in `longbench13/CHANGES.md`. For the four tasks of `longbench.md` (multifieldqa_en, hotpotqa, 2wikimqa, repobench-p) the with-document cells of all eight checkpoints and the without-document cells of the released checkpoint are the same result files as there; for the released checkpoint these four tasks were also rerun with the extended evaluator, which gave identical generated tokens and scores. The same numbers are in `longbench13.csv`.

**SAMSum caveat.** The official `pred.py` forbids a newline or EOS as the first generated token for SAMSum and the official scoring uses the first line of the prediction. The repository's generator has no first-token rule and we did not change generation. The checkpoints trained with synthetic recall data start the SAMSum answer with a newline in 190-248 of 300 examples (table below), so their SAMSum score is not what the official procedure would give; for the other checkpoints the scored string is the official one in all but at most 2 examples. Compare the synthetic-data arms on `mean_12`.

## Scores with the document

| run_id | arm | qasper | multifieldqa_en | hotpotqa | 2wikimqa | gov_report | multi_news | samsum | trec | triviaqa | passage_count | passage_retrieval_en | lcc | repobench-p | mean_13 | mean_12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (paper, Table 33) | FreeSolo-B-743M | 6.7 | 14.8 | 6.8 | 7.2 | 15.6 | 13.6 | 15.1 | 21.3 | 19.5 | 1.6 | 5.7 | 20.4 | 24.2 | 13.27 | 13.12 |
| FreeSolo-B-743M | released | 6.57 | 14.64 | 7.37 | 8.40 | 13.87 | 13.12 | 14.52 | 22.50 | 22.36 | 2.42 | 6.32 | 20.45 | 24.95 | 13.65 | 13.58 |
| zb_ctrl | FS-B recipe, control, seeds 42/43 | 6.28 | 13.75 | 7.11 | 8.10 | 14.61 | 13.69 | 15.23 | 18.83 | 21.92 | 1.50 | 6.26 | 16.12 | 21.93 | 12.72 | 12.51 |
| zb2_ctrl | FS-B recipe, control, seeds 52/53 | 6.63 | 14.77 | 6.29 | 7.83 | 14.55 | 11.98 | 16.66 | 26.17 | 21.26 | 0.85 | 4.93 | 15.61 | 21.32 | 12.99 | 12.68 |
| zb_synthdiv | +20% synth_recall, seeds 42/43 | 6.33 | 12.09 | 6.74 | 7.54 | 14.69 | 13.76 | 8.95 | 28.17 | 20.75 | 1.92 | 4.75 | 17.04 | 20.79 | 12.58 | 12.88 |
| zb2_synthdiv | +20% synth_recall, seeds 52/53 | 6.90 | 11.53 | 6.50 | 6.78 | 14.88 | 12.62 | 6.25 | 25.00 | 22.66 | 1.34 | 5.05 | 16.75 | 19.74 | 12.00 | 12.48 |
| zb_tlce | TLCE mask, seeds 42/43 | 6.76 | 12.94 | 7.19 | 7.26 | 20.15 | 15.98 | 14.14 | 13.00 | 17.70 | 4.02 | 2.58 | 17.30 | 19.94 | 12.23 | 12.07 |
| zb2_tlce | TLCE mask, seeds 52/53 | 6.41 | 12.66 | 6.00 | 7.80 | 19.40 | 15.32 | 15.96 | 16.67 | 18.58 | 3.80 | 4.69 | 14.79 | 18.42 | 12.35 | 12.04 |
| zb_synthconf | +20% synth_confusable, seeds 42/43 | 6.24 | 12.74 | 6.99 | 7.37 | 15.34 | 13.62 | 9.58 | 23.67 | 19.31 | 2.40 | 5.10 | 16.87 | 22.65 | 12.45 | 12.69 |

SAMSum, examples (of 300) whose first generated token is a newline or EOS / whose scored first line is empty: FreeSolo-B-743M 0 / 0; zb_ctrl 0 / 0; zb2_ctrl 0 / 0; zb_synthdiv 191 / 129; zb2_synthdiv 248 / 185; zb_tlce 0 / 0; zb2_tlce 2 / 0; zb_synthconf 190 / 132.

## Scores without the document (`--without-context`), released FreeSolo-B-743M

| run_id | qasper | multifieldqa_en | hotpotqa | 2wikimqa | gov_report | multi_news | samsum | trec | triviaqa | passage_count | passage_retrieval_en | lcc | repobench-p | mean_13 | mean_12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FreeSolo-B-743M | 3.89 | 12.80 | 5.00 | 7.90 | 4.29 | 8.52 | 13.19 | 0.67 | 21.09 | 4.89 | 6.48 | 17.31 | 24.60 | 10.05 | 9.79 |

The without-document cells of the four controls / +20% recall arms on the four tasks of the subset are in `longbench.md`.

## Differences, paired bootstrap

Difference in score (points). Per task, per-example differences (seed pairs averaged per example where two are pooled) are resampled 5000 times by document (examples sharing a document form one cluster); the means resample the tasks independently. 95% percentile intervals; `*` marks intervals that exclude 0. No correction for the number of tasks tested.

| comparison | qasper | multifieldqa_en | hotpotqa | 2wikimqa | gov_report | multi_news | samsum | trec | triviaqa | passage_count | passage_retrieval_en | lcc | repobench-p | mean_13 | mean_12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| +20% synth_recall (2 seed pairs) - control (2 seed pairs) | +0.16 [-0.44, +0.79] | -2.45 [-3.83, -1.12]* | -0.08 [-0.82, +0.70] | -0.81 [-1.80, +0.13] | +0.21 [-0.36, +0.78] | +0.35 [-0.29, +1.02] | -8.35 [-9.66, -7.03]* | +4.08 [+1.25, +7.08]* | +0.11 [-1.94, +2.09] | +0.46 [-0.13, +1.04] | -0.70 [-1.84, +0.33] | +1.03 [-0.17, +2.30] | -1.36 [-2.59, -0.22]* | -0.56 [-0.93, -0.22]* | +0.08 [-0.29, +0.45] |
| +20% synth_recall - control, seeds 42/43 | +0.05 [-0.69, +0.83] | -1.66 [-3.05, -0.29]* | -0.37 [-1.35, +0.65] | -0.56 [-1.88, +0.73] | +0.08 [-0.74, +0.92] | +0.07 [-0.75, +0.88] | -6.28 [-8.01, -4.56]* | +9.33 [+5.50, +13.50]* | -1.17 [-3.84, +1.54] | +0.43 [-0.45, +1.23] | -1.51 [-3.14, -0.04]* | +0.92 [-0.76, +2.59] | -1.14 [-2.88, +0.47] | -0.14 [-0.64, +0.36] | +0.37 [-0.16, +0.89] |
| +20% synth_recall - control, seeds 52/53 | +0.27 [-0.61, +1.23] | -3.23 [-5.09, -1.43]* | +0.21 [-0.83, +1.28] | -1.06 [-2.25, +0.08] | +0.33 [-0.50, +1.15] | +0.64 [-0.18, +1.49] | -10.41 [-12.10, -8.77]* | -1.17 [-5.33, +3.00] | +1.40 [-1.48, +4.29] | +0.50 [-0.11, +1.13] | +0.11 [-1.07, +1.29] | +1.14 [-0.52, +2.74] | -1.58 [-3.35, +0.09] | -0.99 [-1.48, -0.51]* | -0.20 [-0.73, +0.32] |
| TLCE (2 seed pairs) - control (2 seed pairs) | +0.13 [-0.51, +0.74] | -1.45 [-2.82, -0.13]* | -0.11 [-0.93, +0.78] | -0.44 [-1.68, +0.75] | +5.19 [+4.48, +5.92]* | +2.81 [+2.16, +3.48]* | -0.89 [-2.24, +0.47] | -7.67 [-11.67, -3.83]* | -3.45 [-5.77, -1.11]* | +2.74 [+1.83, +3.66]* | -1.96 [-3.55, -0.52]* | +0.18 [-1.22, +1.61] | -2.45 [-3.86, -1.05]* | -0.57 [-1.04, -0.11]* | -0.54 [-1.04, -0.05]* |
| TLCE - control, seeds 42/43 | +0.48 [-0.33, +1.31] | -0.81 [-2.46, +0.77] | +0.08 [-0.97, +1.20] | -0.84 [-2.31, +0.61] | +5.54 [+4.60, +6.45]* | +2.29 [+1.44, +3.16]* | -1.08 [-2.82, +0.58] | -5.83 [-10.83, -1.00]* | -4.22 [-7.04, -1.38]* | +2.52 [+1.43, +3.66]* | -3.68 [-5.75, -1.79]* | +1.18 [-0.59, +2.92] | -2.00 [-3.87, -0.11]* | -0.49 [-1.11, +0.14] | -0.44 [-1.09, +0.22] |
| TLCE - control, seeds 52/53 | -0.22 [-1.22, +0.79] | -2.10 [-3.75, -0.46]* | -0.29 [-1.39, +0.83] | -0.04 [-1.56, +1.46] | +4.85 [+3.84, +5.88]* | +3.34 [+2.49, +4.16]* | -0.70 [-2.54, +1.12] | -9.50 [-14.50, -4.83]* | -2.69 [-5.70, +0.34] | +2.95 [+1.89, +4.12]* | -0.24 [-1.88, +1.26] | -0.82 [-2.61, +0.95] | -2.90 [-4.85, -1.01]* | -0.64 [-1.21, -0.10]* | -0.64 [-1.23, -0.07]* |
| +20% synth_confusable - control, seeds 42/43 | -0.03 [-0.83, +0.77] | -1.01 [-2.38, +0.42] | -0.12 [-1.07, +0.85] | -0.73 [-1.97, +0.52] | +0.73 [-0.12, +1.57] | -0.06 [-0.86, +0.73] | -5.65 [-7.48, -3.80]* | +4.83 [+0.67, +9.17]* | -2.61 [-5.19, +0.00] | +0.91 [+0.06, +1.77]* | -1.16 [-2.75, +0.27] | +0.75 [-1.06, +2.57] | +0.72 [-1.00, +2.47] | -0.26 [-0.75, +0.23] | +0.19 [-0.33, +0.70] |
| +20% synth_confusable - +20% synth_recall, seeds 42/43 | -0.08 [-0.84, +0.61] | +0.65 [-0.69, +2.00] | +0.25 [-0.68, +1.17] | -0.17 [-1.43, +1.09] | +0.65 [-0.16, +1.46] | -0.13 [-0.85, +0.60] | +0.63 [-0.89, +2.13] | -4.50 [-8.50, -0.50]* | -1.44 [-3.95, +1.04] | +0.48 [-0.21, +1.23] | +0.36 [-0.94, +1.62] | -0.17 [-2.06, +1.72] | +1.86 [+0.34, +3.39]* | -0.12 [-0.57, +0.33] | -0.19 [-0.66, +0.30] |
| seed noise: control 52/53 - control 42/43 | +0.35 [-0.54, +1.25] | +1.02 [-0.48, +2.45] | -0.81 [-1.72, +0.10] | -0.27 [-1.45, +0.91] | -0.06 [-0.87, +0.77] | -1.71 [-2.45, -0.95]* | +1.44 [-0.21, +3.04] | +7.33 [+3.00, +11.83]* | -0.66 [-3.51, +2.21] | -0.65 [-1.44, +0.06] | -1.33 [-2.44, -0.16]* | -0.51 [-2.15, +1.18] | -0.61 [-2.46, +1.35] | +0.27 [-0.23, +0.79] | +0.17 [-0.35, +0.72] |
| control (2 seed pairs) - released FreeSolo-B-743M | -0.11 [-0.85, +0.61] | -0.38 [-1.59, +0.73] | -0.67 [-1.44, +0.08] | -0.43 [-1.55, +0.66] | +0.71 [-0.02, +1.42] | -0.29 [-1.02, +0.47] | +1.42 [+0.02, +2.79]* | +0.00 [-3.75, +3.75] | -0.77 [-3.47, +1.80] | -1.25 [-2.14, -0.40]* | -0.73 [-2.11, +0.61] | -4.58 [-6.07, -3.16]* | -3.32 [-4.90, -1.71]* | -0.80 [-1.23, -0.37]* | -0.99 [-1.44, -0.53]* |
| released FreeSolo-B-743M: with document - without document | +2.68 [+1.76, +3.64]* | +1.84 [+0.37, +3.38]* | +2.37 [+1.41, +3.34]* | +0.49 [-0.84, +1.85] | +9.58 [+8.88, +10.33]* | +4.60 [+3.85, +5.38]* | +1.33 [-0.36, +3.05] | +21.83 [+17.17, +26.67]* | +1.27 [-1.87, +4.44] | -2.47 [-3.67, -1.34]* | -0.16 [-1.94, +1.76] | +3.14 [+1.68, +4.61]* | +0.34 [-1.25, +2.00] | +3.60 [+3.08, +4.13]* | +3.79 [+3.23, +4.37]* |
