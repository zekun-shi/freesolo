# LongBench-E four-task subset (`eval_longbench.py`, held out)

743M. Full official test sets (multifieldqa_en 150, hotpotqa 300, 2wikimqa 300, repobench-p 300 examples), inputs truncated to 32,768 tokens by the evaluator's defaults, greedy generation. `document_given = no` is the evaluator's `--without-context` control (question only). Runs under the plain FS operator ran out of GPU memory and are not reported.

This is a subset of four of the 13 English LongBench-E tasks, the four that the repository's `prepare_longbench.py` prepares. Its mean is not representative of the 13-task result in `longbench13.md`: for the +20% synth_recall arms the subset holds the two tasks with a significant deficit (multifieldqa_en, repobench-p), and 2wikimqa and repobench-p barely use the document at this scale. Read `longbench13.md` first.

| run_id | arm | operator | document_given | multifieldqa_en | hotpotqa | 2wikimqa | repobench-p | mean_of_4 |
|---|---|---|---|---|---|---|---|---|
| FreeSolo-B-743M | released | FS-B | yes | 14.64 | 7.37 | 8.40 | 24.95 | 13.84 |
| FreeSolo-B-743M | released | FS-B | no | 12.80 | 5.00 | 7.90 | 24.60 | 12.58 |
| FreeSolo-B-743M | released | FS-L | yes | 13.95 | 6.60 | 7.40 | 24.00 | 12.99 |
| FreeSolo-743M | released (base checkpoint), FS-B operator with tau calibrated by us | FS-B | yes | 15.31 | 7.04 | 8.45 | 23.53 | 13.58 |
| m743k_ctrl | plain CPT 400 steps, control (no far-recall weighting) | FS-B | yes | 14.95 | 6.60 | 7.92 | 21.80 | 12.82 |
| zb_ctrl | FS-B recipe, control, seeds 42/43 | FS-B | yes | 13.75 | 7.11 | 8.10 | 21.93 | 12.72 |
| zb_ctrl | FS-B recipe, control, seeds 42/43 | FS-B | no | 12.34 | 5.11 | 8.31 | 21.83 | 11.90 |
| zb_ctrl | FS-B recipe, control, seeds 42/43 | FS-L | yes | 13.51 | 6.63 | 7.58 | 22.22 | 12.49 |
| zb2_ctrl | FS-B recipe, control, seeds 52/53 | FS-B | yes | 14.77 | 6.29 | 7.83 | 21.32 | 12.55 |
| zb2_ctrl | FS-B recipe, control, seeds 52/53 | FS-B | no | 12.13 | 4.98 | 8.68 | 20.91 | 11.67 |
| zb2_ctrl | FS-B recipe, control, seeds 52/53 | FS-L | yes | 13.93 | 6.19 | 7.63 | 21.34 | 12.27 |
| zb_synthdiv | +20% synth_recall, seeds 42/43 | FS-B | yes | 12.09 | 6.74 | 7.54 | 20.79 | 11.79 |
| zb_synthdiv | +20% synth_recall, seeds 42/43 | FS-B | no | 11.35 | 4.92 | 8.92 | 20.35 | 11.38 |
| zb_synthdiv | +20% synth_recall, seeds 42/43 | FS-L | yes | 12.11 | 6.16 | 8.48 | 20.91 | 11.91 |
| zb2_synthdiv | +20% synth_recall, seeds 52/53 | FS-B | yes | 11.53 | 6.50 | 6.78 | 19.74 | 11.14 |
| zb2_synthdiv | +20% synth_recall, seeds 52/53 | FS-B | no | 11.18 | 4.88 | 8.83 | 20.34 | 11.31 |
| zb2_synthdiv | +20% synth_recall, seeds 52/53 | FS-L | yes | 12.45 | 6.31 | 8.23 | 20.08 | 11.77 |
| zb_synthdiv_p10 | +10% synth_recall | FS-B | yes | 12.48 | 6.64 | 7.52 | 21.49 | 12.03 |
| zb_synthdiv_p40 | +40% synth_recall | FS-B | yes | 11.70 | 6.55 | 7.81 | 21.25 | 11.83 |
| zb_synthconf | +20% synth_confusable | FS-B | yes | 12.74 | 6.99 | 7.37 | 22.65 | 12.44 |
| zb_aggmix | +20% synth_mix_recall_agg | FS-B | yes | 11.68 | 6.51 | 6.95 | 22.27 | 11.85 |
| zb_mix3 | +30% synth_mix3 | FS-B | yes | 11.18 | 6.12 | 6.67 | 22.41 | 11.60 |
| zb_tlce | TLCE mask, seeds 42/43 | FS-B | yes | 12.94 | 7.19 | 7.26 | 19.94 | 11.83 |
| zb2_tlce | TLCE mask, seeds 52/53 | FS-B | yes | 12.66 | 6.00 | 7.80 | 18.42 | 11.22 |
| zb_tlce_synthdiv | TLCE mask +20% synth_recall | FS-B | yes | 11.74 | 6.65 | 7.43 | 18.20 | 11.00 |
| zb_ctrl_stage1 | FS-B recipe, control, end of stage 1 | FS-B | yes | 14.61 | 7.49 | 7.50 | 22.05 | 12.91 |
| zb_synthdiv_stage1 | +20% synth_recall, end of stage 1 | FS-B | yes | 11.93 | 6.45 | 7.11 | 19.62 | 11.28 |
| zb_ctrl_b3 | FS-B recipe, control, loss weight 3 | FS-B | yes | 15.53 | 8.13 | 7.37 | 21.22 | 13.06 |
| zb_synthdiv_b3 | +20% synth_recall, loss weight 3 | FS-B | yes | 13.17 | 7.08 | 7.24 | 20.02 | 11.88 |
| zb_tlce_b3 | TLCE mask, beta 3 | FS-B | yes | 13.92 | 6.33 | 7.86 | 20.16 | 12.07 |

## Treatment minus control, paired bootstrap

Difference in score (points) between the +20% synth_recall arms and the controls, both seed pairs pooled: per task, per-example differences are resampled 5000 times by document (examples sharing a document form one cluster); the four-task mean resamples the tasks independently. 95% intervals.

| operator | comparison | multifieldqa_en | hotpotqa | 2wikimqa | repobench-p | mean of 4 |
|---|---|---|---|---|---|---|
| FS-B | +20% synth_recall (2 seeds) - control (2 seeds) | -2.45 [-3.83, -1.12] | -0.08 [-0.82, +0.70] | -0.81 [-1.80, +0.13] | -1.36 [-2.59, -0.22] | -1.17 [-2.26, -0.13] |
| FS-B | seeds 42/43 only | -1.66 [-3.05, -0.29] | -0.37 [-1.35, +0.65] | -0.56 [-1.88, +0.73] | -1.14 [-2.88, +0.47] | -0.93 [-2.29, +0.39] |
| FS-B | seeds 52/53 only | -3.23 [-5.09, -1.43] | +0.21 [-0.83, +1.28] | -1.06 [-2.25, +0.08] | -1.58 [-3.35, +0.09] | -1.42 [-2.88, +0.01] |
| FS-B | seed noise: control 52/53 - control 42/43 | +1.02 [-0.48, +2.45] | -0.81 [-1.72, +0.10] | -0.27 [-1.45, +0.91] | -0.61 [-2.46, +1.35] | -0.17 [-1.53, +1.20] |
| FS-B | seed noise: synthetic 52/53 - synthetic 42/43 | -0.56 [-1.77, +0.69] | -0.24 [-1.23, +0.80] | -0.77 [-1.98, +0.54] | -1.05 [-2.67, +0.61] | -0.65 [-1.91, +0.66] |
| FS-B, question only | +20% synth_recall (2 seeds) - control (2 seeds) | -0.97 [-1.68, -0.30] | -0.14 [-0.53, +0.23] | +0.38 [-0.33, +1.11] | -1.02 [-1.99, -0.09] | -0.44 [-1.13, +0.24] |
| FS-L | +20% synth_recall (2 seeds) - control (2 seeds) | -1.44 [-2.51, -0.39] | -0.17 [-0.85, +0.52] | +0.75 [-0.18, +1.72] | -1.29 [-2.43, -0.17] | -0.54 [-1.49, +0.42] |
| FS-L | seeds 42/43 only | -1.39 [-2.64, -0.17] | -0.47 [-1.33, +0.34] | +0.90 [-0.29, +2.15] | -1.32 [-2.78, +0.15] | -0.57 [-1.76, +0.62] |
| FS-L | seeds 52/53 only | -1.49 [-3.03, +0.04] | +0.13 [-0.76, +1.07] | +0.59 [-0.44, +1.68] | -1.26 [-2.76, +0.21] | -0.51 [-1.75, +0.75] |
