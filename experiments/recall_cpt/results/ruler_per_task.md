# RULER per-task scores

One row per (checkpoint, operator, length). Scores are those written by `eval_ruler.py` through `scripts/eval_ruler_{fs,fsl,fsb}.sh` (100 examples per task). `mean` is the unweighted mean over the tasks present (`n`); at 2k and 4k `qa_2` cannot be generated, so those means cover 12 tasks. MQ = multi-query, MV = multi-value. Operator `FS-B (rebuttal tree, graph on)` is the FS-B launcher run from the rebuttal branch with the decode graph enabled; see README section 2 for which FS-B rows used `FSB_DECODE_GRAPH=0`. The same data is in `ruler_per_task.csv` with the training corpus of each run.


## A. 743M, FS-B recipe (2 x 800 steps)

| run_id | arm | seeds | operator | length | n | mean | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | MK-1 | MK-2 | MK-3 | MQ | MV | VT | CWE | FWE | QA-1 | QA-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zb_ctrl | control (recipe unchanged) | 42/43 | FS-B | 4096 | 12 | 38.57 | 91 | 100 | 95 | 40 | 3 | 1 | 30.25 | 33.25 | 1.2 | 23.5 | 24.67 | 20 | - |
| zb_ctrl | control (recipe unchanged) | 42/43 | FS-B | 8192 | 13 | 31.79 | 87 | 93 | 87 | 35 | 0 | 0 | 29.75 | 29.5 | 1 | 9.4 | 14.67 | 15 | 12 |
| zb_ctrl | control (recipe unchanged) | 42/43 | FS-B | 16384 | 13 | 29.64 | 81 | 90 | 90 | 28 | 1 | 0 | 27 | 26.5 | 0.2 | 4.6 | 11 | 12 | 14 |
| zb_ctrl | control (recipe unchanged) | 42/43 | FS-B | 32768 | 13 | 27.03 | 77 | 81 | 81 | 30 | 0 | 0 | 27.75 | 22.5 | 0.2 | 2 | 10 | 8 | 12 |
| zb_ctrl | control (recipe unchanged) | 42/43 | FS-L | 8192 | 13 | 26.97 | 54 | 93 | 56 | 36 | 0 | 1 | 26.5 | 29.5 | 0.4 | 8.2 | 15 | 14 | 17 |
| zb_ctrl | control (recipe unchanged) | 42/43 | FS-L | 16384 | 13 | 24.31 | 54 | 90 | 49 | 34 | 1 | 0 | 26 | 24.25 | 0.4 | 5.4 | 7 | 10 | 15 |
| zb2_ctrl | control (recipe unchanged) | 52/53 | FS-B | 8192 | 13 | 31.95 | 100 | 94 | 85 | 28 | 3 | 2 | 32.5 | 27.25 | 0.2 | 6.7 | 3.67 | 18 | 15 |
| zb2_ctrl | control (recipe unchanged) | 52/53 | FS-B | 16384 | 13 | 29.17 | 98 | 87 | 83 | 23 | 1 | 0 | 26.75 | 24.5 | 0 | 3 | 3 | 12 | 18 |
| zb2_ctrl | control (recipe unchanged) | 52/53 | FS-B | 32768 | 13 | 27.40 | 98 | 72 | 71 | 41 | 1 | 0 | 25.25 | 23.25 | 0 | 1 | 3.67 | 7 | 13 |
| zb2_ctrl | control (recipe unchanged) | 52/53 | FS-L | 8192 | 13 | 24.79 | 48 | 91 | 50 | 36 | 0 | 1 | 26.75 | 27.75 | 0 | 8.1 | 4.67 | 13 | 16 |
| zb2_ctrl | control (recipe unchanged) | 52/53 | FS-L | 16384 | 13 | 23.04 | 56 | 88 | 38 | 36 | 1 | 0 | 24 | 24.5 | 0 | 3.4 | 2.67 | 11 | 15 |
| zb_synthdiv | +20% synth_recall | 42/43 | FS-B | 4096 | 12 | 43.83 | 100 | 100 | 98 | 44 | 15 | 1 | 46.25 | 40.5 | 1 | 29.5 | 22.67 | 28 | - |
| zb_synthdiv | +20% synth_recall | 42/43 | FS-B | 8192 | 13 | 35.64 | 100 | 97 | 97 | 34 | 2 | 0 | 36 | 36 | 1 | 16.3 | 13 | 15 | 16 |
| zb_synthdiv | +20% synth_recall | 42/43 | FS-B | 16384 | 13 | 32.89 | 99 | 93 | 91 | 37 | 2 | 0 | 35 | 33.75 | 0.2 | 6 | 8.67 | 9 | 13 |
| zb_synthdiv | +20% synth_recall | 42/43 | FS-B | 32768 | 13 | 30.87 | 99 | 90 | 80 | 34 | 0 | 0 | 36.5 | 32.5 | 0 | 2.6 | 4.67 | 6 | 16 |
| zb_synthdiv | +20% synth_recall | 42/43 | FS-B (rebuttal tree, graph on) | 16384 | 13 | 33.05 | 99 | 92 | 91 | 43 | 2 | 0 | 33.75 | 33.25 | 0 | 6.7 | 10 | 6 | 13 |
| zb_synthdiv | +20% synth_recall | 42/43 | FS-L | 8192 | 13 | 31.26 | 73 | 96 | 76 | 39 | 1 | 1 | 38.75 | 36.5 | 0.2 | 10.2 | 4.67 | 11 | 19 |
| zb_synthdiv | +20% synth_recall | 42/43 | FS-L | 16384 | 13 | 30.05 | 79 | 94 | 66 | 42 | 4 | 0 | 36.5 | 35.75 | 0 | 5.1 | 2.33 | 8 | 18 |
| zb2_synthdiv | +20% synth_recall | 52/53 | FS-B | 8192 | 13 | 33.32 | 100 | 97 | 90 | 36 | 3 | 1 | 40 | 34.5 | 0.2 | 6.1 | 2.33 | 9 | 14 |
| zb2_synthdiv | +20% synth_recall | 52/53 | FS-B | 16384 | 13 | 32.40 | 100 | 94 | 87 | 44 | 2 | 0 | 34.75 | 32 | 0.2 | 2.6 | 3.67 | 10 | 11 |
| zb2_synthdiv | +20% synth_recall | 52/53 | FS-B | 32768 | 13 | 30.83 | 100 | 89 | 79 | 40 | 0 | 0 | 37 | 30.5 | 0 | 1.3 | 2 | 9 | 13 |
| zb2_synthdiv | +20% synth_recall | 52/53 | FS-L | 8192 | 13 | 29.91 | 54 | 95 | 74 | 44 | 3 | 1 | 38.75 | 31.25 | 0.2 | 9 | 7.67 | 13 | 18 |
| zb2_synthdiv | +20% synth_recall | 52/53 | FS-L | 16384 | 13 | 29.12 | 69 | 94 | 68 | 42 | 2 | 0 | 35 | 31 | 0 | 3.5 | 5 | 12 | 17 |
| zb_synthdiv_p10 | +10% synth_recall | 42/43 | FS-B | 8192 | 13 | 35.50 | 100 | 97 | 95 | 37 | 2 | 0 | 39.5 | 34.75 | 3.8 | 16.5 | 9 | 13 | 14 |
| zb_synthdiv_p10 | +10% synth_recall | 42/43 | FS-B | 16384 | 13 | 32.89 | 100 | 94 | 90 | 37 | 2 | 0 | 35.5 | 31.25 | 3.6 | 4.9 | 5.33 | 11 | 13 |
| zb_synthdiv_p40 | +40% synth_recall | 42/43 | FS-B | 8192 | 13 | 36.92 | 100 | 98 | 96 | 40 | 4 | 1 | 42.75 | 39.5 | 3 | 10.7 | 15 | 13 | 17 |
| zb_synthdiv_p40 | +40% synth_recall | 42/43 | FS-B | 16384 | 13 | 33.90 | 99 | 95 | 93 | 37 | 1 | 0 | 36.5 | 41 | 2.2 | 5.3 | 7.67 | 7 | 16 |
| zb_synthsep | +20% synth_recall_sep | 42/43 | FS-B | 8192 | 13 | 36.64 | 99 | 98 | 99 | 49 | 5 | 0 | 43.75 | 36.5 | 0.8 | 10.3 | 9 | 16 | 10 |
| zb_synthsep | +20% synth_recall_sep | 42/43 | FS-B | 16384 | 13 | 33.52 | 100 | 95 | 93 | 41 | 3 | 0 | 38 | 37 | 0 | 5.1 | 8.67 | 5 | 10 |
| zb2_synthsep | +20% synth_recall_sep | 52/53 | FS-B | 8192 | 13 | 36.13 | 100 | 100 | 94 | 56 | 5 | 0 | 41.25 | 36.5 | 0.6 | 9 | 2.33 | 10 | 15 |
| zb2_synthsep | +20% synth_recall_sep | 52/53 | FS-B | 16384 | 13 | 33.51 | 100 | 98 | 92 | 44 | 2 | 0 | 35.75 | 35.25 | 0.2 | 3.4 | 1 | 9 | 15 |
| zb_synthsep_p10 | +10% synth_recall_sep | 42/43 | FS-B | 8192 | 13 | 36.03 | 88 | 100 | 95 | 40 | 4 | 0 | 41.25 | 39 | 0.6 | 13.2 | 15.33 | 16 | 16 |
| zb_synthsep_p10 | +10% synth_recall_sep | 42/43 | FS-B | 16384 | 13 | 31.86 | 90 | 94 | 90 | 35 | 3 | 0 | 36.75 | 32 | 0 | 4.4 | 8 | 8 | 13 |
| zb2_synthsep_p10 | +10% synth_recall_sep | 52/53 | FS-B | 8192 | 13 | 34.52 | 100 | 97 | 93 | 44 | 3 | 0 | 36 | 36 | 0.2 | 8.9 | 1.67 | 13 | 16 |
| zb2_synthsep_p10 | +10% synth_recall_sep | 52/53 | FS-B | 16384 | 13 | 31.37 | 99 | 93 | 87 | 33 | 1 | 0 | 36.5 | 34.75 | 0 | 2.5 | 1 | 7 | 13 |
| zb_synthsep_b3 | +20% synth_recall_sep, loss weight 3 | 42/43 | FS-B | 8192 | 13 | 36.34 | 100 | 98 | 96 | 47 | 2 | 1 | 40 | 36.25 | 0 | 11.9 | 6.33 | 17 | 17 |
| zb_synthsep_b3 | +20% synth_recall_sep, loss weight 3 | 42/43 | FS-B | 16384 | 13 | 32.42 | 100 | 95 | 89 | 36 | 3 | 0 | 32.75 | 33.5 | 0 | 4.6 | 5.67 | 12 | 10 |
| zb2_synthsep_b3 | +20% synth_recall_sep, loss weight 3 | 52/53 | FS-B | 8192 | 13 | 35.41 | 100 | 96 | 96 | 47 | 5 | 0 | 42.5 | 34 | 1 | 6.5 | 6.33 | 11 | 15 |
| zb2_synthsep_b3 | +20% synth_recall_sep, loss weight 3 | 52/53 | FS-B | 16384 | 13 | 33.10 | 99 | 95 | 92 | 43 | 3 | 1 | 35.5 | 29 | 2.4 | 3.7 | 3.67 | 9 | 14 |
| zb_synthsep_p10_b3 | +10% synth_recall_sep, loss weight 3 | 42/43 | FS-B | 8192 | 13 | 35.99 | 100 | 98 | 99 | 47 | 4 | 1 | 38.75 | 32.75 | 0 | 12.1 | 5.33 | 12 | 18 |
| zb_synthsep_p10_b3 | +10% synth_recall_sep, loss weight 3 | 42/43 | FS-B | 16384 | 13 | 33.06 | 100 | 96 | 92 | 40 | 5 | 0 | 34.25 | 33.25 | 0 | 4.6 | 4.67 | 7 | 13 |
| zc_mixck | +20% synth_mix_ck | 42/43 | FS-B | 8192 | 13 | 37.65 | 100 | 98 | 98 | 56 | 5 | 1 | 43.75 | 39.5 | 4.2 | 7.7 | 16.33 | 7 | 13 |
| zc_mixck | +20% synth_mix_ck | 42/43 | FS-B | 16384 | 13 | 35.70 | 100 | 96 | 91 | 52 | 2 | 0 | 42 | 35.5 | 6.2 | 3.1 | 15.33 | 6 | 15 |
| zc2_mixck | +20% synth_mix_ck | 52/53 | FS-B | 8192 | 13 | 35.70 | 94 | 99 | 95 | 53 | 5 | 0 | 43.5 | 37 | 0.8 | 6.1 | 4.67 | 9 | 17 |
| zc2_mixck | +20% synth_mix_ck | 52/53 | FS-B | 16384 | 13 | 32.27 | 94 | 93 | 89 | 41 | 3 | 0 | 36.5 | 36 | 0.8 | 2.9 | 5.33 | 8 | 10 |
| zc_mixck_b3 | +20% synth_mix_ck, loss weight 3 | 42/43 | FS-B | 8192 | 13 | 38.53 | 100 | 99 | 98 | 57 | 6 | 1 | 41 | 39 | 6.4 | 10.2 | 14.33 | 13 | 16 |
| zc_mixck_b3 | +20% synth_mix_ck, loss weight 3 | 42/43 | FS-B | 16384 | 13 | 35.14 | 100 | 96 | 92 | 50 | 3 | 0 | 37 | 33 | 5.6 | 3.6 | 11.67 | 10 | 15 |
| zc2_mixck_b3 | +20% synth_mix_ck, loss weight 3 | 52/53 | FS-B | 8192 | 13 | 37.15 | 96 | 100 | 98 | 54 | 4 | 0 | 42.5 | 35.5 | 4.2 | 7.8 | 14 | 10 | 17 |
| zc2_mixck_b3 | +20% synth_mix_ck, loss weight 3 | 52/53 | FS-B | 16384 | 13 | 33.97 | 96 | 95 | 92 | 45 | 2 | 0 | 37.75 | 33.5 | 2.4 | 3.3 | 10.67 | 11 | 13 |
| zb_synthconf | +20% synth_confusable | 42/43 | FS-B | 8192 | 13 | 36.75 | 100 | 97 | 96 | 40 | 3 | 0 | 42 | 34.25 | 0.6 | 14.9 | 19 | 13 | 18 |
| zb_synthconf | +20% synth_confusable | 42/43 | FS-B | 16384 | 13 | 34.13 | 100 | 95 | 90 | 46 | 2 | 1 | 37.5 | 32.75 | 1.4 | 4 | 11 | 7 | 16 |
| zb_aggmix | +20% synth_mix_recall_agg | 42/43 | FS-B | 8192 | 13 | 35.64 | 100 | 100 | 95 | 40 | 3 | 0 | 40.5 | 37 | 0.6 | 9.9 | 16.33 | 8 | 13 |
| zb_aggmix | +20% synth_mix_recall_agg | 42/43 | FS-B | 16384 | 13 | 33.13 | 100 | 94 | 93 | 35 | 3 | 0 | 33.25 | 34.25 | 0 | 3.5 | 12.67 | 10 | 12 |
| zb2_aggmix | +20% synth_mix_recall_agg | 52/53 | FS-B | 8192 | 13 | 36.58 | 99 | 97 | 91 | 40 | 3 | 0 | 41.25 | 35 | 1.4 | 10.5 | 23.33 | 14 | 20 |
| zb2_aggmix | +20% synth_mix_recall_agg | 52/53 | FS-B | 16384 | 13 | 33.41 | 100 | 93 | 85 | 37 | 3 | 0 | 42 | 31.25 | 0.2 | 4.2 | 19.67 | 7 | 12 |
| zb_mix3 | +30% synth_mix3 | 42/43 | FS-B | 8192 | 13 | 36.49 | 100 | 97 | 94 | 44 | 4 | 0 | 37 | 39.25 | 0.4 | 12.1 | 21.67 | 9 | 16 |
| zb_mix3 | +30% synth_mix3 | 42/43 | FS-B | 16384 | 13 | 34.30 | 100 | 95 | 90 | 34 | 4 | 0 | 39.75 | 37.25 | 0.6 | 4 | 17.33 | 9 | 15 |
| zb_tlce | TLCE mask instead of far-recall mask | 42/43 | FS-B | 8192 | 13 | 34.33 | 99 | 95 | 89 | 35 | 0 | 0 | 29.75 | 30 | 1.4 | 6.8 | 30.33 | 18 | 12 |
| zb_tlce | TLCE mask instead of far-recall mask | 42/43 | FS-B | 16384 | 13 | 32.82 | 97 | 89 | 84 | 40 | 1 | 0 | 26.75 | 29.5 | 0.2 | 3.6 | 34.67 | 9 | 12 |
| zb_tlce | TLCE mask instead of far-recall mask | 42/43 | FS-L | 8192 | 13 | 27.11 | 42 | 89 | 42 | 39 | 2 | 0 | 25.25 | 27.5 | 1.2 | 14.1 | 43.33 | 13 | 14 |
| zb_tlce | TLCE mask instead of far-recall mask | 42/43 | FS-L | 16384 | 13 | 23.03 | 50 | 83 | 32 | 35 | 1 | 0 | 23.5 | 24 | 0 | 6.9 | 23 | 9 | 12 |
| zb2_tlce | TLCE mask instead of far-recall mask | 52/53 | FS-B | 8192 | 13 | 31.78 | 100 | 94 | 69 | 32 | 1 | 0 | 29.5 | 26.5 | 0.4 | 10.4 | 24.33 | 13 | 13 |
| zb2_tlce | TLCE mask instead of far-recall mask | 52/53 | FS-B | 16384 | 13 | 31.53 | 100 | 88 | 82 | 27 | 0 | 0 | 27.25 | 26.25 | 0 | 5 | 33.33 | 10 | 11 |
| zb2_tlce | TLCE mask instead of far-recall mask | 52/53 | FS-L | 8192 | 13 | 26.70 | 46 | 87 | 39 | 34 | 1 | 0 | 22.75 | 26.75 | 0.2 | 17.4 | 43 | 13 | 17 |
| zb2_tlce | TLCE mask instead of far-recall mask | 52/53 | FS-L | 16384 | 13 | 23.44 | 50 | 84 | 36 | 29 | 0 | 0 | 23.5 | 21.5 | 0.2 | 7.5 | 27 | 14 | 12 |
| zb_tlce_synthdiv | TLCE mask + 20% synth_recall | 42/43 | FS-B | 8192 | 13 | 35.62 | 100 | 97 | 95 | 42 | 1 | 0 | 37.5 | 36 | 2 | 4.2 | 20.33 | 14 | 14 |
| zb_tlce_synthdiv | TLCE mask + 20% synth_recall | 42/43 | FS-B | 16384 | 13 | 33.52 | 100 | 95 | 90 | 38 | 1 | 1 | 36.25 | 31.75 | 1.6 | 3.1 | 22 | 9 | 7 |
| zb_ctrl_stage1 | control, end of stage 1 (step 800, before the switch-beta-49 stage) | 42 | FS-B | 8192 | 13 | 31.74 | 100 | 93 | 84 | 28 | 2 | 0 | 30.25 | 27 | 0.6 | 12.5 | 9.33 | 13 | 13 |
| zb_ctrl_stage1 | control, end of stage 1 (step 800, before the switch-beta-49 stage) | 42 | FS-B | 16384 | 13 | 30.44 | 100 | 89 | 84 | 28 | 1 | 0 | 26.5 | 26.25 | 0.2 | 4.8 | 8 | 16 | 12 |
| zb_synthdiv_stage1 | +20% synth_recall, end of stage 1 (step 800, before the switch-beta-49 stage) | 42 | FS-B | 8192 | 13 | 34.60 | 100 | 97 | 89 | 36 | 4 | 1 | 39.5 | 35.75 | 0.4 | 11.5 | 6.67 | 13 | 16 |
| zb_synthdiv_stage1 | +20% synth_recall, end of stage 1 (step 800, before the switch-beta-49 stage) | 42 | FS-B | 16384 | 13 | 32.53 | 100 | 95 | 84 | 43 | 2 | 0 | 37.5 | 30 | 0.4 | 5.6 | 2.33 | 9 | 14 |
| zb_ctrl_b3 | control, loss weight 3 (far beta 3, switch beta 3 then 16); the two stages on different corpus copies, superseded by zb_ctrl_b3k | 42/43 | FS-B | 8192 | 13 | 27.38 | 35 | 94 | 88 | 28 | 1 | 0 | 29.5 | 28.75 | 0.6 | 11.1 | 9 | 17 | 14 |
| zb_ctrl_b3 | control, loss weight 3 (far beta 3, switch beta 3 then 16); the two stages on different corpus copies, superseded by zb_ctrl_b3k | 42/43 | FS-B | 16384 | 13 | 24.92 | 24 | 94 | 87 | 25 | 1 | 1 | 25.5 | 21.25 | 0.6 | 5.6 | 9 | 14 | 16 |
| zb_ctrl_b3k | control, loss weight 3 (far beta 3, switch beta 3 then 16), both stages on the 16 GB prefix | 42/43 | FS-B | 8192 | 13 | 32.51 | 99 | 92 | 87 | 35 | 0 | 0 | 30.75 | 29.5 | 0.2 | 13.2 | 9 | 14 | 13 |
| zb_ctrl_b3k | control, loss weight 3 (far beta 3, switch beta 3 then 16), both stages on the 16 GB prefix | 42/43 | FS-B | 16384 | 13 | 30.12 | 100 | 89 | 84 | 30 | 1 | 0 | 24.25 | 23.25 | 0 | 5.1 | 9 | 14 | 12 |
| zb2_ctrl_b3k | control, loss weight 3 (far beta 3, switch beta 3 then 16), both stages on the 16 GB prefix | 52/53 | FS-B | 8192 | 13 | 31.43 | 100 | 92 | 80 | 29 | 2 | 1 | 30.5 | 28.5 | 0.2 | 6.4 | 6 | 15 | 18 |
| zb2_ctrl_b3k | control, loss weight 3 (far beta 3, switch beta 3 then 16), both stages on the 16 GB prefix | 52/53 | FS-B | 16384 | 13 | 29.35 | 99 | 87 | 81 | 33 | 1 | 0 | 25 | 23.5 | 0 | 4.4 | 6.67 | 11 | 10 |
| zb_synthdiv_b3 | +20% synth_recall, loss weight 3 (far beta 3, switch beta 3 then 16) | 42/43 | FS-B | 8192 | 13 | 36.16 | 100 | 97 | 94 | 37 | 2 | 0 | 40.75 | 37.5 | 0.4 | 16.4 | 16 | 12 | 17 |
| zb_synthdiv_b3 | +20% synth_recall, loss weight 3 (far beta 3, switch beta 3 then 16) | 42/43 | FS-B | 16384 | 13 | 32.39 | 100 | 94 | 85 | 38 | 2 | 0 | 35.5 | 31.25 | 0.2 | 4.5 | 8.67 | 8 | 14 |
| zb_tlce_b3 | TLCE mask, beta 3 | 42/43 | FS-B | 8192 | 13 | 33.53 | 100 | 93 | 87 | 33 | 1 | 0 | 31.5 | 30.5 | 0.6 | 12.3 | 15 | 17 | 15 |
| zb_tlce_b3 | TLCE mask, beta 3 | 42/43 | FS-B | 16384 | 13 | 30.71 | 99 | 90 | 87 | 25 | 1 | 0 | 25.25 | 27.75 | 0.6 | 5.9 | 12.67 | 14 | 11 |
| zb_sas | training-only soft log-gate on the router (not packaged) | 42/43 | FS-B | 8192 | 13 | 33.67 | 100 | 95 | 92 | 28 | 0 | 1 | 29.75 | 28.5 | 0.2 | 8.3 | 24 | 16 | 15 |
| zb_sas | training-only soft log-gate on the router (not packaged) | 42/43 | FS-B | 16384 | 13 | 28.87 | 98 | 78 | 86 | 32 | 1 | 0 | 22.75 | 23 | 0 | 2.9 | 9.67 | 11 | 11 |
| zb_sas_synthdiv | training-only soft log-gate on the router (not packaged) + 20% synth_recall | 42/43 | FS-B | 8192 | 13 | 34.81 | 98 | 92 | 90 | 37 | 4 | 0 | 42 | 34.5 | 0.6 | 8.4 | 18 | 13 | 15 |
| zb_sas_synthdiv | training-only soft log-gate on the router (not packaged) + 20% synth_recall | 42/43 | FS-B | 16384 | 13 | 31.22 | 98 | 89 | 86 | 35 | 1 | 0 | 34.5 | 30.25 | 0.2 | 3.3 | 7.67 | 10 | 11 |

## B. 743M, FS-L recipe (3000 steps)

| run_id | arm | seeds | operator | length | n | mean | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | MK-1 | MK-2 | MK-3 | MQ | MV | VT | CWE | FWE | QA-1 | QA-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zl_ctrl | control (recipe unchanged) | 42 | FS-L | 4096 | 12 | 32.93 | 92 | 97 | 68 | 34 | 1 | 1 | 28.75 | 29 | 0.4 | 14.7 | 1.33 | 28 | - |
| zl_ctrl | control (recipe unchanged) | 42 | FS-L | 8192 | 13 | 23.48 | 69 | 88 | 45 | 25 | 1 | 1 | 23.75 | 23.25 | 0.4 | 7.9 | 2 | 7 | 12 |
| zl_ctrl | control (recipe unchanged) | 42 | FS-L | 16384 | 13 | 21.32 | 75 | 82 | 33 | 26 | 2 | 0 | 18.5 | 19.5 | 0 | 4.1 | 0 | 5 | 12 |
| zl_synthdiv | +20% synth_recall | 42 | FS-L | 4096 | 12 | 36.00 | 95 | 98 | 87 | 41 | 3 | 0 | 27 | 24.75 | 0.8 | 20.8 | 8.67 | 26 | - |
| zl_synthdiv | +20% synth_recall | 42 | FS-L | 8192 | 13 | 29.62 | 87 | 94 | 74 | 24 | 2 | 1 | 29.5 | 26.25 | 0 | 10 | 13.33 | 9 | 15 |
| zl_synthdiv | +20% synth_recall | 42 | FS-L | 16384 | 13 | 26.87 | 91 | 91 | 66 | 33 | 2 | 0 | 23.5 | 20 | 0.2 | 2.9 | 2.67 | 6 | 11 |

## C. 743M, released checkpoints

| run_id | arm | seeds | operator | length | n | mean | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | MK-1 | MK-2 | MK-3 | MQ | MV | VT | CWE | FWE | QA-1 | QA-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FreeSolo-B-743M | released | - | FS-B | 4096 | 12 | 38.99 | 100 | 100 | 96 | 37 | 3 | 1 | 29.75 | 31 | 2 | 24.8 | 17.33 | 26 | - |
| FreeSolo-B-743M | released | - | FS-B | 8192 | 13 | 31.99 | 99 | 97 | 86 | 29 | 2 | 0 | 29.75 | 27.25 | 1 | 9.5 | 6.33 | 15 | 14 |
| FreeSolo-B-743M | released | - | FS-B | 16384 | 13 | 30.72 | 100 | 91 | 86 | 33 | 1 | 0 | 25.25 | 24.75 | 0.6 | 3.8 | 8 | 12 | 14 |
| FreeSolo-B-743M | released | - | FS-B | 32768 | 13 | 27.61 | 100 | 82 | 77 | 30 | 0 | 0 | 22.75 | 21.25 | 0.4 | 1.8 | 6.67 | 5 | 12 |
| FreeSolo-B-743M | released | - | FS-B (rebuttal tree, graph on) | 4096 | 12 | 39.03 | 98 | 100 | 95 | 37 | 2 | 1 | 28.5 | 31.25 | 2.6 | 28 | 19 | 26 | - |
| FreeSolo-B-743M | released | - | FS-B (rebuttal tree, graph on) | 16384 | 13 | 30.39 | 100 | 90 | 81 | 31 | 1 | 0 | 27.5 | 23.75 | 0.4 | 5.1 | 8.33 | 13 | 14 |
| FreeSolo-L-743M | released | - | FS-L | 4096 | 12 | 32.45 | 93 | 98 | 80 | 33 | 2 | 0 | 20 | 21.75 | 1.2 | 12.1 | 1.33 | 27 | - |
| FreeSolo-L-743M | released | - | FS-L | 8192 | 13 | 26.02 | 83 | 90 | 55 | 32 | 2 | 1 | 15.75 | 20.25 | 0.4 | 8.2 | 1.67 | 10 | 19 |
| FreeSolo-L-743M | released | - | FS-L | 16384 | 13 | 23.16 | 85 | 87 | 40 | 30 | 1 | 0 | 12.5 | 14.75 | 0.6 | 2.2 | 0 | 11 | 17 |
| FreeSolo-743M | released, FS-B operator with tau calibrated by us | - | FS-B | 4096 | 12 | 36.96 | 89 | 100 | 86 | 34 | 5 | 0 | 30.75 | 28.25 | 1.4 | 29.1 | 12 | 28 | - |
| FreeSolo-743M | released, FS-B operator with tau calibrated by us | - | FS-B | 8192 | 13 | 31.71 | 93 | 94 | 79 | 31 | 0 | 0 | 29 | 25.25 | 0.4 | 19.2 | 8.33 | 14 | 19 |
| FreeSolo-743M | released, FS-B operator with tau calibrated by us | - | FS-B | 16384 | 13 | 27.36 | 85 | 91 | 78 | 21 | 2 | 0 | 23.75 | 19.75 | 0.2 | 3.7 | 6.33 | 13 | 12 |

## D. 743M, plain low-LR CPT (400 steps, no far-recall weighting)

| run_id | arm | seeds | operator | length | n | mean | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | MK-1 | MK-2 | MK-3 | MQ | MV | VT | CWE | FWE | QA-1 | QA-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m743k_ctrl | control | 42 | FS | 4096 | 12 | 35.75 | 96 | 99 | 78 | 35 | 4 | 0 | 27.5 | 26.75 | 0.6 | 25.1 | 7 | 30 | - |
| m743k_ctrl | control | 42 | FS | 8192 | 13 | 27.38 | 96 | 89 | 47 | 28 | 2 | 1 | 21.25 | 22.25 | 0.2 | 15.3 | 5 | 12 | 17 |
| m743k_ctrl | control | 42 | FS | 16384 | 13 | 23.42 | 99 | 76 | 42 | 22 | 2 | 0 | 18.5 | 16.5 | 0 | 3.4 | 2 | 11 | 12 |
| m743k_ctrl | control | 42 | FS-B | 4096 | 12 | 35.70 | 71 | 100 | 91 | 35 | 3 | 0 | 28.5 | 29.25 | 0.8 | 24.8 | 15 | 30 | - |
| m743k_ctrl | control | 42 | FS-B | 8192 | 13 | 28.65 | 70 | 94 | 75 | 26 | 2 | 1 | 28.5 | 24.75 | 0.4 | 13.5 | 4.33 | 16 | 17 |
| m743k_ctrl | control | 42 | FS-B | 16384 | 13 | 25.03 | 68 | 86 | 73 | 25 | 1 | 1 | 20 | 18.75 | 0 | 4 | 3.67 | 12 | 13 |
| m743k_ctrl | control | 42 | FS-B | 32768 | 13 | 23.32 | 68 | 82 | 69 | 23 | 0 | 0 | 19.75 | 16 | 0.2 | 2.2 | 4 | 9 | 10 |
| m743k_ctrl | control | 42 | FS-L | 4096 | 12 | 32.68 | 63 | 99 | 73 | 34 | 3 | 0 | 27.75 | 26.5 | 0 | 22.6 | 15.33 | 28 | - |
| m743k_ctrl | control | 42 | FS-L | 8192 | 13 | 24.23 | 47 | 89 | 49 | 27 | 3 | 1 | 20.25 | 21.5 | 0 | 11.3 | 15 | 14 | 17 |
| m743k_ctrl | control | 42 | FS-L | 16384 | 13 | 20.25 | 52 | 78 | 40 | 21 | 2 | 0 | 18 | 16.25 | 0 | 3.7 | 7.33 | 10 | 15 |
| m743k_ctrl_s43 | control | 43 | FS | 8192 | 13 | 27.34 | 94 | 91 | 48 | 30 | 1 | 2 | 20.75 | 20 | 0.2 | 12.1 | 2.33 | 17 | 17 |
| m743k_ctrl_s43 | control | 43 | FS | 16384 | 13 | 22.41 | 93 | 75 | 35 | 27 | 1 | 0 | 16.5 | 15.5 | 0 | 3.7 | 1.67 | 9 | 14 |
| m743k_ctrl_s43 | control | 43 | FS-B | 8192 | 13 | 28.80 | 78 | 94 | 73 | 31 | 0 | 1 | 25.25 | 24 | 0.4 | 14.1 | 5.67 | 10 | 18 |
| m743k_ctrl_s43 | control | 43 | FS-B | 16384 | 13 | 25.66 | 78 | 88 | 72 | 27 | 1 | 0 | 20.25 | 17.5 | 0.2 | 4.6 | 1 | 11 | 13 |
| m743k_ctrl_s44 | control | 44 | FS | 8192 | 13 | 27.85 | 100 | 89 | 42 | 29 | 2 | 1 | 21.25 | 22 | 0.6 | 16.2 | 10 | 12 | 17 |
| m743k_ctrl_s44 | control | 44 | FS | 16384 | 13 | 22.66 | 97 | 76 | 31 | 25 | 1 | 0 | 15.25 | 14.5 | 0.4 | 4.4 | 4 | 10 | 16 |
| m743k_ctrl_s44 | control | 44 | FS-B | 8192 | 13 | 31.58 | 88 | 94 | 73 | 29 | 0 | 0 | 26.25 | 26.25 | 0.2 | 20.9 | 18 | 15 | 20 |
| m743k_ctrl_s44 | control | 44 | FS-B | 16384 | 13 | 27.22 | 86 | 85 | 74 | 20 | 2 | 0 | 20.25 | 17.25 | 0.4 | 5.6 | 14.33 | 14 | 15 |
| m743k_synthdiv | +20% synth_recall | 42 | FS | 4096 | 12 | 38.44 | 100 | 99 | 75 | 41 | 5 | 1 | 37.75 | 37.75 | 0.6 | 27.8 | 6.33 | 30 | - |
| m743k_synthdiv | +20% synth_recall | 42 | FS | 8192 | 13 | 32.75 | 100 | 96 | 64 | 44 | 2 | 1 | 36.5 | 35 | 0.4 | 11.9 | 6 | 11 | 18 |
| m743k_synthdiv | +20% synth_recall | 42 | FS | 16384 | 13 | 30.08 | 100 | 95 | 61 | 34 | 3 | 1 | 36.5 | 28.75 | 0 | 3.4 | 3.33 | 11 | 14 |
| m743k_synthdiv | +20% synth_recall | 42 | FS-B | 4096 | 12 | 41.77 | 100 | 100 | 83 | 50 | 7 | 0 | 46.25 | 43 | 0.4 | 26.3 | 11.33 | 34 | - |
| m743k_synthdiv | +20% synth_recall | 42 | FS-B | 8192 | 13 | 34.76 | 100 | 100 | 76 | 48 | 2 | 0 | 41.5 | 36 | 0.4 | 12.6 | 8.33 | 10 | 17 |
| m743k_synthdiv | +20% synth_recall | 42 | FS-B | 16384 | 13 | 31.76 | 100 | 95 | 73 | 34 | 4 | 1 | 38 | 28.75 | 0.4 | 3.7 | 5 | 13 | 17 |
| m743k_synthdiv | +20% synth_recall | 42 | FS-B | 32768 | 13 | 29.63 | 100 | 91 | 60 | 36 | 2 | 0 | 41.25 | 29.25 | 0 | 1.4 | 4.33 | 5 | 15 |
| m743k_synthdiv | +20% synth_recall | 42 | FS-L | 4096 | 12 | 37.69 | 93 | 100 | 70 | 41 | 6 | 1 | 37.75 | 39.25 | 1 | 23.3 | 13 | 27 | - |
| m743k_synthdiv | +20% synth_recall | 42 | FS-L | 8192 | 13 | 31.88 | 90 | 96 | 62 | 42 | 2 | 1 | 35 | 32.25 | 0.2 | 11 | 10 | 13 | 20 |
| m743k_synthdiv | +20% synth_recall | 42 | FS-L | 16384 | 13 | 29.49 | 92 | 95 | 61 | 32 | 3 | 1 | 37.5 | 28.75 | 0 | 4.1 | 6 | 10 | 13 |
| m743k_synthdiv_s43 | +20% synth_recall | 43 | FS | 8192 | 13 | 31.90 | 99 | 96 | 66 | 37 | 1 | 1 | 33 | 31.75 | 0 | 15.6 | 3.33 | 12 | 19 |
| m743k_synthdiv_s43 | +20% synth_recall | 43 | FS | 16384 | 13 | 28.64 | 99 | 93 | 59 | 29 | 2 | 1 | 31.75 | 26.5 | 0.2 | 2.6 | 1.33 | 10 | 17 |
| m743k_synthdiv_s43 | +20% synth_recall | 43 | FS-B | 8192 | 13 | 32.90 | 98 | 98 | 72 | 35 | 2 | 0 | 38.5 | 34.25 | 0.2 | 14.1 | 4.67 | 13 | 18 |
| m743k_synthdiv_s43 | +20% synth_recall | 43 | FS-B | 16384 | 13 | 30.06 | 98 | 96 | 67 | 31 | 2 | 0 | 38.5 | 30.25 | 0 | 4.7 | 1.33 | 10 | 12 |
| m743k_synthdiv_s44 | +20% synth_recall | 44 | FS | 8192 | 13 | 32.80 | 99 | 97 | 67 | 37 | 1 | 1 | 34 | 33.75 | 0 | 17 | 6.67 | 14 | 19 |
| m743k_synthdiv_s44 | +20% synth_recall | 44 | FS | 16384 | 13 | 29.24 | 100 | 92 | 58 | 34 | 2 | 1 | 31.5 | 28 | 0 | 4.3 | 2.33 | 10 | 17 |
| m743k_synthdiv_s44 | +20% synth_recall | 44 | FS-B | 8192 | 13 | 34.73 | 100 | 98 | 78 | 43 | 1 | 0 | 35.5 | 35 | 0.2 | 19.4 | 9.33 | 12 | 20 |
| m743k_synthdiv_s44 | +20% synth_recall | 44 | FS-B | 16384 | 13 | 31.18 | 100 | 96 | 72 | 38 | 2 | 0 | 32.5 | 28 | 0.6 | 4.6 | 2.67 | 14 | 15 |
| m743k_loggate | straight-through router gradient | 42 | FS | 4096 | 12 | 32.44 | 89 | 97 | 65 | 32 | 3 | 0 | 22.5 | 23.25 | 0 | 24.5 | 5 | 28 | - |
| m743k_loggate | straight-through router gradient | 42 | FS | 8192 | 13 | 26.78 | 84 | 94 | 45 | 31 | 2 | 1 | 22.75 | 22.25 | 0.2 | 12.3 | 5.67 | 13 | 15 |
| m743k_loggate | straight-through router gradient | 42 | FS | 16384 | 13 | 20.77 | 89 | 67 | 29 | 22 | 2 | 0 | 18 | 16.75 | 0 | 2.6 | 1.67 | 10 | 12 |
| m743k_loggate | straight-through router gradient | 42 | FS-B | 4096 | 12 | 36.34 | 87 | 100 | 91 | 34 | 7 | 0 | 27.75 | 26.5 | 0.4 | 25.7 | 11.67 | 25 | - |
| m743k_loggate | straight-through router gradient | 42 | FS-B | 8192 | 13 | 29.34 | 90 | 94 | 71 | 27 | 2 | 0 | 25 | 23 | 0.2 | 11.6 | 5.67 | 16 | 16 |
| m743k_loggate | straight-through router gradient | 42 | FS-B | 16384 | 13 | 27.03 | 87 | 87 | 72 | 24 | 2 | 0 | 20.5 | 17 | 0.2 | 4.3 | 5.33 | 13 | 19 |
| m743_ctrl | control | 42 | FS-B | 4096 | 12 | 35.94 | 89 | 100 | 92 | 35 | 5 | 0 | 23.5 | 27.75 | 0.2 | 29.2 | 5.67 | 24 | - |
| m743_ctrl | control | 42 | FS-B | 8192 | 13 | 30.16 | 95 | 93 | 77 | 29 | 2 | 0 | 25.25 | 24 | 0.2 | 14.3 | 3.33 | 13 | 16 |
| m743_ctrl | control | 42 | FS-B | 16384 | 13 | 27.10 | 92 | 90 | 76 | 23 | 1 | 0 | 20.5 | 16.5 | 0.2 | 4.1 | 2 | 13 | 14 |
| m743_synthdiv | +20% synth_recall | 42 | FS | 2048 | 12 | 40.63 | 100 | 96 | 76 | 61 | 7 | 1 | 45.75 | 36.25 | 1.6 | 9.3 | 12.67 | 41 | - |
| m743_synthdiv | +20% synth_recall | 42 | FS | 4096 | 12 | 37.75 | 100 | 100 | 76 | 42 | 4 | 1 | 36.25 | 35.75 | 0.4 | 25.3 | 2.33 | 30 | - |
| m743_synthdiv | +20% synth_recall | 42 | FS | 8192 | 13 | 32.02 | 100 | 95 | 63 | 37 | 2 | 1 | 33.25 | 34.75 | 0.2 | 15 | 5 | 13 | 17 |
| m743_synthdiv | +20% synth_recall | 42 | FS | 16384 | 13 | 29.44 | 100 | 94 | 60 | 32 | 3 | 0 | 34 | 29 | 0.2 | 3.5 | 1 | 13 | 13 |
| m743_maxsim_p | best-token selection in training, norm prior kept | 42 | FS-B | 4096 | 12 | 36.48 | 97 | 100 | 85 | 34 | 3 | 0 | 28.25 | 28.25 | 0.4 | 24.5 | 13.33 | 24 | - |
| m743_maxsim_p | best-token selection in training, norm prior kept | 42 | FS-B | 8192 | 13 | 29.24 | 93 | 91 | 69 | 28 | 0 | 0 | 26.25 | 22.75 | 0.4 | 14 | 8.67 | 10 | 17 |
| m743_maxsim_p | best-token selection in training, norm prior kept | 42 | FS-B | 16384 | 13 | 25.93 | 99 | 80 | 67 | 26 | 2 | 0 | 18.75 | 17.25 | 0 | 3.8 | 4.33 | 9 | 10 |

## E. 341M, released checkpoints

| run_id | arm | seeds | operator | length | n | mean | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | MK-1 | MK-2 | MK-3 | MQ | MV | VT | CWE | FWE | QA-1 | QA-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FreeSolo-341M | released; main, torch 2.14 / triton 3.6 | - | FS | 2048 | 12 | 28.33 | 98 | 86 | 44 | 23 | 0 | 1 | 21.75 | 24.75 | 3.4 | 4.4 | 7.67 | 26 | - |
| FreeSolo-341M | released; main, torch 2.14 / triton 3.6 | - | FS | 4096 | 12 | 23.80 | 98 | 84 | 15 | 19 | 0 | 0 | 18.75 | 20.75 | 1.6 | 8.8 | 4.67 | 15 | - |
| FreeSolo-341M | released; main, torch 2.14 / triton 3.6 | - | FS | 8192 | 13 | 16.99 | 100 | 43 | 6 | 17 | 2 | 0 | 11 | 15.5 | 1 | 5.1 | 6.33 | 6 | 8 |
| FreeSolo-341M | released; main, torch 2.14 / triton 3.6 | - | FS | 16384 | 13 | 11.44 | 100 | 10 | 0 | 7 | 1 | 1 | 4.75 | 9.75 | 1.2 | 1.3 | 2.67 | 6 | 4 |
| FreeSolo-341M (b) | released; main, torch 2.11 / triton 3.6 | - | FS | 2048 | 12 | 28.59 | 98 | 87 | 44 | 26 | 0 | 1 | 21.5 | 24 | 3.4 | 3.8 | 8.33 | 26 | - |
| FreeSolo-341M (b) | released; main, torch 2.11 / triton 3.6 | - | FS | 4096 | 12 | 24.09 | 99 | 84 | 16 | 19 | 0 | 0 | 18.25 | 21 | 1.8 | 9.3 | 4.67 | 16 | - |
| FreeSolo-341M (b) | released; main, torch 2.11 / triton 3.6 | - | FS | 8192 | 13 | 16.96 | 100 | 40 | 9 | 18 | 1 | 0 | 10.75 | 16 | 0.8 | 5.3 | 6.67 | 5 | 8 |
| FreeSolo-341M (b) | released; main, torch 2.11 / triton 3.6 | - | FS | 16384 | 13 | 11.54 | 100 | 10 | 0 | 8 | 1 | 1 | 4.75 | 9.5 | 1 | 1.4 | 2.33 | 6 | 5 |
| FreeSolo-341M (c) | released; main, reference stack torch 2.5.1 / triton 3.1.0 | - | FS | 2048 | 12 | 28.49 | 98 | 88 | 44 | 23 | 0 | 1 | 21.5 | 24.5 | 3.6 | 3.9 | 9.33 | 25 | - |
| FreeSolo-341M (c) | released; main, reference stack torch 2.5.1 / triton 3.1.0 | - | FS | 4096 | 12 | 23.85 | 99 | 85 | 14 | 19 | 0 | 0 | 18.5 | 20.25 | 1.8 | 9 | 4.67 | 15 | - |
| FreeSolo-341M (c) | released; main, reference stack torch 2.5.1 / triton 3.1.0 | - | FS | 8192 | 13 | 16.87 | 100 | 43 | 7 | 16 | 0 | 0 | 11.25 | 16.25 | 1 | 5.2 | 6.67 | 5 | 8 |
| FreeSolo-341M (c) | released; main, reference stack torch 2.5.1 / triton 3.1.0 | - | FS | 16384 | 13 | 11.29 | 100 | 10 | 0 | 7 | 1 | 1 | 4.5 | 9.75 | 1.4 | 1.1 | 2 | 5 | 4 |
| FreeSolo-341M (d) | released; commit 8f59a12 (named on the model cards) | - | FS | 2048 | 12 | 28.59 | 98 | 87 | 44 | 26 | 0 | 1 | 21.5 | 24 | 3.4 | 3.8 | 8.33 | 26 | - |
| FreeSolo-341M (d) | released; commit 8f59a12 (named on the model cards) | - | FS | 4096 | 12 | 24.08 | 99 | 84 | 16 | 19 | 0 | 0 | 18.25 | 21 | 1.8 | 9.3 | 4.67 | 16 | - |
| FreeSolo-341M (e) | released, FS-B operator with tau calibrated by us | - | FS-B | 4096 | 12 | 31.24 | 99 | 99 | 81 | 23 | 1 | 0 | 22 | 22 | 1.6 | 8.3 | 5 | 13 | - |
| FreeSolo-341M (e) | released, FS-B operator with tau calibrated by us | - | FS-B | 8192 | 13 | 27.38 | 100 | 90 | 67 | 26 | 1 | 0 | 18.25 | 22.75 | 1 | 5.9 | 11 | 5 | 8 |
| FreeSolo-341M (e) | released, FS-B operator with tau calibrated by us | - | FS-B | 16384 | 13 | 17.78 | 100 | 57 | 11 | 16 | 1 | 1 | 11.75 | 19.75 | 1 | 1 | 2.67 | 4 | 5 |
| FreeSolo-B-341M | released | - | FS-B | 4096 | 12 | 31.58 | 99 | 99 | 84 | 25 | 1 | 0 | 22 | 21.5 | 0.6 | 10.2 | 6.67 | 10 | - |
| FreeSolo-B-341M | released | - | FS-B | 8192 | 13 | 27.58 | 99 | 87 | 70 | 25 | 1 | 1 | 17.75 | 23 | 1 | 7.1 | 11.67 | 4 | 11 |
| FreeSolo-B-341M | released | - | FS-B | 16384 | 13 | 19.28 | 99 | 60 | 26 | 18 | 1 | 0 | 11 | 19.5 | 1.2 | 1 | 5 | 4 | 5 |
| FreeSolo-L-341M | released | - | FS-L | 4096 | 12 | 22.11 | 87 | 79 | 19 | 22 | 1 | 0 | 17 | 20.5 | 0 | 9.5 | 1.33 | 9 | - |
| FreeSolo-L-341M | released | - | FS-L | 8192 | 13 | 14.99 | 88 | 36 | 8 | 13 | 1 | 1 | 9.25 | 16 | 0 | 3.9 | 4.67 | 4 | 10 |
| FreeSolo-L-341M | released | - | FS-L | 16384 | 13 | 9.70 | 86 | 12 | 1 | 6 | 1 | 0 | 5.5 | 6.75 | 0 | 0.5 | 0.33 | 3 | 4 |

## F. 341M, plain low-LR CPT (800 steps, no far-recall weighting)

| run_id | arm | seeds | operator | length | n | mean | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | MK-1 | MK-2 | MK-3 | MQ | MV | VT | CWE | FWE | QA-1 | QA-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x_ctrl | control | 42 | FS | 2048 | 12 | 29.09 | 100 | 90 | 46 | 24 | 0 | 1 | 20.25 | 23.25 | 2.2 | 4 | 12.33 | 26 | - |
| x_ctrl | control | 42 | FS | 4096 | 12 | 24.14 | 99 | 88 | 12 | 20 | 1 | 0 | 17 | 20.5 | 1 | 9.2 | 6 | 16 | - |
| x_ctrl | control | 42 | FS | 8192 | 13 | 18.32 | 100 | 53 | 6 | 21 | 1 | 1 | 9.75 | 16.5 | 1.2 | 5 | 9.67 | 5 | 9 |
| x_ctrl | control | 42 | FS | 16384 | 13 | 11.48 | 99 | 10 | 1 | 7 | 1 | 0 | 4.5 | 9.5 | 1 | 1.2 | 3 | 6 | 6 |
| x_ctrl | control | 42 | FS-B | 4096 | 12 | 32.12 | 99 | 99 | 86 | 23 | 0 | 0 | 21.5 | 22 | 1.4 | 9.6 | 7 | 17 | - |
| x_ctrl | control | 42 | FS-B | 8192 | 13 | 28.19 | 100 | 94 | 67 | 29 | 0 | 1 | 20 | 22 | 0.8 | 4.7 | 14 | 5 | 9 |
| x_ctrl | control | 42 | FS-B | 16384 | 13 | 18.09 | 99 | 57 | 11 | 14 | 1 | 1 | 16 | 20.25 | 0.4 | 1.8 | 3.67 | 4 | 6 |
| x_ctrl | control | 42 | FS-L | 4096 | 12 | 21.34 | 72 | 85 | 14 | 19 | 0 | 0 | 17.5 | 20.5 | 0 | 7.4 | 3.67 | 17 | - |
| x_ctrl | control | 42 | FS-L | 8192 | 13 | 14.82 | 66 | 52 | 6 | 21 | 1 | 0 | 10 | 16.5 | 0 | 4.2 | 6 | 3 | 7 |
| x_ctrl | control | 42 | FS-L | 16384 | 13 | 7.43 | 53 | 10 | 0 | 7 | 1 | 0 | 4.75 | 9.75 | 0 | 0.8 | 1.33 | 3 | 6 |
| x_ctrl_s43 | control | 43 | FS | 2048 | 12 | 27.37 | 98 | 87 | 42 | 21 | 0 | 0 | 21.25 | 22.75 | 3 | 3.8 | 7.67 | 22 | - |
| x_ctrl_s43 | control | 43 | FS | 4096 | 12 | 23.21 | 99 | 80 | 17 | 19 | 0 | 0 | 18 | 19.5 | 2.2 | 9.2 | 0.67 | 14 | - |
| x_ctrl_s43 | control | 43 | FS | 8192 | 13 | 17.15 | 100 | 46 | 10 | 15 | 0 | 0 | 11.5 | 16.75 | 1 | 4.7 | 4 | 6 | 8 |
| x_ctrl_s43 | control | 43 | FS | 16384 | 13 | 11.09 | 99 | 11 | 0 | 4 | 1 | 0 | 5.5 | 10.25 | 0.6 | 0.5 | 0.33 | 6 | 6 |
| x_ctrl_s44 | control | 44 | FS | 2048 | 12 | 29.10 | 98 | 88 | 47 | 24 | 0 | 1 | 19.75 | 23.5 | 3 | 4.9 | 15 | 25 | - |
| x_ctrl_s44 | control | 44 | FS | 4096 | 12 | 23.88 | 99 | 84 | 15 | 19 | 0 | 0 | 17.25 | 18.75 | 2 | 9.2 | 7.33 | 15 | - |
| x_ctrl_s44 | control | 44 | FS | 8192 | 13 | 18.79 | 98 | 54 | 6 | 18 | 1 | 0 | 12 | 18.5 | 0.8 | 4.7 | 16.33 | 5 | 10 |
| x_ctrl_s44 | control | 44 | FS | 16384 | 13 | 12.08 | 99 | 13 | 0 | 6 | 1 | 0 | 6 | 11 | 1.4 | 0.7 | 7 | 5 | 7 |
| x_loggate | straight-through router gradient | 42 | FS | 2048 | 12 | 29.74 | 100 | 94 | 44 | 27 | 0 | 1 | 22.25 | 24.5 | 2.8 | 3.6 | 12.67 | 25 | - |
| x_loggate | straight-through router gradient | 42 | FS | 4096 | 12 | 25.44 | 98 | 93 | 24 | 17 | 1 | 0 | 17.25 | 21.25 | 1 | 8.8 | 8 | 16 | - |
| x_loggate | straight-through router gradient | 42 | FS | 8192 | 13 | 21.61 | 100 | 85 | 6 | 21 | 0 | 1 | 13 | 20.75 | 1.4 | 4.1 | 12.67 | 8 | 8 |
| x_loggate | straight-through router gradient | 42 | FS | 16384 | 13 | 14.58 | 100 | 44 | 1 | 4 | 1 | 0 | 9 | 14.5 | 0.8 | 1.2 | 3 | 5 | 6 |
| x_loggate | straight-through router gradient | 42 | FS-B | 4096 | 12 | 32.01 | 99 | 99 | 84 | 20 | 2 | 0 | 21.75 | 21.75 | 1 | 8.9 | 8.67 | 18 | - |
| x_loggate | straight-through router gradient | 42 | FS-B | 8192 | 13 | 28.83 | 99 | 94 | 76 | 28 | 0 | 1 | 19 | 22.75 | 1.2 | 5.5 | 15.33 | 5 | 8 |
| x_loggate | straight-through router gradient | 42 | FS-B | 16384 | 13 | 18.94 | 100 | 65 | 13 | 12 | 1 | 1 | 18.25 | 20.5 | 0.4 | 1.8 | 3.33 | 4 | 6 |
| x_loggate | straight-through router gradient | 42 | FS-L | 4096 | 12 | 22.53 | 68 | 92 | 20 | 18 | 0 | 0 | 16.75 | 21.75 | 0 | 7.2 | 7.67 | 19 | - |
| x_loggate | straight-through router gradient | 42 | FS-L | 8192 | 13 | 19.04 | 69 | 85 | 6 | 23 | 0 | 1 | 13.25 | 21.25 | 0 | 4.7 | 12.33 | 4 | 8 |
| x_loggate | straight-through router gradient | 42 | FS-L | 16384 | 13 | 11.40 | 63 | 43 | 0 | 4 | 1 | 0 | 8.5 | 14.75 | 0 | 1 | 3 | 4 | 6 |
| x_loggate_s43 | straight-through router gradient | 43 | FS | 2048 | 12 | 28.22 | 99 | 90 | 39 | 24 | 0 | 0 | 21.75 | 24 | 4.8 | 3.1 | 11 | 22 | - |
| x_loggate_s43 | straight-through router gradient | 43 | FS | 4096 | 12 | 23.58 | 98 | 82 | 18 | 21 | 0 | 0 | 19 | 19.75 | 2.2 | 8 | 1 | 14 | - |
| x_loggate_s43 | straight-through router gradient | 43 | FS | 8192 | 13 | 19.00 | 100 | 61 | 7 | 16 | 0 | 1 | 13.25 | 18.5 | 0.8 | 4.8 | 7.67 | 7 | 10 |
| x_loggate_s43 | straight-through router gradient | 43 | FS | 16384 | 13 | 13.62 | 100 | 31 | 1 | 5 | 1 | 0 | 7.75 | 15.25 | 0.8 | 0.9 | 2.33 | 6 | 6 |
| x_loggate_s44 | straight-through router gradient | 44 | FS | 2048 | 12 | 28.75 | 99 | 92 | 41 | 24 | 0 | 1 | 21 | 24.75 | 1.8 | 3.1 | 14.33 | 23 | - |
| x_loggate_s44 | straight-through router gradient | 44 | FS | 4096 | 12 | 24.65 | 98 | 89 | 17 | 16 | 0 | 0 | 18 | 19.75 | 2 | 7.1 | 11 | 18 | - |
| x_loggate_s44 | straight-through router gradient | 44 | FS | 8192 | 13 | 20.81 | 99 | 68 | 7 | 21 | 1 | 1 | 14 | 19 | 0.8 | 3.1 | 19.67 | 7 | 10 |
| x_loggate_s44 | straight-through router gradient | 44 | FS | 16384 | 13 | 14.36 | 100 | 37 | 0 | 6 | 1 | 0 | 9 | 13.75 | 0.8 | 1.1 | 8 | 4 | 6 |
| x_synth | +20% single-template recall (predecessor of synth_recall, not packaged) | 42 | FS | 2048 | 12 | 32.50 | 100 | 96 | 65 | 31 | 5 | 1 | 24.25 | 28 | 0.8 | 3.9 | 6 | 29 | - |
| x_synth | +20% single-template recall (predecessor of synth_recall, not packaged) | 42 | FS | 4096 | 12 | 29.45 | 99 | 98 | 45 | 28 | 2 | 0 | 21.5 | 24.75 | 0.8 | 9 | 6.33 | 19 | - |
| x_synth | +20% single-template recall (predecessor of synth_recall, not packaged) | 42 | FS | 8192 | 13 | 24.93 | 100 | 87 | 28 | 30 | 2 | 0 | 23.25 | 27.5 | 0.8 | 5.5 | 6 | 5 | 9 |
| x_synth | +20% single-template recall (predecessor of synth_recall, not packaged) | 42 | FS | 16384 | 13 | 19.02 | 100 | 65 | 6 | 18 | 1 | 0 | 19.25 | 26 | 0.6 | 1.4 | 0 | 5 | 5 |
| x_synth | +20% single-template recall (predecessor of synth_recall, not packaged) | 42 | FS-B | 4096 | 12 | 34.00 | 100 | 99 | 92 | 29 | 2 | 0 | 23.5 | 26.75 | 0.6 | 9.5 | 5.67 | 20 | - |
| x_synth | +20% single-template recall (predecessor of synth_recall, not packaged) | 42 | FS-B | 8192 | 13 | 30.71 | 100 | 98 | 88 | 30 | 0 | 0 | 25.75 | 28.25 | 1 | 5.5 | 6.67 | 6 | 10 |
| x_synth | +20% single-template recall (predecessor of synth_recall, not packaged) | 42 | FS-B | 16384 | 13 | 24.56 | 100 | 80 | 53 | 19 | 2 | 0 | 23.75 | 28.25 | 0.2 | 1.7 | 0.33 | 4 | 7 |
| x_synth_s43 | +20% single-template recall (predecessor of synth_recall, not packaged) | 43 | FS | 2048 | 12 | 32.03 | 99 | 93 | 63 | 35 | 5 | 1 | 25 | 25.75 | 1.2 | 4.1 | 7.33 | 25 | - |
| x_synth_s43 | +20% single-template recall (predecessor of synth_recall, not packaged) | 43 | FS | 4096 | 12 | 29.07 | 100 | 98 | 45 | 28 | 2 | 0 | 22 | 24.75 | 1.2 | 9.6 | 0.33 | 18 | - |
| x_synth_s43 | +20% single-template recall (predecessor of synth_recall, not packaged) | 43 | FS | 8192 | 13 | 26.02 | 100 | 89 | 32 | 40 | 2 | 0 | 24 | 27.5 | 0.2 | 4.5 | 4 | 5 | 10 |
| x_synth_s43 | +20% single-template recall (predecessor of synth_recall, not packaged) | 43 | FS | 16384 | 13 | 19.51 | 100 | 63 | 16 | 15 | 1 | 0 | 19.25 | 25.25 | 1.2 | 0.9 | 0 | 5 | 7 |
| x_synth_s44 | +20% single-template recall (predecessor of synth_recall, not packaged) | 44 | FS | 2048 | 12 | 31.74 | 98 | 94 | 66 | 36 | 6 | 1 | 23.25 | 25.25 | 2.4 | 4.6 | 5.33 | 19 | - |
| x_synth_s44 | +20% single-template recall (predecessor of synth_recall, not packaged) | 44 | FS | 4096 | 12 | 28.22 | 99 | 98 | 42 | 23 | 0 | 0 | 22 | 24.75 | 0.6 | 9 | 4.33 | 16 | - |
| x_synth_s44 | +20% single-template recall (predecessor of synth_recall, not packaged) | 44 | FS | 8192 | 13 | 27.16 | 100 | 90 | 44 | 41 | 0 | 0 | 23.5 | 26.25 | 0.6 | 5.1 | 7.67 | 6 | 9 |
| x_synth_s44 | +20% single-template recall (predecessor of synth_recall, not packaged) | 44 | FS | 16384 | 13 | 21.07 | 100 | 69 | 22 | 18 | 1 | 0 | 22 | 25.5 | 1.4 | 1.4 | 0.67 | 4 | 9 |
| x_synthdiv | +20% synth_recall | 42 | FS | 2048 | 12 | 30.23 | 100 | 96 | 60 | 22 | 0 | 1 | 21.75 | 25 | 1.4 | 4.6 | 6 | 25 | - |
| x_synthdiv | +20% synth_recall | 42 | FS | 4096 | 12 | 29.48 | 99 | 98 | 56 | 26 | 1 | 0 | 19 | 22.75 | 0.2 | 9.2 | 5.67 | 17 | - |
| x_synthdiv | +20% synth_recall | 42 | FS | 8192 | 13 | 25.66 | 100 | 94 | 43 | 25 | 1 | 1 | 19.25 | 22 | 0.4 | 5.9 | 7 | 6 | 9 |
| x_synthdiv | +20% synth_recall | 42 | FS | 16384 | 13 | 19.95 | 100 | 68 | 24 | 16 | 1 | 1 | 15 | 22.5 | 0.4 | 1.4 | 1 | 4 | 5 |
| x_synthdiv | +20% synth_recall | 42 | FS-B | 4096 | 12 | 32.76 | 99 | 99 | 90 | 23 | 2 | 0 | 20.75 | 22.75 | 0.4 | 8.9 | 8.33 | 19 | - |
| x_synthdiv | +20% synth_recall | 42 | FS-B | 8192 | 13 | 30.22 | 100 | 98 | 90 | 27 | 0 | 1 | 22.25 | 24 | 0.4 | 6.2 | 9 | 5 | 10 |
| x_synthdiv | +20% synth_recall | 42 | FS-B | 16384 | 13 | 24.50 | 100 | 83 | 54 | 20 | 1 | 1 | 21 | 25.75 | 0.6 | 1.5 | 1.67 | 4 | 5 |
| x_synthdiv | +20% synth_recall | 42 | FS-L | 4096 | 12 | 28.54 | 96 | 98 | 53 | 26 | 0 | 0 | 19.25 | 23.25 | 0 | 8 | 3 | 16 | - |
| x_synthdiv | +20% synth_recall | 42 | FS-L | 8192 | 13 | 24.30 | 95 | 91 | 39 | 24 | 1 | 1 | 19.25 | 22 | 0.2 | 4.4 | 4 | 5 | 10 |
| x_synthdiv | +20% synth_recall | 42 | FS-L | 16384 | 13 | 19.04 | 96 | 68 | 19 | 14 | 1 | 1 | 15 | 21.75 | 0 | 0.8 | 0 | 3 | 8 |
| x_synthdiv_s43 | +20% synth_recall | 43 | FS | 2048 | 12 | 30.77 | 100 | 95 | 60 | 25 | 1 | 3 | 23 | 24.25 | 1.8 | 4.5 | 7.67 | 24 | - |
| x_synthdiv_s43 | +20% synth_recall | 43 | FS | 4096 | 12 | 28.89 | 99 | 98 | 54 | 25 | 1 | 0 | 20 | 22.5 | 1 | 8.8 | 0.33 | 17 | - |
| x_synthdiv_s43 | +20% synth_recall | 43 | FS | 8192 | 13 | 25.28 | 100 | 92 | 46 | 23 | 2 | 1 | 18.5 | 22.5 | 0.2 | 5.1 | 5.33 | 5 | 8 |
| x_synthdiv_s43 | +20% synth_recall | 43 | FS | 16384 | 13 | 19.79 | 100 | 68 | 27 | 11 | 1 | 1 | 13.5 | 22.75 | 1.2 | 0.8 | 0 | 6 | 5 |
| x_maxsim | best-token selection in training, no norm prior | 42 | FS-B | 4096 | 12 | 30.51 | 99 | 98 | 79 | 18 | 1 | 0 | 20 | 21 | 2.4 | 8.7 | 8 | 11 | - |
| x_maxsim | best-token selection in training, no norm prior | 42 | FS-B | 8192 | 13 | 24.33 | 100 | 68 | 53 | 26 | 0 | 1 | 16.75 | 21.25 | 1 | 5.3 | 13 | 5 | 6 |
| x_maxsim | best-token selection in training, no norm prior | 42 | FS-B | 16384 | 13 | 14.26 | 100 | 27 | 5 | 9 | 1 | 1 | 9.75 | 15 | 0.6 | 1.4 | 4.67 | 4 | 7 |
| x_maxsim_p | best-token selection in training, norm prior kept | 42 | FS-B | 4096 | 12 | 30.33 | 100 | 100 | 70 | 21 | 1 | 0 | 20.75 | 20 | 1.2 | 8 | 6 | 16 | - |
| x_maxsim_p | best-token selection in training, norm prior kept | 42 | FS-B | 8192 | 13 | 25.35 | 100 | 82 | 49 | 31 | 1 | 1 | 15.5 | 20.25 | 0.4 | 5.1 | 12.33 | 5 | 7 |
| x_maxsim_p | best-token selection in training, norm prior kept | 42 | FS-B | 16384 | 13 | 14.56 | 100 | 39 | 1 | 7 | 1 | 1 | 9.75 | 15.5 | 0.2 | 1.2 | 4.67 | 3 | 6 |
| x_maxsim_synthdiv | best-token (no prior) + 20% synth_recall | 42 | FS-B | 4096 | 12 | 31.90 | 100 | 100 | 83 | 24 | 1 | 0 | 20 | 23.75 | 0.2 | 9.2 | 4.67 | 17 | - |
| x_maxsim_synthdiv | best-token (no prior) + 20% synth_recall | 42 | FS-B | 8192 | 13 | 29.47 | 100 | 95 | 80 | 35 | 0 | 1 | 19 | 24 | 0.8 | 6 | 12.33 | 4 | 6 |
| x_maxsim_synthdiv | best-token (no prior) + 20% synth_recall | 42 | FS-B | 16384 | 13 | 22.88 | 100 | 74 | 52 | 18 | 1 | 0 | 15.5 | 23 | 0 | 1.3 | 2.67 | 3 | 7 |
| x_maxsim_p_synthdiv | best-token (prior kept) + 20% synth_recall | 42 | FS-B | 4096 | 12 | 30.55 | 100 | 99 | 75 | 20 | 1 | 0 | 18.5 | 22 | 0.2 | 8.2 | 5.67 | 17 | - |
| x_maxsim_p_synthdiv | best-token (prior kept) + 20% synth_recall | 42 | FS-B | 8192 | 13 | 28.61 | 100 | 94 | 74 | 32 | 1 | 1 | 18.5 | 21.5 | 0.4 | 4.8 | 11.67 | 5 | 8 |
| x_maxsim_p_synthdiv | best-token (prior kept) + 20% synth_recall | 42 | FS-B | 16384 | 13 | 21.79 | 100 | 73 | 51 | 14 | 1 | 0 | 13.25 | 18 | 0 | 1.3 | 2.67 | 3 | 6 |
