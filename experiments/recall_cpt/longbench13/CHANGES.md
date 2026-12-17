# longbench13: changes relative to the repository's LongBench-E scripts

Sources (untouched): `eval_longbench.py` and `experiments/scaling/prepare_longbench.py` (rebuttal branch; identical to
`main` for these two files). The copies here import the model and generation code read-only from the checkout named by
`LB13_FS_TREE` (for the reported numbers: the rebuttal branch). Everything not listed below is byte-identical to the
sources: model settings, FS-B calibration loading, middle truncation at 32,768 tokens, greedy `cached_generate`, bf16,
single EOS, score = max over references, summary = 100 x mean. Line numbers refer to the files in this directory.

## prepare_longbench13.py
- L10-13 `TASKS` / `SIZES`: 4 tasks -> the 13 English `_e` tasks of the official `pred.py --e` list, with their
  official test-set sizes (qasper 224, multifieldqa_en 150, multi_news 294, others 300). Nothing else changed: same
  source (HF `THUDM/LongBench` data.zip + GitHub protocol files pinned by revision), same pilot-index code.
  The manifest we evaluated with has the same dataset revision (5e628be4), protocol revision (2e00731f) and archive
  hash as the 4-task directory prepared by the repository's script, and the four old task files and the protocol
  files have identical SHA256.

## eval_longbench13.py
- [C1] L7-8: `_HERE` = `$LB13_FS_TREE` instead of the script's own directory (`_HERE` is used for `sys.path` and for
  the source-hash manifest, which therefore hashes the tree the model code is imported from).
- [C2] L34-48 `official_metrics`: the set of functions exec'd from the pinned official `metrics.py` grows from
  {normalize_answer, f1_score, qa_f1_score, code_sim_score} by {count_score, retrieval_score, classification_score,
  rouge_score}; `rouge.Rouge` is imported and put in their namespace (official `rouge_score` = ROUGE-L F of the
  `rouge` package). Function bodies are the official ones, not rewritten. jieba (Chinese only) still skipped.
  L198-199, L213 new required `--rouge-wheel`: `rouge-1.0.1-py3-none-any.whl` (sha256 28d11853...), obtained with
  `pip download rouge==1.0.1 --no-deps` and put on `sys.path`; not installed in the environment. Its only dependency,
  `six`, must be importable. L231-232, L238: wheel hash, evaluator hash, rouge version logged.
- [C3] L51-68 `official_eval_protocol` (new), L159-162: the metric of a task is read from `dataset2metric` in the
  pinned official `eval.py` (parsed, not executed) instead of the repository's hard-coded
  `"code_sim_score" if task == "repobench-p" else "qa_f1_score"`. For the four old tasks this selects the same
  functions. The list of tasks whose prediction is reduced to its first line is read from the same file.
- [C4] L180-181, L251-256: scoring call follows the official `eval.py` `scorer`:
  (a) for trec, triviaqa, samsum (and lsht) `prediction.lstrip('\n').split('\n')[0]` is scored (the full prediction
  is still stored as `prediction`, the scored string as `scored_prediction`);
  (b) `all_classes=record["all_classes"]` is passed to the metric (needed by `classification_score`; ignored via
  `**kwargs` by every other metric, so the four old tasks are unaffected).
- [C5] L150-152: the task file is split into records with `read_bytes().splitlines()` (on `\n` only, exactly as
  the preparer does) instead of `read_text().splitlines()`. Python's str.splitlines also splits on U+2028 / U+0085,
  which occur raw inside two records of `triviaqa_e.jsonl`, so the repository's line fails with JSONDecodeError on
  triviaqa. For the other twelve files both forms give identical records (checked).
- L239, L262-263: one extra logged field per example, `first_token_newline_or_eos` (diagnostic for the caveat below).

## Check against the repository's evaluator
For the released FreeSolo-B-743M the four old tasks (multifieldqa_en, hotpotqa, 2wikimqa, repobench-p) were run with
both evaluators: identical generated tokens for every example and identical scores (14.6413, 7.3672, 8.3962, 24.9467).

## Known deviation from the official pred.py (not from the repository's evaluator)
- samsum: the official `pred.py` generates with an extra stop token (newline) and `min_length = prompt + 1`, i.e.
  the first generated token may not be EOS or newline. The repository's `cached_generate` takes a single EOS and has
  no minimum length, and we did not alter generation. Because generation is greedy and scoring uses the first line only,
  the scored string is identical to the official procedure for every example whose first generated token is not
  newline/EOS; `first_token_newline_or_eos` counts the examples where it could differ. How the paper handled this is
  not known to us (its 13-task harness is not in the repository).
  Observed: 0/300 for the released FreeSolo-B-743M, both controls and the first TLCE arm; 2/300 for the second TLCE
  arm; but 191/300 and 248/300 for the two +20% synthetic-recall arms and 190/300 for the confusable-key arm (these
  models open with a newline after "Summary: "). SAMSum is therefore NOT scored as the official procedure would for
  those synthetic-data arms; `tabulate_longbench13.py` also reports a 12-task mean without it. For the arms trained
  with `synth_recall_sep` the counts are 110/300, 151/300 (20%) and 89/300 (10%), with an empty scored first line
  in 10, 6 and 2 examples (129, 185 and 132 for the three arms above); 0/300 for the two weight-3 controls.
- As in the repository's evaluator, the task score is the mean over all examples of the `_e` set (not the official
  per-length-bucket breakdown), and no chat template is used (paper, App. G.1).

## tabulate_longbench13.py
Reads the output files and prints the per-task table, the comparison with the paper's row, the paired-bootstrap
differences (5000 resamples over examples clustered by document, seeded) and the SAMSum first-token counts.
