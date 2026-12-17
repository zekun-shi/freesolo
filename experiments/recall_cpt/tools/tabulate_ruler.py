"""Per-task RULER table from the output directories of scripts/eval_ruler_{fs,fsl,fsb}.sh.

usage: python experiments/recall_cpt/tools/tabulate_ruler.py $OUT_DIR [$OUT_DIR ...] [--csv]
Each directory is an `OUT` of the launcher (files officialruler_<tag>_<task>_L<length>.json). Prints one row per
(directory, length): number of tasks with a score, their unweighted mean, and all 13 task scores. Failed or missing
cells are left empty and excluded from the mean, so check the task count before comparing means.
"""
import collections
import glob
import json
import os
import sys

TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multiquery", "niah_multivalue", "vt", "cwe", "fwe", "qa_1", "qa_2"]


def load(directory):
    scores = collections.defaultdict(dict)
    for path in glob.glob(os.path.join(directory, "officialruler_*.json")):
        try:
            with open(path) as stream:
                record = json.load(stream)
        except (OSError, ValueError):
            continue
        length = int(record["meta"]["length"])
        for task, value in record.get("results", {}).items():
            if isinstance(value, dict) and value.get("score") is not None:
                scores[length][task] = float(value["score"])
    return scores


def main():
    args = [a for a in sys.argv[1:] if a != "--csv"]
    as_csv = "--csv" in sys.argv[1:]
    sep = "," if as_csv else " | "
    head = ["run", "length", "n_tasks", "mean"] + TASKS
    print(sep.join(head) if as_csv else "| " + sep.join(head) + " |\n|" + "---|" * len(head))
    for directory in args:
        scores = load(directory)
        name = os.path.basename(os.path.normpath(directory))
        for length in sorted(scores):
            v = scores[length]
            row = [name, str(length), str(len(v)), f"{sum(v.values()) / len(v):.2f}"] + \
                  [f"{v[t]:g}" if t in v else "" for t in TASKS]
            print(sep.join(row) if as_csv else "| " + sep.join(row) + " |")


if __name__ == "__main__":
    main()
