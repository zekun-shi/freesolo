# LongBench-E, 13 English tasks, FS-B: tables from eval_longbench13.py outputs.
# usage: python3 tabulate_longbench13.py <dir with <name>_FS-B_<task>[_nocontext].json> [<second dir: fallback>]
# A (name, task, context) cell is taken from the first directory that has a complete file for it; a cell present in
# both directories is compared (generated tokens and scores). NAMES below are the checkpoint names of our result files
# (relB = released FreeSolo-B-743M); edit NAMES and the comparison list at the bottom for other checkpoints.
# The bootstrap is seeded, so the printed intervals are reproducible from the same result files.
import json, glob, os, sys, random
from collections import defaultdict
DIRS = sys.argv[1:]
ARCH = "FS-B"
TASKS = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news", "samsum", "trec", "triviaqa",
         "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]            # paper Table 33 column order
SHORT = ["Qasper", "MFQA", "Hotpot", "2Wiki", "GovRep", "MNews", "SAMSum", "TREC", "Trivia", "PCount", "PRetr", "LCC", "Repo"]
PAPER = [6.7, 14.8, 6.8, 7.2, 15.6, 13.6, 15.1, 21.3, 19.5, 1.6, 5.7, 20.4, 24.2]
NAMES = ["relB", "zb_ctrl", "zb2_ctrl", "zb_synthdiv", "zb2_synthdiv", "zb_tlce", "zb2_tlce", "zb_synthconf",
         "zb_synthsep", "zb2_synthsep", "zb_synthsep_p10", "zb_ctrl_b3k", "zb2_ctrl_b3k",
         "zb2_synthsep_p10", "zb_synthsep_b3", "zb2_synthsep_b3", "zb_synthsep_p10_b3", "zc_mixck", "zc2_mixck", "zc_mixck_b3", "zc2_mixck_b3"]
RES = 5000
runs, origin = {}, {}
for di, D in enumerate(DIRS):
    for f in sorted(glob.glob(os.path.join(D, "*.json"))):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows or rows[0].get("kind") != "manifest":
            continue
        a = rows[0]["args"]
        if a["architecture"] != ARCH or a.get("limit"):
            continue
        name = os.path.basename(f).split("_" + ARCH + "_")[0]
        summ = [r for r in rows if r["kind"] == "summary"]
        key = (name, a["task"], bool(a["without_context"]))
        if not summ:
            continue
        ex = {r["index"]: r for r in rows if r["kind"] == "example"}
        if key in runs:   # same cell in the fallback directory: report agreement, keep the first
            o = runs[key]
            same = all(o["ex"][i]["generated_ids"] == ex[i]["generated_ids"] for i in ex) and len(ex) == len(o["ex"])
            maxd = max(abs(o["ex"][i]["score"] - ex[i]["score"]) for i in ex)
            origin[key] += f" | also in dir{di}: score {summ[0]['score']:.4f} vs {o['summ']['score']:.4f}, generated_ids identical={same}, max |score diff|={maxd:.2e}"
            continue
        runs[key] = dict(ex=ex, summ=summ[0], trunc=sum(r["truncated"] for r in ex.values()))
        origin[key] = f"dir{di}"


def table(noctx, names):
    print("| checkpoint | " + " | ".join(SHORT) + " | mean13 | n tasks |")
    print("|---|" + "---|" * (len(TASKS) + 2))
    if not noctx:
        print("| paper FS-B-743M | " + " | ".join(f"{x:.1f}" for x in PAPER) + f" | {sum(PAPER) / 13:.2f} | 13 |")
    for n in names:
        cells = [runs[(n, t, noctx)]["summ"]["score"] if (n, t, noctx) in runs else None for t in TASKS]
        ok = [c for c in cells if c is not None]
        if not ok:
            continue
        mean = f"{sum(ok) / 13:.2f}" if len(ok) == 13 else "—"
        print(f"| {n} | " + " | ".join("—" if c is None else f"{c:.2f}" for c in cells) + f" | {mean} | {len(ok)} |")


print("## FS-B, with context (score = 100 x mean over the full official _e test set)")
table(False, NAMES)
print("\n## FS-B, WITHOUT context")
table(True, NAMES)

print("\n## 3a: cells present in both directories (new evaluator vs existing 4-task results)")
for k, v in sorted(origin.items()):
    if "also" in v:
        print(k, v)

print("\n## 3b: released FS-B-743M (relB) vs paper Table 33")
print("| task | ours | paper | diff | n | truncated | first tok newline/eos |")
print("|---|---|---|---|---|---|---|")
tot = []
for t, s, p in zip(TASKS, SHORT, PAPER):
    r = runs.get(("relB", t, False))
    if r:
        tot.append(r["summ"]["score"])
        fn = sum(bool(e.get("first_token_newline_or_eos")) for e in r["ex"].values()) if "first_token_newline_or_eos" in next(iter(r["ex"].values())) else "n/a"
        print(f"| {s} | {r['summ']['score']:.2f} | {p:.1f} | {r['summ']['score'] - p:+.2f} | {r['summ']['n']} | {r['trunc']} | {fn} |")
if len(tot) == 13:
    print(f"| mean | {sum(tot) / 13:.2f} | 13.27 | {sum(tot) / 13 - 13.27:+.2f} | | | |")


def paired(A, B, noctx=False, noctxB=None):
    # treatment-minus-control per task: paired bootstrap over examples (clusters = shared document), seeds pooled
    noctxB = noctx if noctxB is None else noctxB
    out = {}
    for t in TASKS:
        ra = [runs.get((n, t, noctx)) for n in A]; rb = [runs.get((n, t, noctxB)) for n in B]
        if any(r is None for r in ra + rb):
            continue
        idx = sorted(set.intersection(*[set(r["ex"]) for r in ra + rb]))
        d = {i: 100 * (sum(r["ex"][i]["score"] for r in ra) / len(ra) - sum(r["ex"][i]["score"] for r in rb) / len(rb)) for i in idx}
        groups = defaultdict(list)
        for i in idx:
            groups[ra[0]["ex"][i]["document_sha256"]].append(d[i])
        g = list(groups.values()); rng = random.Random(20260928); bs = []
        for _ in range(RES):
            tot = n = 0
            for _ in range(len(g)):
                x = g[rng.randrange(len(g))]; tot += sum(x); n += len(x)
            bs.append(tot / n)
        out[t] = (sum(d.values()) / len(d), sorted(bs)[int(.025 * RES)], sorted(bs)[int(.975 * RES)], bs)
    if len(out) == len(TASKS):
        m = sorted(sum(out[t][3][k] for t in TASKS) / len(TASKS) for k in range(RES))   # tasks resampled independently
        out["mean13"] = (sum(out[t][0] for t in TASKS) / len(TASKS), m[int(.025 * RES)], m[int(.975 * RES)], None)
        T12 = [t for t in TASKS if t != "samsum"]   # samsum is not official-faithful for arms whose first token is a newline
        m = sorted(sum(out[t][3][k] for t in T12) / 12 for k in range(RES))
        out["mean12"] = (sum(out[t][0] for t in T12) / 12, m[int(.025 * RES)], m[int(.975 * RES)], None)
    return out


def show(label, o):
    if not o:
        return
    print(f"\n### {label}")
    print("| task | diff | 95% CI | excludes 0 |")
    print("|---|---|---|---|")
    for t, s in list(zip(TASKS, SHORT)) + [("mean13", "MEAN (13)"), ("mean12", "MEAN (12, no SAMSum)")]:
        if t in o:
            m, lo, hi, _ = o[t]
            print(f"| {s} | {m:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {'YES' if lo > 0 or hi < 0 else ''} |")


print("\n## treatment minus control (paired bootstrap over examples, clusters = shared document, 95% CI, 5000 resamples)")
for label, A, B in [("synthdiv (2 seeds) - ctrl (2 seeds)", ["zb_synthdiv", "zb2_synthdiv"], ["zb_ctrl", "zb2_ctrl"]),
                    ("tlce (2 seeds) - ctrl (2 seeds)", ["zb_tlce", "zb2_tlce"], ["zb_ctrl", "zb2_ctrl"]),
                    ("synthsep (2 seeds) - ctrl (2 seeds)", ["zb_synthsep", "zb2_synthsep"], ["zb_ctrl", "zb2_ctrl"]),
                    ("synthsep (2 seeds) - synthdiv (2 seeds)", ["zb_synthsep", "zb2_synthsep"], ["zb_synthdiv", "zb2_synthdiv"]),
                    ("zb_synthsep_p10 - zb_ctrl (1 seed)", ["zb_synthsep_p10"], ["zb_ctrl"]),
                    ("ctrl weight 3 (2 seeds) - ctrl weight 9 (2 seeds)", ["zb_ctrl_b3k", "zb2_ctrl_b3k"], ["zb_ctrl", "zb2_ctrl"]),
                    ("mixck (2 seeds) - ctrl (2 seeds)", ["zc_mixck", "zc2_mixck"], ["zb_ctrl", "zb2_ctrl"]),
                    ("mixck weight 3 (2 seeds) - ctrl (2 seeds)", ["zc_mixck_b3", "zc2_mixck_b3"], ["zb_ctrl", "zb2_ctrl"]),
                    ("synthsep weight 3 (2 seeds) - ctrl (2 seeds)", ["zb_synthsep_b3", "zb2_synthsep_b3"], ["zb_ctrl", "zb2_ctrl"]),
                    ("synthsep weight 3 (2 seeds) - ctrl weight 3 (2 seeds)", ["zb_synthsep_b3", "zb2_synthsep_b3"], ["zb_ctrl_b3k", "zb2_ctrl_b3k"]),
                    ("synthsep 10% (2 seeds) - ctrl (2 seeds)", ["zb_synthsep_p10", "zb2_synthsep_p10"], ["zb_ctrl", "zb2_ctrl"]),
                    ("zb2_ctrl_b3k - zb2_ctrl (1 seed)", ["zb2_ctrl_b3k"], ["zb2_ctrl"]),
                    ("seed noise, weight 3: zb2_ctrl_b3k - zb_ctrl_b3k", ["zb2_ctrl_b3k"], ["zb_ctrl_b3k"]),
                    ("zb_ctrl_b3k - zb_ctrl (1 seed)", ["zb_ctrl_b3k"], ["zb_ctrl"]),
                    ("zb_synthconf - zb_ctrl (1 seed)", ["zb_synthconf"], ["zb_ctrl"]),
                    ("zb_synthconf - zb_synthdiv (1 seed)", ["zb_synthconf"], ["zb_synthdiv"]),
                    ("zb_synthdiv - zb_ctrl", ["zb_synthdiv"], ["zb_ctrl"]),
                    ("zb2_synthdiv - zb2_ctrl", ["zb2_synthdiv"], ["zb2_ctrl"]),
                    ("zb_tlce - zb_ctrl", ["zb_tlce"], ["zb_ctrl"]),
                    ("zb2_tlce - zb2_ctrl", ["zb2_tlce"], ["zb2_ctrl"]),
                    ("seed noise: zb2_ctrl - zb_ctrl", ["zb2_ctrl"], ["zb_ctrl"]),
                    ("ctrl (2 seeds) - relB (released)", ["zb_ctrl", "zb2_ctrl"], ["relB"])]:
    show(label, paired(A, B))

print("\n## relB: with context minus without context (paired bootstrap, same examples)")
show("relB with - without", paired(["relB"], ["relB"], False, True))

print("\n## samsum: examples whose first generated token is newline/EOS (official pred.py forbids it; see CHANGES.md)")
for n in NAMES:
    r = runs.get((n, "samsum", False))
    if r:
        ex = r["ex"].values()
        rest = [runs.get((n, t, False)) for t in TASKS if t != "samsum"]      # a row with a missing cell has no mean
        mean12 = f"{sum(x['summ']['score'] for x in rest) / 12:.2f}" if all(rest) else "n/a (row incomplete)"
        print(f"{n}: {sum(bool(e.get('first_token_newline_or_eos')) for e in ex)}/{len(ex)}; empty scored string: {sum(not e['scored_prediction'].strip() for e in ex)}; "
              f"12-task mean without samsum: {mean12}")
