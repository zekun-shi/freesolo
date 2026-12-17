"""Pre-registered LongBench-E confirmation of the ADDING form: fresh sets F1 zb2_synthsep 0-99,
F2 zb_synthsep_b3 0-99, F3 zb_synthsep 100-199. Differences pooled over checkpoint-examples per task, bootstrap over documents, tasks equal."""
import json, glob, random, collections
D = "results/"                      # directory with the lb_<set>_<form>_<task>.json files written by gen_rlr.py --longbench
SETS = {"F1 zb2_synthsep": "lb_zb2_synthsep_s0", "F2 zb_synthsep_b3": "lb_zb_synthsep_b3_s0", "F3 zb_synthsep 100-199": "lb_zb_synthsep_s100"}
def load(p):
    o = {}
    for form in ("native", "add"):
        for f in glob.glob(f"{D}{p}_{form}_*.json"):
            for k, v in json.load(open(f)).items():
                if k != "_meta": o[(k.split("|")[0], form)] = v["ex"]
    return o
def stat(names):
    R = {n: load(SETS[n]) for n in names}; T = sorted({t for r in R.values() for t, _ in r}); bss = {}; M = {}; N = {}
    for t in T:
        g = collections.defaultdict(list)
        for r in R.values():
            a, b = r[(t, "add")], r[(t, "native")]; assert set(a) == set(b)
            for i in a: g[a[i]["document_sha256"]].append(100 * (a[i]["score"] - b[i]["score"]))
        g = list(g.values()); rng = random.Random(20260928); bs = []
        for _ in range(5000):
            s = n = 0
            for _ in range(len(g)): x = g[rng.randrange(len(g))]; s += sum(x); n += len(x)
            bs.append(s / n)
        bss[t] = bs; N[t] = sum(map(len, g)); M[t] = sum(map(sum, g)) / N[t]
    assert len(T) == 10, T
    m = sorted(sum(bss[t][k] for t in T) / 10 for k in range(5000))
    return T, M, N, {t: (sorted(bss[t])[125], sorted(bss[t])[4875]) for t in T}, (sum(M.values()) / 10, m[125], m[4875])
if __name__ == "__main__":
    for n in SETS: s = stat([n]); print(f"{n:26s} mean of 10: {s[4][0]:+.2f} [{s[4][1]:+.2f}, {s[4][2]:+.2f}]")
    T, M, N, C, m = stat(list(SETS)); print("\nPOOLED FRESH")
    for t in T: print(f"  {t:22s} n={N[t]} {M[t]:+.2f} [{C[t][0]:+.2f}, {C[t][1]:+.2f}]")
    print(f"  MEAN {m[0]:+.2f} [{m[1]:+.2f}, {m[2]:+.2f}]  ->", "no material held-out cost (interval above -1.0)" if m[1] > -1 else "a cost" if m[2] < 0 else "inconclusive")
