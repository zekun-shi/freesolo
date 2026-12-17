"""13-task RULER generation with the research operator (probes/research_lr.py), repo scorer and repo generation limits,
using the operator's generation cache (the long range of a new token is computed for that token only).

  python -u gen_rlr.py --ckpt_dir <dir or stripped copy> --config_json <released config.json> --opts '<research_lr options json>' \
         --lengths 8192,16384 --out results/<name>.json [--carry_from <trained>/model.safetensors] [--capped]
  python -u gen_rlr.py ... --verify_cache 20      (greedy outputs with and without the cache must be identical)

Trained carried-selection arms: strip the gate parameters first (probes/strip_gates.py) and pass --carry_from."""
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--ckpt_dir", required=True); p.add_argument("--config_json", required=True)
p.add_argument("--ruler", required=True, help="RULER data directory: L<length>/<task>/validation.jsonl")
p.add_argument("--probes", default=os.path.dirname(os.path.abspath(__file__)))
p.add_argument("--opts", default="{}", help="research_lr options (json)")
p.add_argument("--carry_from", default="")
p.add_argument("--rule_json", default="", help="origin heads, agreement count and habit share from a stored rule file (read at run time)")
p.add_argument("--fsb_tau_text", default="", help="selector fsb: uint16 token file; per-head tau = median key-norm ceiling over 8 windows of 4096")
p.add_argument("--lb_start", type=int, default=0, help="LongBench: skip the first n examples (then take --limit)")
p.add_argument("--tasks", default="niah_single_1,niah_single_2,niah_single_3,niah_multikey_1,niah_multikey_2,niah_multikey_3,"
                                  "niah_multivalue,niah_multiquery,vt,cwe,fwe,qa_1,qa_2")
p.add_argument("--lengths", default="8192"); p.add_argument("--limit", type=int, default=100)
p.add_argument("--capped", action="store_true", help="lower generation caps (needle 16 / 48, cwe 80, fwe 30) instead of the repo limits")
p.add_argument("--no_cache", action="store_true")
p.add_argument("--verify_cache", type=int, default=0)
p.add_argument("--longbench", default="", help="LongBench-E data dir: score with the project's evaluator functions (prompts, truncation, limits, scorers)")
p.add_argument("--lb_eval", default=""); p.add_argument("--lb_tree", default=""); p.add_argument("--lb_wheels", default="")
p.add_argument("--lb_tasks", default="qasper,multifieldqa_en,hotpotqa,2wikimqa,trec,triviaqa,passage_retrieval_en,samsum,lcc,repobench-p")
p.add_argument("--input_limit", type=int, default=32768)
p.add_argument("--name", default="run"); p.add_argument("--out", required=True)
a = p.parse_args()
a.out = os.path.abspath(a.out)
sys.path.insert(0, a.probes); os.chdir(a.probes)
from pathlib import Path
from experiments.scaling.hub import configure, load_native, file_sha256
folder = Path(a.ckpt_dir); config = json.load(open(a.config_json)); sha = file_sha256(folder / "model.safetensors"); config["weights_sha256"] = sha
configure("fs", False, "cuda")
import torch
from transformers import AutoTokenizer
import research_lr, eval_ruler as _er
torch.backends.cuda.matmul.allow_tf32 = False
tok = AutoTokenizer.from_pretrained(config["tokenizer"])
maxlen = max(int(v) for v in a.lengths.split(",")) + 512
model, _ = load_native(folder, dict(config, variant="fs"), device="cuda", max_seq_len=maxlen, weights_sha256=sha)
from experiments.scaling.longctx_infer import extend_rope_cache
extend_rope_cache(model, maxlen)
opts = json.loads(a.opts)
if a.carry_from:
    opts["carry_from"] = a.carry_from
if a.rule_json:
    r_ = json.load(open(a.rule_json))
    opts.update(origin_heads=r_["origin"].split(","), carry_agree=r_["agree"], carry_habit=r_["habit"])
if opts.get("selector") == "fsb" and not opts.get("fsb_tau"):
    import numpy as np
    mm_ = np.memmap(a.fsb_tau_text, dtype=np.uint16, mode="r"); rg_ = np.random.default_rng(1234); st_ = {}
    research_lr.install(model, norm_store=st_)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j_ in rg_.integers(0, len(mm_) // 4096 - 1, 8):
            model(torch.from_numpy(np.asarray(mm_[j_ * 4096:(j_ + 1) * 4096], dtype=np.int64)).cuda()[None])
    opts["fsb_tau"] = [torch.cat(st_[l_], 1).median(1).values.tolist() for l_ in range(len(model.blocks))]
    print("fsb tau, layer 0:", [round(v, 3) for v in opts["fsb_tau"][0]], flush=True)
CAPS = {"niah_single_1": 16, "niah_single_2": 16, "niah_single_3": 48, "niah_multikey_1": 16, "niah_multikey_2": 16, "niah_multikey_3": 48,
        "niah_multivalue": 48, "niah_multiquery": 48, "vt": 30, "cwe": 80, "fwe": 30, "qa_1": 32, "qa_2": 32}
cap = (lambda t: CAPS[t]) if a.capped else _er.max_new_for


@torch.no_grad()
def greedy(ids, n_new, refs=None, metric=None, cache=True):
    st = {}
    research_lr.install(model, stats=st, gen_cache=cache, **opts)
    research_lr.reset_gen_cache(model)
    x = torch.tensor(ids, dtype=torch.long, device="cuda")[None]
    out = []
    greedy.logits = []
    for _ in range(n_new):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x)[0, -1].float()
        nxt = int(lg.argmax())
        greedy.logits.append(lg.cpu())
        if nxt == 2:
            break
        out.append(nxt)
        if refs is not None and _er.score_one(tok.decode(out, skip_special_tokens=True), refs, metric) >= 1.0:
            break
        x = torch.cat([x, torch.tensor([[nxt]], device="cuda")], 1)
    research_lr.reset_gen_cache(model)
    return out, st


if a.verify_cache:
    L = int(a.lengths.split(",")[0])
    tasks = [t for t in a.tasks.split(",") if os.path.exists(f"{a.ruler}/L{L}/{t}/validation.jsonl")]
    same = tot = 0; t_c = t_u = 0.0; bad = []
    for i in range(a.verify_cache):
        t = tasks[i % len(tasks)]
        r = [json.loads(v) for v in open(f"{a.ruler}/L{L}/{t}/validation.jsonl")][i // len(tasks)]
        ids = tok.encode(r["input"] + r.get("answer_prefix", ""))
        t0 = time.time(); oc, _ = greedy(ids, 24, cache=True); lc = greedy.logits; t1 = time.time()
        ou, _ = greedy(ids, 24, cache=False); lu = greedy.logits; t2 = time.time()
        tot += 1; same += oc == ou; t_c += t1 - t0; t_u += t2 - t1
        k = next((j for j in range(min(len(oc), len(ou))) if oc[j] != ou[j]), min(len(oc), len(ou)) - 1)     # first differing step
        dmax = max(float((lc[j] - lu[j]).abs().max()) for j in range(k + 1))                                   # same inputs up to step k
        maxdiff = max(maxdiff, dmax) if "maxdiff" in dir() else dmax
        if oc != ou:
            top2 = lu[k].topk(2).values
            bad.append({"task": t, "step": k, "top2_margin_uncached": round(float(top2[0] - top2[1]), 4), "max_logit_diff_up_to_step": round(dmax, 4),
                        "cached": tok.decode(oc), "uncached": tok.decode(ou)})
        print(f"{t} #{i}: identical {oc == ou} | cached {t1 - t0:.1f}s uncached {t2 - t1:.1f}s | {tok.decode(oc)[:50]!r}", flush=True)
    res = {"opts": opts, "length": L, "prompts": tot, "identical_greedy_outputs": same, "seconds_cached": round(t_c, 1), "seconds_uncached": round(t_u, 1),
           "max_logit_diff_on_identical_prefixes": round(maxdiff, 4), "differences": bad}
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "differences"})); print("DONE"); sys.exit(0)

if a.longbench:
    import importlib.util, types as _t
    os.environ["LB13_FS_TREE"] = a.lb_tree
    _keep = os.environ.get("FS_FUSED_ATTN")
    spec = importlib.util.spec_from_file_location("lb13eval", a.lb_eval); ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    if _keep is not None:
        os.environ["FS_FUSED_ATTN"] = _keep
    for w_ in sorted(os.listdir(a.lb_wheels)):
        sys.path.insert(0, os.path.join(a.lb_wheels, w_))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res.setdefault("_meta", {"ckpt": str(folder), "sha": sha, "opts": opts, "input_limit": a.input_limit, "limit": a.limit, "evaluator": a.lb_eval})
    for task in a.lb_tasks.split(","):
        key = f"{task}|{a.name}"
        if key in res:
            continue
        ns = _t.SimpleNamespace(data=a.longbench, task=task, pilot=False, limit=a.lb_start + a.limit, shard=0, shards=1, input_limit=a.input_limit, without_context=False)
        ex = {}; t0 = time.time()
        for pos_, (item, metric) in enumerate(ev.longbench_records(ns, tok)):
            if pos_ < a.lb_start:
                continue
            if len(item["tokens"]) + item["max_new"] > maxlen - 8:
                continue
            out, _ = greedy(item["tokens"], item["max_new"], cache=True)
            pred = tok.decode(out, skip_special_tokens=True)
            sp = pred.lstrip("\n").split("\n")[0] if item["first_line"] else pred
            sc = max((metric(sp, ans, all_classes=item["all_classes"]) for ans in item["answers"]), default=0.0)
            ex[str(item["index"])] = {"score": float(sc), "document_sha256": item["document_sha256"], "prompt_tokens": len(item["tokens"]), "prediction": pred[:400]}
        res[key] = {"n": len(ex), "score": round(100 * sum(e_["score"] for e_ in ex.values()) / max(len(ex), 1), 3), "seconds": round(time.time() - t0), "ex": ex}
        print(key, json.dumps({k: v for k, v in res[key].items() if k != "ex"}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("DONE"); sys.exit(0)

res = json.load(open(a.out)) if os.path.exists(a.out) else {}
res.setdefault("_meta", {"ckpt": str(folder), "sha": sha, "opts": opts, "capped": a.capped, "cache": not a.no_cache, "limit": a.limit})
for L in [int(v) for v in a.lengths.split(",")]:
    for task in a.tasks.split(","):
        key = f"{task}|L{L}|{a.name}"
        fp = f"{a.ruler}/L{L}/{task}/validation.jsonl"
        if key in res or not os.path.exists(fp):
            continue
        rows = [json.loads(v) for v in open(fp)][:a.limit]
        metric = _er.scorer_for(task)
        t0 = time.time(); sc = 0.0; ex = []; act = pos = 0.0
        for r in rows:
            out, st = greedy(tok.encode(r["input"] + r.get("answer_prefix", "")), cap(task), r["outputs"], metric, cache=not a.no_cache)
            pred = tok.decode(out, skip_special_tokens=True)
            s_ = _er.score_one(_er.postprocess_pred(pred), r["outputs"], metric)
            sc += s_; ex.append({"pred": pred[:300], "score": s_}); act += st.get("carry_active", 0.0); pos += st.get("carry_positions", 0.0)
        res[key] = {"n": len(rows), "score": round(100 * sc / len(rows), 2), "seconds": round(time.time() - t0),
                    "offered_fraction": round(act / pos, 4) if pos else 0.0, "examples": ex}
        print(key, json.dumps({k: v for k, v in res[key].items() if k != "examples"}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
print("DONE")
