import argparse, ast, hashlib, importlib.metadata, json, os, re, string, sys, time
os.environ.pop("FS_FUSED_ATTN", None)
import torch
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
# longbench13 [C1]: this copy lives outside the author's tree; the tree is named by LB13_FS_TREE
_HERE = os.path.abspath(os.environ["LB13_FS_TREE"])
sys.path.insert(0, os.path.join(_HERE, "experiments", "scaling"))
sys.path.insert(0, _HERE)
import longctx_infer as _lci
from kv_cache import cached_generate
from decode_graph import graphed_generate

TOK_NAME = "fla-hub/transformer-1.3B-100B"
ROOT = Path(_HERE)
_ENV_PREFIXES = ("FS_", "FSB_", "FSL_", "KV_", "PYTORCH_CUDA", "CUDA_VISIBLE_DEVICES")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes():
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths += sorted((ROOT / "experiments/scaling").glob("*.py"))
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def official_metrics(path):
    # exec only the required scorer definitions of the pinned metrics.py, skipping the
    # unused Chinese (jieba) imports; scoring itself is not rewritten
    # longbench13 [C2]: + count_score, retrieval_score, classification_score, rouge_score (needs rouge.Rouge)
    from fuzzywuzzy import fuzz
    from rouge import Rouge
    tree = ast.parse(Path(path).read_text())
    names = {"normalize_answer", "f1_score", "qa_f1_score", "code_sim_score",
             "count_score", "retrieval_score", "classification_score", "rouge_score"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == names
    module = ast.Module(body=nodes, type_ignores=[])
    namespace = dict(re=re, string=string, Counter=Counter, fuzz=fuzz, Rouge=Rouge)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def official_eval_protocol(path):
    # longbench13 [C3]: read the task -> metric table (dataset2metric) and the list of tasks whose prediction
    # is cut to its first line before scoring, from the pinned official eval.py instead of restating them
    tree = ast.parse(Path(path).read_text())
    table = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and [getattr(t, "id", None) for t in node.targets] == ["dataset2metric"]]
    assert len(table) == 1 and isinstance(table[0], ast.Dict)
    dataset2metric = {k.value: v.id for k, v in zip(table[0].keys, table[0].values)}
    first_line = set()
    for function in tree.body:
        if isinstance(function, ast.FunctionDef) and function.name in ("scorer", "scorer_e"):
            tests = [n.test for n in ast.walk(function) if isinstance(n, ast.If)
                     and ast.unparse(n.body[0]) == "prediction = prediction.lstrip('\\n').split('\\n')[0]"]
            assert len(tests) == 1 and ast.unparse(tests[0].left) == "dataset" and isinstance(tests[0].ops[0], ast.In)
            first_line.add(tuple(ast.literal_eval(tests[0].comparators[0])))
    assert len(first_line) == 1, first_line   # scorer and scorer_e agree
    return dataset2metric, set(first_line.pop())


def load_fs(args):
    _lci.MODEL_CONFIGS[args.config]["vocab_size"] = 32000
    prune = int(args.architecture == "FS-L")
    os.environ["FS_PRUNE_KERNEL"] = str(prune)
    os.environ["FS_PRUNE_POOL"] = str(args.pool if prune else 0)
    os.environ["FS_PRUNE_WINDOW"] = "8"
    os.environ["FS_PRUNE_BLKCHUNK"] = "16"
    os.environ["FS_STRICT_CAUSAL"] = "1"
    os.environ["FS_FUSED_ATTN"] = "0"
    os.environ["FS_FUSED_SELECT"] = "0"
    os.environ["FSL_LINEAR_CACHE"] = str(prune)
    kw = dict(window_size=512, long_range_variant="cell_topk", cell_stride=32, cell_topk=4,
              cell_select="score", sel_strict_causal=1, use_rope=True, fs_uniform_sr=True,
              rope_long_range=False, cell_prune_kernel=prune, cell_prune_pool=args.pool if prune else 0,
              cell_prune_window=8, cell_prune_blkchunk=16, fs_fused_attn=0)
    is_fsb = args.architecture in ("FS-B", "FS-B-single-forest")
    if is_fsb:
        kw.update(fsb_enabled=True, fsb_policy="fixed", fsb_width=4, fsb_delta=0,
                  fsb_tree="forest", fsb_node_score="bound", fsb_bound_radius_coef=8.0,
                  fsb_leaf_radius=0, fsb_prefill_blkchunk=32)
    if args.architecture == "FS-B":
        kw.update(fsb_width=16, fsb_read_top=4, fsb_rerank_score="lse_pos",
                  fsb_rerank_query="raw", fsb_union_width=16, fsb_union_tau_quantile=0.5)
    model = _lci.load_model(None, config=args.config, attn_type="fsattn", device="cuda",
                            max_seq_len=4096, **kw).eval()
    state = _lci._clean_keys(_lci._unwrap_state_dict(_lci._load_raw_state_dict(args.checkpoint, "cpu")))
    if "lm_head.weight" not in state and model.lm_head.weight is model.tok_emb.weight:
        state["lm_head.weight"] = state["tok_emb.weight"]
    added = []
    if is_fsb:
        # the only new persistent state of the zero-converted FS checkpoint is a zero
        # admission threshold; no learned router
        for name, value in model.state_dict().items():
            if name.endswith(".fsb_tau") and name not in state:
                state[name] = torch.zeros_like(value, device="cpu")
                added.append(name)
    model.load_state_dict(state, strict=True)
    del state
    if is_fsb:
        for module in model.modules():
            if getattr(module, "fsb_enabled", False):
                module.fsb_tau.zero_()
    if args.architecture == "FS-B":
        from experiments.scaling.fsb_release import load_union_calibration
        checkpoint = Path(args.checkpoint)
        if checkpoint.is_dir():
            checkpoint /= "model.safetensors"
        load_union_calibration(model, args.fsb_union_tau_file,
                               checkpoint_sha256=digest(checkpoint), quantile=0.5)
    if args.weight_dtype != "float32":
        for parameter in model.parameters():
            parameter.data = parameter.data.to(getattr(torch, args.weight_dtype))
    return model, {"attention": kw, "added_zero_tau_buffers": added,
                   "parameters": sum(p.numel() for p in model.parameters())}


def fs_decode_mode(args, prompt_length):
    if args.architecture == "FS-L":
        return "bounded_graph" if args.graph and prompt_length >= 512 else "bounded_eager"
    return "cached"


def generate_fs(model, ids, max_new, args, eos):
    if fs_decode_mode(args, ids.numel()) == "bounded_graph":
        return graphed_generate(model, ids, max_new, dtype="bfloat16",
                                eos_token_id=eos, linear=True)
    return cached_generate(model, ids, max_new, dtype="bfloat16", eos_token_id=eos,
                           linear=args.architecture == "FS-L",
                           lean_prefill=args.architecture != "FS-L" and ids.numel() >= 16384,
                           prefill_chunk_size=2048)


def longbench_records(args, tok):
    directory = Path(args.data)
    metadata = json.loads((directory / "manifest.json").read_text())
    data_path = directory / (args.task + "_e.jsonl")
    assert digest(data_path) == metadata["files"][data_path.name]
    for name, expected in metadata["files"].items():
        if name.startswith("protocol/"):
            assert digest(directory / name) == expected
    # longbench13 [C5]: split on b"\n" only, as the preparer does; str.splitlines() also splits on the raw
    # U+2028 / U+0085 characters inside triviaqa_e.jsonl and fails to parse it (identical for the other 12 files)
    records = [json.loads(line) for line in data_path.read_bytes().splitlines()]
    templates = json.loads((directory / "protocol/dataset2prompt.json").read_text())
    caps = json.loads((directory / "protocol/dataset2maxlen.json").read_text())
    indices = metadata["tasks"][args.task]["pilot_indices"] if args.pilot else list(range(len(records)))
    if args.limit:
        indices = indices[:args.limit]
    scorers = official_metrics(directory / "protocol/metrics.py")
    # longbench13 [C3]: metric and first-line rule from the pinned eval.py (was: repobench-p -> code_sim, else qa_f1)
    dataset2metric, first_line_tasks = official_eval_protocol(directory / "protocol/eval.py")
    metric = scorers[dataset2metric[args.task]]
    first_line = args.task in first_line_tasks
    for index in indices[args.shard::args.shards]:
        record = records[index]
        prompt_record = dict(record)
        if args.without_context:
            prompt_record["context"] = ""
        prompt = templates[args.task].format(**prompt_record)
        ids = tok.encode(prompt)
        full_length = len(ids)
        truncated = full_length > args.input_limit
        if truncated:
            half = args.input_limit // 2
            prompt = (tok.decode(ids[:half], skip_special_tokens=True)
                      + tok.decode(ids[-half:], skip_special_tokens=True))
            ids = tok.encode(prompt)
        yield dict(index=index, record_id=record.get("_id"), tokens=ids, prompt=prompt,
                   raw_tokens=full_length, truncated=truncated, benchmark_length=record["length"],
                   document_sha256=hashlib.sha256(record["context"].encode()).hexdigest(),
                   answers=record["answers"], max_new=caps[args.task],
                   all_classes=record["all_classes"], first_line=first_line), metric


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--architecture", choices=["FS", "FS-L", "FS-B", "FS-B-single-forest"], required=True)
    p.add_argument("--fsb-union-tau-file", help="portable union calibration JSON, required for two-forest FS-B")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="800m")
    p.add_argument("--pool", type=int, default=64)
    p.add_argument("--weight-dtype", default="float32")
    p.add_argument("--graph", action="store_true", help="bounded FS-L decode graph (FS-L only)")
    p.add_argument("--data", required=True, help="directory prepared by experiments/scaling/prepare_longbench.py")
    p.add_argument("--task", required=True)
    p.add_argument("--pilot", action="store_true", help="the manifest's length-stratified 50-example pilot subset")
    p.add_argument("--without-context", action="store_true", help="question-only qa or current-file-only code control")
    p.add_argument("--scorer-wheel", help="pinned, isolated fuzzywuzzy wheel; does not modify the shared environment")
    p.add_argument("--rouge-wheel", required=True,
                   help="longbench13 [C2]: isolated pure-python rouge wheel (official rouge_score); not installed")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--input-limit", type=int, default=32768)
    p.add_argument("--output", required=True)
    # carried selection (src/fsattn/fsb_carry.py): the only change of this copy against longbench13/eval_longbench13.py
    p.add_argument("--fsb-carry-rule", default=None, help="rule file (origin heads, agree, habit); unset = off")
    p.add_argument("--fsb-carry-mode", default="replace", choices=["replace", "add"])
    args = p.parse_args()
    if args.architecture == "FS-B" and not args.fsb_union_tau_file:
        p.error("FS-B requires --fsb-union-tau-file; the historical ablation is FS-B-single-forest")
    assert 0 <= args.shard < args.shards
    if args.graph and args.architecture != "FS-L":
        p.error("--graph here denotes the bounded FS-L graph, not the FS-B internal graph")
    if args.scorer_wheel:
        sys.path.insert(0, args.scorer_wheel)
    sys.path.insert(0, args.rouge_wheel)
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(TOK_NAME, trust_remote_code=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        def emit(record):
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
        hashes = source_hashes()
        emit(dict(kind="manifest", args=vars(args), source_hashes=hashes,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  hardware=torch.cuda.get_device_name(), eos=tok.eos_token_id,
                  tokenizer=TOK_NAME,
                  scorer_wheel_sha256=digest(args.scorer_wheel) if args.scorer_wheel else None,
                  source_revision=os.environ.get("FS_SOURCE_GIT"),
                  rouge_wheel_sha256=digest(args.rouge_wheel), evaluator="longbench13",
                  evaluator_sha256=digest(os.path.abspath(__file__)),
                  data_sha256=digest(Path(args.data) / "manifest.json")))
        model, load_info = load_fs(args)
        carry = None
        if args.fsb_carry_rule:
            assert args.architecture == "FS-B", "--fsb-carry-rule needs --architecture FS-B"
            from src.fsattn import fsb_carry
            carry = fsb_carry.install(model, args.fsb_carry_rule, mode=args.fsb_carry_mode)
            load_info["fsb_carry"] = {"rule": args.fsb_carry_rule, "rule_sha256": digest(args.fsb_carry_rule),
                                      "mode": args.fsb_carry_mode, "origin": carry.origin, "agree": carry.agree,
                                      "habit": carry.habit, "first_layer": carry.first}
        emit(dict(kind="load", **load_info, env={k: v for k, v in os.environ.items()
                  if k.startswith(_ENV_PREFIXES)},
                  fuzzywuzzy=importlib.metadata.version("fuzzywuzzy"),
                  rouge=importlib.metadata.version("rouge")))
        newline_id = tok.encode("\n", add_special_tokens=False)[-1]   # as pred.py's samsum stop token
        scores, prefix_scores = [], {}
        for item, metric in longbench_records(args, tok):
            ids = torch.tensor(item.pop("tokens"), dtype=torch.long)
            prompt = item.pop("prompt")
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            generated = generate_fs(model, ids, item["max_new"], args, tok.eos_token_id)
            generated_ids = generated[0, ids.numel():].tolist()
            offered = None
            if carry is not None:
                of = carry.offered_fraction(int(generated.shape[1]) - 1)
                offered = sum(of.values()) / len(of) if of else 0.0
            del generated
            torch.cuda.synchronize()
            prediction = tok.decode(generated_ids, skip_special_tokens=True)
            # longbench13 [C4]: official eval.py scorer: first line only for trec/triviaqa/samsum(/lsht), and
            # all_classes passed to every metric (only classification_score reads it)
            all_classes = item.pop("all_classes")
            scored_prediction = prediction.lstrip('\n').split('\n')[0] if item.pop("first_line") else prediction
            score = max((metric(scored_prediction, answer, all_classes=all_classes)
                         for answer in item["answers"]), default=0.0)
            scores.append(score)
            prefix_scores.setdefault(item["index"], []).append(score)
            emit(dict(kind="example", **item, prompt_tokens=ids.numel(), generated_ids=generated_ids,
                      decode_mode=fs_decode_mode(args, ids.numel()),
                      **({"carry_offered_fraction": offered} if offered is not None else {}),
                      prediction=prediction, score=score, seconds=time.perf_counter()-t0,
                      scored_prediction=scored_prediction,
                      first_token_newline_or_eos=bool(generated_ids) and generated_ids[0] in (newline_id, tok.eos_token_id),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      copies_other_value=any(v.lower() in prediction.lower()
                                             for v in item.get("other_values", [])),
                      prompt_text_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                      prompt_tokens_sha256=hashlib.sha256(
                          json.dumps(ids.tolist(), separators=(",", ":")).encode()).hexdigest()))
            print("PROGRESS", args.architecture, args.task, len(scores), score, flush=True)
            del ids
            torch.cuda.empty_cache()
        assert hashes == source_hashes(), "Source changed during evaluation"
        if not scores:
            raise RuntimeError("No evaluation examples")
        emit(dict(kind="summary", status="ok", n=len(scores), score=100*sum(scores)/len(scores),
                  n_prefixes=len(prefix_scores),
                  prefix_mean_score=100 * sum(sum(v) / len(v)
                                              for v in prefix_scores.values()) / len(prefix_scores)))
        print("COMPLETE", args.architecture, args.task, len(scores), flush=True)


if __name__ == "__main__":
    main()
