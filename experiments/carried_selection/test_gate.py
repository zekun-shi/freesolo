"""usage: test_gate.py CKPT_DIR CONFIG_JSON THIS_DIR TOKENS_U16.bin     (run from the repository root, root on PYTHONPATH, one GPU)
Gate for launching arms with carry_content / carry_emit_fixed. Asserts (exit 1 on failure):
 1 closed gates (theta = phi = 0) reproduce the default research operator exactly, eval and train mode;
 2 causality with theta = 0.5 gate and a content slope;  3 the slope changes the output;  4 theta and phi get non-zero gradients."""
import json, os, sys
ck, cfg, probes, binf = sys.argv[1:5]
sys.path.insert(0, probes); os.chdir(probes)
from pathlib import Path
import numpy as np, torch
from experiments.scaling.hub import configure, load_native, file_sha256
config = json.load(open(cfg)); sha = file_sha256(Path(ck) / "model.safetensors"); config["weights_sha256"] = sha
configure("fs", False, "cuda")
torch.backends.cuda.matmul.allow_tf32 = False
import research_lr
model, _ = load_native(Path(ck), dict(config, variant="fs"), device="cuda", max_seq_len=4160, weights_sha256=sha)
H = model.blocks[0].attn.fsattn.n_heads
CAR = dict(carry=1, carry_replace=False, carry_content=True, carry_emit_fixed=True, origin_selector="maxsim", origin_shortlist=64,
           carry_agree=3.0, origin_heads=["7.15", "8.2", "8.11", "9.10", "10.5", "10.9", "10.15", "13.9"])
def gates(th, ph, grad=False):
    for b in model.blocks:
        at = b.attn.fsattn
        for nm, v in (("accept", th), ("slope", ph), ("emit", 0.0)):
            at.__dict__["lr_group_carry_" + nm] = torch.full((H,), float(v), device="cuda", requires_grad=grad and nm != "emit")
def fwd(x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x).float()
mm = np.memmap(binf, dtype=np.uint16, mode="r")
X = [torch.from_numpy(np.asarray(mm[i * 900001:i * 900001 + 4096], dtype=np.int64)).cuda()[None] for i in range(3)]
d = lambda a, b: float((a - b).abs().max()); bad = []
for i, x in enumerate(X):
    with torch.no_grad():
        research_lr.install(model); base = fwd(x)
        research_lr.install(model, **CAR); gates(0, 0); c1 = fwd(x); model.train(); c2 = fwd(x); model.eval()
        gates(.005, 0); o1 = fwd(x); gates(.005, .005); o2 = fwd(x)
        x2 = x.clone(); x2[0, 2500:] = torch.randint(5, 31000, (1596,), device="cuda"); o3 = fwd(x2)
    r = dict(batch=i, closed_eval=d(c1, base), closed_train=d(c2, base), open_vs_base=d(o1, base), slope_effect=d(o2, o1), causal=d(o2[:, :2500], o3[:, :2500]))
    print(r, flush=True)
    if r["closed_eval"] or r["closed_train"] or r["causal"] or not r["open_vs_base"] or not r["slope_effect"]: bad.append(r)
torch.cuda.empty_cache(); model.train(); gates(0, 0, True)
for b in model.blocks: b.attn.fsattn.recompute_long_range = True      # as in training: the long-range branch is checkpointed
for p in model.parameters(): p.requires_grad_(False)
model.tok_emb.weight.requires_grad_(True) if hasattr(model, "tok_emb") else None
x = X[0]; lg = fwd(x); torch.nn.functional.cross_entropy(lg[0, :-1], x[0, 1:]).backward()
g = {nm: sum(int((b.attn.fsattn.__dict__["lr_group_carry_" + nm].grad is not None) and bool(b.attn.fsattn.__dict__["lr_group_carry_" + nm].grad.abs().sum() > 0)) for b in model.blocks) for nm in ("accept", "slope")}
print("layers with non-zero gate gradient", g)
if not g["accept"] or not g["slope"]: bad.append(g)
print("peak GiB", torch.cuda.max_memory_allocated() / 2**30)
print("FAILED" if bad else "PASSED"); sys.exit(1 if bad else 0)
