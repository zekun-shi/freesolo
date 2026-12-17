"""Write a copy of a checkpoint without the research-operator parameters (keys containing lr_group_), which the repo loader rejects.
usage: strip_gates.py <ckpt_dir> <out_dir>     then evaluate <out_dir> with carry_from / temp_from = <ckpt_dir>/model.safetensors"""
import os, sys
from safetensors.torch import load_file, save_file
src, dst = sys.argv[1], sys.argv[2]
sd = load_file(os.path.join(src, "model.safetensors"))
keep = {k: v for k, v in sd.items() if "lr_group_" not in k}
os.makedirs(dst, exist_ok=True)
save_file(keep, os.path.join(dst, "model.safetensors"))
print(f"kept {len(keep)} of {len(sd)} tensors; dropped: {sorted(k for k in sd if k not in keep)[:6]} ...")
