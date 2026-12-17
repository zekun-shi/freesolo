"""Run FreeSolo's train_dist.py with the research long-range branch patched in.
RLR_OPTS (json): research_lr options. SYNTH_P (float): fraction of training chunks replaced by synthetic
key-value recall sequences (SYNTH_MODULE, a generator of experiments/recall_cpt). All other arguments go to train_dist.py unchanged."""
import json, os, runpy, sys
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.join(os.path.dirname(_here), "recall_cpt")]      # the data generators live in recall_cpt
import numpy as np
import torch
import research_lr
import experiments.scaling.train_dist as _td
if os.environ.get("RLR_SKIP"):                      # unpatched repo operator (the reference CPT flags) + optional synthetic data
    print("[research_lr] skipped: the repo's own operator is used unchanged", flush=True)
else:
    opts = research_lr.install_class(**json.loads(os.environ.get("RLR_OPTS", "{}")))
    print(f"[research_lr] long-range branch patched: { {k: v for k, v in opts.items() if k != 'stats'} }", flush=True)
sys.argv = [_td.__file__] + sys.argv[1:]
SYNTH_P = float(os.environ.get("SYNTH_P", "0"))
TLCE = float(os.environ.get("TLCE_THRESH", "0"))
if TLCE > 0:   # model-based long-context weights (thresholded LongCE): key tokens = log p_full - log p_local(512 window) > TLCE nats
    from experiments.scaling.model import FreeSoloLM as _LM
    _reg = {}
    _lm_init = _LM.__init__

    def _init_reg(self, *a, **k):
        _lm_init(self, *a, **k); _reg["m"] = self
    _LM.__init__ = _init_reg
    _om, _ol = _td.far_recall_masks, _td.far_recall_loss

    def _masks(x, y, *a, **k):
        _reg["x"] = x
        return _om(x, y, *a, **k)

    def _loss(logits, y, far, sw, beta, beta_sw):
        with torch.no_grad():
            m = _reg["m"]; prev = _td.set_long_range_disabled(m, True)
            try:
                ll = m(_reg["x"])
            finally:
                _td.restore_long_range(prev)
            lf = torch.log_softmax(logits.float(), -1).gather(-1, y[..., None])[..., 0]
            lo = torch.log_softmax(ll.float(), -1).gather(-1, y[..., None])[..., 0]
            key = (lf - lo) > TLCE
        return _ol(logits, y, key, torch.zeros_like(key), beta, 0.0)
    _td.far_recall_masks, _td.far_recall_loss = _masks, _loss
    print(f"[tlce] key tokens = full-minus-local log-prob > {TLCE} nats replace the text-derived far-recall mask", flush=True)
if SYNTH_P > 0:
    synth_data = __import__(os.environ.get("SYNTH_MODULE", "synth_recall_sep"))
    _orig_iter = _td.DistPreTokenizedDataset.__iter__

    def _iter(self):
        if self.val_split:
            yield from _orig_iter(self)
            return
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("fla-hub/transformer-1.3B-100B")
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(1000003 * (self.seed + 1) + 7919 * self.rank + (wi.id if wi is not None else 0))
        for x, y in _orig_iter(self):
            if rng.random() < SYNTH_P:
                chunk = np.concatenate([x.numpy(), y.numpy()[-1:]])
                seq = synth_data.make_synth(chunk, rng, tok)
                x, y = torch.from_numpy(seq[:-1].copy()), torch.from_numpy(seq[1:].copy())
            yield x, y

    _td.DistPreTokenizedDataset.__iter__ = _iter
    print(f"[synth] {SYNTH_P:.0%} of training chunks carry synthetic key-value recall", flush=True)
    _td.main()
elif TLCE > 0:
    _td.main()
else:
    runpy.run_path(_td.__file__, run_name="__main__")
