"""Run experiments/scaling/train_dist.py unchanged, with up to two additions selected by environment variables.

All command-line arguments are passed to train_dist.py as they are. Nothing in the model or the attention operator
is touched; with neither variable set this is exactly `python experiments/scaling/train_dist.py ...`.

SYNTH_P (float in [0, 1], default 0)
    Fraction of TRAINING chunks that are replaced by a synthetic version of themselves. The chunk's own natural text
    is kept as the haystack; `make_synth(chunk, rng, tok)` of the module named by SYNTH_MODULE splices facts into it
    and overwrites the tail with questions and answers (see synth_recall.py). Validation chunks are never changed.
    The decision and the generator use a numpy Generator seeded from (--seed, process rank, dataloader worker id),
    independent of the trainer's own chunk shuffling, so the order of natural chunks is the same with and without
    synthetic data.
SYNTH_MODULE (default "synth_recall")
    One of the generator modules in this directory: synth_recall, synth_recall_sep, synth_confusable,
    synth_aggregation, synth_chains_tables, synth_mix_recall_agg, synth_mix3.
SYNTH_TOKENIZER (default "fla-hub/transformer-1.3B-100B")
    Tokenizer used to encode the synthetic text (the corpus tokenizer).

TLCE_THRESH (float, default 0 = off)
    Thresholded long-context weighting in place of the text-derived far-recall mask. Requires --far_recall_beta > 0
    (that flag switches the weighted-loss path on in train_dist.py and supplies beta). For every micro-batch one
    extra forward pass is run without gradient with the long-range branch disabled (train_dist.set_long_range_disabled,
    i.e. the 512-token window only). A target token is a key token iff
        log p_full(y_t) - log p_local(y_t) > TLCE_THRESH   (nats),
    where p_full comes from the training forward pass itself. The loss is train_dist.far_recall_loss with
    far := key and the source-switch term off: w_t = 1 + beta * key_t, loss = sum w l / sum w.
    --far_recall_switch_beta is ignored by the loss in this mode (pass 0 so that logs are not misleading); the
    n-gram masks are still computed by the trainer and discarded. The "[far_recall]" statistics the trainer logs
    then describe the key mask (first number = fraction of key tokens).

The two additions are independent and can be combined.

Usage (from the repository root; see scripts/ in this directory for full recipes):
    SYNTH_P=0.2 SYNTH_MODULE=synth_recall accelerate launch ... experiments/recall_cpt/train_cpt_synth.py <train_dist args>
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import experiments.scaling.train_dist as _td

SYNTH_P = float(os.environ.get("SYNTH_P", "0"))
SYNTH_MODULE = os.environ.get("SYNTH_MODULE", "synth_recall")
SYNTH_TOKENIZER = os.environ.get("SYNTH_TOKENIZER", "fla-hub/transformer-1.3B-100B")
TLCE = float(os.environ.get("TLCE_THRESH", "0"))


def install_tlce(td, thresh):
    """Replace the far-recall mask of `td` (the train_dist module) by the model-based key-token mask."""
    from experiments.scaling.model import FreeSoloLM as _LM
    reg = {}
    lm_init = _LM.__init__

    def init_and_register(self, *a, **k):          # remember the (unwrapped) model the trainer builds
        lm_init(self, *a, **k)
        reg["m"] = self
    _LM.__init__ = init_and_register
    orig_masks, orig_loss = td.far_recall_masks, td.far_recall_loss

    def masks(x, y, *a, **k):                      # called by the trainer just before the loss: remember the inputs
        reg["x"] = x
        return orig_masks(x, y, *a, **k)

    def loss(logits, y, far, sw, beta, beta_sw):
        with torch.no_grad():
            m = reg["m"]
            prev = td.set_long_range_disabled(m, True)
            try:
                local_logits = m(reg["x"])         # runs inside the trainer's autocast context
            finally:
                td.restore_long_range(prev)
            lp_full = torch.log_softmax(logits.float(), -1).gather(-1, y[..., None])[..., 0]
            lp_local = torch.log_softmax(local_logits.float(), -1).gather(-1, y[..., None])[..., 0]
            key = (lp_full - lp_local) > thresh
        return orig_loss(logits, y, key, torch.zeros_like(key), beta, 0.0)

    td.far_recall_masks, td.far_recall_loss = masks, loss
    print(f"[tlce] key tokens = full-minus-local log-prob > {thresh} nats replace the text-derived far-recall mask",
          flush=True)


def install_synth(td, p, module_name, tokenizer_name):
    """Make the training stream of `td.DistPreTokenizedDataset` carry a fraction `p` of synthetic chunks."""
    synth = __import__(module_name)
    orig_iter = td.DistPreTokenizedDataset.__iter__

    def iter_with_synth(self):
        if self.val_split:
            yield from orig_iter(self)
            return
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_name)
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(1000003 * (self.seed + 1) + 7919 * self.rank + (wi.id if wi is not None else 0))
        for x, y in orig_iter(self):
            if rng.random() < p:
                chunk = np.concatenate([x.numpy(), y.numpy()[-1:]])      # the full seq_len + 1 token chunk
                seq = synth.make_synth(chunk, rng, tok)
                x, y = torch.from_numpy(seq[:-1].copy()), torch.from_numpy(seq[1:].copy())
            yield x, y

    td.DistPreTokenizedDataset.__iter__ = iter_with_synth
    print(f"[synth] {p:.0%} of training chunks are synthetic ({module_name})", flush=True)


def main():
    if not 0.0 <= SYNTH_P <= 1.0:
        raise SystemExit("SYNTH_P must be in [0, 1]")
    if TLCE < 0:
        raise SystemExit("TLCE_THRESH must be >= 0")
    sys.argv = [_td.__file__] + sys.argv[1:]
    if TLCE > 0 and not any(a.startswith("--far_recall_beta") for a in sys.argv[1:]):
        raise SystemExit("TLCE_THRESH needs --far_recall_beta > 0 (it supplies beta and enables the weighted loss)")
    if TLCE > 0:
        install_tlce(_td, TLCE)
    if SYNTH_P > 0:
        install_synth(_td, SYNTH_P, SYNTH_MODULE, SYNTH_TOKENIZER)
    _td.main()        # called on the imported module so that the patches above are the functions it uses


if __name__ == "__main__":
    main()
