"""Checks for the synthetic-data generators: output length, dtype, determinism for a fixed seed, short-chunk fallback.

Run with `pytest experiments/recall_cpt/test_synth.py` or `python experiments/recall_cpt/test_synth.py`.
Needs the corpus tokenizer (fla-hub/transformer-1.3B-100B, or SYNTH_TOKENIZER); skipped if it cannot be loaded.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODULES = ["synth_recall", "synth_recall_sep", "synth_confusable", "synth_aggregation", "synth_chains_tables", "synth_mix_ck",
           "synth_mix_recall_agg", "synth_mix3"]
L = 4097          # the trainer hands over seq_len + 1 tokens
_TOK = []


def _tokenizer():
    if not _TOK:
        try:
            from transformers import AutoTokenizer
            _TOK.append(AutoTokenizer.from_pretrained(os.environ.get("SYNTH_TOKENIZER", "fla-hub/transformer-1.3B-100B")))
        except Exception as e:  # no network / no cache / no transformers
            _TOK.append(e)
    if isinstance(_TOK[0], Exception):
        try:
            import pytest
        except ImportError:
            raise _Skip(repr(_TOK[0]))
        pytest.skip(f"tokenizer unavailable: {_TOK[0]!r}")
    return _TOK[0]


class _Skip(Exception):
    pass


def _chunk(seed, n=L):
    return np.random.default_rng(seed).integers(1000, 30000, size=n).astype(np.int64)


def test_length_dtype_and_determinism():
    tok = _tokenizer()
    for name in MODULES:
        mod = importlib.import_module(name)
        changed = 0
        for seed in range(20):
            chunk = _chunk(seed)
            a = mod.make_synth(chunk.copy(), np.random.default_rng(seed), tok)
            b = mod.make_synth(chunk.copy(), np.random.default_rng(seed), tok)
            assert len(a) == L, (name, seed, len(a))
            assert np.issubdtype(np.asarray(a).dtype, np.integer), (name, a.dtype)
            assert np.array_equal(a, b), (name, seed)
            assert int(a.min()) >= 0 and int(a.max()) < 32000, name
            changed += int(not np.array_equal(a, chunk))
        assert changed == 20, (name, changed)     # a 4097-token chunk always has room


def test_prefix_is_natural_text():
    # the head of the sequence is the untouched start of the chunk (facts are spliced in at position >= 1)
    tok = _tokenizer()
    for name in MODULES:
        mod = importlib.import_module(name)
        chunk = _chunk(7)
        a = mod.make_synth(chunk.copy(), np.random.default_rng(7), tok)
        assert a[0] == chunk[0], name


def test_inserted_text_is_far_from_the_questions():
    # With a haystack made of one filler token that the generators never emit, every other token is synthetic.
    # The trailing synthetic block is the questions; every inserted fact / marker / table row must end at least
    # 640 tokens (the generators' `gap`, larger than the 512-token local window) before that block starts.
    tok = _tokenizer()
    filler = 31999
    for name in MODULES:
        mod = importlib.import_module(name)
        for seed in range(20):
            chunk = np.full(L, filler, dtype=np.int64)
            a = np.asarray(mod.make_synth(chunk, np.random.default_rng(seed), tok))
            is_fill = a == filler
            assert not is_fill[-1] and is_fill.any(), (name, seed)
            q_start = int(np.nonzero(is_fill)[0][-1]) + 1
            inserted = np.nonzero(~is_fill[:q_start])[0]
            assert len(inserted) > 0, (name, seed)
            assert q_start - 1 - int(inserted[-1]) >= 640, (name, seed, q_start, int(inserted[-1]))


def _question_block(mod, seed, tok, filler=31999):
    a = np.asarray(mod.make_synth(np.full(L, filler, dtype=np.int64), np.random.default_rng(seed), tok))
    return tok.decode(a[int(np.nonzero(a == filler)[0][-1]) + 1:].tolist())


def test_separators_before_questions():
    # synth_recall: the question block always opens with a newline. synth_recall_sep: it does so in about 3/4 of
    # the chunks, and questions that continue the current line after " | " or " ... " occur.
    tok = _tokenizer()
    old = [_question_block(importlib.import_module("synth_recall"), s, tok) for s in range(60)]
    new = [_question_block(importlib.import_module("synth_recall_sep"), s, tok) for s in range(60)]
    assert all(b.startswith("\n") for b in old)
    assert not any(" | " in b or " ... " in b for b in old)
    starts = sum(b.startswith("\n") for b in new)
    assert 30 <= starts <= 55, starts
    assert any(" | " in b for b in new) and any(" ... " in b for b in new)


def test_short_chunk_is_returned_unchanged():
    tok = _tokenizer()
    for name in MODULES:
        mod = importlib.import_module(name)
        chunk = _chunk(3, n=300)                  # shorter than the 640-token gap: nothing can be placed
        a = mod.make_synth(chunk.copy(), np.random.default_rng(3), tok)
        assert np.array_equal(a, chunk), name


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    try:
        for t in tests:
            t()
            print("ok  ", t.__name__)
    except _Skip as e:
        print("SKIPPED (tokenizer unavailable):", e)
