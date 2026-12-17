"""Synthetic recall mix for the carried-selection arms (SYNTH_MODULE=synth_mix_ck).

Separator-varied recall (surface forms of synth_recall / synth_recall_sep) with
  - CONFUSABLE keys in half of the chunks (synth_confusable._confusable_keys: the keys of a chunk share most of their tokens);
  - FACT-DENSE chunks one time in three: 24-64 facts with ONE fact template written as a contiguous block (one per line or run
    together), so that many same-template cells compete for the selection, as in multi-key retrieval;
  - FAR questions always: every fact ends at least `gap` (640) tokens before the first question, outside the 512-token window.
Wording stays disjoint from RULER and from the probes (see synth_recall)."""
import numpy as np
import synth_recall as s6
from synth_confusable import _confusable_keys


def make_synth(chunk, rng, tok, gap=640, max_facts=12, dense_p=1.0 / 3.0, confusable_p=0.5):
    L = len(chunk)
    dense = rng.random() < dense_p
    F = int(rng.integers(24, 65)) if dense else int(rng.integers(2, max_facts + 1))
    kstyle, vstyle = int(rng.integers(0, 5)), int(rng.integers(0, 6))
    if rng.random() < confusable_p:
        keys = _confusable_keys(rng, min(F, 12))            # its pools hold 16-32 items: larger requests would never finish
        if dense and len(keys) < F:                         # the confusable pools are small: fill up with ordinary keys of one style
            while len(keys) < F:
                k = s6._key(rng, kstyle)
                if k not in keys:
                    keys.append(k)
    else:
        keys = []
        while len(keys) < F:
            k = s6._key(rng, kstyle)
            if k not in keys:
                keys.append(k)
    F = len(keys)
    same_attr = dense or rng.random() < 0.7
    attr0 = str(rng.choice(s6.ATTR))
    attrs = [attr0 if same_attr else str(rng.choice(s6.ATTR)) for _ in range(F)]
    vals = [s6._val(rng, vstyle) for _ in range(F)]
    nq = int(min(F, rng.integers(2, 6)))
    asked = rng.choice(F, size=nq, replace=False)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    qa_text = ""
    for i in asked:
        t = str(rng.choice(s6.QA)).format(attr=attrs[i], key=keys[i], val=vals[i])
        if rng.random() < 0.5:
            t = str(rng.choice([" ", "  ", " | ", " ... "])) + t[1:].replace("\n", " ")
        qa_text += t
    qa = enc(qa_text if rng.random() < 0.5 else "\n" + qa_text)
    body_len = L - len(qa)
    if dense:
        tmpl = str(rng.choice(s6.FACT))
        sep = "\n" if rng.random() < 0.5 else " "
        block = enc(sep + sep.join(tmpl.format(attr=attrs[i], key=keys[i], val=vals[i]) for i in range(F)) + sep)
        room = body_len - gap - len(block)
        if room < 64:
            return chunk
        c = int(rng.integers(1, room))
        body = np.concatenate([chunk[:c], np.asarray(block, dtype=np.int64), chunk[c:]])[:body_len]
    else:
        facts = [enc(" " + str(rng.choice(s6.FACT)).format(attr=attrs[i], key=keys[i], val=vals[i])) for i in range(F)]
        room = body_len - gap - sum(len(f) for f in facts)
        if room < 64:
            return chunk
        cuts = np.sort(rng.integers(1, room, size=F))
        out, prev = [], 0
        for c, f in zip(cuts, facts):
            out.append(chunk[prev:c]); out.append(np.asarray(f, dtype=np.int64)); prev = c
        body = np.concatenate(out + [chunk[prev:]])[:body_len]
    seq = np.concatenate([body, np.asarray(qa, dtype=np.int64)])
    assert len(seq) == L
    return seq
