"""Synthetic key-value recall with varied separators before the questions.

`synth_recall` with one change, in the question block only. There, every question template starts with a newline and
one more newline precedes the block, so every question and the block itself begin on a new line; a model trained on
that data tends to open an answer with a newline (README 4.8, SAMSum). Here:

- each question keeps its template's leading newline with probability 1/2; otherwise that newline is replaced by one
  of " ", "  ", " | ", " ... " and any newline inside the template (two of the 14 have one before the answer part)
  becomes a space, so the question continues the current line;
- the extra newline in front of the block is kept with probability 1/2;
- the block is tokenized as one string (in `synth_recall` each question is tokenized on its own).

Facts, keys, values, attribute words, templates, placement and the 640-token gap are those of `synth_recall`; the
random draws up to the question block are the same, so for the same generator state the two modules choose the same
facts and questions and differ from the question block on.
"""
import numpy as np
import synth_recall as s2

SEPARATORS = [" ", "  ", " | ", " ... "]


def make_synth(chunk, rng, tok, gap=640, max_facts=12):
    L = len(chunk)
    F = int(rng.integers(2, max_facts + 1))
    kstyle, vstyle = int(rng.integers(0, 5)), int(rng.integers(0, 6))
    same_attr = rng.random() < 0.7                           # usually one attribute for all facts, so the key must decide
    attr0 = str(rng.choice(s2.ATTR))
    keys = []
    while len(keys) < F:
        k = s2._key(rng, kstyle)
        if k not in keys:
            keys.append(k)
    attrs = [attr0 if same_attr else str(rng.choice(s2.ATTR)) for _ in range(F)]
    vals = [s2._val(rng, vstyle) for _ in range(F)]
    nq = int(min(F, rng.integers(2, 6)))
    asked = rng.choice(F, size=nq, replace=False)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    qa_text = ""
    for i in asked:                                           # the templates start with a newline; replace it half the time
        t = str(rng.choice(s2.QA)).format(attr=attrs[i], key=keys[i], val=vals[i])
        if rng.random() < 0.5:
            t = str(rng.choice(SEPARATORS)) + t[1:].replace("\n", " ")
        qa_text += t
    qa = enc(qa_text if rng.random() < 0.5 else "\n" + qa_text)
    facts = [enc(" " + str(rng.choice(s2.FACT)).format(attr=attrs[i], key=keys[i], val=vals[i])) for i in range(F)]
    body_len = L - len(qa)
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
