"""Synthetic recall with confusable keys.

Half of the chunks are plain `synth_recall` chunks. In the other half all facts share one attribute word and their
keys share most of their tokens (same noun with a different adjective, same adjective with a different noun, same
first name with a different surname, same noun with nearby numbers, same noun at different places), so only the
distinguishing token of the key selects the value. Templates, value styles and placement are those of `synth_recall`.
"""
import numpy as np
import synth_recall as s2
from synth_recall import ADJ, NOUN, FIRST, LAST, PLACE


def _confusable_keys(rng, F):
    mode = int(rng.integers(0, 5))
    keys = set()
    if mode == 0:
        n = rng.choice(NOUN)
        while len(keys) < F: keys.add(f"the {rng.choice(ADJ)} {n}")
    elif mode == 1:
        a = rng.choice(ADJ)
        while len(keys) < F: keys.add(f"the {a} {rng.choice(NOUN)}")
    elif mode == 2:
        f = rng.choice(FIRST)
        while len(keys) < min(F, len(LAST)): keys.add(f"{f} {rng.choice(LAST)}")
    elif mode == 3:
        n, base = rng.choice(NOUN), int(rng.integers(10, 900))
        while len(keys) < F: keys.add(f"{n} {base + int(rng.integers(0, 40))}")
    else:
        n = rng.choice(NOUN)
        while len(keys) < min(F, len(PLACE)): keys.add(f"the {n} at {rng.choice(PLACE)}")
    keys = list(keys); rng.shuffle(keys)
    return keys


def make_synth(chunk, rng, tok, gap=640, max_facts=12):
    if rng.random() < 0.5:
        return s2.make_synth(chunk, rng, tok, gap=gap, max_facts=max_facts)
    L = len(chunk)
    F = int(rng.integers(2, max_facts + 1))
    keys = _confusable_keys(rng, F); F = len(keys)
    vstyle = int(rng.integers(0, 6))
    attr = str(rng.choice(s2.ATTR))
    vals = [s2._val(rng, vstyle) for _ in range(F)]
    nq = int(min(F, rng.integers(2, 6)))
    asked = rng.choice(F, size=nq, replace=False)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    qa = []
    for i in asked:
        qa += enc(str(rng.choice(s2.QA)).format(attr=attr, key=keys[i], val=vals[i]))
    qa = enc("\n") + qa
    facts = [enc(" " + str(rng.choice(s2.FACT)).format(attr=attr, key=keys[i], val=vals[i])) for i in range(F)]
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
