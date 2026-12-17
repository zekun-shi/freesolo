"""Synthetic value chains and dense tables.

Chosen with probability 1/2 each per chunk:
  chains : 1..3 chains of 2..5 names; the first name is set to a number and each later name is defined as a copy of
           the previous one; statements are spliced into the natural text in order, one chain after the other (chains are
           not interleaved). Questions ask for the value of a
           later name in the chain and (half the time) for all names holding a value.
  table  : one contiguous block of 20..119 "key: value" rows with opaque hexadecimal keys; 2..5 rows are asked for at
           the end.

Aimed at RULER variable tracking and at the multi-key tasks with all-needle haystacks (MK-2, MK-3). Wording is
disjoint from RULER ("VAR x = ...", "special magic number/uuid") and from the other generators.
"""
import numpy as np
import synth_recall as s2

GREEK = ["alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "lambda", "theta", "zeta", "rho", "tau", "phi",
         "psi", "eta", "iota", "nu", "xi", "upsilon", "chi"]
SET0 = ["Let {a} stand for {v}.", "Set {a} to {v}.", "{a} starts out as {v}.", "The quantity {a} is fixed at {v}."]
COPY = ["{b} takes the same value as {a}.", "Whatever {a} holds, {b} holds too.", "Define {b} to equal {a}.",
        "{b} is a copy of {a}."]
Q_VAL = ["\nWhat value does {b} hold? {v}", "\nResolving the definitions, {b} = {v}", "\nValue of {b}: {v}"]
Q_ALL = ["\nNames that end up holding {v}: {names}", "\nEverything equal to {v} -> {names}"]
ROW = ["{k}: {v}", "{k} => {v}", "{k} | {v}", "{k} = {v}"]
Q_ROW = ["\nLook up {k}. It maps to {v}", "\nTable entry for {k} -> {v}", "\nThe row {k} holds {v}", "\n{k} resolves to {v}"]
HEX = list("0123456789abcdef")


def _opaque(rng):
    return "-".join("".join(rng.choice(HEX) for _ in range(n)) for n in (4, 4, 6))


def _splice(chunk, pieces, body_len, gap, rng):
    room = body_len - gap - sum(len(p) for p in pieces)
    if room < 64:
        return None
    cuts = np.sort(rng.integers(1, room, size=len(pieces)))
    out, prev = [], 0
    for c, p in zip(cuts, pieces):
        out.append(chunk[prev:c]); out.append(p); prev = c
    return np.concatenate(out + [chunk[prev:]])[:body_len]


def make_synth(chunk, rng, tok, gap=640, **_):
    L = len(chunk)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    if rng.random() < 0.5:                                    # chains
        nch = int(rng.integers(1, 4)); names = list(rng.permutation(GREEK)); stmts, val_of, groups = [], {}, []
        for _ in range(nch):
            hops = int(rng.integers(2, 6)); v = str(rng.integers(1000, 99999))
            chain = [names.pop() for _ in range(hops) if names]
            if len(chain) < 2:
                break
            stmts.append(str(rng.choice(SET0)).format(a=chain[0], v=v)); val_of[chain[0]] = v
            for a, b in zip(chain[:-1], chain[1:]):
                stmts.append(str(rng.choice(COPY)).format(a=a, b=b)); val_of[b] = v
            groups.append((v, chain))
        # statements are spliced in list order (chain after chain, each chain in definition order); no interleaving
        qs = []
        for v, chain in groups:
            b = chain[int(rng.integers(1, len(chain)))]
            qs.append(str(rng.choice(Q_VAL)).format(b=b, v=v))
            if rng.random() < 0.5:
                qs.append(str(rng.choice(Q_ALL)).format(v=v, names=", ".join(chain)))
        qa = enc("\n" + "".join(qs))
        pieces = [np.asarray(enc(" " + s), dtype=np.int64) for s in stmts]
        body = _splice(chunk, pieces, L - len(qa), gap, rng)
    else:                                                     # dense table
        n = int(rng.integers(20, 120)); fmt = str(rng.choice(ROW)); vstyle = int(rng.integers(0, 5))
        keys = [_opaque(rng) for _ in range(n)]; vals = [s2._val(rng, vstyle) for _ in range(n)]
        asked = rng.choice(n, size=int(rng.integers(2, 6)), replace=False)
        qa = enc("\n" + "".join(str(rng.choice(Q_ROW)).format(k=keys[i], v=vals[i]) for i in asked))
        block = np.asarray(enc("\n" + "\n".join(fmt.format(k=k, v=v) for k, v in zip(keys, vals)) + "\n"), dtype=np.int64)
        body_len = L - len(qa); room = body_len - gap - len(block)
        if room < 64:
            return chunk
        at = int(rng.integers(1, room))
        body = np.concatenate([chunk[:at], block, chunk[at:]])[:body_len]
    if body is None:
        return chunk
    seq = np.concatenate([body, np.asarray(qa, dtype=np.int64)])
    assert len(seq) == L
    return seq
