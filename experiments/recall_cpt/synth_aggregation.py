"""Synthetic aggregation data: most-frequent and counting questions over items scattered or listed in a chunk.

Two constructions, chosen with probability 1/2 each per chunk:
  scattered : about 12..39 short marker lines, each naming one of 3..8 made-up tags with strictly ordered (skewed) counts,
              spliced at random places into the natural text;
  listed    : one contiguous list of about 40..159 items drawn from the tags with skewed counts, placed at a random position
              at least `gap` tokens before the questions.
2..4 questions at the end ask for the most frequent tag, the top two in order, or the count of one tag.

Wording is disjoint from RULER's frequent-word / common-word tasks (no "most common words", no numbered list
"1. word", no coded-text instruction) and from the recall templates.
"""
import numpy as np
import synth_recall as s2

SYL = ["ba", "ke", "mo", "ri", "tu", "za", "ne", "lo", "vi", "sha", "dro", "fen", "gal", "hix", "jor", "kam", "lum", "nep",
       "ost", "pru", "quo", "ras", "sil", "tov", "ulm", "vek", "wim", "yar", "zen", "bri", "cal", "dun"]
MARK = ["[{tag}]", "Logged: {tag}.", "(signal {tag})", "Entry {tag} recorded.", "-- {tag} --", "Seen again: {tag}.",
        "{tag} came up.", "Marker: {tag}"]
Q_TOP = ["\nWhich marker appeared most often above? It was {a}", "\nThe most frequent marker in the text: {a}",
         "\nCounting the markers, the one seen the most is {a}", "\nMost repeated item -> {a}"]
Q_TOP2 = ["\nThe two most frequent markers, in order: {a}, {b}", "\nMost often {a}, then {b}",
          "\nRanking by count, first {a} and second {b}"]
Q_CNT = ["\nHow many times did {t} appear? {n}", "\nCount of {t}: {n}", "\nThe marker {t} was seen {n} times",
         "\nOccurrences of {t} = {n}"]


def _tag(rng):
    return "".join(rng.choice(SYL) for _ in range(int(rng.integers(2, 4))))


def _counts(rng, T, total):
    w = 1.0 / np.arange(1, T + 1) ** rng.uniform(0.8, 1.6)
    c = np.maximum(1, np.round(w / w.sum() * total)).astype(int)
    for i in range(1, T):                                    # strict order so that the answers are unambiguous
        if c[i] >= c[i - 1]:
            c[i - 1] = c[i] + 1
    for i in range(T - 2, -1, -1):
        if c[i] <= c[i + 1]:
            c[i] = c[i + 1] + 1
    return c


def make_synth(chunk, rng, tok, gap=640, **_):
    L = len(chunk)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    T = int(rng.integers(3, 9))
    tags = []
    while len(tags) < T:
        t = _tag(rng)
        if t not in tags:
            tags.append(t)
    listed = rng.random() < 0.5
    total = int(rng.integers(40, 160)) if listed else int(rng.integers(12, 40))
    c = _counts(rng, T, total)
    seq_tags = np.repeat(np.arange(T), c); rng.shuffle(seq_tags)
    qs = []
    for _ in range(int(rng.integers(2, 5))):
        r = rng.random()
        if r < 0.4:
            qs.append(str(rng.choice(Q_TOP)).format(a=tags[0]))
        elif r < 0.65:
            qs.append(str(rng.choice(Q_TOP2)).format(a=tags[0], b=tags[1]))
        else:
            i = int(rng.integers(0, T)); qs.append(str(rng.choice(Q_CNT)).format(t=tags[i], n=int(c[i])))
    qa = enc("\n" + "".join(qs))
    body_len = L - len(qa)
    if listed:
        sep = str(rng.choice([" ", ", ", " / ", "\n"]))
        block = np.asarray(enc("\n" + sep.join(tags[i] for i in seq_tags) + "\n"), dtype=np.int64)
        room = body_len - gap - len(block)
        if room < 64:
            return chunk
        at = int(rng.integers(1, room))
        body = np.concatenate([chunk[:at], block, chunk[at:]])[:body_len]
    else:
        m = str(rng.choice(MARK))
        pieces = [np.asarray(enc(" " + m.format(tag=tags[i])), dtype=np.int64) for i in seq_tags]
        room = body_len - gap - sum(len(p) for p in pieces)
        if room < 64:
            return chunk
        cuts = np.sort(rng.integers(1, room, size=len(pieces)))
        out, prev = [], 0
        for cpos, p in zip(cuts, pieces):
            out.append(chunk[prev:cpos]); out.append(p); prev = cpos
        body = np.concatenate(out + [chunk[prev:]])[:body_len]
    seq = np.concatenate([body, np.asarray(qa, dtype=np.int64)])
    assert len(seq) == L
    return seq
