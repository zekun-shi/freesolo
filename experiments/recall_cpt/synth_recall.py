"""Template-diverse synthetic key-value recall.

`make_synth(chunk, rng, tok)` takes one training chunk of natural text (token ids, length L), splices 2..12 short
"fact" statements (key -> value, optionally with an attribute word) into it at random positions, and replaces the tail
by 2..5 questions about a random subset of the facts, each followed by its answer. The result has length L exactly.
Every fact ends at least `gap` (640) tokens before the question block starts, so no answer can be read through
the 512-token local window; the facts are otherwise uniformly placed in the chunk.

Surface forms: 16 fact templates, 14 question templates, 5 key styles, 6 value styles, 24 attribute words. In 70% of
chunks all facts share one attribute word, so only the key distinguishes them. One key style and one value style are
drawn per chunk.

Wording is kept disjoint from the evaluation sets: no "special magic number/uuid" phrasing and no RULER templates;
none of the key nouns or syllable entity names used by experiments/scaling/gen_multifact_data.py.

If the chunk is too short to host the facts (fewer than 64 free positions) the chunk is returned unchanged.
"""
import numpy as np

ADJ = ["quiet", "silver", "northern", "brittle", "hidden", "second", "eastern", "narrow", "copper", "late", "outer",
       "plain", "double", "frozen", "little", "upper", "western", "rapid", "dusty", "bright", "lower", "ancient",
       "spare", "main", "old", "new", "left", "right", "inner", "central", "remote", "local"]
NOUN = ["ledger", "station", "locker", "parcel", "channel", "voucher", "ticket", "badge", "folder", "vessel", "sensor",
        "account", "shipment", "permit", "console", "cabinet", "relay", "archive", "invoice", "passport", "beacon",
        "printer", "router", "gate", "pump", "valve", "meter", "camera", "drone", "kiosk", "terminal", "depot"]
FIRST = ["Mara", "Jonas", "Priya", "Tomas", "Aiko", "Lena", "Omar", "Ines", "Viktor", "Nadia", "Pablo", "Greta", "Samir",
         "Elif", "Hugo", "Yara", "Anton", "Mei", "Felix", "Zofia"]
LAST = ["Okafor", "Lindqvist", "Marchetti", "Tanaka", "Novak", "Haddad", "Ferreira", "Kowalski", "Ibarra", "Stavros",
        "Bergstrom", "Adeyemi", "Castellan", "Dubois", "Rahimi", "Vasquez"]
PLACE = ["Harlow", "Brinmoor", "Tessaly", "Corvane", "Wexford", "Oldrin", "Marrow Bay", "Ashby", "Kellmere", "Dunroth",
         "Pellan", "Sorrel Hill", "Vantage", "Eastmere", "Lowick", "Tarn"]
ATTR = ["code", "serial", "reference", "access key", "tag", "identifier", "token", "label", "pin", "password", "extension",
        "account number", "license", "combination", "passphrase", "batch number", "order number", "tracking id", "room",
        "frequency", "version", "checksum", "callsign", "locker number"]
FACT = ["Note: the {attr} for {key} is {val}.", "For the record, {key} has {attr} {val}.",
        "The {attr} assigned to {key} was {val}.", "({key}: {attr} = {val})",
        "Remember that {key} uses {val} as its {attr}.", "According to the register, the {attr} of {key} is {val}.",
        "{key} -> {attr}: {val}", "Someone had written down that {key} goes with {val}.",
        "By the way, {val} is the {attr} of {key}.", "Entry: {key}; {attr} {val}.",
        "It was agreed that the {attr} for {key} would be {val}.", "The {attr} {val} belongs to {key}.",
        "{key}'s {attr}: {val}.", "As of today, {key} is listed under {attr} {val}.",
        "They set the {attr} of {key} to {val} and moved on.", "A sticker on the side read: {key}, {attr} {val}."]
QA = ["\nQuestion: what is the {attr} for {key}?\nAnswer: {val}", "\nQ: which {attr} belongs to {key}? A: {val}",
      "\nThe {attr} of {key}, as stated earlier, is {val}", "\nLooking back, {key} had the {attr} {val}",
      "\n{key}: {attr}? {val}", "\nTo recap, the {attr} for {key} was {val}",
      "\nWhat {attr} goes with {key}? It is {val}", "\nRecall the {attr} of {key}: {val}",
      "\nEarlier the text gave the {attr} for {key} as {val}", "\nQuery -> {key} / {attr}\nResult -> {val}",
      "\nThe {attr} that was assigned to {key} is {val}", "\nFill in: {key}'s {attr} is {val}",
      "\nAsked for the {attr} of {key}, the correct reply is {val}", "\n{attr} of {key} = {val}"]
HEX = list("0123456789abcdef"); ALNUM = list("abcdefghjkmnpqrstuvwxyz23456789")


def _key(rng, style):
    if style == 0:
        return f"the {rng.choice(ADJ)} {rng.choice(NOUN)}"
    if style == 1:
        return f"the {rng.choice(NOUN)} at {rng.choice(PLACE)}"
    if style == 2:
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    if style == 3:
        return f"the {rng.choice(ADJ)} {rng.choice(NOUN)} of {rng.choice(PLACE)}"
    return f"{rng.choice(NOUN)} {rng.integers(2, 999)}"


def _val(rng, style):
    if style == 0:
        return str(rng.integers(10000, 99999999))
    if style == 1:
        return "".join(rng.choice(ALNUM) for _ in range(rng.integers(5, 10)))
    if style == 2:
        return f"{rng.choice(LAST)}-{rng.integers(100, 9999)}"
    if style == 3:
        return "-".join("".join(rng.choice(HEX) for _ in range(4)) for _ in range(int(rng.integers(2, 5))))
    if style == 4:
        return f"{rng.integers(1, 99)}.{rng.integers(0, 99)}.{rng.integers(0, 999)}"
    return f"{rng.choice(ADJ)} {rng.choice(PLACE)}"


def make_synth(chunk, rng, tok, gap=640, max_facts=12):
    L = len(chunk)
    F = int(rng.integers(2, max_facts + 1))
    kstyle, vstyle = int(rng.integers(0, 5)), int(rng.integers(0, 6))
    same_attr = rng.random() < 0.7                           # usually one attribute for all facts, so the key must decide
    attr0 = str(rng.choice(ATTR))
    keys = []
    while len(keys) < F:
        k = _key(rng, kstyle)
        if k not in keys:
            keys.append(k)
    attrs = [attr0 if same_attr else str(rng.choice(ATTR)) for _ in range(F)]
    vals = [_val(rng, vstyle) for _ in range(F)]
    nq = int(min(F, rng.integers(2, 6)))
    asked = rng.choice(F, size=nq, replace=False)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    qa = []
    for i in asked:
        qa += enc(str(rng.choice(QA)).format(attr=attrs[i], key=keys[i], val=vals[i]))
    qa = enc("\n") + qa
    facts = [enc(" " + str(rng.choice(FACT)).format(attr=attrs[i], key=keys[i], val=vals[i])) for i in range(F)]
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
