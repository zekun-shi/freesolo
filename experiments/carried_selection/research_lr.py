"""Drop-in replacement for FSAttn._long_range with switchable research options.

A dense, chunked torch implementation of the FS long-range branch (score cells, pick top-K per query and head,
exact softmax over the selected cells' tokens). With default options it reproduces the native operator; the
options change the selector, the readout or add a far-field term. Differentiable everywhere except the top-K
indices, so it can also sit in a training loop at short context.

Usage:
    import research_lr
    research_lr.install(model, selector="cum2")      # patches every FSAttn layer
    research_lr.uninstall(model)
"""
import math
import types

import torch

DEFAULTS = dict(
    selector="native",     # native | cum2 | lse | maxsim   (content part of the cell score)
                           # fsb (evaluation): FS-B's selection with exact beams: candidates = top fsb_width cells by the native score,
                           # joined with the top fsb_width among the cells whose max key norm is >= the head's fsb_tau; the candidates
                           # are re-ranked by the log-sum-exp token score + the native prior (lse_pos) and the best top-k are read.
    fsb_width=16, fsb_tau=None,     # fsb_tau: per-layer list of per-head thresholds (median key-norm ceiling on held-out text)
    norm_store=None,       # dict: collects the per-cell max key norms of every layer (to calibrate fsb_tau)
    prior="native",        # native (lam*a_c*erf, a_c = max |k|) | centred (a_c = max |k - mean k|) | none
    topk=None,             # None -> the layer's cell_topk
    topk_layers=None,      # if set, topk applies only in these layers (the others keep the layer's cell_topk)
    temp=1.0,              # multiplies readout logits
    farfield="none",       # none | mono (count-weighted cell monopoles in the same softmax) | mono2 (tilted by half the variance)
                           # | bg (ONE background entry: mean cell mass of the unselected cells, value = their mass-weighted mean;
                           #       its weight does not grow with the number of cells, unlike mono)
    fusion="joint",        # joint (one softmax over selected tokens, as FS) | loggate (adds r_c - stopgrad(r_c) to the selected
                           # tokens' logits: forward identical, the LM loss reaches the cell scores) | hier (p(cell) from the
                           # scores times p(token | cell))
    neighbours=0,          # also read this many cells after each selected cell (the text that follows a hit)
    zthresh=None,          # clutter-normalised threshold: keep a selected cell only if score >= mean + z*std of this query's scores
    qema=0.0,              # query persistence: long-range query <- causal exponential average of the last queries (decay qema)
    qema_len=32,
    pool=None,             # bounded retention emulation (FS-L style): norm | history | history+norm | recency. Only cells in
                           # the pool (pool_p by the rule + pool_w most recent) can be selected; evicted cells never return.
                           # history = cells kept by how often/recently they were actually read (ACT-R style activation).
    pool_p=64, pool_w=8, pool_decay=0.5,
    temp_layers=None,      # if set, temp applies only in these layers (the other options apply wherever installed)
    learn_temp=False,      # training: a learned per-head long-range inverse temperature exp(temp_gain * theta), theta init 0
    temp_gain=100.0,       # multiplies theta so the small CPT learning rate can move the temperature
    temp_from=None,        # evaluation: path to a model.safetensors that holds the learned theta (keys ...fsattn.lr_group_logtemp)
    gain=1.0,              # multiplies the long-range output (0 = ablate the branch in the patched layers)
    sel_heads=None,        # per-head selector choice: list of "layer.head" whose OWN selection uses sel_heads_selector for the content
    sel_heads_selector="maxsim",   # part of the cell score (any name content_of knows); every other head keeps `selector`
    origin_heads=None,     # carried selection: list of "layer.head" that emit hits. Their hits are scored with origin_selector
    origin_selector="maxsim",   # (native = mean key | maxsim = best token) + prior; this does NOT change the head's own selection.
    origin_shortlist=0,    # 0 = score every cell for the hit; n = best-token score only inside the head's native top-n cells (cheap form)
    carry=0,               # carried selection (0 = off). Origin heads emit a HIT at each position: their top-1 cell, with weight
                           # emit_h (carry_tau None) or emit_h * relu(margin over the runner-up - carry_tau). Hits on HABITUAL cells
                           # are dropped (cells that drew more than carry_habit of all earlier hits; None = keep all). A later
                           # position (same layer or above, never below and never an earlier position) is offered the cell with the
                           # largest summed weight among the hits of the previous carry_window positions, if that sum exceeds
                           # carry_min, together with the carry_nb cells after it. Each head mixes the read that includes the
                           # offered cells into its normal read with an ACCEPT gate (per head, initialised at exactly 0: the model
                           # is unchanged until the gate is trained or set).
    carry_nb=2, carry_window=64, carry_tau=None, carry_min=0.5, carry_habit=0.05,
    carry_agree=5.0,       # a (position, cell) counts only if the summed hit weight of the origin heads at THAT position reaches this
                           # (with weights 1: at least 5 heads name the same cell at the same position; hits of lower layers included,
                           # so cells are offered from the layer where enough origin heads have spoken). None = no such condition.
    carry_replace=True,    # the offered cells replace the lowest-ranked native cells (same number of cells read); False = added
    carry_gain=100.0,      # gate = clamp(carry_gain * theta, 0, 1) (leaky), emit = relu(1 + carry_gain * theta_e); thetas init 0
    carry_accept=None,     # frozen tests: a fixed accept gate for every head (e.g. 1.0) instead of the learned one
    carry_emit_fixed=False,   # True: every origin head keeps emission weight exactly 1 (the agreement count stays "carry_agree heads")
    carry_content=False,   # content-dependent accept gate, per head AND position: gate = clamp(carry_gain * (theta + phi * tanh(D / 4)), 0, 1)
                           # with D = best-token logit of the offered cells minus best-token logit of the head's own native cells
                           # (detached; no extra read). phi = lr_group_carry_slope, init 0: the model is unchanged at the start.
    carry_slots=1,         # working-set size: offer the carry_slots most-hit cells of the window (each with its carry_nb followers)
    carry_candidate=False, # with selector fsb: the offered cells are only ADDED TO THE CANDIDATES of the token rerank, which then decides
                           # by its own score whether to read them (no forced read, same read count, no new scoring rule)
    carry_from=None,       # evaluation: model.safetensors holding the learned gates (keys ...lr_group_carry_accept / _emit)
    gen_cache=False,       # evaluation only: keep the long-range output (and the hit buffer) of the positions already computed, so a
                           # generation step computes the long range of the NEW positions only (earlier positions cannot change in a
                           # causal model). Call research_lr.reset_gen_cache(model) before every new sequence. Not with `pool`.
    qchunk=512,
    dense_read=False,      # QUADRATIC COST. True: the layers named by topk_layers (all layers if None) read EVERY readable cell (the
                           # same read as topk >= number of cells, computed as one masked softmax over the tokens: no gather, so it
                           # fits in memory for training at 4k and for evaluation at 16k). Ignores topk and the selector there.
    xbatch=False,          # TRAINING ONLY, micro-batch > 1: in-batch distractor cells. Each sequence's candidate cells are its own
                           # readable cells plus the cells of the other sequences of the micro-batch that end at or before the same
                           # query-block start (same positional rule, so no sequence can see its own future through another one).
                           # Foreign cells get the prior at its far limit (erf = 1). Native selector, joint fusion and plain top-k
                           # only. In eval mode or with one sequence the operator is unchanged.
    layers=None,           # None -> all layers; else a set of layer indices to modify (others stay native)
    stats=None,            # dict to accumulate statistics into
)


def _carry_votes(self, o, Q, Kf, a, lam, sig, cen, cell_end, hm, li, N, M, s, Bq, sc):
    """Hits of this layer's origin heads at every position, added to the (detached) hits of the layers below, then summed over the
    previous carry_window positions. Returns (cell, weight, active) per position, or None if no layer up to this one emits."""
    B, H, dev = Q.shape[0], Q.shape[1], Q.device
    store = o.setdefault("_votes", {})
    rstore = o.setdefault("_votes_raw", {})                 # unweighted hit counts (for the habit filter), no gradient
    raw_low = None
    for l2, v in rstore.items():
        if l2 < li and tuple(v.shape) == (B, N, M) and v.device == dev:
            raw_low = v if raw_low is None else raw_low + v
    own = None
    gc = o.get("_gc") if (o.get("gen_cache") and not self.training) else None
    if hm is not None and bool(hm.any()):
        hs = hm.nonzero().flatten()
        em = getattr(self, "lr_group_carry_emit", None)
        e = torch.relu(1.0 + o["carry_gain"] * em.float()[hs]) if em is not None else torch.ones(len(hs), device=dev)
        if o["carry_emit_fixed"]:
            e = torch.ones(len(hs), device=dev)
        own = torch.zeros(B, N, M, device=dev)
        own_raw = torch.zeros(B, N, M, device=dev)
        nv0 = 0
        if gc is not None and ("own", li) in gc and gc[("own", li)].shape[1] <= N:      # hits of the positions already processed
            po, pr = gc[("own", li)], gc[("raw", li)]
            nv0 = po.shape[1]
            own[:, :nv0, :po.shape[2]] = po
            own_raw[:, :nv0, :pr.shape[2]] = pr
        Ko = Kf[:, hs]
        for q0 in range(nv0, N, o["qchunk"]):
            q1 = min(q0 + o["qchunk"], N)
            pos = torch.arange(q0, q1, device=dev)
            ok = cell_end[None, :] <= (pos // Bq * Bq)[:, None]
            if M < 2 or not bool(ok.any()):
                continue
            Lc = (torch.einsum("bhqd,bhnd->bhqn", Q[:, hs, q0:q1].float(), Ko) * sc).view(B, len(hs), q1 - q0, M, s)
            scr = Lc.amax(-1) if o["origin_selector"] == "maxsim" else Lc.mean(-1)
            pri = 0.0
            if o["prior"] != "none":
                pri = lam[:, hs] * a[:, hs, None, :] * torch.erf((pos.float().view(1, 1, -1, 1) - cen.view(1, 1, 1, M)).abs() / (2.0 * sig[:, hs]))
            scr = (scr + pri).masked_fill(~ok.view(1, 1, q1 - q0, M), -1e9)
            if o["origin_shortlist"] and o["origin_shortlist"] < M:                # native shortlist first (constant cost per query)
                nat = (Lc.mean(-1) + pri).masked_fill(~ok.view(1, 1, q1 - q0, M), -1e9)
                sh = torch.zeros_like(nat, dtype=torch.bool).scatter_(-1, nat.topk(int(o["origin_shortlist"]), dim=-1).indices, True)
                scr = scr.masked_fill(~sh, -1e9)
            t2 = scr.topk(2, dim=-1)
            if o["carry_tau"] is None:
                w = e.view(1, -1, 1).expand(B, len(hs), q1 - q0)
            else:
                w = e.view(1, -1, 1) * (t2.values[..., 0] - t2.values[..., 1] - o["carry_tau"]).clamp_min(0)
            valid = (ok.sum(-1) >= 2).view(1, 1, q1 - q0).to(w.dtype)
            w = w * valid
            ti = t2.indices[..., 0].permute(0, 2, 1)
            upd = torch.zeros(B, q1 - q0, M, device=dev).scatter_add(-1, ti, w.permute(0, 2, 1))
            own = torch.cat([own[:, :q0], upd, own[:, q1:]], 1)
            own_raw[:, q0:q1] = torch.zeros(B, q1 - q0, M, device=dev).scatter_add(-1, ti, valid.expand(B, len(hs), q1 - q0).permute(0, 2, 1))
            del Lc, scr
    tot = None
    for l2, v in store.items():
        if l2 < li and tuple(v.shape) == (B, N, M) and v.device == dev:
            tot = v if tot is None else tot + v
    if own is not None:
        if o["carry_habit"] is not None:                                       # drop hits on habitual cells (causal: earlier positions only)
            raw = own_raw if raw_low is None else own_raw + raw_low
            cr = raw.cumsum(1)
            before = torch.cat([cr.new_zeros(B, 1, M), cr[:, :-1]], 1)         # hits per cell at positions < p
            tb = before.sum(-1, keepdim=True)
            own = own * ((before <= o["carry_habit"] * tb) | (tb < 64)).to(own.dtype)
        rstore[li] = own_raw
        store[li] = own.detach()
        if gc is not None:
            gc[("own", li)], gc[("raw", li)] = own.detach(), own_raw
        tot = own if tot is None else tot + own
    if tot is None:
        return None
    if o["carry_agree"] is not None:
        tot = tot * (tot >= o["carry_agree"]).to(tot.dtype)
    C = torch.cat([tot.new_zeros(B, 1, M), tot.cumsum(1)], 1)
    idx = torch.arange(N, device=dev)
    win = C[:, idx] - C[:, (idx - o["carry_window"]).clamp_min(0)]           # hits of positions p - window .. p - 1 (never p itself)
    if o["carry_slots"] > 1:
        tk = win.topk(min(int(o["carry_slots"]), M), dim=-1)                  # (B, N, m): the working set
        return tk.indices, tk.values, tk.values[..., 0] > o["carry_min"]
    r, cell = win.max(-1)
    return cell, r, r > o["carry_min"]


def _carry_gate(self, o, H, dev):
    if o["carry_accept"] is not None:
        return torch.full((H,), float(o["carry_accept"]), device=dev)
    th = getattr(self, "lr_group_carry_accept", None)
    if th is None:
        return None
    x = o["carry_gain"] * th.float()
    c = x.clamp(0.0, 1.0)
    return c + 0.01 * (x - c)


def _carry_content_gate(self, o, Lc, okb, top, cell, g):
    """Per-head, per-position accept gate (B, H, nq, 1). Uses logits that are computed anyway; constant cost per position."""
    th, ph = getattr(self, "lr_group_carry_accept", None), getattr(self, "lr_group_carry_slope", None)
    if o["carry_accept"] is not None or th is None or ph is None:
        return g.view(1, -1, 1, 1)
    M, H = Lc.shape[3], Lc.shape[1]
    with torch.no_grad():
        best = Lc.detach().float().amax(-1).masked_fill(~okb, -1e9)                # (B, H, nq, M)
        off = torch.full(best.shape[:3], -1e9, device=best.device)
        for d in range(o["carry_nb"] + 1):
            cd = cell + d
            v = torch.gather(best, 3, cd.clamp_max(M - 1)[:, None, :, None].expand(-1, H, -1, 1))[..., 0]
            off = torch.maximum(off, torch.where((cd < M)[:, None], v, torch.full_like(v, -1e9)))
        nat = torch.gather(best, 3, top.indices).amax(-1)
        D = torch.tanh((off - nat).clamp(-1e3, 1e3) / 4.0)
    x = o["carry_gain"] * (th.float().view(1, -1, 1) + ph.float().view(1, -1, 1) * D)
    c = x.clamp(0.0, 1.0)
    return (c + 0.01 * (x - c))[..., None]


def _carry_read(self, o, Lc, Vf, okb, top, k_eff, cell, r):
    """Read with the offered cells in the selection (straight-through: the hit weight r reaches the logits of the offered cells with
    zero forward effect, so the LM loss trains the emitting heads)."""
    B, H, nq, M, s = Lc.shape
    D, dev = Vf.shape[-1], Lc.device
    cm = torch.zeros(B, nq, M, dtype=torch.bool, device=dev)
    cells = cell if cell.dim() == 3 else cell[..., None]                          # (B, nq, slots)
    rs = r if r.dim() == 3 else r[..., None]
    for j in range(cells.shape[-1]):
        live = rs[..., j] > o["carry_min"]
        for d in range(o["carry_nb"] + 1):
            cd = cells[..., j] + d
            cm = cm | (torch.zeros(B, nq, M, dtype=torch.bool, device=dev).scatter_(-1, cd.clamp_max(M - 1)[..., None], True) & ((cd < M) & live)[..., None])
    r = rs[..., 0]
    cm = cm[:, None] & okb                                                        # (B, 1, nq, M)
    if o["carry_replace"]:
        keep = torch.arange(k_eff, device=dev).view(1, 1, 1, k_eff) < (k_eff - cm.sum(-1, keepdim=True))
        cn = torch.zeros(B, H, nq, M, dtype=torch.bool, device=dev).scatter_(-1, top.indices, keep.expand(B, H, nq, k_eff)) & okb
        k_tot = k_eff
    else:
        cn = torch.zeros(B, H, nq, M, dtype=torch.bool, device=dev).scatter_(-1, top.indices, True) & okb
        k_tot = min(M, k_eff + (o["carry_nb"] + 1) * int(o["carry_slots"]))
    cmc = cn | cm
    pick = cmc.to(torch.int8).topk(min(M, k_tot), dim=-1)
    idx, valid = pick.indices, pick.values.bool()
    k_tot = idx.shape[-1]
    gl = torch.gather(Lc, 3, idx[..., None].expand(-1, -1, -1, -1, s))
    gl = gl * (o["temp"] if (o["temp_layers"] is None or getattr(self, "_rlr_idx", -1) in o["temp_layers"]) else 1.0)
    _lt = getattr(self, "lr_group_logtemp", None)
    if _lt is not None:
        gl = gl * torch.exp(o["temp_gain"] * _lt.float()).view(1, -1, 1, 1, 1).to(gl.dtype)
    rr = r.view(B, 1, nq, 1)
    gl = gl + (torch.gather(cm.expand(B, H, nq, M), 3, idx).to(gl.dtype) * (rr - rr.detach()))[..., None]
    gl = gl.masked_fill(~valid[..., None], float("-inf")).reshape(B, H, nq, k_tot * s)
    bi = torch.arange(B, device=dev).view(B, 1, 1, 1)
    hi = torch.arange(H, device=dev).view(1, H, 1, 1)
    gv = Vf.view(B, H, M, s, D)[bi, hi, idx].reshape(B, H, nq, k_tot * s, D)
    w = torch.nan_to_num(torch.softmax(gl, dim=-1), nan=0.0)
    return torch.nan_to_num(torch.einsum("bhqt,bhqtd->bhqd", w.to(gv.dtype), gv))


def _long_range_dense(self, Q, K, V, N):
    """dense_read: every readable cell is read (quadratic cost). Equals the top-k path with topk >= number of cells."""
    o = self._rlr
    B, H, _, D = Q.shape
    s, Bq = self.cell_stride, self._cell_block
    li = getattr(self, "_rlr_idx", -1)
    M = N // s
    out = Q.new_zeros(B, H, N, D)
    if M == 0:
        return self.lr_norm(out)
    Kf = K[:, :, :M * s].float()
    Vf = V[:, :, :M * s]
    tmul = o["temp"] if (o["temp_layers"] is None or li in o["temp_layers"]) else 1.0
    _lt = getattr(self, "lr_group_logtemp", None)
    gc, n0 = None, 0
    if o.get("gen_cache") and not self.training:
        gc = o.setdefault("_gc", {})
        if ("out", li) in gc and gc[("out", li)].shape[2] <= N and gc[("out", li)].shape[0] == B:
            n0 = gc[("out", li)].shape[2]
            out[:, :, :n0] = gc[("out", li)]
    tpos = torch.arange(M * s, device=Q.device)
    for q0 in range(n0, N, o["qchunk"]):
        q1 = min(q0 + o["qchunk"], N)
        lim = (torch.arange(q0, q1, device=Q.device) // Bq * Bq) // s * s       # readable tokens of each query: [0, lim)
        E = int(lim.max())
        if E == 0:
            continue
        L = torch.einsum("bhqd,bhnd->bhqn", Q[:, :, q0:q1].float(), Kf[:, :, :E]) * self.scale * tmul
        if _lt is not None:
            L = L * torch.exp(o["temp_gain"] * _lt.float()).view(1, -1, 1, 1).to(L.dtype)
        L = L.masked_fill((tpos[None, :E] >= lim[:, None]).view(1, 1, q1 - q0, E), float("-inf"))
        w = torch.nan_to_num(torch.softmax(L, dim=-1), nan=0.0)                  # rows with nothing readable -> 0
        out[:, :, q0:q1] = torch.matmul(w.to(Vf.dtype), Vf[:, :, :E]).to(out.dtype)
        del L, w
    if gc is not None:
        gc[("out", li)] = out.detach()
    return self.lr_norm(out.to(Q.dtype)) * o["gain"]


def _long_range_xbatch(self, Q, K, V, sigma, N):
    """xbatch: top-k over own readable cells plus the other sequences' cells under the same positional rule (training only)."""
    o = self._rlr
    for k_, v_ in (("selector", "native"), ("prior", "native"), ("farfield", "none"), ("fusion", "joint"), ("neighbours", 0),
                   ("zthresh", None), ("qema", 0.0), ("pool", None), ("carry", 0), ("sel_heads", None)):
        if o[k_] != v_:
            raise ValueError(f"xbatch supports only the default {k_}")
    B, H, _, D = Q.shape
    s, Bq = self.cell_stride, self._cell_block
    dev = Q.device
    li = getattr(self, "_rlr_idx", -1)
    M = N // s
    out = Q.new_zeros(B, H, N, D)
    if M == 0:
        return self.lr_norm(out)
    MB = B * M
    Kf = K[:, :, :M * s].float()
    a = Kf.view(B, H, M, s, D).norm(dim=-1).amax(-1)                             # (B, H, M)
    Kall = Kf.permute(1, 0, 2, 3).reshape(1, H, MB * s, D)                       # cell j of sequence x sits at x * M + j
    Vall = V[:, :, :M * s].permute(1, 0, 2, 3).reshape(H, MB, s, D)
    aall = a.permute(1, 0, 2).reshape(1, H, 1, MB)
    cen = (torch.arange(M, device=dev, dtype=torch.float32) + 0.5) * s
    cell_end = (torch.arange(M, device=dev) + 1) * s
    lam = self.sel_scale.float().view(1, H, 1, 1)
    sig = sigma.float().view(1, H, 1, 1)
    kk = (o["topk"] if (o["topk_layers"] is None or li in o["topk_layers"]) else None) or self.cell_topk
    tmul = o["temp"] if (o["temp_layers"] is None or li in o["temp_layers"]) else 1.0
    _lt = getattr(self, "lr_group_logtemp", None)
    bix = torch.arange(B, device=dev)
    own = (torch.arange(MB, device=dev) // M)[None, :] == bix[:, None]           # (B, MB)
    hi = torch.arange(H, device=dev).view(1, H, 1, 1)
    xs = o.setdefault("_xb", [0.0, 0.0, 0])
    for q0 in range(0, N, o["qchunk"]):
        q1 = min(q0 + o["qchunk"], N)
        nq = q1 - q0
        pos = torch.arange(q0, q1, device=dev)
        ok = cell_end[None, :] <= (pos // Bq * Bq)[:, None]                      # (nq, M): the same rule for every sequence
        if not bool(ok.any()):
            continue
        okb = ok.repeat(1, B).view(1, 1, nq, MB)
        L = torch.einsum("bhqd,xhnd->bhqn", Q[:, :, q0:q1].float(), Kall) * self.scale   # (B, H, nq, MB*s)
        Lc = L.view(B, H, nq, MB, s)
        erf = torch.erf((pos.float().view(1, 1, -1, 1) - cen.view(1, 1, 1, M)).abs() / (2.0 * sig))     # (1, H, nq, M)
        erf = torch.where(own.view(B, 1, 1, MB), erf.repeat(1, 1, 1, B), torch.ones((), device=dev))      # foreign cells: far limit
        score = (Lc.mean(-1) + lam * aall * erf).masked_fill(~okb, -1e9)
        k_eff = min(kk, MB)
        top = score.detach().topk(k_eff, dim=-1)
        cmask = torch.zeros(B, H, nq, MB, dtype=torch.bool, device=dev).scatter_(-1, top.indices, True) & okb
        pick = cmask.to(torch.int8).topk(k_eff, dim=-1)
        idx, valid = pick.indices, pick.values.bool()                            # (B, H, nq, k)
        gl = torch.gather(Lc, 3, idx[..., None].expand(-1, -1, -1, -1, s)) * tmul
        if _lt is not None:
            gl = gl * torch.exp(o["temp_gain"] * _lt.float()).view(1, -1, 1, 1, 1).to(gl.dtype)
        gl = gl.masked_fill(~valid[..., None], float("-inf")).reshape(B, H, nq, k_eff * s)
        gv = Vall[hi, idx].reshape(B, H, nq, k_eff * s, D)
        w = torch.nan_to_num(torch.softmax(gl, dim=-1), nan=0.0)
        out[:, :, q0:q1] = torch.einsum("bhqt,bhqtd->bhqd", w.to(gv.dtype), gv).to(out.dtype)
        with torch.no_grad():                                                    # share of the cells read that are foreign
            xs[0] += float((valid & ~torch.gather(own.view(B, 1, 1, MB).expand(B, H, nq, MB), 3, idx)).sum())
            xs[1] += float(valid.sum())
        del L, Lc, gl, gv, w
    xs[2] += 1
    if xs[2] % 4800 == 0:
        print(f"[xbatch] calls {xs[2]} | foreign share of cells read {xs[0] / max(xs[1], 1.0):.4f} | B {B}", flush=True)
        xs[0] = xs[1] = 0.0
    return self.lr_norm(out.to(Q.dtype)) * o["gain"]


def _long_range(self, Q, K, V, sigma, N):
    o = self._rlr
    if o.get("xbatch") and self.training and Q.shape[0] > 1:
        return _long_range_xbatch(self, Q, K, V, sigma, N)
    if o.get("dense_read") and (o["topk_layers"] is None or getattr(self, "_rlr_idx", -1) in o["topk_layers"]):
        return _long_range_dense(self, Q, K, V, N)
    B, H, _, D = Q.shape
    s, Bq = self.cell_stride, self._cell_block
    dev = Q.device
    M = N // s
    out = Q.new_zeros(B, H, N, D)
    if M == 0:
        return self.lr_norm(out)
    sc = self.scale
    if o["qema"] > 0:
        g, Qf0 = o["qema"], Q.float()
        Qs = Qf0.clone()
        for lag in range(1, o["qema_len"] + 1):
            Qs[:, :, lag:] += (g ** lag) * Qf0[:, :, :-lag]
        Q = (Qs * (1.0 - g)).to(Q.dtype) if o.get("qema_norm", True) else Qs.to(Q.dtype)
        # keep the query scale: rescale to the original per-position norm
        Q = (Q.float() * (Qf0.norm(dim=-1, keepdim=True) / Q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6))).to(K.dtype)
    Kf = K[:, :, :M * s].float()
    Vf = V[:, :, :M * s]
    Kc = Kf.view(B, H, M, s, D)
    if o["prior"] == "centred":
        csum = Kc.sum(3).cumsum(2)
        cnt = (torch.arange(M, device=dev).float() + 1) * s
        run = csum / cnt.view(1, 1, M, 1)                      # causal running mean of keys up to each cell
        a = (Kc - run[:, :, :, None]).norm(dim=-1).amax(-1)
    else:
        a = Kc.norm(dim=-1).amax(-1)                           # (B, H, M)
    if o["norm_store"] is not None:
        o["norm_store"].setdefault(getattr(self, "_rlr_idx", -1), []).append(a[0].detach().float().cpu())
    cen = (torch.arange(M, device=dev, dtype=torch.float32) + 0.5) * s
    cell_end = (torch.arange(M, device=dev) + 1) * s
    lam = self.sel_scale.float().view(1, H, 1, 1)
    sig = sigma.float().view(1, H, 1, 1)
    kk = (o["topk"] if (o["topk_layers"] is None or getattr(self, "_rlr_idx", -1) in o["topk_layers"]) else None) or self.cell_topk
    li = getattr(self, "_rlr_idx", -1)
    def _head_mask(names):
        hl = [int(x.split(".")[1]) for x in (names or []) if int(x.split(".")[0]) == li]
        if not hl:
            return None
        m_ = torch.zeros(H, dtype=torch.bool, device=dev)
        m_[hl] = True
        return m_
    hm_origin, hm_sel = _head_mask(o["origin_heads"]), _head_mask(o["sel_heads"])
    car = _carry_votes(self, o, Q, Kf, a, lam, sig, cen, cell_end, hm_origin, li, N, M, s, Bq, sc) if o["carry"] else None
    far = o["farfield"] != "none"
    if far:
        Vbar = Vf.float().view(B, H, M, s, D).mean(3)          # (B, H, M, D)
    if o["pool"]:
        act = torch.zeros(B, H, M, device=dev)                 # read activation per cell
        alive = torch.ones(B, H, M, dtype=torch.bool, device=dev)   # not yet evicted
        qstep = Bq                                              # pools change at query-block boundaries
    else:
        qstep = o["qchunk"]
    gc, n0 = None, 0
    if o.get("gen_cache") and not self.training and not o["pool"]:
        gc = o.setdefault("_gc", {})
        if ("out", li) in gc and gc[("out", li)].shape[2] <= N and gc[("out", li)].shape[0] == B:
            n0 = gc[("out", li)].shape[2]
            out[:, :, :n0] = gc[("out", li)]
    for q0 in range(n0, N, qstep):
        q1 = min(q0 + qstep, N)
        pos = torch.arange(q0, q1, device=dev)
        ok = cell_end[None, :] <= (pos // Bq * Bq)[:, None]    # (nq, M)
        if not bool(ok.any()):
            continue
        L = torch.einsum("bhqd,bhnd->bhqn", Q[:, :, q0:q1].float(), Kf) * sc     # (B, H, nq, M*s)
        Lc = L.view(B, H, q1 - q0, M, s)
        mean = Lc.mean(-1)
        def content_of(sel):
            if sel == "native":
                return mean
            elif sel == "cum2":
                return mean + 0.5 * Lc.var(-1, unbiased=False)
            elif sel == "lse":
                return torch.logsumexp(Lc, -1)
            elif sel == "maxsim":
                return Lc.amax(-1)
            elif sel.startswith("normtop"):                    # max over the m highest-norm keys of each cell (a stored summary)
                m = int(sel[len("normtop"):].split("+")[0])
                nidx = Kc.norm(dim=-1).topk(m, dim=-1).indices                                   # (B, H, M, m)
                c_ = torch.gather(Lc, 4, nidx[:, :, None].expand(-1, -1, q1 - q0, -1, -1)).amax(-1)
                return torch.maximum(c_, mean) if sel.endswith("+mean") else c_
            elif sel.startswith("submax"):                     # max over sub-cell mean keys (sub-cells of g tokens): s/g vectors per cell
                g = int(sel[len("submax"):])
                return Lc.reshape(B, H, q1 - q0, M, s // g, g).mean(-1).amax(-1)
            elif sel == "shift":                               # boundary-robust: max of the cell mean and the two half-shifted window means
                hm = Lc.reshape(B, H, q1 - q0, M, 2, s // 2).mean(-1)                             # half-cell means (2 summaries per cell)
                mid = (hm[..., :-1, 1] + hm[..., 1:, 0]) / 2                                      # windows straddling each boundary
                left = torch.cat([mean[..., :1], mid], dim=-1)                                    # window ending in the first half of cell c
                right = torch.cat([mid, mean[..., -1:]], dim=-1)                                  # window starting in the second half of cell c
                ok_next = torch.cat([ok[:, 1:], torch.zeros_like(ok[:, :1])], dim=-1)             # cell c+1 must itself be readable (causality)
                right = torch.where(ok_next.view(1, 1, q1 - q0, M), right, mean)
                return torch.maximum(mean, torch.maximum(left, right))
            elif sel.startswith("topm"):                       # mean of the m largest token logits (m=1 is maxsim)
                return Lc.topk(int(sel[4:]), dim=-1).values.mean(-1)
            else:
                raise ValueError(sel)

        sel = o["selector"]
        if sel.startswith("cascade:"):                     # cheap shortlist of n cells, then exact max-token rank inside it
            _, cheap, n_short = sel.split(":")
            with_prior = cheap.endswith("+p")
            cs = content_of(cheap[:-2] if with_prior else cheap)
            if with_prior:                                 # the native FS score (mean key + norm prior) as the shortlist rule
                cs = cs + lam * a[:, :, None, :] * torch.erf((pos.float().view(1, 1, -1, 1) - cen.view(1, 1, 1, M)).abs() / (2.0 * sig))
            cs = cs.masked_fill(~ok.view(1, 1, q1 - q0, M), -1e9)
            short = torch.zeros_like(cs, dtype=torch.bool).scatter_(-1, cs.topk(min(int(n_short), M), dim=-1).indices, True)
            content = Lc.amax(-1).masked_fill(~short, -1e9)
        elif sel == "fsb":
            nat_ = (mean + lam * a[:, :, None, :] * torch.erf((pos.float().view(1, 1, -1, 1) - cen.view(1, 1, 1, M)).abs() / (2.0 * sig))
                    ).masked_fill(~ok.view(1, 1, q1 - q0, M), -1e9)
            w_ = min(int(o["fsb_width"]), M)
            short = torch.zeros_like(nat_, dtype=torch.bool).scatter_(-1, nat_.topk(w_, dim=-1).indices, True)
            tau_ = torch.as_tensor(o["fsb_tau"][self._rlr_idx], device=dev, dtype=a.dtype).view(1, H, 1, 1)
            adm_ = (a[:, :, None, :] >= tau_).expand_as(nat_)
            t2_ = nat_.masked_fill(~adm_, -1e9).topk(w_, dim=-1)
            short = short | (torch.zeros_like(short).scatter_(-1, t2_.indices, True) & adm_)
            if o["carry_candidate"] and car is not None:
                act_ = car[2][:, q0:q1]
                for d_ in range(o["carry_nb"] + 1):
                    cd_ = car[0][:, q0:q1] + d_
                    add_ = torch.zeros(B, q1 - q0, M, dtype=torch.bool, device=dev).scatter_(-1, cd_.clamp_max(M - 1)[..., None], True)
                    short = short | ((add_ & (cd_ < M)[..., None] & act_[..., None])[:, None] & ok.view(1, 1, q1 - q0, M))
            content = torch.logsumexp(Lc, -1).masked_fill(~short, -1e9)
        else:
            content = content_of(sel)
        if hm_sel is not None:                                 # per-head selector choice
            content = torch.where(hm_sel.view(1, H, 1, 1), content_of(o["sel_heads_selector"]), content)
        if o["prior"] == "none":
            score = content
        else:
            erf = torch.erf((pos.float().view(1, 1, -1, 1) - cen.view(1, 1, 1, M)).abs() / (2.0 * sig))
            score = content + lam * a[:, :, None, :] * erf
        okb = ok.view(1, 1, q1 - q0, M)
        if o["pool"]:
            nel = int(ok[0].sum())                             # cells eligible for this block (a prefix of the cells)
            if nel > o["pool_p"] + o["pool_w"]:
                elig = torch.zeros(M, dtype=torch.bool, device=dev); elig[:nel] = True
                recent = torch.zeros(M, dtype=torch.bool, device=dev); recent[nel - o["pool_w"]:nel] = True
                an = a / a.amax(-1, keepdim=True).clamp_min(1e-9)
                rule = {"norm": a, "history": act + 1e-4 * an, "recency": torch.arange(M, device=dev).float().expand(B, H, M),
                        "history+norm": act / act.amax(-1, keepdim=True).clamp_min(1e-9) + an}[o["pool"]]
                rule = rule.masked_fill(~(alive & elig & ~recent), -float("inf"))
                keep = torch.zeros(B, H, M, dtype=torch.bool, device=dev).scatter_(-1, rule.topk(o["pool_p"], -1).indices, True)
                alive = alive & (keep | recent | ~elig)        # everything else among the eligible is evicted for good
            okb = okb & alive[:, :, None, :]
        score = score.masked_fill(~okb, -1e9)
        k_eff = min(kk, M)
        top = score.detach().topk(k_eff, dim=-1)
        cmask = torch.zeros(B, H, q1 - q0, M, dtype=torch.bool, device=dev).scatter_(-1, top.indices, True) & okb
        if o["zthresh"] is not None:
            nok = okb.float().sum(-1, keepdim=True).clamp_min(1)
            mu = (score * okb).sum(-1, keepdim=True) / nok
            sd = (((score - mu) ** 2) * okb).sum(-1, keepdim=True).div(nok).sqrt()
            cmask = cmask & (score >= mu + o["zthresh"] * sd)
        for d in range(1, o["neighbours"] + 1):
            sh = torch.zeros_like(cmask)
            sh[..., d:] = cmask[..., :-d]
            cmask = cmask | (sh & okb)
        if o["pool"]:
            act = act * (1.0 - 1.0 / max(1.0, (q0 / Bq) + 1.0)) ** o["pool_decay"] + cmask.float().sum(2)   # slow power-law-like decay
        if o["stats"] is not None:
            st = o["stats"]
            st["cells_read"] = st.get("cells_read", 0.0) + float(cmask.sum())
            st["queries"] = st.get("queries", 0.0) + float(okb.any(-1).expand(B, H, -1).sum())
        # gather the selected cells (padding slots are masked) instead of a dense softmax over every token
        nq = q1 - q0
        k_tot = min(M, k_eff * (1 + o["neighbours"]))
        pick = cmask.to(torch.int8).topk(k_tot, dim=-1)                              # indices of selected cells
        idx, valid = pick.indices, pick.values.bool()                                # (B, H, nq, k_tot)
        gl = torch.gather(Lc, 3, idx[..., None].expand(-1, -1, -1, -1, s))           # (B, H, nq, k_tot, s)
        gl = gl * (o["temp"] if (o["temp_layers"] is None or getattr(self, "_rlr_idx", -1) in o["temp_layers"]) else 1.0)
        _lt = getattr(self, "lr_group_logtemp", None)
        if _lt is not None:                                                          # learned per-head temperature
            gl = gl * torch.exp(o["temp_gain"] * _lt.float()).view(1, -1, 1, 1, 1).to(gl.dtype)
        if o["fusion"] != "joint":
            rsel = torch.gather(score, 3, idx)                                       # (B, H, nq, k_tot), differentiable
            if o["fusion"] == "loggate":
                gl = gl + (rsel - rsel.detach())[..., None]
            elif o["fusion"] == "sasgate":                                           # SAS-style soft log-gate (arXiv 2609.13141): training only,
                if self.training:                                                    # inference is the plain hard top-k operator
                    lg = torch.log_softmax(score.masked_fill(~okb, float("-inf")), dim=-1)      # gate over ALL readable cells
                    gl = gl + torch.nan_to_num(torch.gather(lg, 3, idx), neginf=0.0)[..., None]
            else:                                                                    # hier: p(cell) * p(token | cell)
                pc = torch.log_softmax(rsel.masked_fill(~valid, float("-inf")), dim=-1)
                gl = torch.log_softmax(gl, dim=-1) + torch.nan_to_num(pc, neginf=0.0)[..., None]
        gl = gl.masked_fill(~valid[..., None], float("-inf")).reshape(B, H, nq, k_tot * s)
        Vcells = Vf.view(B, H, M, s, D)
        bi = torch.arange(B, device=dev).view(B, 1, 1, 1)
        hi = torch.arange(H, device=dev).view(1, H, 1, 1)
        gv = Vcells[bi, hi, idx].reshape(B, H, nq, k_tot * s, D)                     # (B, H, nq, k_tot*s, D)
        if far:
            fl = mean + math.log(s)
            if o["farfield"] == "mono2":
                fl = fl + 0.5 * Lc.var(-1, unbiased=False)
            fl = fl.masked_fill(cmask | ~okb, float("-inf"))                        # unselected, eligible cells only
            if o["farfield"] == "bg":
                nun = (~cmask & okb).float().sum(-1, keepdim=True).clamp_min(1.0)
                wb = torch.nan_to_num(torch.softmax(fl, dim=-1), nan=0.0)             # mass shares among unselected cells
                vb = torch.matmul(wb.to(Vf.dtype), Vbar.to(Vf.dtype))                # (B, H, nq, D) background value
                bl = torch.logsumexp(fl, dim=-1, keepdim=True) - torch.log(nun)      # mean unselected cell mass
                w = torch.nan_to_num(torch.softmax(torch.cat([gl, bl], dim=-1), dim=-1), nan=0.0)
                ob = (torch.einsum("bhqt,bhqtd->bhqd", w[..., :k_tot * s].to(gv.dtype), gv)
                      + w[..., k_tot * s:].to(vb.dtype) * vb)
            else:
                w = torch.nan_to_num(torch.softmax(torch.cat([gl, fl], dim=-1), dim=-1), nan=0.0)
                ob = (torch.einsum("bhqt,bhqtd->bhqd", w[..., :k_tot * s].to(gv.dtype), gv)
                      + torch.matmul(w[..., k_tot * s:].to(Vf.dtype), Vbar.to(Vf.dtype)))
        else:
            w = torch.nan_to_num(torch.softmax(gl, dim=-1), nan=0.0)                 # rows with nothing selected -> 0
            ob = torch.einsum("bhqt,bhqtd->bhqd", w.to(gv.dtype), gv)
        del gl, gv, w
        if car is not None:
            g = _carry_gate(self, o, H, dev)
            act = car[2][:, q0:q1]
            if o["stats"] is not None:
                o["stats"]["carry_active"] = o["stats"].get("carry_active", 0.0) + float(act.sum())
                o["stats"]["carry_positions"] = o["stats"].get("carry_positions", 0.0) + float(act.numel())
            if o["carry_candidate"]:
                g = None
            if g is not None and o["carry_content"] and o["carry_slots"] == 1:
                g = _carry_content_gate(self, o, Lc, okb, top, car[0][:, q0:q1], g)
            elif g is not None:
                g = g.view(1, H, 1, 1)
            if g is not None and bool(act.any()) and (self.training or bool((g != 0).any())):
                obc = _carry_read(self, o, Lc, Vf, okb, top, k_eff, car[0][:, q0:q1], car[1][:, q0:q1])
                ob = ob + ((g * act.view(B, 1, nq, 1)).to(ob.dtype) * (obc.to(ob.dtype) - ob))
        out[:, :, q0:q1] = ob.to(out.dtype)
        del L, Lc
    if gc is not None:
        gc[("out", li)] = out.detach()
    return self.lr_norm(out.to(Q.dtype)) * o["gain"]


def reset_gen_cache(model):
    """Forget the cached positions (call before every new sequence when gen_cache is on)."""
    for blk in model.blocks:
        o = getattr(blk.attn.fsattn, "_rlr", None)
        if o is not None:
            for k in ("_gc", "_votes", "_votes_raw"):
                o.pop(k, None)


def install(model, **opts):
    o = dict(DEFAULTS)
    o.update(opts)
    n = 0
    for i, blk in enumerate(model.blocks):
        at = blk.attn.fsattn
        if o["layers"] is not None and i not in o["layers"]:
            if hasattr(at, "_rlr"):
                uninstall_layer(at)
            continue
        at._rlr = o
        at._rlr_idx = i
        if o.get("temp_from"):
            if "_lt_cache" not in o:
                from safetensors.torch import load_file
                o["_lt_cache"] = {k: v for k, v in load_file(o["temp_from"]).items() if k.endswith("lr_group_logtemp")}
            key = [k for k in o["_lt_cache"] if f"blocks.{i}." in k]
            assert key, f"no learned temperature for layer {i} in {o['temp_from']}"
            at.lr_group_logtemp = o["_lt_cache"][key[0]].to(next(at.parameters()).device)
        elif isinstance(getattr(at, "lr_group_logtemp", None), torch.Tensor) and not isinstance(at.lr_group_logtemp, torch.nn.Parameter):
            del at.lr_group_logtemp
        if o.get("carry_from"):
            if "_cg_cache" not in o:
                from safetensors.torch import load_file
                o["_cg_cache"] = {k: v for k, v in load_file(o["carry_from"]).items() if "lr_group_carry_" in k}
            for nm in ("lr_group_carry_accept", "lr_group_carry_emit") + (("lr_group_carry_slope",) if o["carry_content"] else ()):
                key = [k for k in o["_cg_cache"] if f"blocks.{i}." in k and k.endswith(nm)]
                assert key, f"no {nm} for layer {i} in {o['carry_from']}"
                setattr(at, nm, o["_cg_cache"][key[0]].to(next(at.parameters()).device))
        else:
            for nm in ("lr_group_carry_accept", "lr_group_carry_emit", "lr_group_carry_slope"):
                if isinstance(at.__dict__.get(nm, None), torch.Tensor):
                    del at.__dict__[nm]
        at._long_range = types.MethodType(_long_range, at)
        at.recompute_long_range = False
        n += 1
    return n


def uninstall_layer(at):
    for nm in ("lr_group_carry_accept", "lr_group_carry_emit", "lr_group_carry_slope"):   # learned gates loaded for evaluation
        if isinstance(at.__dict__.get(nm, None), torch.Tensor):
            del at.__dict__[nm]
    if isinstance(at.__dict__.get("lr_group_logtemp", None), torch.Tensor):       # learned temperature loaded for evaluation
        del at.__dict__["lr_group_logtemp"]
    if "_long_range" in at.__dict__:
        del at.__dict__["_long_range"]
    if hasattr(at, "_rlr"):
        del at._rlr


def uninstall(model):
    for blk in model.blocks:
        uninstall_layer(blk.attn.fsattn)


def install_class(**opts):
    """Patch FSAttn itself (every instance, present and future): for training scripts. Keeps the layer's own
    gradient-checkpointing of the long-range branch."""
    from src.fsattn.attention import FSAttn
    o = dict(DEFAULTS)
    o.update(opts)
    FSAttn._rlr = o
    FSAttn._long_range = _long_range
    if o["learn_temp"] and not getattr(FSAttn, "_rlr_init_patched", False):
        _init = FSAttn.__init__

        def __init__(self, *a, **k):
            _init(self, *a, **k)
            self.lr_group_logtemp = torch.nn.Parameter(torch.zeros(self.n_heads))
        FSAttn.__init__ = __init__
        FSAttn._rlr_init_patched = True
    if (o["carry"] or o["origin_heads"] or o["sel_heads"] or o["topk_layers"] is not None) and not getattr(FSAttn, "_rlr_carry_patched", False):
        from experiments.scaling.model import FreeSoloLM
        _init2, _minit = FSAttn.__init__, FreeSoloLM.__init__

        def __init__(self, *a, **k):                                             # the gates (both theta = 0: the model is unchanged)
            _init2(self, *a, **k)
            if o["carry"]:
                self.lr_group_carry_accept = torch.nn.Parameter(torch.zeros(self.n_heads))
                self.lr_group_carry_emit = torch.nn.Parameter(torch.zeros(self.n_heads), requires_grad=not o["carry_emit_fixed"])
                if o["carry_content"]:
                    self.lr_group_carry_slope = torch.nn.Parameter(torch.zeros(self.n_heads))

        def _model_init(self, *a, **k):                                          # the layers need their index (origin heads, hit store)
            _minit(self, *a, **k)
            for i, blk in enumerate(self.blocks):
                blk.attn.fsattn._rlr_idx = i
        FSAttn.__init__ = __init__
        FreeSoloLM.__init__ = _model_init
        FSAttn._rlr_carry_patched = True
    return o
