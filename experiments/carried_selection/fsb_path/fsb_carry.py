"""Carried selection on the FS-B inference path (experimental, off unless installed).

A few fixed "origin" heads each name one cell per query position: the best cell by (best-matching token + the native
prior) inside that head's native top-`shortlist` cells (mean key + prior). A (position, cell) hit counts when at least
`agree` origin heads of this layer and the layers below name the cell at that position; hits on cells that drew more
than a `habit` share of all earlier hits are dropped (once 64 hits exist). From the first layer where `agree` heads can
have spoken, every position is offered the cell with the most counted hits over the previous `window` positions (never
its own), if that count exceeds `min_w`, plus the next `nb` cells. Offered cells replace the lowest-ranked of the
head's read cells (mode "replace") or are read in addition (mode "add").

One pass, layer-causal: a layer reads only hits of itself and lower layers, at earlier positions. The hits are computed
from the layer's queries and keys, which the offers do not change, so within a layer hits come first and offers second.

Plain PyTorch, batch size 1. The prefill computes a layer's hits for the whole prompt at once. The decode step stores
the origin heads' queries as their layers run and, at the last origin layer, computes all hits of the position in one
batched pass and the offers of the NEXT position for every level (an offer never uses its own position), with
tensor-only operations on fixed-shape buffers (no host reads), so that a step can be captured in a CUDA graph and
replayed (every state update is idempotent for a repeated position).

Not optimised: the native shortlist is taken by scoring every eligible cell's mean key for the origin heads (linear in
the number of cells, a small constant), and the prefill uses dense (positions x cells) count tables.
"""
from __future__ import annotations

import json

import torch

NEG = -1e9


_RANK = {}


def _rank(K: int, device) -> torch.Tensor:
    key = (K, str(device))
    if key not in _RANK:
        _RANK[key] = torch.arange(K, device=device)
    return _RANK[key]


def _compact(x: torch.Tensor) -> torch.Tensor:
    """Entries >= 0 first, in their order, then -1 (a stable partition without a sort)."""
    ok = x >= 0
    n = x.shape[-1]
    out = torch.full(x.shape[:-1] + (n + 1,), -1, dtype=x.dtype, device=x.device)
    out.scatter_(-1, torch.where(ok, ok.cumsum(-1) - 1, n), x)
    return out[..., :n]


def apply_offer(sel: torch.Tensor, off: torch.Tensor, replace: bool) -> torch.Tensor:
    """sel (..., K): a head's read cells in rank order (-1 = empty). off (..., n) broadcastable: offered cells (-1 =
    none). replace: the first K - (number offered) cells of sel are kept and the offered cells follow (K slots);
    else the offered cells are appended (K + n slots). A cell is never listed twice; empty slots go last."""
    K = sel.shape[-1]
    if off.dtype != sel.dtype:
        off = off.to(sel.dtype)
    kept = torch.where(_rank(K, sel.device) < K - (off >= 0).sum(-1, keepdim=True), sel, -1) if replace else sel
    dup = (kept[..., :, None] == off[..., None, :]).any(-1)          # (an empty slot "equal" to an empty offer stays -1)
    allc = _compact(torch.cat([kept.masked_fill(dup, -1), off.expand(*sel.shape[:-1], off.shape[-1])], dim=-1))
    return allc[..., :K].contiguous() if replace else allc


@torch.no_grad()
def int8_readout(attn, cache, q_t: torch.Tensor, sel: torch.Tensor):
    """The decode readout over the cells of sel ((T, 1, K) int64, -1 = empty) for an int8-mode cache, in torch on the
    cache's fixed buffers (so a captured step can hold it): the operations of fsb_tree._fsb_decode_readout on the
    dequantised rows. For read lists that the fused decode readout does not take (K = 7 at head_dim 96). Every cell a
    query may read is complete and lies before the query's block, so no row needs the position mask or the open cell."""
    B, H, _, Dh = q_t.shape
    s = attn.cell_stride
    K = sel.shape[-1]
    sel = sel.view(H, K)
    cells = sel.clamp(min=0)
    rows = (cells[..., None] * s + torch.arange(s, device=sel.device)).view(H, K * s)
    hi = torch.arange(H, device=sel.device).view(H, 1)
    sk = cache._ks_buf[0][hi, cells].float().repeat_interleave(s, dim=-1)[..., None]
    sv = cache._vs_buf[0][hi, cells].float().repeat_interleave(s, dim=-1)[..., None]
    Kc = (cache._qk_buf[0][hi, rows].float() * sk).to(q_t.dtype)
    Vc = (cache._qv_buf[0][hi, rows].float() * sv).to(q_t.dtype)
    sc = torch.einsum("hd,hkd->hk", q_t[0, :, 0], Kc).float() * attn.scale
    allow = (sel >= 0).repeat_interleave(s, dim=-1)
    sc = sc.masked_fill(~allow, NEG)
    w = torch.softmax(sc, dim=-1).to(Vc.dtype)
    ob = torch.einsum("hk,hkd->hd", w, Vc)
    ob = ob * allow.any(dim=-1, keepdim=True).to(ob.dtype)
    return attn.lr_norm(ob.view(1, H, 1, Dh).to(q_t.dtype))


class CarryState:
    def __init__(self, origin, agree, habit, mode="replace", window=64, nb=2, min_w=0.5, shortlist=64, slack=4096,
                 qchunk=256, dense_max=32768, tok_kernel=False):
        assert mode in ("replace", "add"), mode
        self.origin = {}
        for x in origin:
            l, h = (int(v) for v in x.split("."))
            self.origin.setdefault(l, []).append(h)
        self.levels = sorted(self.origin)             # origin layers, ascending; the heads are kept in this order
        self.agree, self.habit = float(agree), (None if habit is None else float(habit))
        self.replace = mode == "replace"
        self.mode = mode
        self.window, self.nb, self.min_w, self.shortlist = int(window), int(nb), float(min_w), int(shortlist)
        self.slack, self.qchunk = int(slack), int(qchunk)
        # prefill only: up to this many prompt tokens the origin heads' best-token scores are taken from one matrix
        # product over every key and then restricted to the shortlist (same hits; faster than gathering the shortlist's
        # keys per query at these lengths, but quadratic in the prompt length); longer prompts gather. 0 = always gather
        self.dense_max = int(dense_max)
        # decode only: best-token scores of the shortlist from FS-B's own re-rank kernel in its "max" mode
        # (fsb_fast_step.rerank_scores_fast) instead of torch gather + product; not bit-identical (summation order)
        self.tok_kernel = bool(tok_kernel)
        cum, self.first = 0, None
        self.cols, c0 = {}, 0
        for l in self.levels:
            self.cols[l] = slice(c0, c0 + len(self.origin[l]))
            c0 += len(self.origin[l])
            cum += len(self.origin[l])
            if self.first is None and cum >= self.agree:
                self.first = l                       # the first layer where `agree` heads can have spoken
        self.nh = c0
        self.rd = [l for l in self.levels if self.first is not None and l >= self.first]    # offering levels
        self.pcap_hint = 0                           # positions the decode will reach (set by the generation drivers)
        self.T = None                                # tables of the current sequence
        self.lay = {}                                # per origin layer: views of the tables (hits, offers)
        self.caches, self.attns = {}, {}
        self.enabled = True
        self.debug = None                            # optional callable(layer, dict) for tests

    # ---- helpers -------------------------------------------------------------------------------------------------
    def level_of(self, li: int):
        if not self.enabled or self.first is None or li < self.first:
            return None
        return max(l for l in self.levels if l <= li)

    def reads(self, li: int) -> bool:
        return self.level_of(li) is not None

    def _low(self, li: int):
        return [l for l in self.levels if l < li]

    def _alloc(self, dev, pcap: int, s: int, N: int):
        nh, nL, nr = self.nh, len(self.levels), len(self.rd)
        lay_of = torch.tensor([l for l in self.levels for _ in self.origin[l]], device=dev)
        T = {"s": s, "pcap": pcap,
             "ids": torch.full((pcap, nh), -1, dtype=torch.long, device=dev),
             "keep": torch.zeros((pcap, nh), dtype=torch.bool, device=dev),
             "cid": torch.full((pcap, max(nr, 1), nh), -1, dtype=torch.long, device=dev),
             "off": torch.full((pcap + 1, max(nr, 1), self.nb + 1), -1, dtype=torch.long, device=dev),
             "rawcnt": torch.zeros((nL, pcap // s + 2), dtype=torch.float32, device=dev),
             "rawtot": torch.zeros((nL,), dtype=torch.float32, device=dev),
             "done": torch.full((), N, dtype=torch.long, device=dev),
             "qbuf": None, "lam": torch.zeros((nh, 1), device=dev), "sig": torch.ones((nh, 1), device=dev),
             "lrank": torch.tensor([i for i, l in enumerate(self.levels) for _ in self.origin[l]], device=dev),
             "memL": lay_of[None, :] <= torch.tensor(self.levels, device=dev)[:, None],            # (nL, nh)
             "memR": lay_of[None, :] <= torch.tensor(self.rd or [-1], device=dev)[:, None],        # (nr, nh)
             "hs": {l: torch.tensor(self.origin[l], device=dev) for l in self.levels}}
        self.T = T
        self.lay = {}
        self.caches, self.attns = {}, {}
        return T

    def _views(self, l: int):
        T = self.T
        v = {"hs": T["hs"][l], "ids": T["ids"][:, self.cols[l]], "keep": T["keep"][:, self.cols[l]]}
        if l in self.rd:
            k = self.rd.index(l)
            v["off"] = T["off"][:, k]
            v["cid"] = T["cid"][:, k]
        self.lay[l] = v

    def _grow(self, pcap: int):
        # eager decode past the reserved positions: larger tables (never under a captured step)
        T = self.T
        for k, extra in (("ids", 0), ("keep", 0), ("cid", 0), ("off", 1)):
            old = T[k]
            new = torch.full((pcap + extra,) + tuple(old.shape[1:]), -1 if old.dtype != torch.bool else 0,
                             dtype=old.dtype, device=old.device)
            new[:old.shape[0]] = old
            T[k] = new
        mc = pcap // T["s"] + 2
        if T["rawcnt"].shape[1] < mc:
            new = torch.zeros((T["rawcnt"].shape[0], mc), dtype=torch.float32, device=T["rawcnt"].device)
            new[:, :T["rawcnt"].shape[1]] = T["rawcnt"]
            T["rawcnt"] = new
        T["pcap"] = pcap
        for l in list(self.lay):
            self._views(l)

    # ---- prefill -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill_layer(self, attn, Q, Kp, Kbar, ceil_c, sigma, N: int):
        """Hits of this layer's origin heads at every prompt position and, from the first offering layer, the offers
        of this level (for the prompt positions and for the first position after the prompt).
        Q (1, H, N, D); Kp (1, H, >= M*s, D) token keys; Kbar (1, H, >= M, D), ceil_c (1, H, >= M)."""
        li = attn._fsb_carry_idx
        if not self.enabled or li not in self.origin:
            return
        assert Q.shape[0] == 1, "carried selection: batch size 1 only"
        dev = Q.device
        s = attn.cell_stride
        Bq = min(attn._cell_block, N)
        if li == self.levels[0] or self.T is None:
            pcap = max(int(self.pcap_hint), N + self.slack)
            self._alloc(dev, pcap, s, N)
        T = self.T
        cs = self.cols[li]
        hs = T["hs"][li]
        n = hs.numel()
        M = N // s                                   # complete cells
        lr = self.levels.index(li)
        low = self._low(li)
        idx = torch.arange(N, device=dev)
        mvis_all = (idx // Bq * Bq) // s
        with torch.autocast(device_type=dev.type, enabled=False):
            T["lam"][cs] = attn.sel_scale.float().index_select(0, hs).view(n, 1)
            T["sig"][cs] = sigma.float().index_select(0, hs).view(n, 1)
            if M >= 2:
                Kb = Kbar[0].index_select(0, hs)[:, :M].float()
                A = ceil_c[0].index_select(0, hs)[:, :M].float()
                Ko = Kp[0].index_select(0, hs)[:, :M * s].float()
                lam = T["lam"][cs].view(n, 1, 1)
                sig = T["sig"][cs].view(n, 1, 1)
                cen = (torch.arange(M, device=dev, dtype=torch.float32) + 0.5) * s
                carange = torch.arange(M, device=dev)
                S = min(self.shortlist, M)
                hi = torch.arange(n, device=dev).view(n, 1, 1)
                offs = torch.arange(s, device=dev)
                sc = float(attn.scale)
                qch = self.qchunk * 4 if N <= self.dense_max else self.qchunk
                for q0 in range(0, N, qch):
                    q1 = min(q0 + qch, N)
                    nq = q1 - q0
                    pos = idx[q0:q1]
                    mv = mvis_all[q0:q1]
                    if int(mv[-1]) < 2:
                        continue
                    ok = carange[None, :] < mv[:, None]
                    q = Q[0].index_select(0, hs)[:, q0:q1].float()
                    pri = lam * A[:, None, :] * torch.erf((pos.float().view(1, nq, 1) - cen.view(1, 1, M)).abs() / (2.0 * sig))
                    nat = (torch.einsum("hqd,hmd->hqm", q, Kb) * sc + pri).masked_fill(~ok[None], NEG)
                    sh = nat.topk(S, dim=-1).indices.sort(dim=-1).values
                    shok = sh < mv.view(1, nq, 1)
                    if N <= self.dense_max:
                        best = torch.einsum("hqd,htd->hqt", q, Ko).view(n, nq, M, s).amax(-1)
                        lg = torch.gather(best, 2, sh) * sc
                        del best
                    else:
                        rows = (sh[..., None] * s + offs).view(n, nq, S * s)
                        keys = Ko[hi, rows]
                        lg = torch.einsum("hqd,hqtd->hqt", q, keys).view(n, nq, S, s).amax(-1) * sc
                        del keys
                    scr = (lg + torch.gather(pri, 2, sh)).masked_fill(~shok, NEG)
                    hit = torch.gather(sh, 2, scr.argmax(-1, keepdim=True))[..., 0]
                    hit = torch.where((mv >= 2)[None, :], hit, torch.full_like(hit, -1))
                    T["ids"][q0:q1, cs] = hit.transpose(0, 1)
            Md = max(M, 1)
            c1 = cs.stop                                # the heads of this layer and of the layers below
            ids_all = T["ids"][:N, :c1]
            raw = torch.zeros(N, Md, device=dev).scatter_add_(1, ids_all.clamp(min=0), (ids_all >= 0).float())
            cr = raw.cumsum(0)
            del raw
            own = T["ids"][:N, cs]
            if self.habit is not None:
                before = torch.cat([cr.new_zeros(1, Md), cr[:-1]], dim=0)
                tb = before.sum(-1, keepdim=True)
                bh = torch.gather(before, 1, own.clamp(min=0))
                keep = (own >= 0) & ((bh <= self.habit * tb) | (tb < 64))
                del before
            else:
                keep = own >= 0
            T["keep"][:N, cs] = keep
            T["rawcnt"][lr, :Md] = cr[-1]
            T["rawtot"][lr] = cr[-1].sum()
            del cr
            self._views(li)
            if li in self.rd:
                k = self.rd.index(li)
                keep_all = T["keep"][:N, :c1]
                eq = (ids_all[:, :, None] == ids_all[:, None, :]) & keep_all[:, None, :]
                counted = keep_all & (eq.sum(-1) >= self.agree)
                cid = torch.where(counted, ids_all, torch.full_like(ids_all, -1))
                T["cid"][:N, k, :c1] = cid
                tot = torch.zeros(N, Md, device=dev).scatter_add_(1, cid.clamp(min=0), counted.float())
                C = torch.cat([tot.new_zeros(1, Md), tot.cumsum(0)], dim=0)
                del tot
                idx1 = torch.arange(N + 1, device=dev)                             # position N: the first decode position
                win = C[idx1] - C[(idx1 - self.window).clamp_min(0)]
                del C
                r, cell = win.max(-1)
                del win
                act = r > self.min_w
                oc = cell[:, None] + torch.arange(self.nb + 1, device=dev)
                mv1 = torch.cat([mvis_all, mvis_all.new_tensor([(N // attn._cell_block * attn._cell_block) // s])])
                off = torch.where(act[:, None] & (oc < mv1[:, None]), oc, torch.full_like(oc, -1))
                T["off"][:N + 1, k] = off
        if self.debug is not None:
            self.debug(li, {"phase": "prefill", "Q": Q, "Kp": Kp, "N": N, "state": self.lay[li], "attn": attn, "sigma": sigma,
                            "Kbar": Kbar, "ceil": ceil_c})

    @torch.no_grad()
    def prefill_apply(self, attn, sel: torch.Tensor, N: int) -> torch.Tensor:
        """sel (1, H, Npad, K) read cells of the prompt positions -> with this layer's offers applied."""
        L = self.level_of(attn._fsb_carry_idx)
        if L is None:
            return sel
        off = self.lay[L]["off"][:N]
        Npad = sel.shape[2]
        if Npad > N:
            off = torch.cat([off, off.new_full((Npad - N, off.shape[1]), -1)], dim=0)
        return apply_offer(sel, off.view(1, 1, Npad, -1), self.replace)

    # ---- decode --------------------------------------------------------------------------------------------------
    @staticmethod
    def _tok_keys(cache, hs, rows, s):
        hi = hs.view(-1, 1)
        if getattr(cache, "use_int8", False):
            return cache._qk_buf[0][hi, rows].float() * cache._ks_buf[0][hi, rows // s].float()[..., None]
        kb = cache._k_buf if getattr(cache, "_k_buf", None) is not None else cache.lr_tokens()[0]
        return kb[0][hi, rows].float()

    @torch.no_grad()
    def decode_layer(self, attn, q_t, cache, sigma, pos):
        """One decode position. Origin layers store their heads' queries; the last origin layer then computes the
        position's hits and the next position's offers. Offering layers return this position's offered cells
        ((1, nb + 1) int64, -1 = none), else None."""
        li = attn._fsb_carry_idx
        L = self.level_of(li)
        is_origin = li in self.origin
        T = self.T
        if not self.enabled or T is None or (not is_origin and L is None):
            return None
        dev = q_t.device
        if torch.is_tensor(pos):
            p = pos.long().reshape(())
        else:
            p = torch.full((), int(pos), dtype=torch.long, device=dev)
            if int(pos) + 1 >= T["pcap"]:
                self._grow(int(pos) + 1 + self.slack)
                T = self.T
        pv = p.view(1)
        if is_origin:
            self.caches[li], self.attns[li] = cache, attn
            if T["qbuf"] is None:
                T["qbuf"] = torch.zeros((self.nh, q_t.shape[-1]), dtype=torch.float32, device=dev)
            T["qbuf"][self.cols[li]] = q_t[0, :, 0].index_select(0, T["hs"][li]).float()
            if li == self.levels[-1] and len(self.caches) == len(self.levels):
                self._decode_batch(p, pv)
        if L is None:
            return None
        return self.lay[L]["off"].index_select(0, pv)

    def _decode_batch(self, p, pv):
        T = self.T
        dev = p.device
        nh = self.nh
        at0 = self.attns[self.levels[0]]
        s = at0.cell_stride
        Bq = at0._cell_block
        sc = float(at0.scale)
        with torch.autocast(device_type=dev.type, enabled=False):
            mvis = (p // Bq * Bq) // s
            kb_l, ce_l = [], []
            for l in self.levels:
                c = self.caches[l]
                kb_src = c._kbar_buf if getattr(c, "_kbar_buf", None) is not None else c._kbar
                ce_src = c._ceil_buf if getattr(c, "_ceil_buf", None) is not None else c._ceil
                kb_l.append(kb_src[0].index_select(0, T["hs"][l]))
                ce_l.append(ce_src[0].index_select(0, T["hs"][l]))
            Kb = torch.cat(kb_l, 0).float()
            A = torch.cat(ce_l, 0).float()
            Mk = Kb.shape[1]
            carange = torch.arange(Mk, device=dev)
            q = T["qbuf"]
            cen = (carange.float() + 0.5) * s
            pri = T["lam"] * A * torch.erf((p.float() - cen).abs().view(1, Mk) / (2.0 * T["sig"]))
            nat = (torch.einsum("hd,hmd->hm", q, Kb) * sc + pri).masked_fill(~(carange < mvis)[None], NEG)
            S = min(self.shortlist, Mk)
            sh = nat.topk(S, dim=-1).indices.sort(dim=-1).values
            shok = sh < mvis
            if self.tok_kernel:
                from .fsb_fast_step import rerank_scores_fast
                selm = torch.where(shok, sh, torch.full_like(sh, -1))
                lg_l = []
                for l in self.levels:
                    cs = self.cols[l]
                    n = cs.stop - cs.start
                    lg_l.append(rerank_scores_fast(selm[cs].reshape(n, 1, S).contiguous(), q[cs].reshape(n, 1, -1).contiguous(),
                                                   None, None, None, None, T["hs"][l], sc, s, "max",
                                                   self.caches[l].rerank_keys()).view(n, S))
                lg = torch.cat(lg_l, 0)
            else:
                rows = (sh[..., None] * s + torch.arange(s, device=dev)).view(nh, S * s)
                keys = torch.cat([self._tok_keys(self.caches[l], T["hs"][l], rows[self.cols[l]], s) for l in self.levels], 0)
                lg = torch.einsum("hd,htd->ht", q, keys).view(nh, S, s).amax(-1) * sc
            scr = (lg + torch.gather(pri, 1, sh)).masked_fill(~shok, NEG)
            hit = torch.gather(sh, 1, scr.argmax(-1, keepdim=True))[:, 0]
            hit = torch.where(mvis >= 2, hit, torch.full_like(hit, -1))
            # the raw hit counts of the positions before p: add position p - 1 once (a repeated step adds nothing)
            ip = T["ids"].index_select(0, (p - 1).clamp_min(0).view(1))[0]
            w = (ip >= 0).float() * (T["done"] < p).float()
            add = T["memL"].float() * w[None, :]
            T["rawcnt"].scatter_add_(1, ip.clamp(min=0)[None, :].expand_as(add), add)
            T["rawtot"].add_(add.sum(1))
            T["done"].copy_(p)
            if self.habit is not None:
                bh = T["rawcnt"][T["lrank"], hit.clamp(min=0)]
                tb = T["rawtot"].index_select(0, T["lrank"])
                keep = (hit >= 0) & ((bh <= self.habit * tb) | (tb < 64))
            else:
                keep = hit >= 0
            T["ids"].index_copy_(0, pv, hit.view(1, nh))
            T["keep"].index_copy_(0, pv, keep.view(1, nh))
            if not self.rd:
                return
            memR = T["memR"]
            eq = (hit[:, None] == hit[None, :]) & keep[None, :]
            cnt = (eq[None] & memR[:, None, :]).sum(-1)
            counted = keep[None] & memR & (cnt >= self.agree)
            T["cid"].index_copy_(0, pv, torch.where(counted, hit[None].expand_as(counted), torch.full_like(cnt, -1))[None])
            # the offers of position p + 1: counted hits of positions p - window + 1 .. p
            widx = p + torch.arange(-self.window + 1, 1, device=dev)
            wc = T["cid"].index_select(0, widx.clamp_min(0))                       # (window, nr, nh)
            wv = ((wc >= 0) & (widx >= 0)[:, None, None]).float()
            nr = wc.shape[1]
            cells = torch.zeros((nr, T["rawcnt"].shape[1]), device=dev).scatter_add_(
                1, wc.clamp(min=0).permute(1, 0, 2).reshape(nr, -1), wv.permute(1, 0, 2).reshape(nr, -1))
            r, cell = cells.max(1)
            mv1 = ((p + 1) // Bq * Bq) // s
            oc = cell[:, None] + torch.arange(self.nb + 1, device=dev)
            off = torch.where((r > self.min_w)[:, None] & (oc < mv1), oc, torch.full_like(oc, -1))
            T["off"].index_copy_(0, pv + 1, off[None])

    # ---- reporting -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def offers(self, end: int) -> dict:
        """{level: (end, nb + 1) offered cells of positions < end (-1 = none)} of the current sequence."""
        return {l: self.lay[l]["off"][:end].clone() for l in self.rd if l in self.lay}

    @torch.no_grad()
    def offered_fraction(self, end: int) -> dict:
        return {l: float((o[:, 0] >= 0).float().mean()) for l, o in self.offers(end).items()}


def install(model, rule, mode="replace", **kw) -> CarryState:
    """rule: path of a rule file or its dict ({"origin": "l.h,l.h,...", "agree": n, "habit": share})."""
    r = json.load(open(rule)) if isinstance(rule, str) else rule
    origin = r["origin"].split(",") if isinstance(r["origin"], str) else list(r["origin"])
    st = CarryState(origin, r["agree"], r.get("habit"), mode=mode, **kw)
    for i, blk in enumerate(model.blocks):
        at = blk.attn.fsattn
        at._fsb_carry = st
        at._fsb_carry_idx = i
    model._fsb_carry = st
    return st


def uninstall(model):
    for blk in model.blocks:
        at = blk.attn.fsattn
        for k in ("_fsb_carry", "_fsb_carry_idx"):
            if k in at.__dict__:
                del at.__dict__[k]
    if "_fsb_carry" in model.__dict__:
        del model.__dict__["_fsb_carry"]
