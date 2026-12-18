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

Plain PyTorch, batch size 1. The prefill computes a layer's hits for the whole prompt at once; the decode step computes
them for the new position with tensor-only operations on fixed-shape buffers (no host reads), so that a step can be
captured in a CUDA graph and replayed (every state update is idempotent for a repeated position).

Not optimised: the native shortlist is taken by scoring every eligible cell's mean key for the origin heads (linear in
the number of cells, a small constant), and the prefill uses dense (positions x cells) count tables.
"""
from __future__ import annotations

import json

import torch

NEG = -1e9


def apply_offer(sel: torch.Tensor, off: torch.Tensor, replace: bool) -> torch.Tensor:
    """sel (..., K): a head's read cells in rank order (-1 = empty). off (..., n) broadcastable: offered cells (-1 =
    none). replace: the first K - (number offered) cells of sel are kept and the offered cells follow (K slots);
    else the offered cells are appended (K + n slots). A cell is never listed twice; empty slots go last."""
    K = sel.shape[-1]
    off = off.expand(*sel.shape[:-1], off.shape[-1]).to(sel.dtype)
    if replace:
        ncm = (off >= 0).sum(-1, keepdim=True)
        rank = torch.arange(K, device=sel.device)
        kept = torch.where(rank < K - ncm, sel, torch.full_like(sel, -1))
    else:
        kept = sel
    dup = ((kept[..., :, None] == off[..., None, :]) & (off[..., None, :] >= 0)).any(-1)
    allc = torch.cat([kept.masked_fill(dup, -1), off], dim=-1)
    order = (allc < 0).to(torch.int8).sort(dim=-1, stable=True).indices
    allc = torch.gather(allc, -1, order)
    return allc[..., :K].contiguous() if replace else allc.contiguous()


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
                 qchunk=256, dense_max=32768):
        assert mode in ("replace", "add"), mode
        self.origin = {}
        for x in origin:
            l, h = (int(v) for v in x.split("."))
            self.origin.setdefault(l, []).append(h)
        self.levels = sorted(self.origin)
        self.agree, self.habit = float(agree), (None if habit is None else float(habit))
        self.replace = mode == "replace"
        self.mode = mode
        self.window, self.nb, self.min_w, self.shortlist = int(window), int(nb), float(min_w), int(shortlist)
        self.slack, self.qchunk = int(slack), int(qchunk)
        # prefill only: up to this many prompt tokens the origin heads' best-token scores are taken from one matrix
        # product over every key and then restricted to the shortlist (same hits; faster than gathering the shortlist's
        # keys per query at these lengths, but quadratic in the prompt length); longer prompts gather. 0 = always gather
        self.dense_max = int(dense_max)
        cum, self.first = 0, None
        for l in self.levels:
            cum += len(self.origin[l])
            if self.first is None and cum >= self.agree:
                self.first = l                       # the first layer where `agree` heads can have spoken
        self.pcap_hint = 0                           # positions the decode will reach (set by the generation drivers)
        self.lay = {}                                # per origin layer: hits and offers of the current sequence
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

    def _grow(self, st: dict, pcap: int):
        # eager decode past the reserved positions: larger buffers (never under a captured step)
        for k in ("ids", "keep", "cid", "off"):
            if k in st:
                old = st[k]
                new = torch.full((pcap,) + tuple(old.shape[1:]), -1 if old.dtype != torch.bool else 0, dtype=old.dtype,
                                 device=old.device)
                new[:old.shape[0]] = old
                st[k] = new
        if st["rawcnt"].shape[0] < pcap // st["s"] + 2:
            new = torch.zeros(pcap // st["s"] + 2, dtype=torch.float32, device=st["rawcnt"].device)
            new[:st["rawcnt"].shape[0]] = st["rawcnt"]
            st["rawcnt"] = new
        st["pcap"] = pcap

    # ---- prefill -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill_layer(self, attn, Q, Kp, Kbar, ceil_c, sigma, N: int):
        """Hits of this layer's origin heads at every prompt position and, from the first offering layer, the offers
        of this level. Q (1, H, N, D); Kp (1, H, >= M*s, D) token keys; Kbar (1, H, >= M, D), ceil_c (1, H, >= M)."""
        li = attn._fsb_carry_idx
        if not self.enabled or li not in self.origin:
            return
        assert Q.shape[0] == 1, "carried selection: batch size 1 only"
        dev = Q.device
        s = attn.cell_stride
        Bq = min(attn._cell_block, N)
        hs = torch.tensor(self.origin[li], device=dev)
        n = hs.numel()
        M = N // s                                   # complete cells
        pcap = max(int(self.pcap_hint), N + self.slack)
        mcap = pcap // s + 2
        st = {"s": s, "pcap": pcap, "hs": hs,
              "ids": torch.full((pcap, n), -1, dtype=torch.long, device=dev),
              "keep": torch.zeros((pcap, n), dtype=torch.bool, device=dev),
              "rawcnt": torch.zeros(mcap, dtype=torch.float32, device=dev),
              "rawtot": torch.zeros((), dtype=torch.float32, device=dev),
              "done": torch.full((), N, dtype=torch.long, device=dev)}
        self.lay[li] = st
        low = self._low(li)
        idx = torch.arange(N, device=dev)
        mvis_all = (idx // Bq * Bq) // s
        with torch.autocast(device_type=dev.type, enabled=False):
            if M >= 2:
                Kb = Kbar[0].index_select(0, hs)[:, :M].float()
                A = ceil_c[0].index_select(0, hs)[:, :M].float()
                Ko = Kp[0].index_select(0, hs)[:, :M * s].float()
                lam = attn.sel_scale.float().index_select(0, hs).view(n, 1, 1)
                sig = sigma.float().index_select(0, hs).view(n, 1, 1)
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
                    st["ids"][q0:q1] = hit.transpose(0, 1)
            Md = max(M, 1)
            ids_all = torch.cat([self.lay[l2]["ids"][:N] for l2 in low] + [st["ids"][:N]], dim=1)
            raw = torch.zeros(N, Md, device=dev).scatter_add_(1, ids_all.clamp(min=0), (ids_all >= 0).float())
            cr = raw.cumsum(0)
            del raw
            own = st["ids"][:N]
            if self.habit is not None:
                before = torch.cat([cr.new_zeros(1, Md), cr[:-1]], dim=0)
                tb = before.sum(-1, keepdim=True)
                bh = torch.gather(before, 1, own.clamp(min=0))
                keep = (own >= 0) & ((bh <= self.habit * tb) | (tb < 64))
                del before
            else:
                keep = own >= 0
            st["keep"][:N] = keep
            st["rawcnt"][:Md] = cr[-1]
            st["rawtot"].copy_(cr[-1].sum())
            del cr
            if self.first is not None and li >= self.first:
                nL = ids_all.shape[1]
                keep_all = torch.cat([self.lay[l2]["keep"][:N] for l2 in low] + [keep], dim=1)
                eq = (ids_all[:, :, None] == ids_all[:, None, :]) & keep_all[:, None, :]
                counted = keep_all & (eq.sum(-1) >= self.agree)
                cid = torch.where(counted, ids_all, torch.full_like(ids_all, -1))
                st["cid"] = torch.full((pcap, nL), -1, dtype=torch.long, device=dev)
                st["cid"][:N] = cid
                tot = torch.zeros(N, Md, device=dev).scatter_add_(1, cid.clamp(min=0), counted.float())
                C = torch.cat([tot.new_zeros(1, Md), tot.cumsum(0)], dim=0)
                del tot
                win = C[idx] - C[(idx - self.window).clamp_min(0)]
                del C
                r, cell = win.max(-1)
                del win
                act = r > self.min_w
                oc = cell[:, None] + torch.arange(self.nb + 1, device=dev)
                off = torch.where(act[:, None] & (oc < mvis_all[:, None]), oc, torch.full_like(oc, -1))
                st["off"] = torch.full((pcap, self.nb + 1), -1, dtype=torch.long, device=dev)
                st["off"][:N] = off
                st["r"] = r if self.debug is not None else None
        if self.debug is not None:
            self.debug(li, {"phase": "prefill", "Q": Q, "Kp": Kp, "N": N, "state": st, "attn": attn, "sigma": sigma})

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
        """One decode position. Origin layers store their hits; offering layers return this position's offered cells
        ((1, nb + 1) int64, -1 = none), else None."""
        li = attn._fsb_carry_idx
        L = self.level_of(li)
        if not self.enabled or (li not in self.origin and L is None):
            return None
        dev = q_t.device
        if torch.is_tensor(pos):
            p = pos.long().reshape(())
        else:
            p = torch.full((), int(pos), dtype=torch.long, device=dev)
            for l2 in self.levels:
                if l2 in self.lay and int(pos) >= self.lay[l2]["pcap"] and l2 <= li:
                    self._grow(self.lay[l2], int(pos) + self.slack)
        pv = p.view(1)
        if li in self.origin:
            self._decode_hits(attn, q_t, cache, sigma, p, pv, li)
        if L is None:
            return None
        return self.lay[L]["off"].index_select(0, pv)

    def _decode_hits(self, attn, q_t, cache, sigma, p, pv, li):
        st = self.lay[li]
        dev = q_t.device
        hs = st["hs"]
        n = hs.numel()
        s = attn.cell_stride
        Bq = attn._cell_block
        low = self._low(li)
        with torch.autocast(device_type=dev.type, enabled=False):
            mvis = (p // Bq * Bq) // s
            kb_src = cache._kbar_buf if getattr(cache, "_kbar_buf", None) is not None else cache._kbar
            ce_src = cache._ceil_buf if getattr(cache, "_ceil_buf", None) is not None else cache._ceil
            Kb = kb_src[0].index_select(0, hs).float()
            A = ce_src[0].index_select(0, hs).float()
            Mk = Kb.shape[1]
            carange = torch.arange(Mk, device=dev)
            ok = carange < mvis
            q = q_t[0, :, 0].index_select(0, hs).float()
            lam = attn.sel_scale.float().index_select(0, hs).view(n, 1)
            sig = sigma.float().index_select(0, hs).view(n, 1)
            cen = (carange.float() + 0.5) * s
            sc = float(attn.scale)
            pri = lam * A * torch.erf((p.float() - cen).abs().view(1, Mk) / (2.0 * sig))
            nat = (torch.einsum("hd,hmd->hm", q, Kb) * sc + pri).masked_fill(~ok[None], NEG)
            S = min(self.shortlist, Mk)
            sh = nat.topk(S, dim=-1).indices.sort(dim=-1).values
            shok = sh < mvis
            rows = (sh[..., None] * s + torch.arange(s, device=dev)).view(n, S * s)
            keys = self._tok_keys(cache, hs, rows, s)
            lg = torch.einsum("hd,htd->ht", q, keys).view(n, S, s).amax(-1) * sc
            scr = (lg + torch.gather(pri, 1, sh)).masked_fill(~shok, NEG)
            hit = torch.gather(sh, 1, scr.argmax(-1, keepdim=True))[:, 0]
            hit = torch.where(mvis >= 2, hit, torch.full_like(hit, -1))
            # the raw hit counts of the positions before p: add position p - 1 once (a repeated step adds nothing)
            prev = (p - 1).clamp_min(0).view(1)
            ip = torch.cat([self.lay[l2]["ids"].index_select(0, prev) for l2 in low] + [st["ids"].index_select(0, prev)],
                           dim=1)[0]
            w = (ip >= 0).float() * (st["done"] < p).float()
            st["rawcnt"].scatter_add_(0, ip.clamp(min=0), w)
            st["rawtot"].add_(w.sum())
            st["done"].copy_(p)
            if self.habit is not None:
                bh = st["rawcnt"].gather(0, hit.clamp(min=0))
                tb = st["rawtot"]
                keep = (hit >= 0) & ((bh <= self.habit * tb) | (tb < 64))
            else:
                keep = hit >= 0
            st["ids"].index_copy_(0, pv, hit.view(1, n))
            st["keep"].index_copy_(0, pv, keep.view(1, n))
            if self.first is None or li < self.first:
                return
            ids_all = torch.cat([self.lay[l2]["ids"].index_select(0, pv) for l2 in low] + [hit.view(1, n)], dim=1)[0]
            keep_all = torch.cat([self.lay[l2]["keep"].index_select(0, pv) for l2 in low] + [keep.view(1, n)], dim=1)[0]
            eq = (ids_all[:, None] == ids_all[None, :]) & keep_all[None, :]
            counted = keep_all & (eq.sum(-1) >= self.agree)
            st["cid"].index_copy_(0, pv, torch.where(counted, ids_all, torch.full_like(ids_all, -1)).view(1, -1))
            widx = p + torch.arange(-self.window, 0, device=dev)
            wc = st["cid"].index_select(0, widx.clamp_min(0))
            wv = (wc >= 0) & (widx >= 0)[:, None]
            cnt = torch.zeros(st["rawcnt"].shape[0], device=dev).scatter_add_(0, wc.clamp(min=0).reshape(-1),
                                                                             wv.float().reshape(-1))
            r, cell = cnt.max(0)
            oc = cell + torch.arange(self.nb + 1, device=dev)
            off = torch.where((r > self.min_w) & (oc < mvis), oc, torch.full_like(oc, -1))
            st["off"].index_copy_(0, pv, off.view(1, -1))

    # ---- reporting -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def offers(self, end: int) -> dict:
        """{level: (end, nb + 1) offered cells of positions < end (-1 = none)} of the current sequence."""
        return {l: self.lay[l]["off"][:end].clone() for l in self.levels
                if l in self.lay and "off" in self.lay[l]}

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
