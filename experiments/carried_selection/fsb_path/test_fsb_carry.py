"""Carried selection (src/fsattn/fsb_carry.py): the decode step reproduces the prefill, a repeated step changes nothing,
and the offered cells enter a read list as specified. CPU, planted data."""
import types

import torch

from src.fsattn import fsb_carry

H, D, S, BQ, N = 16, 32, 32, 128, 1500 + 21
ORIGIN = "8.11,10.5,7.15,13.9,8.2,9.10,10.9,10.15".split(",")
LAYERS = (7, 8, 9, 10, 13)


def _data(seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.nn.functional.normalize(torch.randn(4, D, generator=g), dim=-1)
    lay = {}
    for l in LAYERS:
        K = torch.randn(1, H, N, D, generator=g) * 0.6
        Q = torch.randn(1, H, N, D, generator=g) * 0.6
        for j, c in enumerate((3, 9, 20, 21)):
            K[:, :, c * S + 5 + j] += 4.0 * v[j]
        for j, (p0, p1) in enumerate(((700, 760), (900, 1000), (1200, 1210), (1300, 1500))):
            Q[:, :, p0:p1] += 3.0 * v[j]
        lay[l] = (Q, K)
    return lay, torch.rand(H, generator=g) * 0.5, torch.rand(H, generator=g) * 2000 + 200


def _attn(l, sel_scale):
    return types.SimpleNamespace(cell_stride=S, _cell_block=BQ, sel_scale=sel_scale, scale=D ** -0.5, _fsb_carry_idx=l)


def _stats(K, n):
    m = n // S
    Kc = K[:, :, :m * S].view(1, H, m, S, D)
    return Kc.mean(3).float(), Kc.float().norm(dim=-1).amax(-1)


def _prefill(st, lay, sel_scale, sigma, n):
    for l in LAYERS:
        Q, K = lay[l]
        kb, ce = _stats(K, n)
        st.prefill_layer(_attn(l, sel_scale), Q[:, :, :n], K[:, :, :n], kb, ce, sigma, n)


def test_decode_matches_prefill():
    lay, sel_scale, sigma = _data(0)
    full = fsb_carry.CarryState(ORIGIN, 4, 0.02)
    _prefill(full, lay, sel_scale, sigma, N)
    assert full.first == 9 and full.level_of(8) is None and full.level_of(12) == 10 and full.level_of(23) == 13
    assert int((full.lay[13]["off"][:N, 0] >= 0).sum()) > 0
    st = fsb_carry.CarryState(ORIGIN, 4, 0.02, slack=64)
    st.pcap_hint = N                                              # as the generation drivers set it
    n0 = 640
    _prefill(st, lay, sel_scale, sigma, n0)
    for p in range(n0, N):
        for _ in range(2 if p % 5 == 0 else 1):                   # a repeated position (graph warm-up, then replay)
            for l in range(7, 15):
                Q, K = lay.get(l, lay[13])
                kb, ce = _stats(K, p)
                cache = types.SimpleNamespace(use_int8=False, _kbar_buf=None, _ceil_buf=None, _kbar=kb, _ceil=ce,
                                              _k_buf=K[:, :, :p + 1])
                off = st.decode_layer(_attn(l, sel_scale), Q[:, :, p:p + 1], cache, sigma,
                                      p if p % 2 else torch.tensor(float(p)))
                assert (off is None) == (l < 9)
    for l in LAYERS:
        assert torch.equal(st.lay[l]["ids"][:N], full.lay[l]["ids"][:N])
        assert torch.equal(st.lay[l]["keep"][:N], full.lay[l]["keep"][:N])
    for l in (9, 10, 13):
        assert torch.equal(st.lay[l]["off"][:N], full.lay[l]["off"][:N])


def test_offers_are_causal():
    lay, sel_scale, sigma = _data(1)
    a = fsb_carry.CarryState(ORIGIN, 4, 0.02)
    _prefill(a, lay, sel_scale, sigma, N)
    t = 1111
    lay2 = {l: (Q.clone(), K.clone()) for l, (Q, K) in lay.items()}
    for l in LAYERS:
        lay2[l][0][:, :, t:] = torch.randn(1, H, N - t, D)
        lay2[l][1][:, :, t:] = torch.randn(1, H, N - t, D)
    b = fsb_carry.CarryState(ORIGIN, 4, 0.02)
    _prefill(b, lay2, sel_scale, sigma, N)
    for l in (9, 10, 13):
        assert torch.equal(a.lay[l]["off"][:t], b.lay[l]["off"][:t])


def test_apply_offer():
    sel = torch.tensor([[7, 3, 9, 5], [7, 3, -1, -1], [1, 2, 3, 4]])
    off = torch.tensor([[3, 4, -1], [-1, -1, -1], [10, 11, 12]])
    r = fsb_carry.apply_offer(sel, off, True)
    assert r.tolist() == [[7, 3, 4, -1], [7, 3, -1, -1], [1, 10, 11, 12]]          # 7, 3 kept; 3 is offered too: read once
    r = fsb_carry.apply_offer(sel, off, False)
    assert r.tolist() == [[7, 9, 5, 3, 4, -1, -1], [7, 3, -1, -1, -1, -1, -1], [1, 2, 3, 4, 10, 11, 12]]


def test_dense_prefill_matches_gather():
    lay, sel_scale, sigma = _data(3)
    a = fsb_carry.CarryState(ORIGIN, 4, 0.02)
    b = fsb_carry.CarryState(ORIGIN, 4, 0.02, dense_max=0)
    _prefill(a, lay, sel_scale, sigma, N)
    _prefill(b, lay, sel_scale, sigma, N)
    for l in LAYERS:
        assert torch.equal(a.lay[l]["ids"], b.lay[l]["ids"])
    for l in (9, 10, 13):
        assert torch.equal(a.lay[l]["off"], b.lay[l]["off"])
