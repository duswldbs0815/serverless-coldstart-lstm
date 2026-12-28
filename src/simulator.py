"""콜드스타트 시뮬레이터 (앱 단위, 분 단위).

X[a, t]: 앱 a의 t분 호출 수, W[a, t]: t분에 앱이 켜져 있는지.
콜드스타트 = 호출이 있는 분에 꺼져 있던 경우, 낭비 = 켜져 있는데 호출이 없는 분.
"""
from __future__ import annotations

import numpy as np


def evaluate_mask(X: np.ndarray, W: np.ndarray, start: int = 0, end: int | None = None,
                  mem_mb: np.ndarray | None = None) -> dict:
    """[start, end) 구간의 앱별 콜드스타트와 낭비."""
    end = X.shape[1] if end is None else end
    x = X[:, start:end]
    w = W[:, start:end].astype(bool)
    inv_min = x > 0
    cold = (inv_min & ~w).sum(1)
    waste = (w & ~inv_min).sum(1)
    return _metrics(x.sum(1), inv_min.sum(1), cold, waste, mem_mb)


def _metrics(invocations, inv_minutes, cold, waste_min, mem_mb):
    invocations = np.asarray(invocations, dtype=np.int64)
    with np.errstate(divide='ignore', invalid='ignore'):
        cold_rate = np.where(invocations > 0, cold / np.maximum(invocations, 1), np.nan)
    out = {
        'invocations': invocations,
        'inv_minutes': np.asarray(inv_minutes, dtype=np.int64),
        'cold_starts': np.asarray(cold, dtype=np.int64),
        'cold_rate': cold_rate,
        'waste_min': np.asarray(waste_min, dtype=np.int64),
    }
    if mem_mb is not None:
        out['waste_gb_min'] = out['waste_min'] * np.asarray(mem_mb) / 1024.0
    return out


def summarize(m: dict, baseline: dict | None = None) -> dict:
    """전체 요약. baseline(고정 10분)이 있으면 낭비를 그 대비 %로."""
    r = m['cold_rate'][~np.isnan(m['cold_rate'])]
    s = {
        'cold_rate_mean_%': 100 * float(r.mean()),
        'cold_rate_p75_%': 100 * float(np.percentile(r, 75)),
        'cold_total_%': 100 * float(m['cold_starts'].sum() / max(m['invocations'].sum(), 1)),
        'cold_starts': int(m['cold_starts'].sum()),
        'waste_min': int(m['waste_min'].sum()),
    }
    key = 'waste_gb_min' if 'waste_gb_min' in m else 'waste_min'
    if key == 'waste_gb_min':
        s['waste_gb_min'] = float(m[key].sum())
    if baseline is not None:
        s['waste_vs_base_%'] = 100 * float(m[key].sum() / max(baseline[key].sum(), 1e-9))
    return s


# 고정 keep-alive

def last_invocation_before(X: np.ndarray) -> np.ndarray:
    """t분 이전의 마지막 호출 시각 (없으면 매우 작은 값)."""
    A, T = X.shape
    idx = np.where(X > 0, np.arange(T)[None, :], -10**9)
    last_incl = np.maximum.accumulate(idx, axis=1)
    L = np.full((A, T), -10**9, dtype=np.int64)
    L[:, 1:] = last_incl[:, :-1]
    return L


def fixed_keepalive_mask(X: np.ndarray, keep_alive: int) -> np.ndarray:
    """마지막 호출 후 keep_alive분 동안 켜 둔다."""
    L = last_invocation_before(X)
    t = np.arange(X.shape[1])[None, :]
    return (t - L) <= keep_alive


# 하이브리드 히스토그램 (Shahrad et al., 2020) 단순화 구현

def histogram_policy_mask(X: np.ndarray, range_min: int = 240, head_pct: float = 5,
                          tail_pct: float = 99, margin: float = 0.10, min_samples: int = 10,
                          oob_limit: float = 0.5, fallback_keep_alive: int = 10) -> np.ndarray:
    """앱별 호출 간격 히스토그램으로 다음에 켜 둘 구간을 정한다.

    호출 후 head 백분위 간격까지는 끄고, tail 백분위 간격까지 켜 둔다.
    표본이 적거나 범위를 넘는 간격이 많으면 고정 keep-alive로 대체 (원 논문의 ARIMA는 생략).
    """
    A, T = X.shape
    W = np.zeros((A, T), dtype=bool)
    nb = range_min + 1
    for a in range(A):
        ev = np.flatnonzero(X[a] > 0)
        if len(ev) == 0:
            continue
        hist = np.zeros(nb, dtype=np.int64)   # 마지막 칸 = 범위 초과
        n = 0
        for k, t0 in enumerate(ev):
            if k > 0:
                it = int(t0 - ev[k - 1])
                hist[min(it, range_min)] += 1
                n += 1
            if n < min_samples or hist[-1] / max(n, 1) >= oob_limit:
                lo, hi = t0 + 1, t0 + fallback_keep_alive
            else:
                c = np.cumsum(hist[:-1])
                inb = c[-1]
                head = int(np.searchsorted(c, inb * head_pct / 100.0))
                tail = int(np.searchsorted(c, inb * tail_pct / 100.0))
                pre = int(np.floor(head * (1 - margin)))
                ka_end = int(np.ceil(tail * (1 + margin)))
                lo, hi = t0 + max(pre, 1), t0 + max(ka_end, 1)
            nxt = ev[k + 1] if k + 1 < len(ev) else T
            hi = min(hi, nxt, T - 1)           # 다음 호출까지만 적용
            if lo <= hi:
                W[a, lo:hi + 1] = True
    return W


# 예측 기반 정책

def threshold_mask(P: np.ndarray, threshold: float) -> np.ndarray:
    """예측 확률이 임계값 이상이면 켜 둔다."""
    return P >= threshold


def cap_idle_warm(W: np.ndarray, X: np.ndarray, max_idle: int) -> np.ndarray:
    """호출 없이 켜진 상태가 max_idle분을 넘으면 끈다 (06 노트북 7절)."""
    A, T = W.shape
    t = np.arange(T)[None, :]
    seg_start = np.maximum.accumulate(np.where(~W, t + 1, 0), axis=1)
    L = last_invocation_before(X)
    idle_start = np.maximum(seg_start, L + 1)
    return W & ((t - idle_start + 1) <= max_idle)


def oracle_mask(X: np.ndarray) -> np.ndarray:
    """미래를 아는 경우의 하한 (호출 있는 분에만 켜 둠)."""
    return X > 0
