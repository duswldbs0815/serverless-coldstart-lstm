"""앱별 분당 호출 수 -> 신경망 입력 윈도우.

t분에 호출이 올지를 t-1분까지의 정보로 예측한다. 입력은 직전 L분의 채널별 시계열.
채널: recent(호출 수), yday(어제 같은 시각), gap(마지막 호출 후 경과), tod_sin/tod_cos(시각), weekend(주말)
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MIN = 1440
WEEKEND_DAYS = {5, 6, 12, 13}          # 0부터 센 날짜
CHANNELS = ['recent', 'yday', 'gap', 'tod_sin', 'tod_cos', 'weekend']
GAP_NORM = np.log1p(14 * MIN)


def app_scale(x: np.ndarray, train_end: int) -> float:
    """앱별 정규화 값 (학습 구간 최대 호출 수)."""
    return float(np.log1p(max(int(x[:train_end].max()), 1)))


def channel_matrix(x: np.ndarray, scale: float, use: tuple[str, ...] = tuple(CHANNELS)) -> np.ndarray:
    """앱 하나의 (T, C) 채널 행렬. s행에는 s분까지의 정보만 들어간다."""
    T = len(x)
    lx = np.log1p(x.astype(np.float32)) / scale
    cols = {}
    cols['recent'] = lx
    yd = np.zeros(T, np.float32)
    yd[MIN - 1:] = lx[:T - MIN + 1]                     # 윈도우 마지막 칸 = 어제 t분
    cols['yday'] = yd
    idx = np.where(x > 0, np.arange(T), -1)
    last = np.maximum.accumulate(idx)
    gap = np.where(last >= 0, np.arange(T) - last, 14 * MIN)
    cols['gap'] = (np.log1p(gap) / GAP_NORM).astype(np.float32)
    tod = (np.arange(T) % MIN) / MIN * 2 * np.pi
    cols['tod_sin'] = np.sin(tod).astype(np.float32)
    cols['tod_cos'] = np.cos(tod).astype(np.float32)
    cols['weekend'] = np.isin(np.arange(T) // MIN, list(WEEKEND_DAYS)).astype(np.float32)
    # 추가 채널 (10·11 실험)
    ya = np.zeros(T, np.float32)                        # 어제 다음 1시간
    ya[MIN - 1 - AHEAD:] = lx[:T - MIN + 1 + AHEAD]
    cols['yday_ahead'] = ya
    d2 = np.zeros(T, np.float32)                        # 이틀 전 같은 시각
    d2[2 * MIN - 1:] = lx[:T - 2 * MIN + 1]
    cols['day2'] = d2
    return np.stack([cols[c] for c in use], axis=1)


AHEAD = 60
EXTRA_CHANNELS = ['yday_ahead', 'day2']


def windows(F: np.ndarray, targets: np.ndarray, L: int, h: int = 1) -> np.ndarray:
    """목표 시각마다 t-h분까지의 최근 L분을 (N, L, C)로 반환. h는 몇 분 앞서 결정하는지."""
    V = sliding_window_view(F, (L, F.shape[1]))[:, 0]
    return V[targets - (h - 1) - L]


def sample_training_set(X: np.ndarray, t_lo: int, t_hi: int, train_end: int, L: int,
                        per_app: int, rng: np.random.Generator, use=tuple(CHANNELS), h: int = 1):
    """앱마다 호출 있는 분과 없는 분을 반반 뽑아 학습용 (X, y)를 만든다."""
    xs, ys = [], []
    for a in range(X.shape[0]):
        x = X[a]
        F = channel_matrix(x, app_scale(x, train_end), use)
        cand = np.arange(t_lo, t_hi)
        pos, neg = cand[x[cand] > 0], cand[x[cand] == 0]
        k = per_app // 2
        pick = np.concatenate([rng.choice(pos, min(k, len(pos)), replace=False) if len(pos) else [],
                               rng.choice(neg, min(per_app - min(k, len(pos)), len(neg)), replace=False)]).astype(int)
        xs.append(windows(F, pick, L, h)); ys.append((x[pick] > 0).astype(np.float32))
    Xw, y = np.concatenate(xs), np.concatenate(ys)
    perm = rng.permutation(len(y))
    return Xw[perm], y[perm]


def predict_range(model, X: np.ndarray, t_lo: int, t_hi: int, train_end: int, L: int,
                  use=tuple(CHANNELS), apps_per_batch: int = 8, batch_size: int = 8192, h: int = 1) -> np.ndarray:
    """모든 앱의 [t_lo, t_hi) 각 분의 호출 확률을 (A, t_hi - t_lo)로 반환."""
    A = X.shape[0]
    P = np.zeros((A, t_hi - t_lo), np.float32)
    targets = np.arange(t_lo, t_hi)
    for s in range(0, A, apps_per_batch):
        chunk = range(s, min(s + apps_per_batch, A))
        Xw = np.concatenate([windows(channel_matrix(X[a], app_scale(X[a], train_end), use), targets, L, h)
                             for a in chunk])
        p = model.predict(Xw, batch_size=batch_size, verbose=0).reshape(len(chunk), -1)
        P[s:s + len(chunk)] = p
    return P
