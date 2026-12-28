"""입력 윈도우에 미래 정보(t분 자신 이후)가 섞이지 않는지 검증. 실행: .venv/bin/python tests/test_features.py"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from features import channel_matrix, windows, MIN, CHANNELS


def test_no_future_leak():
    rng = np.random.default_rng(0)
    x = (rng.random(3 * MIN) < 0.05).astype(int)
    t = np.array([2 * MIN + 100])
    a = windows(channel_matrix(x, 1.0), t, 60)
    x2 = x.copy(); x2[t[0]:] = 99                     # t분 이후를 바꿔도
    b = windows(channel_matrix(x2, 1.0), t, 60)
    assert np.allclose(a, b)                            # 입력은 같아야 한다


def test_yday_alignment():
    x = np.zeros(3 * MIN, int); t = 2 * MIN + 100
    x[t - MIN] = 5                                      # 어제 같은 시각
    w = windows(channel_matrix(x, 1.0), np.array([t]), 60)[0]
    assert w[-1, CHANNELS.index('yday')] > 0           # 윈도우 마지막 칸 = 어제 t분
    assert w[:-1, CHANNELS.index('yday')].sum() == 0


ALL = tuple(CHANNELS) + ('yday_ahead', 'day2')


def test_no_future_leak_extra_channels_and_horizon():
    rng = np.random.default_rng(1)
    x = (rng.random(4 * MIN) < 0.05).astype(int)
    for h in (1, 5):
        t = np.array([3 * MIN + 100])
        a = windows(channel_matrix(x, 1.0, ALL), t, 60, h)
        x2 = x.copy(); x2[t[0] - h + 1:] = 99          # 결정 시점(t-h) 이후를 바꿔도
        b = windows(channel_matrix(x2, 1.0, ALL), t, 60, h)
        assert np.allclose(a, b), h                     # 입력은 같아야 한다


def test_yday_ahead_alignment():
    x = np.zeros(3 * MIN, int); t = 2 * MIN + 100
    x[t - MIN + 30] = 5                                 # 어제 기준 30분 '뒤'
    w = windows(channel_matrix(x, 1.0, ALL), np.array([t]), 60)[0]
    col = w[:, ALL.index('yday_ahead')]
    assert col.sum() > 0 and col[29] > 0                # 윈도우 30번째 칸 = 어제 t+30분


def test_window_shape_and_recent():
    x = np.arange(500) % 3
    F = channel_matrix(x, 1.0)
    w = windows(F, np.array([100, 200]), 30)
    assert w.shape == (2, 30, len(CHANNELS))
    assert np.allclose(w[0, :, 0], np.log1p(x[70:100]))


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('PASS', name)
