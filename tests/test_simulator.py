"""시뮬레이터 동작 검증: 손으로 계산한 값과 비교. 실행: .venv/bin/python tests/test_simulator.py"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from simulator import (evaluate_mask, fixed_keepalive_mask, histogram_policy_mask,
                       last_invocation_before, oracle_mask)


def test_fixed_keepalive_by_hand():
    # 0분, 3분, 20분에 호출. keep-alive 10분
    x = np.zeros((1, 30), dtype=int); x[0, [0, 3, 20]] = [1, 2, 1]
    W = fixed_keepalive_mask(x, 10)
    # 0분: 이전 호출 없음 -> 콜드. 3분: 0+10 안쪽 -> warm. 20분: 마지막 3분 + 10 = 13 < 20 -> 콜드
    assert not W[0, 0] and W[0, 3] and not W[0, 20]
    m = evaluate_mask(x, W)
    assert m['cold_starts'][0] == 2 and m['invocations'][0] == 4
    # warm인데 호출 없는 분: 1~2분, 4~13분, 21~29분 = 2 + 10 + 9 = 21
    assert m['waste_min'][0] == 21, m['waste_min']


def test_keepalive_matches_event_count():
    rng = np.random.default_rng(0)
    X = (rng.random((50, 3000)) < 0.02).astype(int)
    for K in (1, 5, 10, 60):
        m = evaluate_mask(X, fixed_keepalive_mask(X, K))
        for a in range(50):
            ev = np.flatnonzero(X[a])
            gaps = np.diff(ev)
            cold = 1 + int((gaps > K).sum())                     # 첫 호출 + 간격 > K
            waste = int(np.minimum(gaps - 1, K).sum()) + min(K, 3000 - 1 - ev[-1])
            assert m['cold_starts'][a] == cold and m['waste_min'][a] == waste


def test_last_invocation_is_causal():
    x = np.zeros((1, 6), dtype=int); x[0, 2] = 1
    L = last_invocation_before(x)
    assert L[0, 2] < 0 and L[0, 3] == 2      # 2분 자신은 '이전'에 포함되지 않음


def test_histogram_learns_period():
    # 정확히 30분마다 호출되는 앱: 학습 후에는 29분 근처에 미리 켜져서 콜드 거의 0, 낭비는 작아야 함
    T = 30 * 200
    x = np.zeros((1, T), dtype=int); x[0, ::30] = 1
    Wh = histogram_policy_mask(x)
    mh = evaluate_mask(x, Wh, start=T // 2)
    mk = evaluate_mask(x, fixed_keepalive_mask(x, 10), start=T // 2)
    assert mh['cold_starts'][0] == 0
    assert mk['cold_starts'][0] == mk['inv_minutes'][0]   # 10분 고정은 매번 콜드
    assert mh['waste_min'][0] < mk['waste_min'][0]


def test_cap_idle_warm_by_hand():
    from simulator import cap_idle_warm
    T = 40
    x = np.zeros((1, T), int); x[0, 20] = 1                 # 20분에만 호출
    W = np.ones((1, T), bool)                                # AI가 계속 켜두라고 한 상황
    Wc = cap_idle_warm(W, x, 5)
    assert Wc[0, :5].all() and not Wc[0, 5:20].any()        # 0~4분만 켜고, 5분 넘게 쉬면 끔
    assert Wc[0, 21:26].all() and not Wc[0, 26:].any()      # 호출 다음 분부터 다시 5분
    # 미래 정보 누출 없음: t분 이후 호출을 바꿔도 t분까지의 마스크는 같다
    x2 = x.copy(); x2[0, 30] = 1
    assert (cap_idle_warm(W, x2, 5)[0, :31] == Wc[0, :31]).all()


def test_oracle():
    rng = np.random.default_rng(1)
    X = (rng.random((5, 500)) < 0.1).astype(int)
    m = evaluate_mask(X, oracle_mask(X))
    assert m['cold_starts'].sum() == 0 and m['waste_min'].sum() == 0


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('PASS', name)
