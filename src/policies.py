"""검증 기간 기준 임계값 선택.

조건: 검증 낭비가 히스토그램 이하인 것 중 검증 콜드스타트 최소.
tune_global은 모든 앱에 임계값 하나, per_app은 앱마다 다른 임계값 (07 노트북과 같은 방법).
"""
import numpy as np
from simulator import evaluate_mask, summarize, fixed_keepalive_mask, histogram_policy_mask

THRS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LAMS = np.concatenate([[0.0], np.logspace(-4, 3, 36)])


class Bench:
    """데이터셋 하나의 기준 정책(고정 10분, 히스토그램) 결과를 저장."""
    def __init__(self, X, VS, VE, TS, TE, mem=None):
        self.X, self.VS, self.VE, self.TS, self.TE, self.mem = X, VS, VE, TS, TE, mem
        self.key = 'waste_gb_min' if mem is not None else 'waste_min'
        self.BV = evaluate_mask(X, fixed_keepalive_mask(X, 10), VS, VE, mem)
        self.BT = evaluate_mask(X, fixed_keepalive_mask(X, 10), TS, TE, mem)
        self.WH = histogram_policy_mask(X)
        self.HVm, self.HTm = self.ev(self.WH, 'val'), self.ev(self.WH, 'test')
        self.HV, self.HT = summarize(self.HVm, self.BV), summarize(self.HTm, self.BT)

    def ev(self, W, part):
        s, e = (self.VS, self.VE) if part == 'val' else (self.TS, self.TE)
        return evaluate_mask(self.X, W, s, e, self.mem)

    def full(self, P):
        out = np.zeros(self.X.shape, np.float32); out[:, self.VS:self.TE] = P; return out

    def tune_global(self, Pm):
        best = None
        for th in THRS:
            sv = summarize(self.ev(Pm >= th, 'val'), self.BV)
            if sv['waste_vs_base_%'] <= self.HV['waste_vs_base_%'] and (best is None or sv['cold_rate_mean_%'] < best[0]):
                best = (sv['cold_rate_mean_%'], th)
        th = best[1] if best else THRS[-1]
        mt = self.ev(Pm >= th, 'test')
        return {'thr': th, **summarize(mt, self.BT)}, mt

    def per_app(self, Pm):
        A = len(self.X); cv, wv = [], []
        for th in THRS:
            m = self.ev(Pm >= th, 'val'); cv.append(np.nan_to_num(m['cold_rate'] * 100)); wv.append(m[self.key])
        cv, wv = np.array(cv), np.array(wv); ar = np.arange(A)
        wn = wv / (self.BV[self.key][None] + 1e-6) * 100; best = None
        for lam in LAMS:
            k = np.argmin(cv + lam * wn, 0)
            vc = np.nanmean(np.where(np.isnan(self.BV['cold_rate']), np.nan, cv[k, ar]))
            vw = wv[k, ar].sum() / self.BV[self.key].sum() * 100
            if vw <= self.HV['waste_vs_base_%'] and (best is None or vc < best[0]):
                best = (vc, lam, k)
        th_app = np.array(THRS)[best[2]]
        mt = self.ev(Pm >= th_app[:, None], 'test')
        return {'lambda': best[1], **summarize(mt, self.BT)}, mt

    def curve(self, Pm):
        """테스트 기간 임계값별 결과."""
        return [{'thr': th, **summarize(self.ev(Pm >= th, 'test'), self.BT)} for th in THRS]
