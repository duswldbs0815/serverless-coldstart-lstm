"""Ablation 실험 (Colab GPU, LSTM).

1) 입력 채널 빼기  2) 입력 길이 L = 30, 60, 120  3) 학습에 없던 앱 500개에서 평가
"""
import os, sys, json, time, runpy
import numpy as np
import pandas as pd

BASE = os.environ.get('AIP_BASE', '/content/ai_project')
PROC = f'{BASE}/data/processed'
sys.path.insert(0, f'{BASE}/src')
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

if not os.path.exists(f'{PROC}/app_minutes.npz'):          # 데이터가 없으면 먼저 만든다
    os.environ['AIP_DATA_ONLY'] = '1'
    try:
        runpy.run_path(f'{BASE}/src/colab_pipeline.py', run_name='__main__')
    except SystemExit:
        pass

import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import roc_auc_score, average_precision_score
from features import sample_training_set, predict_range, CHANNELS
from models import build_lstm
from simulator import evaluate_mask, summarize, fixed_keepalive_mask, histogram_policy_mask

SEED, MIN = 42, 1440
SMOKE = os.environ.get('SMOKE') == '1'
EPOCHS, PER_TR, PER_VA = (1, 20, 10) if SMOKE else (20, 400, 100)
TR_E, VS, VE, TS, TE = 8 * MIN, 8 * MIN, 10 * MIN, 10 * MIN, 14 * MIN
THRS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

X = np.load(f'{PROC}/app_minutes.npz', allow_pickle=True)['X']
meta = pd.read_csv(f'{PROC}/app_meta.csv')
mem_mb = np.load(f'{PROC}/app_mem_mb.npy')
tgt = (meta['band'] == 'target').to_numpy()
Xt, memt, trig = X[tgt], mem_mb[tgt], meta.loc[tgt, 'trigger'].to_numpy()
if SMOKE:
    Xt, memt, trig = Xt[:40], memt[:40], trig[:40]
A = len(Xt)
rng0 = np.random.default_rng(SEED)
perm = rng0.permutation(A)
SEEN, UNSEEN = np.sort(perm[:int(A * 0.75)]), np.sort(perm[int(A * 0.75):])
log('apps', A, 'seen', len(SEEN), 'unseen', len(UNSEEN), 'GPU', tf.config.list_physical_devices('GPU'))


def train_predict(train_idx, pred_idx, use, L):
    """train_idx 앱으로 학습하고 pred_idx 앱의 검증+테스트 기간 확률을 예측."""
    rng = np.random.default_rng(SEED)
    keras.backend.clear_session(); tf.random.set_seed(SEED); np.random.seed(SEED)
    Xtr, ytr = sample_training_set(Xt[train_idx], MIN + L, TR_E, TR_E, L, PER_TR, rng, use)
    Xva, yva = sample_training_set(Xt[train_idx], VS, VE, TR_E, L, PER_VA, rng, use)
    model = build_lstm(L, len(use))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy')
    t0 = time.time()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=1024, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    tt = time.time() - t0
    P = predict_range(model, Xt[pred_idx], VS, TE, TR_E, L, use=use, apps_per_batch=16)
    return P, {'epochs': len(h.history['loss']), 'train_s': round(tt), 'best_val_loss': round(min(h.history['val_loss']), 5)}


def evaluate(P, idx, label, extra):
    """검증 기간에서 임계값을 고르고 테스트 기간 결과를 반환."""
    x, m = Xt[idx], memt[idx]
    Pf = np.zeros(x.shape, np.float32); Pf[:, VS:TE] = P
    bt, bv = evaluate_mask(x, fixed_keepalive_mask(x, 10), TS, TE, m), evaluate_mask(x, fixed_keepalive_mask(x, 10), VS, VE, m)
    Wh = histogram_policy_mask(x)
    hv = summarize(evaluate_mask(x, Wh, VS, VE, m), bv)
    ht = evaluate_mask(x, Wh, TS, TE, m)
    curve, best = [], None
    for th in THRS:
        W = Pf >= th
        sv, mt_ = summarize(evaluate_mask(x, W, VS, VE, m), bv), evaluate_mask(x, W, TS, TE, m)
        st = summarize(mt_, bt)
        curve.append({'thr': th, 'cold_rate_mean_%': st['cold_rate_mean_%'], 'cold_rate_p75_%': st['cold_rate_p75_%'],
                      'waste_vs_base_%': st['waste_vs_base_%']})
        if sv['waste_vs_base_%'] <= hv['waste_vs_base_%'] and (best is None or sv['cold_rate_mean_%'] < best[0]):
            best = (sv['cold_rate_mean_%'], th, st, mt_)
    if best is None:
        th = THRS[-1]; W = Pf >= th; mt_ = evaluate_mask(x, W, TS, TE, m); best = (None, th, summarize(mt_, bt), mt_)
    _, th, st, mt_ = best
    yt, pt = (x[:, TS:TE] > 0).ravel(), P[:, TS - VS:].ravel()
    by_trig = pd.DataFrame({'t': trig[idx], 'ai': mt_['cold_rate'] * 100, 'hist': ht['cold_rate'] * 100}).dropna() \
                .groupby('t')[['ai', 'hist']].mean().round(2).to_dict('index')
    r = {'run': label, **extra, 'thr': th, 'ROC_AUC': round(float(roc_auc_score(yt, pt)), 4),
         'PR_AUC': round(float(average_precision_score(yt, pt)), 4),
         **{k: round(st[k], 3) for k in ('cold_rate_mean_%', 'cold_rate_p75_%', 'waste_vs_base_%')},
         'hist_cold_rate_mean_%': round(summarize(ht, bt)['cold_rate_mean_%'], 3),
         'hist_waste_vs_base_%': round(summarize(ht, bt)['waste_vs_base_%'], 3),
         'by_trigger': by_trig, 'curve': curve}
    log(label, {k: r[k] for k in ('thr', 'ROC_AUC', 'cold_rate_mean_%', 'cold_rate_p75_%', 'waste_vs_base_%')})
    return r


ALL = np.arange(A)
FULL = tuple(CHANNELS)
RUNS = [
    ('full (L=60)',        FULL, 60),
    ('- yday',             tuple(c for c in FULL if c != 'yday'), 60),
    ('- time (tod, weekend)', tuple(c for c in FULL if c not in ('tod_sin', 'tod_cos', 'weekend')), 60),
    ('- gap',              tuple(c for c in FULL if c != 'gap'), 60),
    ('recent only',        ('recent',), 60),
    ('L=30',               FULL, 30),
    ('L=120',              FULL, 120),
]
OUT = f'{PROC}/ablation_result.json'
results = json.load(open(OUT)) if os.path.exists(OUT) else []     # 끊겼으면 이어서 실행
done = {r['run'] for r in results}
log('already done:', sorted(done))


def save():
    json.dump(results, open(OUT, 'w'))


def run_one(label, use, L):
    if label in done:
        return
    P, info = train_predict(ALL, ALL, use, L)
    results.append(evaluate(P, ALL, label, {'channels': list(use), 'L': L, **info})); save()


for label, use, L in RUNS:
    if L != 120:                       # 메모리를 많이 쓰는 L=120은 마지막에
        run_one(label, use, L)

# 처음 보는 앱: 학습에서 뺀 모델과 포함한 모델(03)을 같은 500개 앱에서 비교
if 'unseen apps (trained without them)' not in done:
    P_un, info = train_predict(SEEN, UNSEEN, FULL, 60)
    results.append(evaluate(P_un, UNSEEN, 'unseen apps (trained without them)', {'channels': list(FULL), 'L': 60, **info})); save()
if 'same apps, model trained with them' not in done and os.path.exists(f'{PROC}/pred_LSTM.npy'):
    P_seen = np.load(f'{PROC}/pred_LSTM.npy').astype(np.float32)[:A][UNSEEN]
    results.append(evaluate(P_seen, UNSEEN, 'same apps, model trained with them', {'channels': list(FULL), 'L': 60})); save()

for label, use, L in RUNS:
    if L == 120:
        run_one(label, use, L)
print('ABLATION', json.dumps([{k: r.get(k) for k in ('run', 'thr', 'ROC_AUC', 'cold_rate_mean_%', 'cold_rate_p75_%',
                                                     'waste_vs_base_%', 'hist_cold_rate_mean_%')} for r in results]))
log('ALL DONE')
