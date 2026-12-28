"""시드 반복 실험과 개선 실험 (Colab GPU, 10·11 노트북).

1) 모델 4개와 입력 ablation을 시드 1·2·3으로 반복
2) 개선 시도: 새 입력(yday_ahead, day2), 비대칭 손실(x5), 5분 앞 결정(h=5)
학습: Adam 1e-3, 배치 2048, 최대 25세대, 조기 멈춤(patience 5). 결과는 실험마다 저장한다.
"""
import os, sys, json, time, gc, runpy
import numpy as np
import pandas as pd

BASE = os.environ.get('AIP_BASE', '/content/ai_project')
PROC = f'{BASE}/data/processed'
sys.path.insert(0, f'{BASE}/src')
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

if not os.path.exists(f'{PROC}/app_minutes.npz'):
    os.environ['AIP_DATA_ONLY'] = '1'
    try:
        runpy.run_path(f'{BASE}/src/colab_pipeline.py', run_name='__main__')
    except SystemExit:
        pass

import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import roc_auc_score, average_precision_score
from features import sample_training_set, predict_range, CHANNELS
from models import BUILDERS
from simulator import evaluate_mask, summarize, fixed_keepalive_mask, histogram_policy_mask

SMOKE = os.environ.get('SMOKE') == '1'
if tf.config.list_physical_devices('GPU'):
    keras.mixed_precision.set_global_policy('mixed_float16')
MIN = 1440
EPOCHS, PER_TR, PER_VA = (1, 20, 10) if SMOKE else (25, 400, 100)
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

# 기준 정책은 한 번만 계산해 재사용
BT = evaluate_mask(Xt, fixed_keepalive_mask(Xt, 10), TS, TE, memt)
BV = evaluate_mask(Xt, fixed_keepalive_mask(Xt, 10), VS, VE, memt)
WH = histogram_policy_mask(Xt)
HT, HV = evaluate_mask(Xt, WH, TS, TE, memt), evaluate_mask(Xt, WH, VS, VE, memt)
HVS = summarize(HV, BV)
log('apps', A, 'GPU', tf.config.list_physical_devices('GPU'), 'histogram test',
    {k: round(v, 2) for k, v in summarize(HT, BT).items() if k in ('cold_rate_mean_%', 'waste_vs_base_%')})


def run(cfg):
    model_name, use, L, seed = cfg['model'], tuple(cfg['use']), cfg['L'], cfg['seed']
    h, pw = cfg.get('h', 1), cfg.get('pos_weight', 1.0)
    rng = np.random.default_rng(seed)
    keras.backend.clear_session(); gc.collect()
    tf.random.set_seed(seed); np.random.seed(seed)
    lo = max(MIN + L + h, 2 * MIN + L + h if 'day2' in use else 0)
    Xtr, ytr = sample_training_set(Xt, lo, TR_E, TR_E, L, PER_TR, rng, use, h)
    Xva, yva = sample_training_set(Xt, VS, VE, TR_E, L, PER_VA, rng, use, h)
    model = BUILDERS[model_name](L, len(use))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy')
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=2048, verbose=0,
                     class_weight={0: 1.0, 1: pw},
                     callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    train_s = time.time() - t0
    del Xtr, ytr, Xva, yva; gc.collect()
    t0 = time.time()
    P = predict_range(model, Xt, VS, TE, TR_E, L, use=use, apps_per_batch=32, h=h)
    pred_s = time.time() - t0
    params = int(model.count_params())
    del model; gc.collect()
    if SAVE_PRED:   # 11 노트북용 예측 저장
        tag = ''.join(ch if ch.isalnum() else '_' for ch in cfg['name'])
        np.save(f"{SAVE_PRED}/pred_{tag}_s{seed}.npy", P.astype(np.float16))

    Pf = np.zeros(Xt.shape, np.float32); Pf[:, VS:TE] = P
    curve, best = [], None
    for th in THRS:
        W = Pf >= th
        sv = summarize(evaluate_mask(Xt, W, VS, VE, memt), BV)
        mt = evaluate_mask(Xt, W, TS, TE, memt)
        st = summarize(mt, BT)
        curve.append({'thr': th, **{k: round(st[k], 3) for k in ('cold_rate_mean_%', 'cold_rate_p75_%', 'waste_vs_base_%')}})
        if sv['waste_vs_base_%'] <= HVS['waste_vs_base_%'] and (best is None or sv['cold_rate_mean_%'] < best[0]):
            best = (sv['cold_rate_mean_%'], th, st, mt)
    if best is None:
        th = THRS[-1]; mt = evaluate_mask(Xt, Pf >= th, TS, TE, memt); best = (None, th, summarize(mt, BT), mt)
    _, th, st, mt = best
    yt, pt = (Xt[:, TS:TE] > 0).ravel(), P[:, TS - VS:].ravel()
    r = {**cfg, 'use': list(use), 'params': params, 'epochs': len(hist.history['loss']),
         'best_val_loss': round(float(min(hist.history['val_loss'])), 5), 'train_s': round(train_s), 'pred_s': round(pred_s),
         'thr': th, 'ROC_AUC': round(float(roc_auc_score(yt, pt)), 4), 'PR_AUC': round(float(average_precision_score(yt, pt)), 4),
         **{k: round(st[k], 3) for k in ('cold_rate_mean_%', 'cold_rate_p75_%', 'cold_total_%', 'waste_vs_base_%')},
         'app_cold_rate': [None if np.isnan(v) else round(float(v), 4) for v in mt['cold_rate']],
         'app_waste_gb_min': [round(float(v), 2) for v in mt['waste_gb_min']],
         'curve': curve}
    del P, Pf; gc.collect()
    return r


FULL = list(CHANNELS)
drop = lambda *cs: [c for c in FULL if c not in cs]
GROUPS = [
    ('LSTM',        'LSTM',     FULL, {}),
    ('- yday',      'LSTM',     drop('yday'), {}),
    ('recent only', 'LSTM',     ['recent'], {}),
    ('- time',      'LSTM',     drop('tod_sin', 'tod_cos', 'weekend'), {}),
    ('- gap',       'LSTM',     drop('gap'), {}),
    ('MLP',         'MLP',      FULL, {}),
    ('CNN',         'CNN',      FULL, {}),
    ('CNN_LSTM',    'CNN_LSTM', FULL, {}),
    ('LSTM + yday_ahead + day2', 'LSTM', FULL + ['yday_ahead', 'day2'], {}),
    ('LSTM asym loss (x5)',      'LSTM', FULL, {'pos_weight': 5.0}),
    ('LSTM h=5 (decide 5 min ahead)', 'LSTM', FULL, {'h': 5}),
]
SEEDS = [1, 2, 3]
# AIP_GROUPS='이름1|이름2'이면 그 그룹만 실행, AIP_SAVE_PRED가 있으면 예측도 저장
ONLY = [g for g in os.environ.get('AIP_GROUPS', '').split('|') if g]
if ONLY:
    GROUPS = [next(g for g in GROUPS if g[0] == n) for n in ONLY]
SAVE_PRED = os.environ.get('AIP_SAVE_PRED')
if SAVE_PRED:
    os.makedirs(SAVE_PRED, exist_ok=True)
# 핵심 그룹을 먼저 실행
CORE = {'LSTM', 'MLP', 'CNN', 'CNN_LSTM', '- yday'}
ORDER = GROUPS if ONLY else [g for g in GROUPS if g[0] in CORE] + [g for g in GROUPS if g[0] not in CORE]
CORE_N = len(GROUPS) if ONLY else sum(g[0] in CORE for g in GROUPS)
CONFIGS = ([{'name': g, 'model': m, 'use': u, 'L': 60, 'seed': s, **extra}
            for s in SEEDS for g, m, u, extra in ORDER[:CORE_N]] +
           [{'name': g, 'model': m, 'use': u, 'L': 60, 'seed': s, **extra}
            for s in SEEDS for g, m, u, extra in ORDER[CORE_N:]])

# AIP_OUT(구글 드라이브)에 저장하면 런타임이 끊겨도 이어서 실행 가능
OUT = os.environ.get('AIP_OUT', f'{PROC}/exp06_result.json')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
results = json.load(open(OUT)) if os.path.exists(OUT) else []
done = {(r['name'], r['seed']) for r in results}
log('configs', len(CONFIGS), 'already done', len(done))
for cfg in CONFIGS:
    if (cfg['name'], cfg['seed']) in done:
        continue
    r = run(cfg)
    results.append(r)
    tmp = OUT + '.tmp'; json.dump(results, open(tmp, 'w')); os.replace(tmp, OUT)
    log(f"{cfg['name']:32s} seed={cfg['seed']} ep={r['epochs']:2d} vl={r['best_val_loss']:.4f} "
        f"AUC={r['ROC_AUC']:.4f} cold={r['cold_rate_mean_%']:.2f}% p75={r['cold_rate_p75_%']:.2f}% "
        f"waste={r['waste_vs_base_%']:.1f} ({r['train_s']}+{r['pred_s']}s)")
log('ALL DONE')
