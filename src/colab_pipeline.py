"""Colab GPU용 전체 실행: 데이터 만들기 → 4개 모델 학습·예측 → 시뮬레이션 (01~04 노트북 내용)."""
import os, sys, json, time, tarfile, hashlib, urllib.request
import numpy as np
import pandas as pd

BASE = os.environ.get('AIP_BASE', '/content/ai_project')
RAW, PROC, MODELS = f'{BASE}/data/raw', f'{BASE}/data/processed', f'{BASE}/models'
for p in (RAW, PROC, MODELS):
    os.makedirs(p, exist_ok=True)
sys.path.insert(0, f'{BASE}/src')
EXPECTED_APPS_HASH = 'f2de0dc85999b391'      # 맥에서 만든 앱 목록과 같은지 확인
DAYS, MIN, SEED = 14, 1440, 42
MINUTE_COLS = [str(i) for i in range(1, MIN + 1)]
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


# 1. 데이터
URL = ('https://github.com/Azure/AzurePublicDataset/releases/download/'
       'dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz')
if not os.path.exists(f'{RAW}/invocations_per_function_md.anon.d14.csv'):
    tar = f'{BASE}/data/azure2019.tar.xz'
    if not os.path.exists(tar):
        urllib.request.urlretrieve(URL, tar)
    with tarfile.open(tar, 'r:xz') as t:
        t.extractall(RAW)
    log('data downloaded')

if not os.path.exists(f'{PROC}/app_minutes.npz'):
    app_parts, func_parts = [], []
    for d in range(1, DAYS + 1):
        df = pd.read_csv(f'{RAW}/invocations_per_function_md.anon.d{d:02d}.csv')
        df['app'] = df['HashOwner'] + '|' + df['HashApp']
        mat = df[MINUTE_COLS].to_numpy(np.int64)
        func_parts.append(pd.DataFrame({'func': df['app'] + '|' + df['HashFunction'], 'app': df['app'],
                                        'trigger': df['Trigger'], 'total': mat.sum(1)}))
        g = df.groupby('app', sort=False)[MINUTE_COLS].sum()
        gm = g.to_numpy(np.int64)
        app_parts.append(pd.DataFrame({'app': g.index, 'day': d, 'total': gm.sum(1), 'active': (gm > 0).sum(1)}))
    funcs = pd.concat(func_parts).groupby('func').agg(app=('app', 'first'), trigger=('trigger', 'first'))
    apps = pd.concat(app_parts).groupby('app').agg(days=('day', 'nunique'), total=('total', 'sum'), active=('active', 'sum'))
    apps['n_funcs'] = funcs.groupby('app').size()
    apps['trigger'] = funcs.groupby(['app', 'trigger']).size().reset_index(name='n') \
                           .sort_values('n').drop_duplicates('app', keep='last').set_index('app')['trigger']
    apps['active_share'] = apps['active'] / (DAYS * MIN)
    apps['band'] = np.select([apps['active_share'] >= 0.5, apps['active_share'] >= 0.001], ['busy', 'target'], 'rare')

    rng = np.random.default_rng(SEED)
    full = apps[apps['days'] == DAYS]
    sel = np.concatenate([rng.choice(full.index[full['band'] == b].to_numpy(),
                                     size=min(n, int((full['band'] == b).sum())), replace=False)
                          for b, n in {'target': 2000, 'busy': 300, 'rare': 300}.items()])
    sel_index = pd.Index(sel)
    X = np.zeros((len(sel), DAYS * MIN), dtype=np.int32)
    for d in range(1, DAYS + 1):
        df = pd.read_csv(f'{RAW}/invocations_per_function_md.anon.d{d:02d}.csv')
        df['app'] = df['HashOwner'] + '|' + df['HashApp']
        g = df[df['app'].isin(sel_index)].groupby('app')[MINUTE_COLS].sum().reindex(sel_index, fill_value=0)
        X[:, (d - 1) * MIN:d * MIN] = g.to_numpy(np.int64)
    meta = apps.loc[sel, ['band', 'trigger', 'n_funcs', 'total', 'active_share']].reset_index()
    np.savez_compressed(f'{PROC}/app_minutes.npz', X=X, app=meta['app'].to_numpy())
    meta.to_csv(f'{PROC}/app_meta.csv', index=False)
    mem_parts = []
    for d in range(1, 13):
        m = pd.read_csv(f'{RAW}/app_memory_percentiles.anon.d{d:02d}.csv', usecols=['HashOwner', 'HashApp', 'AverageAllocatedMb'])
        mem_parts.append(pd.DataFrame({'app': m['HashOwner'] + '|' + m['HashApp'], 'mb': m['AverageAllocatedMb']}))
    mm = meta['app'].map(pd.concat(mem_parts).groupby('app')['mb'].mean())
    np.save(f'{PROC}/app_mem_mb.npy', mm.fillna(mm.median()).to_numpy())
    log('processed data built')

X = np.load(f'{PROC}/app_minutes.npz', allow_pickle=True)['X']
meta = pd.read_csv(f'{PROC}/app_meta.csv')
mem_mb = np.load(f'{PROC}/app_mem_mb.npy')
apps_hash = hashlib.sha256('\n'.join(meta['app']).encode()).hexdigest()[:16]
log('apps hash', apps_hash, 'MATCH' if apps_hash == EXPECTED_APPS_HASH else 'MISMATCH (local results differ!)')
if os.environ.get('AIP_DATA_ONLY') == '1':      # 데이터만 만들고 종료
    raise SystemExit(0)

# 2. 학습
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import roc_auc_score, average_precision_score
from features import sample_training_set, predict_range, CHANNELS
from models import BUILDERS
from simulator import evaluate_mask, summarize, fixed_keepalive_mask, histogram_policy_mask, threshold_mask

log('TF', tf.__version__, 'GPU', tf.config.list_physical_devices('GPU'))
np.random.seed(SEED); tf.random.set_seed(SEED); rng = np.random.default_rng(SEED)
L, C = 60, len(CHANNELS)
TR_E, (VS, VE), (TS, TE) = 8 * MIN, (8 * MIN, 10 * MIN), (10 * MIN, 14 * MIN)
tgt = (meta['band'] == 'target').to_numpy()
Xt, memt = X[tgt], mem_mb[tgt]
SMOKE = os.environ.get('SMOKE') == '1'            # 작은 규모로 코드 점검
if SMOKE:
    Xt, memt = Xt[:20], memt[:20]
EPOCHS, PER_TR, PER_VA = (1, 20, 10) if SMOKE else (20, 400, 100)

Xtr, ytr = sample_training_set(Xt, MIN + L, TR_E, TR_E, L, per_app=PER_TR, rng=rng)
Xva, yva = sample_training_set(Xt, VS, VE, TR_E, L, per_app=PER_VA, rng=rng)
log('train', Xtr.shape, 'val', Xva.shape)

histories, info, P = {}, {}, {}
for name, build in BUILDERS.items():
    keras.backend.clear_session(); tf.random.set_seed(SEED)
    model = build(L, C)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy', metrics=[keras.metrics.AUC(name='auc')])
    t0 = time.time()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=1024, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    tt = time.time() - t0
    model.save(f'{MODELS}/{name}.keras')
    t0 = time.time()
    P[name] = predict_range(model, Xt, VS, TE, TR_E, L, apps_per_batch=16)
    np.save(f'{PROC}/pred_{name}.npy', P[name].astype(np.float16))
    histories[name] = {k: [round(float(v), 5) for v in vs] for k, vs in h.history.items()}
    pt, yt = P[name][:, TS - VS:].ravel(), (Xt[:, TS:TE] > 0).ravel()
    info[name] = {'params': int(model.count_params()), 'epochs': len(h.history['loss']), 'train_s': round(tt),
                  'predict_s': round(time.time() - t0),
                  'ROC_AUC': round(float(roc_auc_score(yt, pt)), 4), 'PR_AUC': round(float(average_precision_score(yt, pt)), 4)}
    log(name, info[name])

# 3. 시뮬레이션
base_test = evaluate_mask(Xt, fixed_keepalive_mask(Xt, 10), TS, TE, memt)
base_val = evaluate_mask(Xt, fixed_keepalive_mask(Xt, 10), VS, VE, memt)
W_hist = histogram_policy_mask(Xt)
hs = summarize(evaluate_mask(Xt, W_hist, TS, TE, memt), base_test)
hv = summarize(evaluate_mask(Xt, W_hist, VS, VE, memt), base_val)
fixed_curve = [{'K': K, **summarize(evaluate_mask(Xt, fixed_keepalive_mask(Xt, K), TS, TE, memt), base_test)}
               for K in [1, 2, 5, 10, 20, 30, 60, 120, 240]]
THRS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
curves, chosen = {}, {}
for name, p in P.items():
    Pf = np.zeros(Xt.shape, np.float32); Pf[:, VS:TE] = p
    rows = []
    for th in THRS:
        W = threshold_mask(Pf, th)
        rows.append({'thr': th, **{f'val_{k}': v for k, v in summarize(evaluate_mask(Xt, W, VS, VE, memt), base_val).items()},
                     **summarize(evaluate_mask(Xt, W, TS, TE, memt), base_test)})
    curves[name] = rows
    cdf = pd.DataFrame(rows)
    ok = cdf[cdf['val_waste_vs_base_%'] <= hv['waste_vs_base_%']]
    chosen[name] = float((ok.sort_values('val_cold_rate_mean_%') if len(ok) else cdf.sort_values('val_waste_vs_base_%')).iloc[0]['thr'])
log('simulation done')

result = {'apps_hash': apps_hash, 'gpu': [d.name for d in tf.config.list_physical_devices('GPU')], 'tf': tf.__version__,
          'models': info, 'histories': histories, 'histogram_test': hs, 'histogram_val': hv,
          'fixed_curve': fixed_curve, 'curves': curves, 'chosen_thr': chosen}
json.dump(result, open(f'{PROC}/colab_result.json', 'w'))
summary = {n: {**info[n], 'thr': chosen[n],
               **{k: round(v, 2) for k, v in next(r for r in curves[n] if r['thr'] == chosen[n]).items()
                  if k in ('cold_rate_mean_%', 'cold_rate_p75_%', 'waste_vs_base_%')}} for n in P}
print('SUMMARY', json.dumps({'histogram': {k: round(hs[k], 2) for k in ('cold_rate_mean_%', 'cold_rate_p75_%', 'waste_vs_base_%')},
                             **summary}))
log('ALL DONE')
