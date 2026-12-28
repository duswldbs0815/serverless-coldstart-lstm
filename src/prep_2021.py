"""Azure Functions 2021 트레이스(호출 단위 기록)를 앱 x 분 호출 수 행렬로 변환.

호출 시작 시각(end_timestamp - duration)을 1분 단위로 묶는다.
대상 앱: 활성 분 비율 0.1~50%이고 학습·검증·테스트 구간에 모두 호출이 있는 앱 (use=True).
메모리 정보가 없어 낭비는 앱·분 단위로 계산한다.

사용: python src/prep_2021.py <트레이스 파일> <출력 폴더>
"""
import os, sys
import numpy as np
import pandas as pd

MIN, DAYS = 1440, 14


def build(csv_path: str, out_dir: str) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    start = df['end_timestamp'].to_numpy(float) - df['duration'].to_numpy(float)
    minute = np.floor(start / 60).astype(np.int64)
    print('호출', len(df), '앱', df['app'].nunique(), '분 범위', minute.min(), minute.max())
    ok = (minute >= 0) & (minute < DAYS * MIN)
    print('14일 밖이라 제외:', int((~ok).sum()))
    df, minute = df[ok], minute[ok]
    codes, apps = pd.factorize(df['app'])
    X = np.zeros((len(apps), DAYS * MIN), np.int32)
    np.add.at(X, (codes, minute), 1)
    active = (X > 0)
    days_present = active.reshape(len(apps), DAYS, MIN).any(2).sum(1)
    share = active.sum(1) / (DAYS * MIN)
    band = np.select([share >= 0.5, share >= 0.001], ['busy', 'target'], 'rare')
    n_funcs = df.groupby(codes)['func'].nunique().reindex(range(len(apps)), fill_value=0).to_numpy()
    meta = pd.DataFrame({'app': apps, 'days': days_present, 'active_share': share, 'band': band,
                         'n_funcs': n_funcs, 'total': X.sum(1)})
    seg = lambda a, b: active[:, a * MIN:b * MIN].any(1)
    meta['in_train'], meta['in_val'], meta['in_test'] = seg(0, 8), seg(8, 10), seg(10, 14)
    meta['use'] = (meta['band'] == 'target') & meta['in_train'] & meta['in_val'] & meta['in_test']
    print('14일 모두 등장한 앱:', int((meta['days'] == DAYS).sum()), '| 사용할 대상 앱:', int(meta['use'].sum()))
    np.savez_compressed(f'{out_dir}/app_minutes_2021.npz', X=X, app=meta['app'].to_numpy())
    meta.to_csv(f'{out_dir}/app_meta_2021.csv', index=False)
    meta.groupby('band').agg(apps=('app', 'size'), all14=('days', lambda d: int((d == DAYS).sum())),
                             used=('use', 'sum')).to_csv(f'{out_dir}/band_counts_2021.csv')
    return meta


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2])
