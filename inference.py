"""Подготовка новых объектов к прогнозированию."""
import numpy as np
import pandas as pd


def prepare(df, meta):
    df = df.copy()
    fs = meta['features']
    missing = [c for c in fs if c not in df]
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(missing))
    df = df[fs].copy()
    for c in fs:
        if c in ['mileage', 'engine', 'max_power']:
            df[c] = pd.to_numeric(df[c].astype('string').str.extract(r'^\s*([+-]?\d+(?:\.\d+)?)', expand=False), errors='coerce')
        elif c in meta['medians']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        else:
            df[c] = df[c].astype('string').str.strip()
            if df[c].isna().any() or df[c].eq('').any():
                raise ValueError(f'Пропущена категория: {c}')
            df[c] = df[c].astype(object)
        if c in meta['medians']:
            df[c] = df[c].fillna(meta['medians'][c])
            if not np.isfinite(df[c].to_numpy(dtype=float)).all():
                raise ValueError(f'Некорректное числовое значение: {c}')
        if c in ['engine', 'seats']:
            df[c] = df[c].astype(int)
    return df


def predict(df, meta):
    return meta['model'].predict(prepare(df, meta))
