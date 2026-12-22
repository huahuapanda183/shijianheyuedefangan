"""用全部历史训练最终模型（BTC、标记价格 10 分钟涨跌），供实时信号工具使用。

用法: train_final.py [oi_lag分钟]   —— 持仓/多空比快照相对收盘时刻的滞后，须与实时取数一致。
同时做一次按季度滚动的样本外评估，确认该滞后设定下的胜率。
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import features
import fut

ROOT = Path(__file__).resolve().parent.parent
OUT, MODEL = ROOT / "out", ROOT / "model"
OI_LAG = int(sys.argv[1]) if len(sys.argv) > 1 else 0
PAYOUT, BE = 0.80, 1 / 1.8


def dataset(oi_lag):
    p = pd.read_parquet(fut.PROC / "panel_off0.parquet")
    sp = p[p.symbol == "BTCUSDT"].set_index("ts")
    b = pd.concat([sp, fut.build("BTCUSDT", sp, oi_lag=oi_lag)], axis=1)
    b = b[b.index >= "2024-01-20"]
    mk = pd.read_parquet(fut.PROC / "BTCUSDT_markPriceKlines_1m.parquet")["close"]
    mk = np.log(mk.reindex(pd.date_range(mk.index[0], mk.index[-1], freq="1min")).ffill(limit=3))
    mk.index = mk.index + pd.Timedelta(minutes=1)
    at = lambda mins: pd.Series(mk.reindex(b.index + pd.Timedelta(minutes=mins)).values, b.index)
    b["mk_fwd_1"] = at(10) - at(0)
    b["mk_fwd_1_d1"] = at(11) - at(1)
    cols = fut.BASE + ["hour", "dow"] + list(fut.FAM) + ["mins_since_fund"]
    return b.dropna(subset=fut.BASE + list(fut.FAM) + ["mk_fwd_1", "mk_fwd_1_d1"]), cols


def fit(X, y, seeds=3):
    ms = []
    for seed in range(seeds):
        sub = np.random.default_rng(seed).choice(len(X), int(len(X) * 0.85), replace=False)
        ms.append(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                                                 l2_regularization=1.0, random_state=seed).fit(X.iloc[sub], y.iloc[sub]))
    return ms


def predict(ms, X):
    return sum(m.predict_proba(X)[:, 1] for m in ms) / len(ms)


def main():
    b, cols = dataset(OI_LAG)
    y = (b["mk_fwd_1"] > 0).astype(int)
    print("样本", len(b), b.index[0], b.index[-1], "| 特征数", len(cols), "| 持仓快照滞后", OI_LAG, "分钟", flush=True)
    # ---- 滚动样本外，确认该设定下的表现 ----
    qcol = b.index.tz_localize(None).to_period("Q")
    parts = []
    for q in pd.period_range("2025Q1", "2026Q4", freq="Q"):
        tr, te = np.where(qcol < q)[0][:-1], qcol == q
        if te.any():
            parts.append(pd.Series(predict(fit(b.iloc[tr][cols], y.iloc[tr]), b.loc[te, cols]), index=b.index[te]))
    p = pd.concat(parts)
    g = b.loc[p.index]
    conf, side = (p - 0.5).abs(), np.sign(p - 0.5)
    roll = conf.rolling(4320, min_periods=4320)
    rep = []
    for top in (0.10, 0.05, 0.02):
        m = (conf >= roll.quantile(1 - top).shift(1))
        w = float((np.sign(g["mk_fwd_1"]) == side)[m].mean()); w1 = float((np.sign(g["mk_fwd_1_d1"]) == side)[m].mean())
        rep.append(dict(top=top, bets=int(m.sum()), win=w, win_delay1m=w1, ev=w * 1.8 - 1))
        print(rep[-1], flush=True)
    p.rename("p").to_frame().to_parquet(OUT / f"final_oos_preds_lag{OI_LAG}.parquet")
    # ---- 最终模型：全部数据 ----
    ms = fit(b[cols], y)
    MODEL.mkdir(exist_ok=True)
    joblib.dump({"models": ms, "cols": cols, "oi_lag": OI_LAG, "trained_to": str(b.index[-1]), "oos": rep,
                 "conf_ref": conf[-4320:].tolist()}, MODEL / "btc_evt_10m.joblib")
    (MODEL / "meta.json").write_text(json.dumps({"cols": cols, "oi_lag": OI_LAG, "trained_to": str(b.index[-1]), "oos": rep}, ensure_ascii=False, indent=1))
    print("模型已保存", MODEL / "btc_evt_10m.joblib")


if __name__ == "__main__":
    main()
