"""每分钟出信号方案的稳健性检验 + 训练最终模型 + 12 月（模型没见过）实盘口径验证。"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import features
import fut
import live

ROOT = Path(__file__).resolve().parent.parent
OUT, MODEL = ROOT / "out", ROOT / "model"
BE = 1 / 1.8
WIN_MIN = 30 * 1440


def select(conf, win, top):
    thr = conf.rolling(win, min_periods=win).quantile(1 - top).shift(1)
    return (conf >= thr).values


def day_boot(w, days, n=2000, seed=0):
    """按天整块重抽样的 95% 区间（同一天内的信号相关，不能当独立样本）。"""
    df = pd.DataFrame({"w": w.astype(float), "d": days})
    agg = df.groupby("d")["w"].agg(["sum", "size"])
    s, c = agg["sum"].values, agg["size"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n, len(s)))
    r = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(r, [2.5, 97.5])


def robustness(p):
    rows = []
    cfg = [("现在的工具(整10分钟,前5%)", "E0", False, 0.05), ("每分钟·前0.5%", "E2", True, 0.005), ("每分钟·前0.25%", "E2", True, 0.0025)]
    for name, e, per_min, top in cfg:
        pr = pd.read_parquet(OUT / f"opt_{e}.parquet")["p"]
        g = p.loc[pr.index, ["offset", "y_d0", "y_d1", "y_d2"]].copy()
        g["p"] = pr.values
        g = g[~g.index.duplicated()].sort_index()
        if not per_min:
            g = g[g.offset == 0]
        conf, side = (g.p - 0.5).abs(), np.sign(g.p - 0.5)
        sel = select(conf, WIN_MIN if per_min else 4320, top)
        s = g[sel]
        sd = side[sel]
        r = dict(方案=name, 注数=len(s), 每天=round(len(s) / ((g.index[-1] - g.index[0]).days), 1))
        for d in (0, 1, 2):
            w = (np.sign(s[f"y_d{d}"]) == sd).values
            lo, hi = day_boot(w, s.index.floor("D"))
            r[f"晚{d}分胜率"] = f"{w.mean():.3f} [{lo:.3f},{hi:.3f}]"
        w0 = pd.Series((np.sign(s.y_d0) == sd).values, s.index)
        r["各季度"] = " ".join(f"{v:.3f}" for v in w0.groupby(s.index.tz_localize(None).to_period("Q")).mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False), flush=True)
    return df


def fit_final(p, cols):
    y = (p["y_d0"] > 0).astype(int)
    ms = []
    for seed in range(3):
        sub = np.random.default_rng(seed).choice(len(p), int(len(p) * 0.85), replace=False)
        ms.append(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=3000,
                                                 l2_regularization=1.0, random_state=seed).fit(p.iloc[sub][cols], y.iloc[sub]))
    return ms


def live_minute_panel():
    """用实时缓存（12 月数据）按 10 种起点算特征，得到每分钟一行。"""
    end = pd.read_parquet(live.LIVE / "BTCUSDT_1m.parquet").index[-1] + pd.Timedelta(minutes=1)
    end = end.floor("10min")
    live.compute.oi_lag = "asof"
    b0 = live.compute(end=end)  # 生成 calc/ 下的无缺口分钟数据
    out = []
    features.PROC = live.LIVE / "calc"
    fut.PROC = live.LIVE
    try:
        for o in range(10):
            features.FAMILY.clear()
            parts = features.cross({s: features.build(s, o) for s in live.SYMS})
            sp = parts["BTCUSDT"]
            sp["hour"], sp["dow"] = sp.index.hour, sp.index.dayofweek
            fut.FAM.clear()
            out.append(pd.concat([sp, fut.build("BTCUSDT", sp, oi_lag="asof")], axis=1))
    finally:
        features.PROC = fut.PROC = live.PROC
    return pd.concat(out).sort_index()


def main():
    p = pd.read_parquet(fut.PROC / "opt_panel.parquet")
    cols = [c for c in p.columns if c not in ("offset", "y_d0", "y_d1", "y_d2", "close")]
    print("== 稳健性（2025-01 ~ 2026-11 样本外）", flush=True)
    rob = robustness(p)
    rob.to_csv(OUT / "opt_robust.csv", index=False)

    print("== 训练最终每分钟模型（数据截至 2026-11-30）", flush=True)
    ms = fit_final(p, cols)
    e2 = pd.read_parquet(OUT / "opt_E2.parquet")["p"]
    e2 = e2[~e2.index.duplicated()].sort_index()
    conf_ref = (e2 - 0.5).abs().iloc[-WIN_MIN:].values
    MODEL.mkdir(exist_ok=True)
    meta = dict(cols=cols, oi_lag="asof", trained_to=str(p.index[-1]), per_minute=True, conf_ref=conf_ref.tolist(),
                oos=json.loads(rob.to_json(orient="records", force_ascii=False)))
    joblib.dump(dict(models=ms, **meta), MODEL / "btc_evt_1m.joblib")

    print("== 12 月验证（模型没见过）", flush=True)
    b = live_minute_panel()
    b = b[(b.index > p.index[-1]) & b[fut.BASE].notna().all(axis=1)]
    pr = sum(m.predict_proba(b[cols])[:, 1] for m in ms) / len(ms)
    g = pd.DataFrame({"p": pr}, index=b.index)
    conf = pd.Series(np.concatenate([conf_ref, (g.p - 0.5).abs().values]))
    side = np.sign(g.p - 0.5).values
    mk = live.mark_series()
    for d in (0, 1, 2):
        g[f"y_d{d}"] = mk.reindex(g.index + pd.Timedelta(minutes=10 + d)).values - mk.reindex(g.index + pd.Timedelta(minutes=d)).values
    n0 = len(conf_ref)
    res = []
    for top in (0.01, 0.005, 0.0025):
        thr = conf.rolling(WIN_MIN, min_periods=1000).quantile(1 - top).shift(1).values[n0:]
        sel = ((g.p - 0.5).abs().values >= thr) & g.y_d2.notna().values
        r = dict(top=top, 注数=int(sel.sum()), 每天=round(sel.sum() / ((g.index[-1] - g.index[0]).total_seconds() / 86400), 1))
        for d in (0, 1, 2):
            r[f"晚{d}分"] = round(float((np.sign(g[f"y_d{d}"].values[sel]) == side[sel]).mean()), 3)
        res.append(r)
    print(pd.DataFrame(res).to_string(index=False))
    print("12 月 现在的工具 A 档 141 注：晚0分 0.582 晚1分 0.560（对照）")
    g.to_parquet(OUT / "opt_dec_preds.parquet")


if __name__ == "__main__":
    main()
