"""第二轮：训练数据量（扩展窗 vs 只用最近 12 个月）和模型参数。
口径同 E2：每分钟出信号，过去 30 天把握程度最高 0.5% 为 A 档。按年分别报告：2025 用来挑，2026 用来验。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
BE = 1 / 1.8
WIN = 30 * 1440

CONFIGS = {
    "基线(扩展窗,叶3000)": dict(),
    "只用最近12个月": dict(window_months=12),
    "叶1000": dict(min_samples_leaf=1000),
    "叶10000": dict(min_samples_leaf=10000),
    "400棵树": dict(max_iter=400),
    "63个叶子": dict(max_leaf_nodes=63),
    "学习率0.1": dict(learning_rate=0.1),
}


def walk(p, cols, cfg, panel_start=None):
    cfg = dict(cfg)
    wm = cfg.pop("window_months", None)
    hp = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=3000, l2_regularization=1.0)
    hp.update(cfg)
    q = p.index.tz_localize(None).to_period("Q")
    y = (p["y_d0"] > 0).astype(int).values
    out = []
    for per in pd.period_range("2025Q1", "2026Q4", freq="Q"):
        te = q == per
        if not te.any():
            continue
        start = per.start_time.tz_localize("UTC")
        tr = p.index < start - pd.Timedelta(minutes=20)
        if wm:
            tr &= p.index >= start - pd.DateOffset(months=wm)
        if panel_start is not None:
            tr &= p.index >= panel_start
        m = HistGradientBoostingClassifier(random_state=0, **hp).fit(p.loc[tr, cols], y[tr])
        out.append(pd.Series(m.predict_proba(p.loc[te, cols])[:, 1], index=p.index[te]))
    return pd.concat(out)


def score(p, pr):
    g = p.loc[pr.index, ["y_d0", "y_d1"]].copy()
    g["p"] = pr.values
    g = g[~g.index.duplicated()].sort_index()
    conf, side = (g.p - 0.5).abs(), np.sign(g.p - 0.5)
    sel = (conf >= conf.rolling(WIN, min_periods=WIN).quantile(0.995).shift(1)).values
    s, sd = g[sel], side[sel]
    r = {}
    for yr in ("2025", "2026"):
        k = s.index.year == int(yr)
        r[f"{yr}注数"] = int(k.sum())
        r[f"{yr}胜率"] = round(float((np.sign(s.y_d0[k]) == sd[k]).mean()), 4)
        r[f"{yr}晚1分"] = round(float((np.sign(s.y_d1[k]) == sd[k]).mean()), 4)
    w = pd.Series((np.sign(s.y_d0) == sd).values, s.index)
    r["各季度"] = " ".join(f"{v:.3f}" for v in w.groupby(s.index.tz_localize(None).to_period("Q")).mean())
    return r


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "proc"
    p = pd.read_parquet(ROOT / "data" / src / "opt_panel.parquet")
    cols = [c for c in p.columns if c not in ("offset", "y_d0", "y_d1", "y_d2", "close")]
    names = sys.argv[2].split("|") if len(sys.argv) > 2 else list(CONFIGS)
    rows = []
    for name in names:
        t = time.time()
        pr = walk(p, cols, CONFIGS[name])
        pr.rename("p").to_frame().to_parquet(OUT / f"opt3_{src}_{name}.parquet")
        rows.append(dict(方案=name, **score(p, pr)))
        print(rows[-1], "%.0fs" % (time.time() - t), flush=True)
    pd.set_option("display.width", 220)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"opt3_{src}.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
