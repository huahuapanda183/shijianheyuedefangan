"""优化实验：
  E0 基线：只用整 10 分钟收盘的 K 线训练和出信号（= 现在的工具）
  E1 训练用全部 10 种起点（每分钟一个样本），仍只在整 10 分钟出信号  → 多数据有没有用
  E2 训练用全部起点，每分钟都出信号，在同样的每天下注次数下挑把握最高的  → 多选择有没有用
  E3 同 E2，但标签改成“晚 1 分钟进场”的输赢  → 对延迟更稳
样本外：2025Q1 起按季度滚动重训。结算按标记价格，平局算输。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import features
import fut

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
BE = 1 / 1.8


def build_all(src="proc", start="2024-01-30"):
    """src: data/ 下的数据目录（proc = 2024 起，proc_ext = 2022 起）。"""
    fut.PROC = features.PROC = ROOT / "data" / src
    f = fut.PROC / "opt_panel.parquet"
    if f.exists():
        return pd.read_parquet(f)
    mk = pd.read_parquet(fut.PROC / "BTCUSDT_markPriceKlines_1m.parquet")["close"]
    mk = np.log(mk.reindex(pd.date_range(mk.index[0], mk.index[-1], freq="1min")).ffill(limit=3))
    mk.index = mk.index + pd.Timedelta(minutes=1)
    out = []
    for o in range(10):
        t = time.time()
        features.FAMILY.clear()
        parts = features.cross({s: features.build(s, o) for s in SYMS})
        sp = parts["BTCUSDT"]
        sp["hour"], sp["dow"] = sp.index.hour, sp.index.dayofweek
        fut.FAM.clear()
        fb = fut.build("BTCUSDT", sp, oi_lag="asof")
        b = pd.concat([sp, fb], axis=1)
        at = lambda mins: mk.reindex(b.index + pd.Timedelta(minutes=mins)).values
        for d in (0, 1, 2):
            b[f"y_d{d}"] = at(10 + d) - at(d)
        b["offset"] = o
        out.append(b)
        print("起点", o, b.shape, "%.0fs" % (time.time() - t), flush=True)
    cols = fut.BASE + ["hour", "dow"] + list(fut.FAM) + ["mins_since_fund"]
    p = pd.concat(out).sort_index()
    # 2022 年大户多空比大量缺失：这几列允许为空（模型能处理缺失值），其余必须完整
    need = fut.BASE + [c for c in fut.FAM if not c.startswith("ls_")] + ["y_d0", "y_d1", "y_d2"]
    p = p[p.index >= start].dropna(subset=need if src != "proc" else fut.BASE + list(fut.FAM) + ["y_d0", "y_d1", "y_d2"])
    p = p[cols + ["offset", "y_d0", "y_d1", "y_d2", "close"]].astype({c: "float32" for c in cols})
    p.to_parquet(f)
    return p


def check_parity(p):
    """整 10 分钟这一组要和原来的训练数据一模一样。"""
    import train_final
    ref, cols = train_final.dataset(5)
    a = p[p.offset == 0]
    common = a.index.intersection(ref.index)
    dif = (a.loc[common, cols].astype(float) - ref.loc[common, cols].astype(float)).abs().max()
    rel = dif / ref[cols].abs().median().clip(lower=1e-9)
    print("与原训练数据对齐:", len(common), "/", len(ref), "行；最大相对偏差前三:", rel.sort_values().tail(3).round(6).to_dict(), flush=True)


def walk(p, cols, train_mask, label, leaf):
    q = p.index.tz_localize(None).to_period("Q")
    y = (p[label] > 0).astype(int)
    preds = []
    for per in pd.period_range("2025Q1", "2026Q4", freq="Q"):
        te = q == per
        if not te.any():
            continue
        # 训练集截止到测试季度开始前 20 分钟，避免标签跨进测试期
        cut = per.start_time.tz_localize("UTC") - pd.Timedelta(minutes=20)
        tr = train_mask & (p.index < cut)
        t = time.time()
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=leaf,
                                           l2_regularization=1.0, random_state=0).fit(p.loc[tr, cols], y[tr])
        preds.append(pd.Series(m.predict_proba(p.loc[te, cols])[:, 1], index=p.index[te]))
        print("  ", per, "训练", int(tr.sum()), "%.0fs" % (time.time() - t), flush=True)
    return pd.concat(preds)


def score(p, pr, tops, per_minute, cooldown=0):
    """按过去 30 天把握程度分位挑信号；返回各档胜率（进场延迟 0/1/2 分钟）。"""
    g = p.loc[pr.index].copy()
    g["p"] = pr.values
    if not per_minute:
        g = g[g.offset == 0]
    g = g[~g.index.duplicated()].sort_index()
    conf = (g["p"] - 0.5).abs()
    side = np.sign(g["p"] - 0.5)
    win = 30 * 144 * (10 if per_minute else 1)
    days = (g.index[-1] - g.index[0]).days
    rows = []
    for top in tops:
        thr = conf.rolling(win, min_periods=win).quantile(1 - top).shift(1)
        sel = (conf >= thr).values
        if cooldown:
            # 同方向信号之间至少隔 cooldown 分钟（避免连续几分钟重复押同一件事）
            ts = g.index.values
            last = {1.0: None, -1.0: None}
            keep = np.zeros(len(g), bool)
            for i in np.where(sel)[0]:
                s = side.iat[i]
                if last[s] is None or (ts[i] - last[s]) >= np.timedelta64(cooldown, "m"):
                    keep[i] = True
                    last[s] = ts[i]
            sel = keep
        r = dict(top=top, bets=int(sel.sum()), per_day=round(sel.sum() / days, 1))
        for d in (0, 1, 2):
            w = (np.sign(g[f"y_d{d}"]) == side)[sel]
            r[f"win_d{d}"] = round(float(w.mean()), 4)
        mon = (np.sign(g["y_d0"]) == side)[sel].groupby(g.index[sel].tz_localize(None).to_period("M")).mean()
        r["months_above_be"] = f"{int((mon > BE).sum())}/{len(mon)}"
        rows.append(r)
    return rows


def main():
    p = build_all()
    cols = fut.BASE + ["hour", "dow"] + list(fut.FAM) + ["mins_since_fund"]
    print("总样本", p.shape, flush=True)
    check_parity(p)
    res = {}
    exps = [("E0 只用整10分钟", p.offset == 0, "y_d0", 300, False),
            ("E2 全部起点·每分钟出信号", p.offset >= 0, "y_d0", 3000, True),
            ("E3 全部起点·晚1分钟标签", p.offset >= 0, "y_d1", 3000, True)]
    for name, mask, label, leaf, _ in exps:
        print(name, flush=True)
        pr = walk(p, cols, mask.values, label, leaf)
        pr.rename("p").to_frame().to_parquet(OUT / f"opt_{name.split()[0]}.parquet")
        res[name] = pr
    tops10 = [0.10, 0.05, 0.02, 0.01]
    tops1 = [0.01, 0.005, 0.0025, 0.001]
    out = []
    for name, pr in res.items():
        if name.startswith("E0"):
            for r in score(p, pr, tops10, False):
                out.append(dict(exp=name, mode="整10分钟", **r))
        else:
            for r in score(p, pr, tops10, False):
                out.append(dict(exp=name, mode="整10分钟", **r))
            for cd in (0, 10):
                for r in score(p, pr, tops1, True, cooldown=cd):
                    out.append(dict(exp=name, mode=f"每分钟 间隔{cd}", **r))
    df = pd.DataFrame(out)
    df.to_csv(OUT / "opt_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:  # 只建数据：evt_opt.py proc_ext 2022-01-30
        p = build_all(sys.argv[1], sys.argv[2])
        print(p.shape, p.index[0], p.index[-1])
        print("各年行数", p.groupby(p.index.year).size().to_dict())
    else:
        main()
