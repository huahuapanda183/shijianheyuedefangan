"""币安事件合约（BTC，标记价格结算，赔率 80%）：直接用标记价格的涨跌做标签训练。

新增“标记价格类”因子：标记价格相对现货 / 合约最新价 / 指数价格的偏离。
标记价格是平滑过的，会滞后于最新成交价，所以这些偏离可能预示它接下来往哪边补。
只用 BTC 训练和评估；阈值用过去 30 天滚动分位；平盘按亏算。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import fut

OUT = Path(__file__).resolve().parent.parent / "out"
PAYOUT = 0.80
BE = 1 / (1 + PAYOUT)
TOPS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
pd.set_option("display.width", 260, "display.max_rows", 300, "display.float_format", "{:.4f}".format)


def ric(x, y):
    ok = x.notna() & y.notna()
    return np.corrcoef(x[ok].rank().values, y[ok].rank().values)[0, 1]


def main():
    d = fut.load()
    b = d[d.symbol == "BTCUSDT"].set_index("ts").sort_index()
    idx = b.index
    one = pd.Timedelta(minutes=1)

    def series(name):
        a = pd.read_parquet(fut.PROC / name)["close"]
        a = np.log(a.reindex(pd.date_range(a.index[0], a.index[-1], freq="1min")).ffill(limit=3))
        a.index = a.index + one  # T 时刻的值 = 开盘时间 T-1 分钟那根的收盘
        return a
    mark, index = series("BTCUSDT_markPriceKlines_1m.parquet"), series("BTCUSDT_indexPriceKlines_1m.parquet")
    perp = series("BTCUSDT_perp_1m.parquet")
    at = lambda a, mins=0: pd.Series(a.reindex(idx + pd.Timedelta(minutes=mins)).values, idx)
    m0, spot = at(mark), np.log(b["close"])
    MF = []

    def add(n, v):
        b[n] = v; MF.append(n)
    add("mk_gap_perp", at(perp) - m0)          # 合约最新价高于标记价 → 标记价可能上补
    add("mk_gap_spot", spot - m0)
    add("mk_gap_index", at(index) - m0)
    add("mk_gap_perp_1m_ago", at(perp, -1) - at(mark, -1))
    add("mk_gap_perp_chg", b["mk_gap_perp"] - b["mk_gap_perp_1m_ago"])
    add("mk_ret_1", m0 - at(mark, -10))
    add("mk_ret_6", m0 - at(mark, -60))
    add("mk_tail_1m", m0 - at(mark, -1))
    add("mk_tail_3m", m0 - at(mark, -3))
    add("mk_lag_1", (at(perp) - at(perp, -10)) - b["mk_ret_1"])   # 这一根里合约比标记价多走的部分
    add("mk_gap_perp_z", (b["mk_gap_perp"] - b["mk_gap_perp"].rolling(144).mean()) / b["mk_gap_perp"].rolling(144).std())
    add("mk_gap_perp_voladj", b["mk_gap_perp"] / b["rv_36"])
    for k in (1, 3, 6):
        b[f"mk_fwd_{k}"] = at(mark, 10 * k) - m0
    for dl in (1, 2):
        b[f"mk_fwd_1_d{dl}"] = at(mark, 10 + dl) - at(mark, dl)
    b = b.dropna(subset=fut.BASE + list(fut.FAM) + MF + ["mk_fwd_6", "mk_fwd_1_d2"])
    idx = b.index
    R = {"payout": PAYOUT, "breakeven": BE, "tie_rate_mark": float((b["mk_fwd_1"] == 0).mean()),
         "agree_spot_mark": float((np.sign(b["fwd_1"]) == np.sign(b["mk_fwd_1"])).mean()),
         "base_up_rate": float((b["mk_fwd_1"] > 0).mean())}
    print("样本", len(b), idx[0], idx[-1], "| 标记价平盘占比 %.4f | 现货与标记价 10 分钟方向一致率 %.4f" % (R["tie_rate_mark"], R["agree_spot_mark"]))

    # ---- 单因子：对标记价格方向 ----
    print("\n==== 单因子对标记价格下一根的秩 IC / 十分位上涨率（BTC）")
    sf = []
    for f in MF + ["rsi_6", "ret_1", "imb_1", "perp_imb_1", "perp_lead_1", "ls_top_pos_chg1", "prem", "prem_chg_1"]:
        q = pd.qcut(b[f].rank(method="first"), 10, labels=False)
        up = (b["mk_fwd_1"] > 0).groupby(q).mean()
        up1 = (b["mk_fwd_1_d1"] > 0).groupby(q).mean()
        oos = b.index >= "2025-07-01"
        sf.append(dict(factor=f, ic=ric(b[f], b["mk_fwd_1"]), ic_oos=ric(b[f][oos], b["mk_fwd_1"][oos]),
                       ic_delay1m=ric(b[f], b["mk_fwd_1_d1"]), ic_spot_label=ric(b[f], b["fwd_1"]),
                       p_up_lo=up.iloc[0], p_up_hi=up.iloc[-1], p_up_lo_d1=up1.iloc[0], p_up_hi_d1=up1.iloc[-1]))
    sf = pd.DataFrame(sf); print(sf.to_string())
    R["single"] = json.loads(sf.round(4).to_json(orient="records"))

    # ---- 滚动训练 ----
    base = fut.BASE + ["hour", "dow"] + list(fut.FAM) + ["mins_since_fund"]
    sets = {"现货+合约因子": base, "再加标记价格因子": base + MF}
    qcol = idx.tz_localize(None).to_period("Q")
    preds = {}
    for hname, k in (("10 分钟", 1), ("30 分钟", 3), ("60 分钟", 6)):
        y = (b[f"mk_fwd_{k}"] > 0).astype(int)
        for sname, cols in sets.items():
            parts = []
            for q in pd.period_range("2025Q1", "2026Q4", freq="Q"):
                tr, te = qcol < q, qcol == q
                if not te.any():
                    continue
                # 训练集末尾去掉 k 根，避免标签窗口伸进测试期
                trn = np.where(tr)[0][:-k]
                gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                                                    l2_regularization=1.0, random_state=0).fit(b.iloc[trn][cols], y.iloc[trn])
                parts.append(pd.Series(gb.predict_proba(b.loc[te, cols])[:, 1], index=idx[te]))
            preds[hname, sname] = pd.concat(parts)
            print(hname, sname, "done", flush=True)
    pd.DataFrame({f"{h}|{s}": v for (h, s), v in preds.items()}).to_parquet(OUT / "evt2_preds.parquet")

    rows, monthly, curves = [], {}, {}
    for (hname, sname), p in preds.items():
        k = {"10 分钟": 1, "30 分钟": 3, "60 分钟": 6}[hname]
        g = b.loc[p.index]
        conf, side = (p - 0.5).abs(), np.sign(p - 0.5)
        win = (np.sign(g[f"mk_fwd_{k}"]) == side) & (side != 0)
        wd1 = np.sign(g["mk_fwd_1_d1"]) == side
        wd2 = np.sign(g["mk_fwd_1_d2"]) == side
        roll = conf.rolling(4320, min_periods=4320)
        days = (p.index[-1] - p.index[0]).days - 30
        for top in TOPS:
            thr = roll.quantile(1 - top).shift(1) if top < 1 else pd.Series(0.0, conf.index).where(roll.count().shift(1) >= 4320)
            m = (conf >= thr) & thr.notna()
            n, w = int(m.sum()), float(win[m].mean())
            # 30/60 分钟的注互相重叠，标准误按重叠倍数放大
            se = np.sqrt(w * (1 - w) / n) * np.sqrt(k)
            mo = win[m].groupby(p.index[m].strftime("%Y-%m")).agg(["mean", "size"])
            pnl = np.where(win[m], PAYOUT, -1.0)
            dly = pd.Series(pnl, p.index[m]).resample("1D").sum()
            eq = dly.cumsum()
            r = dict(horizon=hname, feats=sname, top=top, bets=n, per_day=n / days, win=w, win_lo=w - 1.96 * se, win_hi=w + 1.96 * se,
                     win_long=float(win[m & (side > 0)].mean()), win_short=float(win[m & (side < 0)].mean()),
                     share_long=float((side[m] > 0).mean()),
                     win_delay1m=float(wd1[m].mean()) if k == 1 else None, win_delay2m=float(wd2[m].mean()) if k == 1 else None,
                     worst_month=float(mo["mean"].min()), months_above_be=int((mo["mean"] > BE).sum()), months=int(len(mo)),
                     ev=w * PAYOUT - (1 - w), ev_delay1m=(float(wd1[m].mean()) * (1 + PAYOUT) - 1) if k == 1 else None,
                     total_units=float(pnl.sum()), maxdd_units=float((eq - eq.cummax()).min()),
                     losing_days=float((dly[dly != 0] < 0).mean()), kelly=float((w * PAYOUT - (1 - w)) / PAYOUT),
                     avg_p=float((0.5 + conf[m]).mean()))
            rows.append(r)
            if top in (0.1, 0.05, 0.01):
                monthly[f"{hname}|{sname}|{top}"] = {"month": list(mo.index), "win": mo["mean"].round(4).tolist(), "n": mo["size"].tolist()}
                curves[f"{hname}|{sname}|{top}"] = {"date": [x.strftime("%Y-%m-%d") for x in eq.index], "eq": eq.round(1).tolist()}
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "event_contract_mark.csv", index=False)
    print(res[["horizon", "feats", "top", "bets", "per_day", "win", "win_lo", "win_hi", "win_delay1m", "win_delay2m", "win_long", "win_short",
               "worst_month", "months_above_be", "months", "ev", "total_units", "maxdd_units", "kelly"]].to_string())
    R["rows"] = json.loads(res.round(5).to_json(orient="records"))
    R["monthly"], R["curves"] = monthly, curves

    # ---- 校准 ----
    p = preds["10 分钟", "再加标记价格因子"]
    up = (b.loc[p.index, "mk_fwd_1"] > 0).values
    bins = [0, .30, .38, .44, .48, .52, .56, .62, .70, 1]
    cal = pd.DataFrame({"p": p.values, "up": up}).groupby(pd.cut(p.values, bins), observed=True).agg(pred=("p", "mean"), actual=("up", "mean"), n=("up", "size"))
    print(cal.to_string())
    R["calibration"] = json.loads(cal.round(4).reset_index(drop=True).to_json(orient="records"))

    # ---- 简单规则：只看合约最新价与标记价的偏离 ----
    print("\n==== 简单规则：mk_gap_perp 偏离最大的时刻顺着偏离方向下注（2025-01 起）")
    s = b["mk_gap_perp"]; roll = s.rolling(4320, min_periods=4320)
    rule = []
    for top in (0.2, 0.1, 0.05, 0.02, 0.01):
        lo, hi = roll.quantile(top / 2).shift(1), roll.quantile(1 - top / 2).shift(1)
        sh, lg = (s < lo), (s > hi)
        m = (lg | sh) & (b.index >= "2025-01-01")
        f_ = lambda lab: float((((b[lab] > 0) & lg) | ((b[lab] < 0) & sh))[m].mean())
        rule.append(dict(top=top, bets=int(m.sum()), win=f_("mk_fwd_1"), win_delay1m=f_("mk_fwd_1_d1"), win_delay2m=f_("mk_fwd_1_d2"), win_30m=f_("mk_fwd_3")))
    print(pd.DataFrame(rule).to_string())
    R["rule_gap"] = rule
    (OUT / "results_evt2.json").write_text(json.dumps(R, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
