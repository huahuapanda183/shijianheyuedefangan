"""事件合约口径：只看方向对错，按固定赔率结算。只评估 BTC。

一注押 1 单位：猜对净赚 payout，猜错亏 1；平盘按亏算（保守）。盈亏平衡胜率 = 1 / (1 + payout)。
模型用三个品种的数据一起训练（样本更多），只在 BTC 上评估。阈值用过去 30 天的滚动分位，不用未来数据。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import fut

OUT = Path(__file__).resolve().parent.parent / "out"
PAYOUTS = [0.70, 0.75, 0.80, 0.85, 0.90]
HORIZ = {"10 分钟": "fwd_1", "30 分钟": "fwd_3", "60 分钟": "fwd_6"}
TOPS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
pd.set_option("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.4f}".format)


def main():
    d = fut.load()
    NEW = list(fut.FAM)
    base = fut.BASE + ["hour", "dow"]
    full = base + NEW + ["mins_since_fund"]
    dd = d.dropna(subset=fut.BASE + NEW).sort_values("ts").reset_index(drop=True)
    qcol = dd["ts"].dt.tz_localize(None).dt.to_period("Q")
    R = {"payouts": PAYOUTS, "breakeven": [1 / (1 + p) for p in PAYOUTS]}
    preds = {}
    for hname, lab in HORIZ.items():
        y = (dd[lab] > 0).astype(int)
        for sname, cols in (("现货因子", base), ("现货+合约因子", full)):
            parts = []
            for q in pd.period_range("2025Q1", "2026Q4", freq="Q"):
                tr, te = qcol < q, (qcol == q) & (dd["symbol"] == "BTCUSDT")
                if not te.any():
                    continue
                gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500,
                                                    l2_regularization=1.0, random_state=0).fit(dd.loc[tr, cols], y[tr])
                parts.append(pd.Series(gb.predict_proba(dd.loc[te, cols])[:, 1], index=dd.index[te]))
            preds[hname, sname] = pd.concat(parts)
            print(hname, sname, "done", flush=True)

    btc = dd[dd.symbol == "BTCUSDT"].set_index("ts")
    pd.DataFrame({f"{h}|{f}": v for (h, f), v in preds.items()}).assign(ts=dd.loc[preds["10 分钟", "现货因子"].index, "ts"]).to_parquet(OUT / "evt_preds.parquet")
    # 备用结算价：永续合约的标记价格、指数价格（T 时刻的价格 = 开盘时间为 T-1 分钟那根的收盘）
    alt = {}
    for kind, nm in (("markPriceKlines", "mark"), ("indexPriceKlines", "index")):
        a = pd.read_parquet(fut.PROC / f"BTCUSDT_{kind}_1m.parquet")["close"]
        a = np.log(a.reindex(pd.date_range(a.index[0], a.index[-1], freq="1min")).ffill(limit=3))
        a.index = a.index + pd.Timedelta(minutes=1)
        alt[nm] = a
    def alt_ret(nm, idx, k, delay=0):
        a = alt[nm]
        return pd.Series(a.reindex(idx + pd.Timedelta(minutes=10 * k + delay)).values - a.reindex(idx + pd.Timedelta(minutes=delay)).values, idx)
    rows, monthly, curves = [], {}, {}
    for (hname, sname), p in preds.items():
        lab = HORIZ[hname]
        g = dd.loc[p.index].set_index("ts")
        p = pd.Series(p.values, g.index)
        conf = (p - 0.5).abs()
        side = np.sign(p - 0.5)
        win = (np.sign(g[lab]) == side) & (side != 0)
        win1 = (np.sign(g["fwd_1_skip1m"]) == side) if lab == "fwd_1" else None
        k = int(lab.split("_")[1])
        wmark = np.sign(alt_ret("mark", g.index, k)) == side
        widx = np.sign(alt_ret("index", g.index, k)) == side
        wmark1 = np.sign(alt_ret("mark", g.index, k, 1)) == side
        days = (g.index[-1] - g.index[0]).days
        # 用过去 30 天的把握程度分布定阈值；前 30 天不下注
        roll = conf.rolling(4320, min_periods=4320)
        for top in TOPS:
            thr = roll.quantile(1 - top).shift(1) if top < 1 else pd.Series(0.0, conf.index).where(roll.count().shift(1) >= 4320)
            m = (conf >= thr) & thr.notna()
            n, w = int(m.sum()), float(win[m].mean())
            se = np.sqrt(w * (1 - w) / n)
            mo = win[m].groupby(g.index[m].strftime("%Y-%m")).agg(["mean", "size"])
            r = dict(horizon=hname, feats=sname, top=top, bets=n, per_day=n / (days - 30), win=w, win_lo=w - 1.96 * se, win_hi=w + 1.96 * se,
                     win_long=float(win[m & (side > 0)].mean()), win_short=float(win[m & (side < 0)].mean()),
                     share_long=float((side[m] > 0).mean()),
                     win_delay1m=float(win1[m].mean()) if win1 is not None else None,
                     win_mark=float(wmark[m].mean()), win_index=float(widx[m].mean()), win_mark_delay1m=float(wmark1[m].mean()),
                     worst_month=float(mo["mean"].min()), months_above_556=int((mo["mean"] > 1 / 1.8).sum()), months=int(len(mo)))
            for po in PAYOUTS:
                r[f"ev_{int(po*100)}"] = w * po - (1 - w)
            rows.append(r)
            if top in (0.05, 0.01):
                monthly[f"{hname}|{sname}|{top}"] = {"month": list(mo.index), "win": mo["mean"].round(4).tolist(), "n": mo["size"].tolist()}
                for po in (0.80, 0.85):
                    pnl = np.where(win[m], po, -1.0)
                    dly = pd.Series(pnl, g.index[m]).resample("1D").sum().cumsum()
                    curves[f"{hname}|{sname}|{top}|{po}"] = {"date": [x.strftime("%Y-%m-%d") for x in dly.index], "eq": dly.round(1).tolist()}
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "event_contract.csv", index=False)
    print(res[["horizon", "feats", "top", "bets", "per_day", "win", "win_lo", "win_hi", "win_delay1m", "win_mark", "win_index", "win_mark_delay1m", "win_long", "win_short",
               "worst_month", "months_above_556", "months", "ev_80", "ev_85"]].to_string())
    R["rows"] = json.loads(res.round(5).to_json(orient="records"))
    R["monthly"], R["curves"] = monthly, curves

    # ---- 简单规则：只看 rsi_6 ----
    print("\n==== 简单 RSI 规则（BTC，10 分钟，2025-01 起，阈值为过去 30 天分位）")
    b = btc[btc.index >= "2024-12-01"]
    s = b["rsi_6"]; roll = s.rolling(4320, min_periods=4320)
    rule = []
    for top in (0.2, 0.1, 0.05, 0.02, 0.01):
        lo, hi = roll.quantile(top / 2).shift(1), roll.quantile(1 - top / 2).shift(1)
        lg, sh = (s < lo), (s > hi)
        m = (lg | sh) & (b.index >= "2025-01-01")
        win = ((b["fwd_1"] > 0) & lg) | ((b["fwd_1"] < 0) & sh)
        w1 = ((b["fwd_1_skip1m"] > 0) & lg) | ((b["fwd_1_skip1m"] < 0) & sh)
        w3 = ((b["fwd_3"] > 0) & lg) | ((b["fwd_3"] < 0) & sh)
        n, w = int(m.sum()), float(win[m].mean())
        rule.append(dict(top=top, bets=n, win=w, se=float(np.sqrt(w * (1 - w) / n)), win_delay1m=float(w1[m].mean()), win_30m=float(w3[m].mean())))
    print(pd.DataFrame(rule).to_string())
    R["rule"] = rule

    # ---- 概率校准：模型说 x%，实际是多少 ----
    p = preds["10 分钟", "现货+合约因子"]; g = dd.loc[p.index]
    up = (g["fwd_1"] > 0).values
    bins = [0, .40, .44, .47, .49, .51, .53, .56, .60, 1]
    cal = pd.DataFrame({"p": p.values, "up": up}).groupby(pd.cut(p.values, bins), observed=True).agg(pred=("p", "mean"), actual=("up", "mean"), n=("up", "size"))
    print(cal.to_string())
    R["calibration"] = json.loads(cal.round(4).reset_index(drop=True).to_json(orient="records"))
    R["tie_rate"] = float((btc["fwd_1"] == 0).mean())
    (OUT / "results_evt.json").write_text(json.dumps(R, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
