"""加入逐笔成交与盘口深度因子，按事件合约口径（BTC、标记价格、赔率 80%、10 分钟）检验。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import fut

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
PAYOUT = 0.80
BE = 1 / (1 + PAYOUT)
TOPS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
FAM = {}
pd.set_option("display.width", 270, "display.max_rows", 300, "display.float_format", "{:.4f}".format)


def ric(x, y):
    ok = x.notna() & y.notna()
    return np.corrcoef(x[ok].rank().values, y[ok].rank().values)[0, 1]


def load_dir(d):
    return pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "data" / d).glob("*.parquet"))]).sort_index()


def main():
    d = fut.load()
    b = d[d.symbol == "BTCUSDT"].set_index("ts").sort_index()
    idx = b.index
    one = pd.Timedelta(minutes=1)

    def add(fam, n, v):
        b[n] = np.asarray(v, dtype=float); FAM[n] = fam

    # ---------- 标记价格标签 ----------
    mk = pd.read_parquet(fut.PROC / "BTCUSDT_markPriceKlines_1m.parquet")["close"]
    mk = np.log(mk.reindex(pd.date_range(mk.index[0], mk.index[-1], freq="1min")).ffill(limit=3))
    mk.index = mk.index + one
    at = lambda a, mins=0: pd.Series(a.reindex(idx + pd.Timedelta(minutes=mins)).values, idx)
    b["mk_fwd_1"] = at(mk, 10) - at(mk)
    for dl in (1, 2):
        b[f"mk_fwd_1_d{dl}"] = at(mk, 10 + dl) - at(mk, dl)

    # ---------- 逐笔成交因子 ----------
    t = load_dir("ticks_min")
    t = t.reindex(pd.date_range(t.index[0], t.index[-1], freq="1min"))
    S = lambda col, k=1: pd.Series(t[col].rolling(10 * k, min_periods=10 * k).sum().reindex(idx - one).values, idx)
    MX = lambda col: pd.Series(t[col].rolling(10, min_periods=10).max().reindex(idx - one).values, idx)
    LAST = lambda col: pd.Series(t[col].reindex(idx - one).values, idx)
    f = "逐笔成交"
    for k in (1, 6):
        tot = S("q_buy", k) + S("q_sell", k)
        add(f, f"big1_imb_{k}", (S("big1_buy", k) - S("big1_sell", k)) / tot)
        add(f, f"big5_imb_{k}", (S("big5_buy", k) - S("big5_sell", k)) / tot)
        sm = S("small_buy", k) + S("small_sell", k)
        add(f, f"small_imb_{k}", (S("small_buy", k) - S("small_sell", k)) / sm)
        bg = (S("big1_buy", k) + S("big1_sell", k)).replace(0, np.nan)
        add(f, f"big1_dir_{k}", ((S("big1_buy", k) - S("big1_sell", k)) / bg).fillna(0))
        add(f, f"big_vs_small_{k}", b[f"big1_dir_{k}"] - b[f"small_imb_{k}"])
        add(f, f"big1_share_{k}", bg.fillna(0) / tot)
        add(f, f"cnt_imb_{k}", 2 * S("n_buy", k) / S("n", k) - 1)
        add(f, f"tick_imb_{k}", (S("tick_up", k) - S("tick_dn", k)) / (S("tick_up", k) + S("tick_dn", k)))
        add(f, f"vwap_side_gap_{k}", np.log((S("q_buy", k) / S("qty_buy", k)) / (S("q_sell", k) / S("qty_sell", k))))
    tot = S("q_buy") + S("q_sell")
    add(f, "cnt_vs_vol_imb", b["cnt_imb_1"] - (S("q_buy") - S("q_sell")) / tot)
    add(f, "small_cnt_imb_1", (S("small_n_buy") - S("small_n_sell")) / (S("small_n_buy") + S("small_n_sell")))
    add(f, "retail_share_1", (S("small_buy") + S("small_sell")) / tot)
    add(f, "t10_imb", (LAST("t10_buy") - LAST("t10_sell")) / (LAST("t10_buy") + LAST("t10_sell")).replace(0, np.nan))
    add(f, "t30_imb", (LAST("t30_buy") - LAST("t30_sell")) / (LAST("t30_buy") + LAST("t30_sell")).replace(0, np.nan))
    add(f, "t10_share", (LAST("t10_buy") + LAST("t10_sell")) / tot)
    add(f, "ret_t10", LAST("ret_t10")); add(f, "ret_t30", LAST("ret_t30"))
    avgq = tot.rolling(144).mean() / 10
    add(f, "max_trade_signed", (MX("max_buy") - MX("max_sell")) / avgq)
    add(f, "max_trade_size", np.log(np.maximum(MX("max_buy"), MX("max_sell")) / avgq))
    lc = np.log(t["close"]); r1 = lc.diff()
    rv1m = pd.Series((r1 ** 2).rolling(10, min_periods=10).sum().reindex(idx - one).values, idx)
    add(f, "noise_ratio_1", np.log(S("rv_1s") / rv1m.replace(0, np.nan)))
    rv1m6 = pd.Series((r1 ** 2).rolling(60, min_periods=60).sum().reindex(idx - one).values, idx)
    add(f, "noise_ratio_6", np.log(S("rv_1s", 6) / rv1m6.replace(0, np.nan)))
    add(f, "burst_1", np.log(MX("sec_max_n") / (S("n") / 600)))
    add(f, "trade_intensity", np.log(S("n") / S("n").rolling(144).mean()))
    add(f, "avg_agg_size", np.log((tot / S("n")) / (tot / S("n")).rolling(144).mean()))
    eff = (pd.Series(lc.reindex(idx - one).values, idx) - pd.Series(lc.reindex(idx - 11 * one).values, idx)) / S("abs_1s").replace(0, np.nan)
    add(f, "eff_1s", eff)
    TICK = [k for k, v in FAM.items() if v == f]

    # ---------- 盘口深度因子 ----------
    g = load_dir("bookdepth")
    g = g[~g.index.duplicated()]
    g.index = g.index.as_unit(idx.unit)
    im = lambda lv: (g["b" + lv] - g["a" + lv]) / (g["b" + lv] + g["a" + lv])
    # 注：±0.2% 档位 2026 年 1 月才开始提供，为保留完整历史，这里只用 ±1% 及更远的档位
    band = lambda lo, hi: ((g["b" + hi] - g["b" + lo]) - (g["a" + hi] - g["a" + lo])) / ((g["b" + hi] - g["b" + lo]) + (g["a" + hi] - g["a" + lo]))
    snap = pd.DataFrame({"imb1": im("1_0"), "imb2": im("2_0"), "imb3": im("3_0"), "imb5": im("5_0"),
                         "band12": band("1_0", "2_0"), "band25": band("2_0", "5_0"),
                         "b1": np.log(g["b1_0"]), "a1": np.log(g["a1_0"]), "d1": np.log(g["b1_0"] + g["a1_0"]),
                         "d5": np.log(g["b5_0"] + g["a5_0"]), "raw1": g["b1_0"] + g["a1_0"],
                         "nf": np.log(g["b1_0"] / g["b5_0"]) - np.log(g["a1_0"] / g["a5_0"])})
    now = pd.merge_asof(pd.DataFrame(index=idx), snap, left_index=True, right_index=True, tolerance=pd.Timedelta(minutes=3))
    print("盘口快照缺失率 %.4f" % now["imb1"].isna().mean())
    mean10 = snap[["imb1", "imb2"]].rolling("10min").mean()
    m10 = pd.merge_asof(pd.DataFrame(index=idx), mean10, left_index=True, right_index=True, tolerance=pd.Timedelta(minutes=3))
    mean60 = snap[["imb1"]].rolling("60min").mean()
    m60 = pd.merge_asof(pd.DataFrame(index=idx), mean60, left_index=True, right_index=True, tolerance=pd.Timedelta(minutes=3))
    f = "盘口深度"
    add(f, "ob_imb_1", now["imb1"]); add(f, "ob_imb_2", now["imb2"]); add(f, "ob_imb_3", now["imb3"]); add(f, "ob_imb_5", now["imb5"])
    add(f, "ob_imb_band12", now["band12"]); add(f, "ob_imb_band25", now["band25"])
    add(f, "ob_imb_1_mean10", m10["imb1"]); add(f, "ob_imb_2_mean10", m10["imb2"]); add(f, "ob_imb_1_mean60", m60["imb1"])
    add(f, "ob_imb_1_dev", now["imb1"] - m10["imb1"])
    add(f, "ob_imb_1_chg1", now["imb1"].diff()); add(f, "ob_imb_1_chg6", m10["imb1"].diff(6))
    add(f, "ob_imb_1_z", (now["imb1"] - now["imb1"].rolling(432, min_periods=200).mean()) / now["imb1"].rolling(432, min_periods=200).std())
    add(f, "ob_imb_1_z144", (now["imb1"] - now["imb1"].rolling(144, min_periods=70).mean()) / now["imb1"].rolling(144, min_periods=70).std())
    add(f, "ob_bid_chg", now["b1"].diff()); add(f, "ob_ask_chg", now["a1"].diff())
    add(f, "ob_bidask_chg", now["b1"].diff() - now["a1"].diff())
    add(f, "ob_depth1_rel", now["d1"] - now["d1"].rolling(144, min_periods=70).mean())
    add(f, "ob_depth5_rel", now["d5"] - now["d5"].rolling(144, min_periods=70).mean())
    add(f, "ob_near_far", now["nf"])
    net = S("q_buy") - S("q_sell")
    add(f, "flow_to_depth", net / now["raw1"])
    add(f, "flow_to_depth_6", (S("q_buy", 6) - S("q_sell", 6)) / now["raw1"])
    add(f, "ob_imb_x_ret", now["imb1"] * np.sign(b["ret_1"]))
    DEPTH = [k for k, v in FAM.items() if v == f]

    NEW = TICK + DEPTH
    base = fut.BASE + ["hour", "dow"] + list(fut.FAM) + ["mins_since_fund"]
    b = b.replace([np.inf, -np.inf], np.nan)
    # 新因子允许缺失（梯度提升树原生支持），样本与此前的主模型保持一致
    b = b.dropna(subset=fut.BASE + list(fut.FAM) + ["mk_fwd_1", "mk_fwd_1_d2"])
    idx = b.index
    print("样本", len(b), idx[0], idx[-1], "| 逐笔因子", len(TICK), "| 盘口因子", len(DEPTH))
    R = {"payout": PAYOUT, "breakeven": BE, "family": FAM, "n": int(len(b))}

    # ---------- 单因子 ----------
    X = np.column_stack([b["rsi_6"].rank(), b["ret_1"].rank(), np.ones(len(b))])
    yr = b["mk_fwd_1"].rank().values
    ry = yr - X @ np.linalg.lstsq(X, yr, rcond=None)[0]
    oos = idx >= "2025-07-01"
    mon = idx.strftime("%Y-%m")
    sf = []
    for fac in NEW:
        ok = b[fac].notna().values
        fr_ = b[fac].rank().values[ok]
        rf = fr_ - X[ok] @ np.linalg.lstsq(X[ok], fr_, rcond=None)[0]
        q = pd.qcut(b[fac].rank(method="first"), 10, labels=False)
        up = (b["mk_fwd_1"] > 0).groupby(q).mean()
        mic = b.groupby(mon).apply(lambda z: ric(z[fac], z["mk_fwd_1"]), include_groups=False)
        ic = mic.mean()
        sf.append(dict(factor=fac, family=FAM[fac], ic=ic, t=ic / mic.std(ddof=1) * np.sqrt(len(mic)),
                       ic_is=ric(b[fac][~oos], b["mk_fwd_1"][~oos]), ic_oos=ric(b[fac][oos], b["mk_fwd_1"][oos]),
                       ic_delay1m=ric(b[fac], b["mk_fwd_1_d1"]), ic_incr=np.corrcoef(rf, ry[ok])[0, 1],
                       ic_abs=ric(b[fac], b["mk_fwd_1"].abs()), p_up_lo=up.iloc[0], p_up_hi=up.iloc[-1],
                       pos_months=(np.sign(mic) == np.sign(ic)).mean()))
    sf = pd.DataFrame(sf)
    sf = sf.reindex(sf["ic"].abs().sort_values(ascending=False).index)
    print(sf.to_string())
    sf.to_csv(OUT / "factor_summary_micro.csv", index=False)
    R["single"] = json.loads(sf.round(4).to_json(orient="records"))

    # ---------- 滚动训练 ----------
    sets = {"现货+合约因子（原模型）": base, "加逐笔成交": base + TICK, "加盘口深度": base + DEPTH, "加逐笔+盘口": base + NEW}
    qcol = idx.tz_localize(None).to_period("Q")
    y = (b["mk_fwd_1"] > 0).astype(int)
    preds = {}
    for sname, cols in sets.items():
        parts = []
        for q in pd.period_range("2025Q1", "2026Q4", freq="Q"):
            tr, te = qcol < q, qcol == q
            if not te.any():
                continue
            trn = np.where(tr)[0][:-1]
            # 3 个模型各用 85% 的训练样本，预测取平均，降低单次训练的偶然性
            acc = np.zeros(int(te.sum()))
            for seed in range(3):
                sub = np.random.default_rng(seed).choice(trn, int(len(trn) * 0.85), replace=False)
                gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                                                    l2_regularization=1.0, random_state=seed).fit(b.iloc[sub][cols], y.iloc[sub])
                acc += gb.predict_proba(b.loc[te, cols])[:, 1] / 3
            parts.append(pd.Series(acc, index=idx[te]))
        preds[sname] = pd.concat(parts)
        print(sname, "done", flush=True)
    pd.DataFrame(preds).to_parquet(OUT / "evt3_preds.parquet")

    rows, monthly, curves, overall = [], {}, {}, []
    p0 = preds["现货+合约因子（原模型）"]
    gg = b.loc[p0.index]
    mo_ic0 = gg.assign(p=p0).groupby(p0.index.strftime("%Y-%m")).apply(lambda z: ric(z["p"], z["mk_fwd_1"]), include_groups=False)
    for sname, p in preds.items():
        g = b.loc[p.index]
        up = (g["mk_fwd_1"] > 0).values
        mo_ic = g.assign(p=p).groupby(p.index.strftime("%Y-%m")).apply(lambda z: ric(z["p"], z["mk_fwd_1"]), include_groups=False)
        pc = np.clip(p.values, 1e-6, 1 - 1e-6)
        overall.append(dict(feats=sname, auc=roc_auc_score(up, p), ic=ric(p, g["mk_fwd_1"]), ic_delay1m=ric(p, g["mk_fwd_1_d1"]),
                            acc=float(((p > .5).values == up).mean()), logloss=float(-(up * np.log(pc) + (1 - up) * np.log(1 - pc)).mean()),
                            months_better_than_base=int((mo_ic > mo_ic0).sum()), months=int(len(mo_ic))))
        conf, side = (p - 0.5).abs(), np.sign(p - 0.5)
        win = (np.sign(g["mk_fwd_1"]) == side) & (side != 0)
        wd1, wd2 = np.sign(g["mk_fwd_1_d1"]) == side, np.sign(g["mk_fwd_1_d2"]) == side
        roll = conf.rolling(4320, min_periods=4320)
        days = (p.index[-1] - p.index[0]).days - 30
        for top in TOPS:
            thr = roll.quantile(1 - top).shift(1) if top < 1 else pd.Series(0.0, conf.index).where(roll.count().shift(1) >= 4320)
            m = (conf >= thr) & thr.notna()
            n, w = int(m.sum()), float(win[m].mean())
            se = np.sqrt(w * (1 - w) / n)
            mo = win[m].groupby(p.index[m].strftime("%Y-%m")).agg(["mean", "size"])
            pnl = np.where(win[m], PAYOUT, -1.0)
            eq = pd.Series(pnl, p.index[m]).resample("1D").sum().cumsum()
            rows.append(dict(feats=sname, top=top, bets=n, per_day=n / days, win=w, win_lo=w - 1.96 * se, win_hi=w + 1.96 * se,
                             win_delay1m=float(wd1[m].mean()), win_delay2m=float(wd2[m].mean()),
                             worst_month=float(mo["mean"].min()), months_above_be=int((mo["mean"] > BE).sum()), months=int(len(mo)),
                             ev=w * PAYOUT - (1 - w), ev_delay1m=float(wd1[m].mean()) * (1 + PAYOUT) - 1,
                             total_units=float(pnl.sum()), maxdd_units=float((eq - eq.cummax()).min())))
            if top in (0.1, 0.05, 0.01):
                monthly[f"{sname}|{top}"] = {"month": list(mo.index), "win": mo["mean"].round(4).tolist(), "n": mo["size"].tolist()}
                curves[f"{sname}|{top}"] = {"date": [x.strftime("%Y-%m-%d") for x in eq.index], "eq": eq.round(1).tolist()}
    ov = pd.DataFrame(overall); print(ov.to_string())
    res = pd.DataFrame(rows); res.to_csv(OUT / "event_contract_micro.csv", index=False)
    print(res[["feats", "top", "bets", "per_day", "win", "win_lo", "win_hi", "win_delay1m", "win_delay2m", "worst_month",
               "months_above_be", "months", "ev", "ev_delay1m", "total_units", "maxdd_units"]].to_string())
    R["overall"] = json.loads(ov.round(5).to_json(orient="records"))
    R["rows"] = json.loads(res.round(5).to_json(orient="records"))
    R["monthly"], R["curves"] = monthly, curves
    (OUT / "results_evt3.json").write_text(json.dumps(R, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
