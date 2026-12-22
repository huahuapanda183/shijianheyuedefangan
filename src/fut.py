"""合约因子：资金费率、溢价/基差、持仓量、多空比、合约订单流。构建 + 单因子 + 增量 + 多因子样本外对比。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PROC, OUT = ROOT / "data" / "proc", ROOT / "out"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
BASE_FAM = json.loads((PROC / "family.json").read_text())
BASE = list(BASE_FAM)
FAM = {}
SPLIT = pd.Timestamp("2025-07-01", tz="UTC")
pd.set_option("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.4f}".format)


def reg(f, n):
    FAM[n] = f
    return n


def ric(x, y):
    ok = x.notna() & y.notna()
    if ok.sum() < 200:
        return np.nan
    return np.corrcoef(x[ok].rank().values, y[ok].rank().values)[0, 1]


def z(s, k):
    return (s - s.rolling(k).mean()) / s.rolling(k).std()


def build(sym, spot, oi_lag=0):
    """spot: 该品种的现货面板（index=K线收盘时刻 ts）。oi_lag: 持仓快照额外滞后的分钟数。"""
    idx = spot.index
    d = pd.DataFrame(index=idx)
    at = lambda s1m: s1m.reindex(idx - pd.Timedelta(minutes=1))  # 棒内最后 1 分钟
    one = pd.Timedelta(minutes=1)

    # ----- 溢价指数 / 基差 -----
    f = "资金费率与基差"
    prem = pd.read_parquet(PROC / f"{sym}_premium_1m.parquet")["close"]
    grid = pd.date_range(idx[0] - pd.Timedelta(days=5), idx[-1], freq="1min")
    prem = prem.reindex(grid).ffill(limit=5)
    p_end = pd.Series(at(prem).values, idx)
    p_mean = pd.Series(prem.rolling(10).mean().reindex(idx - one).values, idx)
    d[reg(f, "prem")] = p_end
    d[reg(f, "prem_mean10")] = p_mean
    d[reg(f, "prem_chg_1")] = p_end - p_end.shift(1)
    d[reg(f, "prem_chg_6")] = p_mean - p_mean.shift(6)
    d[reg(f, "prem_z_144")] = z(p_mean, 144)
    d[reg(f, "prem_z_432")] = z(p_mean, 432)
    d[reg(f, "prem_tail_dev")] = p_end - p_mean
    # ----- 资金费率 -----
    fr = pd.read_parquet(PROC / f"{sym}_funding.parquet")["last_funding_rate"]
    fr = fr[~fr.index.duplicated()]
    last = fr.reindex(idx, method="ffill")
    d[reg(f, "fund_last")] = last
    d[reg(f, "fund_ma3")] = fr.rolling(3).mean().reindex(idx, method="ffill")
    d[reg(f, "fund_z_90")] = z(fr, 90).reindex(idx, method="ffill")
    d[reg(f, "fund_chg")] = fr.diff().reindex(idx, method="ffill")
    mins = (idx.hour * 60 + idx.minute) % 480  # 距上次结算的分钟数（结算在 0/8/16 点）
    d["mins_since_fund"] = mins
    # 预估下期资金费率 ≈ 本结算周期内溢价指数的时间加权均值
    cs = prem.fillna(0).cumsum()
    start = idx.floor("8h")
    n_min = np.maximum(((idx - start) / one).astype(int), 1)
    twap = (cs.reindex(idx - one).values - cs.reindex(start - one).values) / n_min
    d[reg(f, "fund_est")] = np.where(mins == 0, last, twap)
    pre = (mins >= 450) | (mins == 0)  # 结算前 30 分钟内的三根（含收盘即结算的那根）
    post = (mins > 0) & (mins <= 30)
    d[reg(f, "fund_x_pre")] = np.where(pre, d["fund_est"], 0.0)
    d[reg(f, "fund_x_post")] = np.where(post, last, 0.0)

    # ----- 合约订单流 / 合约领先 -----
    f = "合约订单流"
    pp = pd.read_parquet(PROC / f"{sym}_perp_1m.parquet")
    lc = np.log(pp["close"])
    agg = lambda s: pd.Series(s.rolling(10).sum().reindex(idx - one).values, idx)
    pq, ptb, pnt = agg(pp["quote_volume"]), agg(pp["taker_buy_quote"]), agg(pp["trades"])
    pret = pd.Series(at(lc).values, idx).diff()
    ptail = pd.Series((lc - lc.shift(3)).reindex(idx - one).values, idx)
    d[reg(f, "perp_lead_1")] = pret - spot["ret_1"]
    d[reg(f, "perp_lead_tail")] = ptail - spot["tail_3m"]
    d[reg(f, "perp_imb_1")] = 2 * ptb / pq - 1
    d[reg(f, "perp_imb_6")] = 2 * ptb.rolling(6).sum() / pq.rolling(6).sum() - 1
    d[reg(f, "perp_imb_36")] = 2 * ptb.rolling(36).sum() / pq.rolling(36).sum() - 1
    d[reg(f, "imb_gap_1")] = d["perp_imb_1"] - spot["imb_1"]
    d[reg(f, "imb_gap_6")] = d["perp_imb_6"] - spot["imb_6"]
    d[reg(f, "perp_net_flow_z")] = (2 * ptb - pq) / pq.rolling(144).mean()
    ratio = np.log(pq / spot["quote_volume"])
    d[reg(f, "perp_spot_vol")] = ratio - ratio.rolling(144).mean()
    d[reg(f, "perp_rel_vol")] = np.log(pq / pq.rolling(144).median())
    ats = pq / pnt
    d[reg(f, "perp_trade_size")] = np.log(ats / ats.rolling(144).mean())

    # ----- 持仓量 / 多空比 -----
    f = "持仓量与多空比"
    m = pd.read_parquet(PROC / f"{sym}_metrics_5m.parquet")
    g5 = pd.date_range(m.index[0], m.index[-1], freq="5min")
    m = m.reindex(g5).ffill(limit=2)
    if oi_lag == "asof":
        # 收盘时刻已发布的最新一个 5 分钟快照（实测整点后约 20 秒发布）；整 10 分钟收盘时等同于 oi_lag=5
        m = m.reindex(idx - pd.Timedelta(minutes=1), method="ffill")
    else:
        m = m.reindex(idx - pd.Timedelta(minutes=oi_lag))
    m.index = idx
    oi = np.log(m["sum_open_interest"])
    for k in (1, 3, 6, 36, 144):
        d[reg(f, f"oi_chg_{k}")] = oi.diff(k)
    d[reg(f, "oi_chg_z")] = oi.diff() / oi.diff().rolling(144).std()
    d[reg(f, "oi_z_432")] = z(oi, 432)
    sg = np.sign(spot["ret_1"])
    d[reg(f, "oi_x_ret_1")] = oi.diff() * sg                       # 增仓上涨为正、增仓下跌为负
    d[reg(f, "oi_x_ret_6")] = oi.diff(6) * np.sign(spot["ret_6"])
    d[reg(f, "oi_up_x_ret")] = oi.diff().clip(lower=0) / oi.diff().rolling(144).std() * spot["ret_1_voladj"]
    d[reg(f, "oi_dn_x_ret")] = (-oi.diff()).clip(lower=0) / oi.diff().rolling(144).std() * spot["ret_1_voladj"]
    turnover = np.log(pq.rolling(144).sum() / m["sum_open_interest_value"])
    d[reg(f, "oi_turnover")] = turnover
    for col, nm in (("sum_toptrader_long_short_ratio", "ls_top_pos"), ("count_toptrader_long_short_ratio", "ls_top_acct"),
                    ("count_long_short_ratio", "ls_all_acct")):
        s = np.log(m[col])
        d[reg(f, nm)] = s
        d[reg(f, nm + "_z")] = z(s, 432)
        d[reg(f, nm + "_chg1")] = s.diff()
        d[reg(f, nm + "_chg6")] = s.diff(6)
    d[reg(f, "ls_smart_gap")] = np.log(m["sum_toptrader_long_short_ratio"]) - np.log(m["count_long_short_ratio"])
    d[reg(f, "ls_smart_gap_chg6")] = d["ls_smart_gap"].diff(6)
    return d


def load():
    p = pd.read_parquet(PROC / "panel_off0.parquet")
    parts, lagp = [], []
    for sym in SYMBOLS:
        sp = p[p.symbol == sym].set_index("ts")
        full = pd.date_range(sp.index[0], sp.index[-1], freq="10min")
        assert len(full) == len(sp), "面板不连续"
        parts.append(pd.concat([sp, build(sym, sp)], axis=1).reset_index())
        lg = build(sym, sp, oi_lag=5)
        lg = lg[[c for c in lg if FAM.get(c) == "持仓量与多空比"]].add_suffix("_lag5")
        lagp.append(lg.reset_index(drop=True))
    d = pd.concat(parts, ignore_index=True)
    d = pd.concat([d, pd.concat(lagp, ignore_index=True)], axis=1)
    d = d[d.ts >= "2024-01-20"].reset_index(drop=True)
    d["month"] = d["ts"].dt.strftime("%Y-%m")
    d["up"] = (d["fwd_1"] > 0).astype(int)
    return d


def main():
    d = load()
    NEW = list(FAM)
    R = {"family": FAM}
    print(d.shape, len(NEW), "个合约因子；缺失率最高：")
    print(d[NEW].isna().mean().sort_values().tail(4))

    # ---------- 单因子 ----------
    rows = []
    for sym, g in d.groupby("symbol"):
        g = g.dropna(subset=["rsi_6", "ret_1"])
        is_, oos = g[g.ts < SPLIT], g[g.ts >= SPLIT]
        X = np.column_stack([g["rsi_6"].rank(), g["ret_1"].rank(), np.ones(len(g))])
        yr = g["fwd_1"].rank().values
        ry = yr - X @ np.linalg.lstsq(X, yr, rcond=None)[0]
        for fac in NEW:
            mic = g.groupby("month").apply(lambda q: ric(q[fac], q["fwd_1"]), include_groups=False).dropna()
            ic = mic.mean()
            ok = g[fac].notna().values
            fr_ = g[fac].rank().values[ok]
            Xo = X[ok]
            rf = fr_ - Xo @ np.linalg.lstsq(Xo, fr_, rcond=None)[0]
            q = pd.qcut(g[fac].rank(method="first"), 10, labels=False)
            up = g["up"].groupby(q).mean()
            rows.append(dict(symbol=sym, factor=fac, family=FAM[fac], ic=ic,
                             ic_t=ic / mic.std(ddof=1) * np.sqrt(len(mic)),
                             pos_months=(np.sign(mic) == np.sign(ic)).mean(),
                             ic_is=ric(is_[fac], is_["fwd_1"]), ic_oos=ric(oos[fac], oos["fwd_1"]),
                             ic_skip1m=ric(g[fac], g["fwd_1_skip1m"]), ic_fwd6=ric(g[fac], g["fwd_6"]),
                             ic_abs=ric(g[fac], g["fwd_abs_1"]),
                             ic_incr=np.corrcoef(rf, ry[ok])[0, 1] if rf.std() > 1e-9 else 0.0,
                             ic_lag5=ric(g[fac + "_lag5"], g["fwd_1"]) if fac + "_lag5" in g else np.nan,
                             p_up_lo=up.iloc[0], p_up_hi=up.iloc[-1]))
    res = pd.DataFrame(rows)
    piv = res.pivot(index="factor", columns="symbol")
    s = pd.DataFrame({"family": pd.Series(FAM), "ic_mean": piv["ic"].mean(1),
                      "ic_BTC": piv["ic"]["BTCUSDT"], "ic_ETH": piv["ic"]["ETHUSDT"], "ic_SOL": piv["ic"]["SOLUSDT"],
                      "t_min_abs": piv["ic_t"].abs().min(1), "ic_is": piv["ic_is"].mean(1), "ic_oos": piv["ic_oos"].mean(1),
                      "ic_skip1m": piv["ic_skip1m"].mean(1), "ic_lag5": piv["ic_lag5"].mean(1),
                      "ic_incr": piv["ic_incr"].mean(1), "incr_same_sign": (np.sign(piv["ic_incr"]).sum(1).abs() == 3),
                      "ic_fwd6": piv["ic_fwd6"].mean(1), "ic_abs": piv["ic_abs"].mean(1),
                      "p_up_lo": piv["p_up_lo"].mean(1), "p_up_hi": piv["p_up_hi"].mean(1),
                      "pos_months": piv["pos_months"].mean(1)})
    s = s.reindex(s["ic_mean"].abs().sort_values(ascending=False).index)
    s.to_csv(OUT / "factor_summary_fut.csv")
    print(s.drop(columns=["ic_fwd6"]).to_string())
    s.index.name = "factor"
    R["factors"] = json.loads(s.round(4).reset_index().to_json(orient="records"))

    # ---------- 资金费率结算前后 ----------
    print("\n==== 结算前后：按预估资金费率高低分 5 组，下一根收益(bps) / 上涨率")
    ev = {}
    for name, msk in (("结算前最后一根(收盘即结算)", d["mins_since_fund"] == 0),
                      ("结算前 30 分钟", d["mins_since_fund"] >= 460),
                      ("结算后第一根", d["mins_since_fund"] == 10),
                      ("其他时间", (d["mins_since_fund"] > 30) & (d["mins_since_fund"] < 450))):
        g = d[msk].dropna(subset=["fund_est"])
        q = g.groupby("symbol")["fund_est"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
        a = g.groupby(q).agg(bps=("fwd_1", lambda x: x.mean() * 1e4), p_up=("up", "mean"), n=("up", "size"),
                             t=("fwd_1", lambda x: x.mean() / x.std() * np.sqrt(len(x))))
        print(name, "IC=%.4f" % ric(g["fund_est"], g["fwd_1"])); print(a.round(3).T.to_string())
        ev[name] = dict(ic=ric(g["fund_est"], g["fwd_1"]), bps=a["bps"].round(3).tolist(), p_up=a["p_up"].round(4).tolist(),
                        t=a["t"].round(2).tolist(), n=int(len(g)))
    R["funding_event"] = ev

    # ---------- 反转信号在不同合约状态下的强弱 ----------
    print("\n==== rsi_6 的 IC：按合约状态分 5 组（低→高）")
    cond = {}
    for key in ("oi_chg_1", "oi_chg_6", "fund_last", "prem_z_144", "ls_all_acct_z", "perp_spot_vol", "oi_turnover"):
        out = []
        for sym, g in d.groupby("symbol"):
            q = pd.qcut(g[key].rank(method="first"), 5, labels=False)
            out.append(g.groupby(q).apply(lambda x: ric(x["rsi_6"], x["fwd_1"]), include_groups=False))
        cond[key] = pd.concat(out, axis=1).mean(1).round(4).tolist()
        print(key, cond[key])
    R["cond_rsi"] = cond

    # ---------- 增仓/减仓 × 涨/跌 四象限 ----------
    print("\n==== 四象限：上一根涨跌 × 持仓增减（各取极端 30%）→ 下一根")
    quad = []
    for rn, rm in (("上一根大涨", lambda g: g["ret_1_voladj"] > g["ret_1_voladj"].quantile(.7)),
                   ("上一根大跌", lambda g: g["ret_1_voladj"] < g["ret_1_voladj"].quantile(.3))):
        for on, om in (("增仓", lambda g: g["oi_chg_z"] > g["oi_chg_z"].quantile(.7)),
                       ("减仓", lambda g: g["oi_chg_z"] < g["oi_chg_z"].quantile(.3))):
            sub = pd.concat([g[rm(g) & om(g)] for _, g in d.groupby("symbol")])
            quad.append(dict(case=rn + " + " + on, n=len(sub), p_up=sub["up"].mean(), bps=sub["fwd_1"].mean() * 1e4,
                             t=sub["fwd_1"].mean() / sub["fwd_1"].std() * np.sqrt(len(sub))))
    print(pd.DataFrame(quad).to_string())
    R["quadrant"] = quad

    # ---------- 多因子样本外：加入合约因子前后 ----------
    print("\n==== 多因子滚动样本外（梯度提升，按季度重训）")
    dd = d.dropna(subset=BASE + NEW).sort_values("ts").reset_index(drop=True)
    qcol = dd["ts"].dt.tz_localize(None).dt.to_period("Q")
    base = BASE + ["hour", "dow"]
    sets = {"现货因子（原 83 个）": base, "现货 + 全部合约因子": base + NEW + ["mins_since_fund"], "仅合约因子": NEW + ["mins_since_fund"]}
    for fam in sorted(set(FAM.values())):
        sets["现货 + " + fam] = base + [f for f in NEW if FAM[f] == fam] + (["mins_since_fund"] if "资金" in fam else [])
        sets["仅" + fam] = [f for f in NEW if FAM[f] == fam]
    pred = {k: [] for k in sets}
    for q in pd.period_range("2025Q1", "2026Q4", freq="Q"):
        tr, te = dd[qcol < q], dd[qcol == q]
        if not len(te):
            continue
        for name, cols in sets.items():
            gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500,
                                                l2_regularization=1.0, random_state=0).fit(tr[cols], tr["up"])
            pred[name].append(pd.Series(gb.predict_proba(te[cols])[:, 1], index=te.index))
        a, b = pred["现货因子（原 83 个）"][-1], pred["现货 + 全部合约因子"][-1]
        print(q, len(tr), len(te), "AUC 现货 %.4f  +合约 %.4f" % (roc_auc_score(te["up"], a), roc_auc_score(te["up"], b)), flush=True)

    def ev_(score):
        df = dd.loc[score.index]
        q = pd.qcut(score.rank(method="first"), 10, labels=False)
        m = df["fwd_1"].groupby(q).mean() * 1e4
        u = df["up"].groupby(q).mean()
        return dict(auc=roc_auc_score(df["up"], score), ic=ric(score, df["fwd_1"]), ic_skip1m=ric(score, df["fwd_1_skip1m"]),
                    acc=((score > 0.5) == (df["up"] == 1)).mean(), top_hit=u.iloc[-1], bot_hit=1 - u.iloc[0],
                    ls_bps=m.iloc[-1] - m.iloc[0])
    P = {k: pd.concat(v) for k, v in pred.items()}
    ml = pd.DataFrame({k: ev_(v) for k, v in P.items()}).T
    print(ml.to_string())
    R["ml"] = json.loads(ml.round(5).reset_index().to_json(orient="records"))
    te = dd.loc[P["现货因子（原 83 个）"].index]
    mon = te["ts"].dt.strftime("%Y-%m")
    mi = pd.DataFrame({k: te.assign(s=P[k]).groupby(mon).apply(lambda g: ric(g["s"], g["fwd_1"]), include_groups=False)
                       for k in ("现货因子（原 83 个）", "现货 + 全部合约因子")})
    print(mi.round(4).T.to_string()); print("加入合约因子后月度 IC 更高的月份:", (mi.iloc[:, 1] > mi.iloc[:, 0]).sum(), "/", len(mi))
    R["monthly"] = {"month": list(mi.index), "base": mi.iloc[:, 0].round(4).tolist(), "full": mi.iloc[:, 1].round(4).tolist()}
    print("\n==== 按把握程度（现货 vs 现货+合约）")
    conf = []
    for name in ("现货因子（原 83 个）", "现货 + 全部合约因子"):
        sc = P[name]; c = (sc - .5).abs(); side = np.sign(sc - .5)
        for lo, hi in [(0, .5), (.5, .8), (.8, .9), (.9, .95), (.95, .99), (.99, 1.0)]:
            mk = (c >= c.quantile(lo)) & (c <= c.quantile(hi)); g = te[mk]
            conf.append(dict(model=name, bucket=f"{int(lo*100)}-{int(hi*100)}%", n=int(mk.sum()),
                             hit=float((np.sign(g["fwd_1"]) == side[mk]).mean()),
                             gross_bps=float((side[mk] * g["fwd_1"]).mean() * 1e4),
                             gross_bps_skip1m=float((side[mk] * g["fwd_1_skip1m"]).mean() * 1e4)))
    print(pd.DataFrame(conf).to_string())
    R["confidence"] = conf
    (OUT / "results_fut.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
