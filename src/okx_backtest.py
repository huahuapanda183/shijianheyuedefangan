"""OKX 永续合约：复算价格类因子 → 反转规则 / 机器学习信号 → 带手续费回测。

撮合假设（都写进结果里）：
  close   收盘瞬间按收盘价成交（最乐观，忽略延迟与价差）
  delay1  信号后等 1 分钟，按下一分钟收盘价成交
  maker   在收盘价挂限价单，下一根 K 线内价格“穿过”挂单价才算成交（不考虑排队，仍偏乐观）
手续费按 OKX 永续普通用户档：吃单 0.05%、挂单 0.02%（每边）。未计资金费与滑点。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
PROC, OUT = ROOT / "data" / "proc", ROOT / "out"
INSTS = ["BTC-USDT-SWAP"]
TAKER, MAKER = 5.0, 2.0  # 基点 / 每边
SPLIT = pd.Timestamp("2025-07-01", tz="UTC")
BARS_PER_YEAR = 144 * 365
pd.set_option("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.3f}".format)


def ric(x, y):
    ok = x.notna() & y.notna()
    return np.corrcoef(x[ok].rank().values, y[ok].rank().values)[0, 1]


def bars(inst):
    m = pd.read_parquet(PROC / f"okx_{inst}_1m.parquet")
    full = pd.date_range(m.index[0], m.index[-1], freq="1min")
    miss = len(full) - len(m)
    m = m.reindex(full)
    m["close"] = m["close"].ffill()
    for c in ("open", "high", "low"):
        m[c] = m[c].fillna(m["close"])
    m[["vol_ccy", "vol_quote"]] = m[["vol_ccy", "vol_quote"]].fillna(0)
    n = len(m) // 10
    g = lambda c: m[c].values[: n * 10].reshape(n, 10)
    o, h, l, c, vc, vq = g("open"), g("high"), g("low"), g("close"), g("vol_ccy"), g("vol_quote")
    idx = m.index[9:n * 10:10] + pd.Timedelta(minutes=1)
    lc = np.log(m["close"].values[: n * 10])
    r1 = np.diff(lc, prepend=np.nan).reshape(n, 10)
    d = pd.DataFrame(index=idx)
    d["open"], d["high"], d["low"], d["close"] = o[:, 0], h.max(1), l.min(1), c[:, -1]
    d["c1"] = c[:, 0]  # 本根第 1 分钟的收盘价（供延迟 1 分钟成交用）
    O, H, L, C = d["open"], d["high"], d["low"], d["close"]
    V, QV = pd.Series(vc.sum(1), idx), pd.Series(vq.sum(1), idx)
    logC = np.log(C); ret = logC.diff()
    sq = pd.Series(np.nansum(r1 ** 2, 1), idx)
    F = {}
    F["ret_1"] = ret
    for k in (2, 3, 6, 18, 36, 144):
        F[f"ret_{k}"] = logC.diff(k)
    F["tail_1m"] = pd.Series(r1[:, -1], idx); F["tail_3m"] = pd.Series(r1[:, -3:].sum(1), idx)
    rv36 = np.sqrt(sq.rolling(36).mean())
    F["ret_1_voladj"] = ret / rv36
    rng = (H - L).replace(0, np.nan)
    F["body"] = ((C - O) / rng).fillna(0); F["clv"] = ((2 * C - H - L) / rng).fillna(0)
    F["upper_shadow"] = ((H - np.maximum(O, C)) / rng).fillna(0); F["lower_shadow"] = ((np.minimum(O, C) - L) / rng).fillna(0)
    ab = pd.Series(np.nansum(np.abs(r1), 1), idx).replace(0, np.nan)
    F["eff_ratio_6"] = logC.diff(6) / ab.rolling(6).sum()
    sg = np.sign(ret); F["streak"] = (sg.groupby((sg != sg.shift()).cumsum()).cumcount() + 1) * sg
    F["rv_1"] = np.sqrt(sq); F["rv_6"] = np.sqrt(sq.rolling(6).mean()); F["rv_36"] = rv36; F["rv_144"] = np.sqrt(sq.rolling(144).mean())
    dn = pd.Series(np.nansum(np.where(r1 < 0, r1 ** 2, 0), 1), idx)
    F["down_semivar_6"] = dn.rolling(6).sum() / sq.rolling(6).sum()
    med = QV.rolling(144).median().replace(0, np.nan)
    F["rel_vol_144"] = np.log((QV / med).replace(0, np.nan)); F["ret_x_relvol"] = ret * (QV / med)
    for k in (1, 6, 36):
        F[f"vwap_dev_{k}"] = np.log(C / (QV.rolling(k).sum() / V.rolling(k).sum()))
    up, dw = ret.clip(lower=0), (-ret).clip(lower=0)
    for k in (6, 14):
        F[f"rsi_{k}"] = 100 - 100 / (1 + up.ewm(alpha=1 / k, adjust=False).mean() / dw.ewm(alpha=1 / k, adjust=False).mean())
    for k in (12, 36, 144):
        F[f"ema_dev_{k}"] = np.log(C / C.ewm(span=k, adjust=False).mean())
    F["boll_z_20"] = (C - C.rolling(20).mean()) / C.rolling(20).std()
    for k in (14, 36, 144):
        hh, ll = H.rolling(k).max(), L.rolling(k).min()
        F[f"donchian_{k}"] = (C - ll) / (hh - ll).replace(0, np.nan)
    F["hour"] = pd.Series(idx.hour, idx); F["dow"] = pd.Series(idx.dayofweek, idx)
    d = pd.concat([d, pd.DataFrame(F)], axis=1)
    d["fwd_1"] = ret.shift(-1)
    return d, list(F), miss


def positions(sig, lo, hi, mid, mode):
    """sig 低于 lo 做多、高于 hi 做空。mode: 1bar / 6bar / tomid（回到中位才平仓）"""
    n = len(sig); pos = np.zeros(n)
    if mode == "1bar":
        pos[sig < lo] = 1; pos[sig > hi] = -1
        return pos
    cur, left = 0, 0
    for i in range(n):
        s = sig[i]
        if np.isnan(s) or np.isnan(lo[i]):
            cur = 0
        elif s < lo[i]:
            cur, left = 1, 6
        elif s > hi[i]:
            cur, left = -1, 6
        elif mode == "tomid":
            if (cur == 1 and s >= mid[i]) or (cur == -1 and s <= mid[i]):
                cur = 0
        else:
            left -= 1
            if left <= 0:
                cur = 0
        pos[i] = cur
    return pos


def run(d, pos, fill, fee):
    """返回逐根净收益（对数收益近似）与换手。"""
    px = np.log(d["close"].values) if fill == "close" else np.log(d["c1"].shift(-1).values)
    r = np.zeros(len(d)); r[:-1] = np.diff(px)
    gross = pos * np.nan_to_num(r)
    turn = np.abs(np.diff(pos, prepend=0))
    return gross, turn, gross - turn * fee / 1e4


def stats(idx, gross, turn, net, mask=None):
    if mask is not None:
        gross, turn, net, idx = gross[mask], turn[mask], net[mask], idx[mask]
    trades = turn.sum() / 2
    daily = pd.Series(net, idx).resample("1D").sum()
    eq = daily.cumsum()
    yrs = len(net) / BARS_PER_YEAR
    return dict(trades=float(trades), exposure=float((gross != 0).mean()),
                gross_bps_per_trade=float(gross.sum() / trades * 1e4) if trades else 0.0,
                net_bps_per_trade=float(net.sum() / trades * 1e4) if trades else 0.0,
                gross_ann=float(gross.sum() / yrs), net_ann=float(net.sum() / yrs),
                sharpe=float(daily.mean() / daily.std() * np.sqrt(365)) if daily.std() > 0 else 0.0,
                maxdd=float((eq - eq.cummax()).min()))


def main():
    R = {"fees": {"taker_bps": TAKER, "maker_bps": MAKER}}
    data = {}
    for inst in INSTS:
        d, feats, miss = bars(inst)
        data[inst] = d
        print(inst, len(d), d.index[0], d.index[-1], "缺失分钟", miss)
    
    # ---------- 1. 信号在 OKX 上是否成立 ----------
    print("\n==== OKX 上的秩 IC（对下一根）")
    binance = pd.read_csv(OUT / "factor_summary.csv", index_col=0)["ic_mean"]
    rep = {}
    for f in ["rsi_6", "ema_dev_12", "vwap_dev_6", "donchian_14", "boll_z_20", "ret_1", "ret_6", "streak", "down_semivar_6",
              "rel_vol_144", "rv_36"]:
        ics = [ric(d[f], d["fwd_1"]) for d in data.values()]
        ioos = [ric(d[f][d.index >= SPLIT], d["fwd_1"][d.index >= SPLIT]) for d in data.values()]
        rep[f] = dict(okx=float(np.mean(ics)), okx_oos=float(np.mean(ioos)), binance=float(binance.get(f, np.nan)),
                      btc=float(ics[0]))
    print(pd.DataFrame(rep).T.to_string())
    R["ic_replication"] = rep

    # ---------- 2. 机器学习信号（OKX 自身数据滚动训练）----------
    print("\n==== 滚动训练梯度提升（OKX 价格类因子，按季度重训，2025Q1 起）")
    pan = pd.concat([d.assign(inst=i) for i, d in data.items()]).reset_index(names="ts")
    pan = pan[pan.ts >= "2024-01-10"].dropna(subset=feats + ["fwd_1"]).sort_values("ts").reset_index(drop=True)
    pan["up"] = (pan["fwd_1"] > 0).astype(int)
    qc = pan["ts"].dt.tz_localize(None).dt.to_period("Q")
    pr = []
    for q in pd.period_range("2025Q1", "2026Q4", freq="Q"):
        tr, te = pan[qc < q], pan[qc == q]
        if not len(te):
            continue
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500,
                                            l2_regularization=1.0, random_state=0).fit(tr[feats], tr["up"])
        pr.append(pd.Series(gb.predict_proba(te[feats])[:, 1], index=te.index))
    pan["p"] = pd.concat(pr)
    oo = pan.dropna(subset=["p"])
    R["ml_okx"] = dict(ic=float(ric(oo["p"], oo["fwd_1"])), acc=float(((oo["p"] > .5) == (oo["up"] == 1)).mean()), n=int(len(oo)))
    print(R["ml_okx"])
    for inst in INSTS:
        s = pan[pan.inst == inst].set_index("ts")["p"]
        data[inst]["ml"] = -(s.reindex(data[inst].index) - 0.5)  # 取负：数值高 = 看跌，与 rsi 同向

    # ---------- 3. 回测 ----------
    print("\n==== 回测（仅 BTC；阈值取过去 30 天滚动分位，不用未来数据）")
    rows, curves = [], {}
    ML_START = pd.Timestamp("2025-01-01", tz="UTC")
    for signame in ("rsi_6", "ml"):
        for qt in (0.10, 0.05, 0.01):
            for mode in ("1bar", "6bar", "tomid"):
                for fill in ("close", "delay1"):
                    per = []
                    for inst, d in data.items():
                        s = d[signame]
                        roll = s.rolling(4320, min_periods=2000)
                        lo, hi, mid = roll.quantile(qt).shift(1).values, roll.quantile(1 - qt).shift(1).values, roll.median().shift(1).values
                        sv = s.values.copy()
                        if mode == "1bar":
                            ok = ~np.isnan(sv) & ~np.isnan(lo)
                            pos = np.zeros(len(sv)); pos[ok & (sv < lo)] = 1; pos[ok & (sv > hi)] = -1
                        else:
                            pos = positions(sv, lo, hi, mid, mode)
                        per.append((d.index, pos) + run(d, pos, fill, 0.0))
                    idx = per[0][0]
                    L = min(len(p[1]) for p in per)
                    gross = sum(p[2][:L] for p in per) / len(per); turn = sum(p[3][:L] for p in per) / len(per); idx = idx[:L]
                    start = ML_START if signame == "ml" else pd.Timestamp("2024-02-15", tz="UTC")
                    for fee, fname in ((0.0, "零费用"), (MAKER, "挂单费 0.02%"), (TAKER, "吃单费 0.05%")):
                        net = gross - turn * fee / 1e4
                        for pname, mask in (("全样本", idx >= start), ("样本外(2025-07起)", idx >= SPLIT)):
                            st = stats(idx, gross, turn, net, mask)
                            st["trades"] *= len(per)
                            rows.append(dict(signal=signame, q=qt, exit=mode, fill=fill, fee=fname, period=pname, **st))
                        if (qt, mode, fill) in ((0.05, "1bar", "close"), (0.05, "tomid", "close"), (0.01, "tomid", "close")):
                            m = idx >= start
                            dly = pd.Series(net[m], idx[m]).resample("1D").sum().cumsum()
                            curves[f"{signame}|{qt}|{mode}|{fname}"] = {"date": [x.strftime("%Y-%m-%d") for x in dly.index],
                                                                         "eq": (dly * 100).round(2).tolist()}
    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "okx_backtest.csv", index=False)
    show = bt[(bt.period == "全样本") & (bt.fill == "close")].pivot_table(
        index=["signal", "q", "exit"], columns="fee", values=["net_bps_per_trade", "net_ann", "sharpe"])
    print(show.to_string())
    print("\n延迟 1 分钟成交，零费用 / 吃单费：")
    print(bt[(bt.period == "全样本") & (bt.fill == "delay1") & (bt.fee != "挂单费 0.02%")].pivot_table(
        index=["signal", "q", "exit"], columns="fee", values=["net_bps_per_trade", "sharpe"]).to_string())
    print("\n每个配置的交易次数与毛收益：")
    print(bt[(bt.period == "全样本") & (bt.fill == "close") & (bt.fee == "零费用")][
        ["signal", "q", "exit", "trades", "exposure", "gross_bps_per_trade", "gross_ann", "sharpe", "maxdd"]].to_string())
    R["backtest"] = json.loads(bt.round(4).to_json(orient="records"))
    R["curves"] = curves

    # ---------- 4. 挂单成交近似 ----------
    print("\n==== 挂单近似：信号出现时在收盘价挂单，下一根内价格穿过才成交，持有到该根收盘")
    mk = []
    for signame in ("rsi_6", "ml"):
        for qt in (0.10, 0.05, 0.01):
            acc = []
            for inst, d in data.items():
                s = d[signame]; roll = s.rolling(4320, min_periods=2000)
                lo, hi = roll.quantile(qt).shift(1), roll.quantile(1 - qt).shift(1)
                nl, nh, nc = d["low"].shift(-1), d["high"].shift(-1), d["close"].shift(-1)
                lg = (s < lo); sh = (s > hi)
                fl = lg & (nl < d["close"]); fs = sh & (nh > d["close"])
                pnl = pd.concat([np.log(nc / d["close"])[fl], -np.log(nc / d["close"])[fs]]) * 1e4
                unf = pd.concat([np.log(nc / d["close"])[lg & ~fl], -np.log(nc / d["close"])[sh & ~fs]]) * 1e4
                acc.append((int(lg.sum() + sh.sum()), pnl, unf))
            n = sum(a[0] for a in acc); pnl = pd.concat([a[1] for a in acc]); unf = pd.concat([a[2] for a in acc])
            mk.append(dict(signal=signame, q=qt, signals=n, fill_rate=len(pnl) / n, gross_bps_filled=pnl.mean(),
                           missed_bps_unfilled=unf.mean(), hit_filled=(pnl > 0).mean(),
                           net_maker_in_taker_out=pnl.mean() - MAKER - TAKER, net_maker_both=pnl.mean() - 2 * MAKER))
    mk = pd.DataFrame(mk); print(mk.to_string())
    R["maker"] = json.loads(mk.round(4).to_json(orient="records"))
    (OUT / "results_okx.json").write_text(json.dumps(R, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
