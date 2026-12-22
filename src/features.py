"""由 1 分钟 K 线合成 10 分钟 K 线，并构建候选因子。

所有因子只使用第 t 根 10 分钟 K 线收盘时刻（含）之前的信息；
标签是第 t+1 根的对数收益。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "proc"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
BAR = 10

# 因子 -> 家族，供分析与展示使用
FAMILY = {}


def reg(fam, name):
    FAMILY[name] = fam
    return name


def rsum(s, k):
    return s.rolling(k).sum()


def build(sym, offset=0):
    m = pd.read_parquet(PROC / f"{sym}_1m.parquet")
    lc = np.log(m["close"].values)
    r1_flat = np.diff(lc, prepend=np.nan)
    n = (len(m) - offset) // BAR
    sl = slice(offset, offset + n * BAR)
    g = lambda col: m[col].values[sl].reshape(n, BAR)
    o, h, l, c = g("open"), g("high"), g("low"), g("close")
    v, qv, nt, tbq = g("volume"), g("quote_volume"), g("trades"), g("taker_buy_quote")
    r1 = r1_flat[sl].reshape(n, BAR)
    idx = m.index[sl][BAR - 1::BAR] + pd.Timedelta(minutes=1)  # K 线收盘时刻

    d = pd.DataFrame(index=idx)
    d["open"], d["high"], d["low"], d["close"] = o[:, 0], h.max(1), l.min(1), c[:, -1]
    O, H, L, C = d["open"], d["high"], d["low"], d["close"]
    V = pd.Series(v.sum(1), idx)
    QV = pd.Series(qv.sum(1), idx)
    NT = pd.Series(nt.sum(1), idx)
    TB = pd.Series(tbq.sum(1), idx)
    d["quote_volume"] = QV
    logC = np.log(C)
    ret = logC.diff()
    sq = pd.Series(np.nansum(r1 ** 2, 1), idx)  # 棒内已实现方差

    # ---------- 1. 动量 / 反转 ----------
    f = "动量反转"
    d[reg(f, "ret_1")] = ret
    for k in (2, 3, 6, 18, 36, 144, 432):
        d[reg(f, f"ret_{k}")] = logC.diff(k)
    d[reg(f, "tail_1m")] = r1[:, -1]
    d[reg(f, "tail_3m")] = r1[:, -3:].sum(1)
    d[reg(f, "head_5m")] = r1[:, :5].sum(1)
    d[reg(f, "half_diff")] = r1[:, 5:].sum(1) - r1[:, :5].sum(1)
    rv36 = np.sqrt(sq.rolling(36).mean())
    d[reg(f, "ret_1_voladj")] = ret / rv36
    d[reg(f, "ret_6_voladj")] = logC.diff(6) / (rv36 * np.sqrt(6))
    d[reg(f, "ret_accel")] = ret - ret.shift(1)

    # ---------- 2. K 线形态 ----------
    f = "K线形态"
    rng = (H - L).replace(0, np.nan)
    d[reg(f, "body")] = ((C - O) / rng).fillna(0)
    d[reg(f, "upper_shadow")] = ((H - np.maximum(O, C)) / rng).fillna(0)
    d[reg(f, "lower_shadow")] = ((np.minimum(O, C) - L) / rng).fillna(0)
    d[reg(f, "shadow_diff")] = d["upper_shadow"] - d["lower_shadow"]
    d[reg(f, "clv")] = ((2 * C - H - L) / rng).fillna(0)
    abs_sum = pd.Series(np.nansum(np.abs(r1), 1), idx).replace(0, np.nan)
    d[reg(f, "eff_ratio_1")] = (ret / abs_sum).fillna(0)
    d[reg(f, "eff_ratio_6")] = (logC.diff(6) / rsum(abs_sum, 6))
    up_run = pd.Series((r1 > 0).sum(1) - (r1 < 0).sum(1), idx)
    d[reg(f, "up_minus_down_min")] = up_run
    sgn = np.sign(ret)
    streak = sgn.groupby((sgn != sgn.shift()).cumsum()).cumcount() + 1
    d[reg(f, "streak")] = streak * sgn

    # ---------- 3. 波动率 ----------
    f = "波动率"
    d[reg(f, "rv_1")] = np.sqrt(sq)
    d[reg(f, "range_hl")] = np.log(H / L)
    d[reg(f, "rv_6")] = np.sqrt(sq.rolling(6).mean())
    d[reg(f, "rv_36")] = rv36
    d[reg(f, "rv_144")] = np.sqrt(sq.rolling(144).mean())
    d[reg(f, "vol_ratio_1_36")] = d["rv_1"] / rv36
    d[reg(f, "vol_ratio_6_144")] = d["rv_6"] / d["rv_144"]
    dn = pd.Series(np.nansum(np.where(r1 < 0, r1 ** 2, 0), 1), idx)
    d[reg(f, "down_semivar_1")] = (dn / sq.replace(0, np.nan)).fillna(0.5)
    d[reg(f, "down_semivar_6")] = rsum(dn, 6) / rsum(sq, 6)
    cu = pd.Series(np.nansum(r1 ** 3, 1), idx)
    d[reg(f, "skew_60m")] = (rsum(cu, 6) / 60) / (rsum(sq, 6) / 60) ** 1.5
    d[reg(f, "skew_6h")] = (rsum(cu, 36) / 360) / (rsum(sq, 36) / 360) ** 1.5
    prod = r1_flat * np.roll(r1_flat, 1)
    pr = pd.Series(np.nansum(prod[sl].reshape(n, BAR), 1), idx)
    d[reg(f, "autocorr_1m_60m")] = rsum(pr, 6) / rsum(sq, 6)
    d[reg(f, "autocorr_1m_6h")] = rsum(pr, 36) / rsum(sq, 36)

    # ---------- 4. 成交量 ----------
    f = "成交量"
    med144 = QV.rolling(144).median()
    d[reg(f, "rel_vol_144")] = np.log(QV / med144)
    tod = sum(QV.shift(144 * k) for k in range(1, 15)) / 14  # 过去 14 天同一时段均量
    d[reg(f, "rel_vol_tod")] = np.log(QV / tod)
    d[reg(f, "dvol_1")] = np.log(QV / QV.shift(1))
    d[reg(f, "vol_6_144")] = np.log(QV.rolling(6).mean() / QV.rolling(144).mean())
    ats = QV / NT
    d[reg(f, "avg_trade_size")] = np.log(ats / ats.rolling(144).mean())
    d[reg(f, "rel_trades")] = np.log(NT / NT.rolling(144).median())
    amihud = ret.abs() / QV
    d[reg(f, "amihud")] = np.log((amihud.rolling(6).mean() / amihud.rolling(144).mean()))
    d[reg(f, "signed_vol")] = np.sign(ret) * d["rel_vol_144"]
    d[reg(f, "ret_x_relvol")] = ret * (QV / med144)
    last_share = pd.Series(qv[:, -3:].sum(1), idx) / QV
    d[reg(f, "tail_vol_share")] = last_share

    # ---------- 5. 订单流（主动买卖）----------
    f = "订单流"
    d[reg(f, "imb_1")] = 2 * TB / QV - 1
    for k in (3, 6, 36, 144):
        d[reg(f, f"imb_{k}")] = 2 * rsum(TB, k) / rsum(QV, k) - 1
    d[reg(f, "imb_tail_3m")] = 2 * tbq[:, -3:].sum(1) / np.where(qv[:, -3:].sum(1) == 0, np.nan, qv[:, -3:].sum(1)) - 1
    d[reg(f, "imb_chg")] = d["imb_1"] - d["imb_6"]
    d[reg(f, "net_flow_z")] = (2 * TB - QV) / QV.rolling(144).mean()
    # 订单流-价格背离：同样的净买入，价格涨得比历史关系少 → 被动卖盘吸收
    cov = (d["net_flow_z"] * ret).rolling(432).mean()
    var = (d["net_flow_z"] ** 2).rolling(432).mean()
    d[reg(f, "flow_resid_ret")] = ret - (cov / var).shift(1) * d["net_flow_z"]
    vwap1 = QV / V
    d[reg(f, "vwap_dev_1")] = np.log(C / vwap1)
    for k in (6, 36, 144):
        d[reg(f, f"vwap_dev_{k}")] = np.log(C / (rsum(QV, k) / rsum(V, k)))

    # ---------- 6. 经典技术指标 ----------
    f = "技术指标"
    up, dw = ret.clip(lower=0), (-ret).clip(lower=0)
    for k in (6, 14):
        rs = up.ewm(alpha=1 / k, adjust=False).mean() / dw.ewm(alpha=1 / k, adjust=False).mean()
        d[reg(f, f"rsi_{k}")] = 100 - 100 / (1 + rs)
    for k in (12, 36, 144):
        d[reg(f, f"ema_dev_{k}")] = np.log(C / C.ewm(span=k, adjust=False).mean())
    d[reg(f, "boll_z_20")] = (C - C.rolling(20).mean()) / C.rolling(20).std()
    macd = C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()
    d[reg(f, "macd_hist")] = (macd - macd.ewm(span=9, adjust=False).mean()) / C
    for k in (14, 36, 144):
        hh, ll = H.rolling(k).max(), L.rolling(k).min()
        d[reg(f, f"donchian_{k}")] = (C - ll) / (hh - ll).replace(0, np.nan)
    d[reg(f, "dist_high_144")] = np.log(C / H.rolling(144).max())
    d[reg(f, "dist_low_144")] = np.log(C / L.rolling(144).min())
    d[reg(f, "new_high_36")] = (H >= H.rolling(36).max()).astype(float) - (L <= L.rolling(36).min()).astype(float)

    # ---------- 标签 ----------
    d["fwd_1"] = ret.shift(-1)
    for k in (2, 3, 6):
        d[f"fwd_{k}"] = logC.shift(-k) - logC
    # 稳健性标签：跳过收盘后的第 1 分钟再进场（排除买卖价跳动 / 延迟）
    lc0 = pd.Series(np.log(c[:, 0]), idx)  # 每根棒第 1 分钟的收盘价
    d["fwd_1_skip1m"] = lc0.shift(-2) - lc0.shift(-1)
    d["fwd_abs_1"] = d["fwd_1"].abs()
    d["symbol"] = sym
    return d


def cross(parts):
    """跨品种因子，原地写入 parts（回测与实时共用）。"""
    f = "跨品种"
    mkt = sum(parts[s]["ret_1"] for s in SYMBOLS) / len(SYMBOLS)
    for s in SYMBOLS:
        d = parts[s]
        others = [x for x in SYMBOLS if x != s]
        lead = "BTCUSDT" if s != "BTCUSDT" else "ETHUSDT"
        p = parts[lead]
        d[reg(f, "lead_ret_1")] = p["ret_1"]
        d[reg(f, "lead_tail_3m")] = p["tail_3m"]
        d[reg(f, "lead_imb_1")] = p["imb_1"]
        d[reg(f, "rel_ret_1")] = d["ret_1"] - p["ret_1"]
        d[reg(f, "rel_ret_6")] = d["ret_6"] - p["ret_6"]
        d[reg(f, "rel_ret_36")] = d["ret_36"] - p["ret_36"]
        d[reg(f, "others_ret_1")] = sum(parts[x]["ret_1"] for x in others) / 2
        d[reg(f, "mkt_ret_1")] = mkt
        d[reg(f, "corr_lead_36")] = d["ret_1"].rolling(36).corr(p["ret_1"])
        d[reg(f, "others_imb_1")] = sum(parts[x]["imb_1"] for x in others) / 2
    return parts


def main(offset=0):
    parts = cross({s: build(s, offset) for s in SYMBOLS})
    panel = pd.concat(parts.values())
    panel.index.name = "ts"
    panel = panel.reset_index()
    # 丢掉预热期与无标签的尾部
    panel = panel[panel["ts"] >= "2024-01-10"].dropna(subset=["fwd_6", "fwd_1_skip1m"])
    panel["hour"] = panel["ts"].dt.hour
    panel["dow"] = panel["ts"].dt.dayofweek
    panel["slot"] = panel["ts"].dt.hour * 6 + panel["ts"].dt.minute // 10
    panel.to_parquet(PROC / f"panel_off{offset}.parquet")
    pd.Series(FAMILY).to_json(PROC / "family.json", force_ascii=False)
    print(offset, panel.shape, len(FAMILY), "个因子")
    print(panel[list(FAMILY)].isna().mean().sort_values().tail(5))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
