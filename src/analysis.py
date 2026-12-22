"""单因子检验：秩 IC、月度稳定性、十分位分层、样本内外、标签稳健性、衰减。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC, OUT = ROOT / "data" / "proc", ROOT / "out"
SPLIT = pd.Timestamp("2025-07-01", tz="UTC")  # 之前为样本内，之后为样本外
FAMILY = json.loads((PROC / "family.json").read_text())
FACTORS = list(FAMILY)


def ric(x, y):
    ok = x.notna() & y.notna()
    if ok.sum() < 200:
        return np.nan
    return np.corrcoef(x[ok].rank().values, y[ok].rank().values)[0, 1]


def monthly_ic(df, fac, label="fwd_1"):
    return df.groupby("month").apply(lambda g: ric(g[fac], g[label]), include_groups=False)


def decile_stats(x, y):
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    q = pd.qcut(x.rank(method="first"), 10, labels=False)
    m = y.groupby(q).mean() * 1e4
    up = (y > 0).groupby(q).mean()
    return m, up


def analyse(panel, tag):
    rows = []
    for sym, df in panel.groupby("symbol"):
        df = df.copy()
        df["month"] = df["ts"].dt.strftime("%Y-%m")
        is_, oos = df[df.ts < SPLIT], df[df.ts >= SPLIT]
        for fac in FACTORS:
            mic = monthly_ic(df, fac).dropna()
            ic = mic.mean()
            t = ic / mic.std(ddof=1) * np.sqrt(len(mic))
            m, up = decile_stats(df[fac], df["fwd_1"])
            mo, upo = decile_stats(oos[fac], oos["fwd_1"])
            s = np.sign(ic) if ic != 0 else 1
            rows.append(dict(
                symbol=sym, factor=fac, family=FAMILY[fac],
                ic=ic, ic_t=t, pos_months=(np.sign(mic) == s).mean(),
                ic_is=ric(is_[fac], is_["fwd_1"]), ic_oos=ric(oos[fac], oos["fwd_1"]),
                ic_skip1m=ric(df[fac], df["fwd_1_skip1m"]),
                ic_fwd2=ric(df[fac], df["fwd_2"]), ic_fwd3=ric(df[fac], df["fwd_3"]),
                ic_fwd6=ric(df[fac], df["fwd_6"]),
                ic_abs=ric(df[fac], df["fwd_abs_1"]),
                ls_bps=s * (m.iloc[-1] - m.iloc[0]),
                ls_bps_oos=s * (mo.iloc[-1] - mo.iloc[0]),
                hit_top=up.iloc[-1] if s > 0 else 1 - up.iloc[0],
                hit_bot=1 - up.iloc[0] if s > 0 else up.iloc[-1],
                mono=np.corrcoef(np.arange(10), m.values)[0, 1],
            ))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"univariate_{tag}.csv", index=False)
    return res


def main():
    OUT.mkdir(exist_ok=True)
    p0 = pd.read_parquet(PROC / "panel_off0.parquet")
    r0 = analyse(p0, "off0")
    p5 = pd.read_parquet(PROC / "panel_off5.parquet")
    r5 = analyse(p5, "off5")

    # 跨品种、跨切分方式汇总
    piv = r0.pivot(index="factor", columns="symbol")
    summ = pd.DataFrame({
        "family": pd.Series(FAMILY),
        "ic_mean": piv["ic"].mean(1),
        "ic_BTC": piv["ic"]["BTCUSDT"], "ic_ETH": piv["ic"]["ETHUSDT"], "ic_SOL": piv["ic"]["SOLUSDT"],
        "t_min_abs": piv["ic_t"].abs().min(1),
        "t_mean": piv["ic_t"].mean(1),
        "same_sign": (np.sign(piv["ic"]).abs().sum(1) == np.sign(piv["ic"]).sum(1).abs()),
        "ic_is": piv["ic_is"].mean(1), "ic_oos": piv["ic_oos"].mean(1),
        "ic_skip1m": piv["ic_skip1m"].mean(1),
        "ic_off5": r5.groupby("factor")["ic"].mean(),
        "ic_fwd2": piv["ic_fwd2"].mean(1), "ic_fwd6": piv["ic_fwd6"].mean(1),
        "ic_abs": piv["ic_abs"].mean(1),
        "ls_bps": piv["ls_bps"].mean(1), "ls_bps_oos": piv["ls_bps_oos"].mean(1),
        "hit_top": piv["hit_top"].mean(1), "hit_bot": piv["hit_bot"].mean(1),
        "pos_months": piv["pos_months"].mean(1),
    })
    summ = summ.reindex(summ["ic_mean"].abs().sort_values(ascending=False).index)
    summ.to_csv(OUT / "factor_summary.csv")
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.4f}".format)
    print(summ[["family", "ic_mean", "ic_BTC", "ic_ETH", "ic_SOL", "t_min_abs", "ic_is", "ic_oos",
                "ic_skip1m", "ic_off5", "ic_fwd6", "ls_bps", "ls_bps_oos", "hit_top", "pos_months"]].to_string())

    # 基准：无条件上涨概率、收益自相关
    print("\n基准")
    for sym, df in p0.groupby("symbol"):
        r = df["fwd_1"]
        print(sym, "上涨占比 %.4f 持平 %.4f 均值bps %.3f 标准差bps %.1f 自相关(1) %.4f |r|自相关 %.3f" % (
            (r > 0).mean(), (r == 0).mean(), r.mean() * 1e4, r.std() * 1e4,
            df["ret_1"].corr(r), df["ret_1"].abs().corr(r.abs())))


if __name__ == "__main__":
    main()
