"""深入分析：分层曲线、非线性、条件 IC、时段效应、因子冗余、多因子滚动样本外。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PROC, OUT = ROOT / "data" / "proc", ROOT / "out"
FAMILY = json.loads((PROC / "family.json").read_text())
FACTORS = list(FAMILY)
R = {}  # 汇总到 results.json


def ric(x, y):
    ok = x.notna() & y.notna()
    return np.corrcoef(x[ok].rank().values, y[ok].rank().values)[0, 1]


def section(t):
    print("\n" + "=" * 8, t)


p = pd.read_parquet(PROC / "panel_off0.parquet")
p["month"] = p["ts"].dt.strftime("%Y-%m")
p["up"] = (p["fwd_1"] > 0).astype(int)
pd.set_option("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.4f}".format)

# ---------- 1. 十分位分层曲线 ----------
section("十分位分层（三品种平均）：下一根均值bps / 上涨概率")
TOP = ["rsi_6", "ret_1", "ret_6", "vwap_dev_6", "imb_1", "down_semivar_6", "streak", "lead_ret_1"]
dec = {}
for fac in TOP:
    rows = []
    for sym, d in p.groupby("symbol"):
        q = pd.qcut(d[fac].rank(method="first"), 10, labels=False)
        rows.append(pd.DataFrame({"mean_bps": d["fwd_1"].groupby(q).mean() * 1e4,
                                  "p_up": d["up"].groupby(q).mean(),
                                  "mean_bps_6": d["fwd_6"].groupby(q).mean() * 1e4}))
    a = sum(rows) / len(rows)
    dec[fac] = a.round(4).to_dict("list")
    print(fac, "bps:", a["mean_bps"].round(2).tolist(), "\n     p_up:", a["p_up"].round(3).tolist())
R["deciles"] = dec

# ---------- 2. 非线性：上一根涨跌幅大小 vs 下一根 ----------
section("上一根收益（按波动率标准化）分 20 档 → 下一根")
rows = []
for sym, d in p.groupby("symbol"):
    q = pd.qcut(d["ret_1_voladj"].rank(method="first"), 20, labels=False)
    rows.append(pd.DataFrame({"x": d["ret_1_voladj"].groupby(q).mean(),
                              "mean_bps": d["fwd_1"].groupby(q).mean() * 1e4,
                              "p_up": d["up"].groupby(q).mean()}))
a = sum(rows) / 3
print(a.round(3).to_string())
R["nonlinear_ret1"] = a.round(4).to_dict("list")

# ---------- 3. 条件 IC ----------
section("条件 IC（三品种平均）")
COND_F = ["rsi_6", "ret_1", "imb_1", "vwap_dev_6", "lead_ret_1"]
cond = {}


def cond_ic(name, keyfun, labels=None):
    out = {}
    for sym, d in p.groupby("symbol"):
        k = keyfun(d)
        for kv, g in d.groupby(k):
            for fac in COND_F:
                out.setdefault((kv, fac), []).append(ric(g[fac], g["fwd_1"]))
    t = pd.Series({k: np.mean(v) for k, v in out.items()}).unstack()
    print(name); print(t.to_string())
    cond[name] = {str(k): v for k, v in t.round(4).to_dict("index").items()}


cond_ic("波动率分位(rv_144, 低→高)", lambda d: pd.qcut(d["rv_144"], 5, labels=False))
cond_ic("相对成交量分位(低→高)", lambda d: pd.qcut(d["rel_vol_144"], 5, labels=False))
cond_ic("UTC 时段(每 4 小时)", lambda d: d["hour"] // 4 * 4)
cond_ic("周末", lambda d: (d["dow"] >= 5).astype(int))
cond_ic("半年度", lambda d: d["ts"].dt.year.astype(str) + "H" + ((d["ts"].dt.month > 6) + 1).astype(str))
R["conditional_ic"] = cond

# ---------- 4. 时段效应 ----------
section("按 UTC 小时：下一根收益均值(bps) 与 t 值、|收益| 均值")
h = p.groupby(["symbol", "hour"])["fwd_1"].agg(["mean", "std", "count"])
h["t"] = h["mean"] / h["std"] * np.sqrt(h["count"])
hh = pd.DataFrame({"mean_bps": h["mean"].unstack(0).mean(1) * 1e4, "t_avg": h["t"].unstack(0).mean(1),
                   "abs_bps": p.groupby("hour")["fwd_abs_1"].mean() * 1e4})
print(hh.round(3).to_string())
R["hourly"] = hh.round(4).to_dict("list")
# 时段效应样本外是否保持：样本内小时均值 vs 样本外小时均值
sp = pd.Timestamp("2025-07-01", tz="UTC")
a = p[p.ts < sp].groupby("hour")["fwd_1"].mean(); b = p[p.ts >= sp].groupby("hour")["fwd_1"].mean()
R["hourly_is_oos_corr"] = float(np.corrcoef(a, b)[0, 1])
print("小时均值 样本内 vs 样本外 相关:", R["hourly_is_oos_corr"])
s = p.groupby(["symbol", "slot"])["fwd_1"].agg(["mean", "std", "count"])
s["t"] = s["mean"] / s["std"] * np.sqrt(s["count"])
print("144 个时段里 |t|>2 的个数(各品种):", (s["t"].abs() > 2).groupby("symbol").sum().to_dict(), "（纯随机期望约 6.5）")

# ---------- 5. 因子冗余：相关矩阵 + 控制反转后的增量 IC ----------
section("控制 rsi_6 + ret_1 后的增量 IC（对残差标签）")
inc = {}
for sym, d in p.groupby("symbol"):
    d = d.dropna(subset=FACTORS)
    X = np.column_stack([d["rsi_6"].rank(), d["ret_1"].rank(), np.ones(len(d))])
    y = d["fwd_1"].rank().values
    resid_y = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    for fac in FACTORS:
        f = d[fac].rank().values
        rf = f - X @ np.linalg.lstsq(X, f, rcond=None)[0]
        inc.setdefault(fac, []).append(np.corrcoef(rf, resid_y)[0, 1] if rf.std() > 1e-9 else 0)
inc = pd.DataFrame(inc, index=["BTC", "ETH", "SOL"]).T
inc["mean"] = inc.mean(1)
inc["family"] = pd.Series(FAMILY)
inc = inc.reindex(inc["mean"].abs().sort_values(ascending=False).index)
print(inc.head(20).to_string())
inc.to_csv(OUT / "incremental_ic.csv")
R["incremental_ic"] = inc.head(15).round(4).reset_index().to_dict("records")
corr_top = p[["rsi_6", "ema_dev_12", "vwap_dev_6", "ret_1", "ret_6", "imb_1", "imb_6", "down_semivar_6",
              "streak", "lead_ret_1", "skew_60m", "body"]].corr(method="spearman")
print(corr_top.round(2).to_string())
R["corr_top"] = {"names": list(corr_top.index), "matrix": corr_top.round(3).values.tolist()}

# ---------- 6. 多因子滚动样本外 ----------
section("多因子滚动样本外（扩展窗口，按季度重训，测试 2025-01 起）")
d = p.dropna(subset=FACTORS).sort_values("ts").reset_index(drop=True)
feats = FACTORS + ["hour", "dow"]
quarters = pd.period_range("2025Q1", "2026Q4", freq="Q")
qcol = d["ts"].dt.tz_localize(None).dt.to_period("Q")


def zrank(df, cols):  # 截面无意义，按品种在训练集分位数上做标准化由模型自身处理；此处仅裁剪
    return df[cols].clip(df[cols].quantile(0.001), df[cols].quantile(0.999), axis=1)


preds = []
fam_sets = {"全部": feats}
for fam in sorted(set(FAMILY.values())):
    fam_sets["仅" + fam] = [f for f in FACTORS if FAMILY[f] == fam]
    fam_sets["去掉" + fam] = [f for f in feats if FAMILY.get(f) != fam]
fam_sets["仅时间"] = ["hour", "dow", "slot"]
abl = {k: [] for k in fam_sets}
for q in quarters:
    tr, te = d[qcol < q], d[qcol == q]
    if len(te) == 0:
        continue
    ytr = tr["up"].values
    mu, sd = tr[FACTORS].mean(), tr[FACTORS].std()
    Ztr = ((tr[FACTORS] - mu) / sd).clip(-5, 5); Zte = ((te[FACTORS] - mu) / sd).clip(-5, 5)
    lr = LogisticRegression(C=0.01, max_iter=300).fit(Ztr, ytr)
    out = te[["ts", "symbol", "fwd_1", "up", "fwd_1_skip1m", "rsi_6"]].copy()
    out["lr"] = lr.predict_proba(Zte)[:, 1]
    for name, cols in fam_sets.items():
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                            min_samples_leaf=500, l2_regularization=1.0,
                                            random_state=0).fit(tr[cols], ytr)
        pr = gb.predict_proba(te[cols])[:, 1]
        if name == "全部":
            out["gb"] = pr
        abl[name].append(pd.Series(pr, index=te.index))
    preds.append(out)
    print(q, len(tr), len(te), "AUC lr %.4f gb %.4f" % (roc_auc_score(out["up"], out["lr"]), roc_auc_score(out["up"], out["gb"])))
pr = pd.concat(preds)
pr.to_parquet(OUT / "oos_preds.parquet")


def evaluate(score, df):
    q = pd.qcut(score.rank(method="first"), 10, labels=False)
    m = df["fwd_1"].groupby(q).mean() * 1e4
    u = df["up"].groupby(q).mean()
    return dict(auc=roc_auc_score(df["up"], score), ic=ric(score, df["fwd_1"]),
                ic_skip1m=ric(score, df["fwd_1_skip1m"]),
                acc=((score > score.median()) == (df["up"] == 1)).mean(),
                top_hit=u.iloc[-1], bot_hit=1 - u.iloc[0], top_bps=m.iloc[-1], bot_bps=m.iloc[0],
                ls_bps=m.iloc[-1] - m.iloc[0])


ml = {"逻辑回归(全部因子)": evaluate(pr["lr"], pr), "梯度提升(全部因子)": evaluate(pr["gb"], pr),
      "单因子 rsi_6(取负)": evaluate(-pr["rsi_6"], pr)}
for sym, g in pr.groupby("symbol"):
    ml["梯度提升 " + sym] = evaluate(g["gb"], g)
print(pd.DataFrame(ml).T.to_string())
R["ml"] = {k: {a: float(b) for a, b in v.items()} for k, v in ml.items()}
ab = {k: evaluate(pd.concat(v), d.loc[pd.concat(v).index]) for k, v in abl.items()}
ab = pd.DataFrame(ab).T[["auc", "ic", "top_hit", "bot_hit", "ls_bps"]]
print(ab.to_string())
R["ablation"] = ab.round(5).reset_index().to_dict("records")

# 置信度越高越准？按预测概率的极端程度看命中率与收益
section("梯度提升：按预测极端程度（样本外）")
conf = (pr["gb"] - 0.5).abs()
side = np.sign(pr["gb"] - 0.5)
rows = []
for lo, hi in [(0, .5), (.5, .8), (.8, .9), (.9, .95), (.95, .99), (.99, 1.0)]:
    a, b = conf.quantile(lo), conf.quantile(hi)
    msk = (conf >= a) & (conf <= b)
    g = pr[msk]
    pnl = side[msk] * g["fwd_1"] * 1e4
    rows.append(dict(bucket=f"{int(lo*100)}-{int(hi*100)}%", n=int(msk.sum()),
                     hit=float((np.sign(g["fwd_1"]) == side[msk]).mean()),
                     gross_bps=float(pnl.mean()), gross_bps_skip1m=float((side[msk] * g["fwd_1_skip1m"] * 1e4).mean())))
print(pd.DataFrame(rows).to_string())
R["confidence"] = rows
mic = pr.assign(m=pr["ts"].dt.strftime("%Y-%m")).groupby("m").apply(lambda g: ric(g["gb"], g["fwd_1"]), include_groups=False)
R["ml_monthly_ic"] = {"month": list(mic.index), "ic": mic.round(4).tolist()}
print("月度 IC:", mic.round(3).tolist())

# ---------- 7. 方向 vs 幅度 ----------
section("对比：预测幅度(|收益|)有多容易")
va = {f: float(np.mean([ric(g[f], g["fwd_abs_1"]) for _, g in p.groupby("symbol")])) for f in
      ["rv_1", "rv_6", "rv_36", "range_hl", "rel_vol_144", "rel_trades"]}
print(va)
R["abs_ic"] = va

(OUT / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float))
