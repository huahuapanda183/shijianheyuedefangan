"""实时取数 + 特征计算 + 预测。特征函数与回测完全共用（features.build / features.cross / fut.build）。

缓存放在 data/live/，文件格式与 data/proc/ 相同；首次运行用历史文件的尾部做种子，再用接口补到当前。
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd

import features
import fut

ROOT = Path(__file__).resolve().parent.parent
PROC, LIVE, MODEL = ROOT / "data" / "proc", ROOT / "data" / "live", ROOT / "model"
SPOT, FAPI = "https://api.binance.com", "https://fapi.binance.com"
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
KEEP_DAYS = 50           # 参与计算的历史长度（最长的回看窗口是 30 天资金费率和 14 天同时段均量）
SEED_FROM = "2026-10-10"
PAYOUT, BE = 0.80, 1 / 1.8
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
         "taker_buy_base", "taker_buy_quote", "ignore"]


def get(url, tries=4):
    err = None
    for i in range(tries):
        try:
            return json.loads(urlopen(Request(url, headers={"User-Agent": "python-research-client"}), timeout=10).read())
        except Exception as e:  # noqa
            err = e
            time.sleep(0.4 * (i + 1))
    raise RuntimeError(f"{url.split('?')[0]} {err}")


def server_ms():
    return get(FAPI + "/fapi/v1/time")["serverTime"]


def klines(base, path, sym, start_ms, limit):
    """从 start_ms 起翻页取 1 分钟 K 线，只保留已收盘的。"""
    rows, now = [], server_ms()
    while True:
        d = get(f"{base}{path}?symbol={sym}&interval=1m&startTime={start_ms}&limit={limit}")
        if not d:
            break
        rows += d
        start_ms = d[-1][0] + 60000
        if len(d) < limit:
            break
    df = pd.DataFrame(rows, columns=KCOLS).astype(float)
    df = df[df["open_time"] + 60000 <= now]
    df.index = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df.index.name = "ts"
    return df


def metric(path, start_ms):
    rows, end = [], None
    # 该接口只支持按 endTime 向前翻页，最多回看 30 天
    while True:
        u = f"{FAPI}/futures/data/{path}?symbol=BTCUSDT&period=5m&limit=500" + (f"&endTime={end}" if end else "")
        d = get(u)
        if not d:
            break
        rows = d + rows
        if d[0]["timestamp"] <= start_ms or len(d) < 500:
            break
        end = d[0]["timestamp"] - 1
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms", utc=True)
    return df[~df.index.duplicated()].sort_index()


SERIES = {  # 缓存文件名 -> (取数函数, 保留的列)
    **{f"{s}_1m": (lambda st, s=s: klines(SPOT, "/api/v3/klines", s, st, 1000),
                   ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]) for s in SYMS},
    "BTCUSDT_perp_1m": (lambda st: klines(FAPI, "/fapi/v1/klines", "BTCUSDT", st, 1500), ["close", "quote_volume", "trades", "taker_buy_quote"]),
    "BTCUSDT_premium_1m": (lambda st: klines(FAPI, "/fapi/v1/premiumIndexKlines", "BTCUSDT", st, 1500), ["open", "high", "low", "close"]),
    "BTCUSDT_markPriceKlines_1m": (lambda st: klines(FAPI, "/fapi/v1/markPriceKlines", "BTCUSDT", st, 1500), ["close"]),
}


def _load(name):
    f = LIVE / f"{name}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d = pd.read_parquet(PROC / f"{name}.parquet")
    return d[d.index >= SEED_FROM]


def _upd_kline(name):
    fn, cols = SERIES[name]
    old = _load(name)[cols]
    start = int(old.index[-1].timestamp() * 1000) - 3 * 60000
    new = fn(start)[cols]
    d = pd.concat([old[old.index < new.index[0]], new]) if len(new) else old
    d = d[d.index >= d.index[-1] - pd.Timedelta(days=KEEP_DAYS + 5)]
    d.to_parquet(LIVE / f"{name}.parquet")
    return name, d.index[-1]


def _upd_funding():
    old = _load("BTCUSDT_funding")
    d = get(f"{FAPI}/fapi/v1/fundingRate?symbol=BTCUSDT&limit=200")
    new = pd.DataFrame({"last_funding_rate": [float(x["fundingRate"]) for x in d], "funding_interval_hours": 8},
                       index=pd.to_datetime([x["fundingTime"] // 60000 * 60000 for x in d], unit="ms", utc=True))
    new.index.name = "ts"
    out = pd.concat([old[old.index < new.index[0]], new])
    out.to_parquet(LIVE / "BTCUSDT_funding.parquet")
    return "funding", out.index[-1]


def _upd_metrics():
    old = _load("BTCUSDT_metrics_5m")
    start = int(old.index[-1].timestamp() * 1000) - 15 * 60000
    with ThreadPoolExecutor(4) as ex:
        oi, tp, ta, ga = ex.map(lambda p: metric(p, start), ["openInterestHist", "topLongShortPositionRatio",
                                                             "topLongShortAccountRatio", "globalLongShortAccountRatio"])
    new = pd.DataFrame({"sum_open_interest": oi["sumOpenInterest"].astype(float),
                        "sum_open_interest_value": oi["sumOpenInterestValue"].astype(float),
                        "count_toptrader_long_short_ratio": ta["longShortRatio"].astype(float),
                        "sum_toptrader_long_short_ratio": tp["longShortRatio"].astype(float),
                        "count_long_short_ratio": ga["longShortRatio"].astype(float)}).dropna()
    new = new[new.index >= pd.Timestamp(start, unit="ms", tz="UTC")]
    cols = list(new.columns)
    out = pd.concat([old[cols][old.index < new.index[0]], new]) if len(new) else old[cols]
    out.index.name = "ts"
    out.to_parquet(LIVE / "BTCUSDT_metrics_5m.parquet")
    return "metrics", out.index[-1]


def update():
    """把所有缓存补到当前，返回各序列最新时间。"""
    LIVE.mkdir(parents=True, exist_ok=True)
    jobs = [lambda n=n: _upd_kline(n) for n in SERIES] + [_upd_funding, _upd_metrics]
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(lambda f: f(), jobs))


def _prep_spot(sym, end):
    """把现货缓存整理成从 10 分钟整点开始、到 end（不含）结束、无缺口的分钟序列，写入计算用临时文件。"""
    d = pd.read_parquet(LIVE / f"{sym}_1m.parquet")
    start = (end - pd.Timedelta(days=KEEP_DAYS)).floor("10min")
    start = max(start, d.index[0].ceil("10min"))
    grid = pd.date_range(start, end - pd.Timedelta(minutes=1), freq="1min")
    miss = int(len(grid) - d.index.isin(grid).sum())
    d = d.reindex(grid)
    d["close"] = d["close"].ffill()
    for c in ("open", "high", "low"):
        d[c] = d[c].fillna(d["close"])
    d = d.fillna(0.0)
    d.index.name = "ts"
    (LIVE / "calc").mkdir(exist_ok=True)
    d.to_parquet(LIVE / "calc" / f"{sym}_1m.parquet")
    return miss


def compute(end=None, src=None, per_minute=False):
    """计算到 end 为止的全部特征，返回 BTC 的特征表。
    per_minute=False：只算整 10 分钟收盘的 K 线（end 默认取已收盘的最新整点）；
    per_minute=True：10 种起点都算，每分钟收盘都有一行（end 默认取最新一根已收盘的 1 分钟）。"""
    global LIVE
    src = src or LIVE
    if end is None:
        last = pd.read_parquet(src / "BTCUSDT_1m.parquet").index[-1] + pd.Timedelta(minutes=1)
        end = last if per_minute else last.floor("10min")
    keep, LIVE = LIVE, src
    try:
        miss = sum(_prep_spot(s, end) for s in SYMS)
        features.PROC = src / "calc"
        fut.PROC = src
        out = []
        for o in (range(10) if per_minute else [0]):
            features.FAMILY.clear()
            parts = features.cross({s: features.build(s, o) for s in SYMS})
            sp = parts["BTCUSDT"]
            sp["hour"], sp["dow"] = sp.index.hour, sp.index.dayofweek
            fut.FAM.clear()
            out.append(pd.concat([sp, fut.build("BTCUSDT", sp, oi_lag=compute.oi_lag)], axis=1))
        b = pd.concat(out).sort_index() if per_minute else out[0]
    finally:
        LIVE = keep
        features.PROC = fut.PROC = PROC
    b.attrs["missing_minutes"] = miss
    return b


compute.oi_lag = 0


class Model:
    """btc_evt_1m：每分钟出信号，A 档=过去 30 天把握程度最高的 0.5%，B 档=0.5%~1%。
    btc_evt_10m：旧版，只在整 10 分钟出信号，A 档=最高 5%，B 档=5%~10%。"""

    def __init__(self, name="btc_evt_1m"):
        m = joblib.load(MODEL / f"{name}.joblib")
        self.models, self.cols, self.oi_lag, self.meta = m["models"], m["cols"], m["oi_lag"], {k: m[k] for k in ("trained_to", "oos")}
        self.conf_ref = np.array(m["conf_ref"])  # 历史样本外的把握程度分布，刚启动时用来定阈值
        self.per_minute = bool(m.get("per_minute", False))
        self.window = 30 * 1440 if self.per_minute else 30 * 144
        self.top_a, self.top_b = (0.005, 0.01) if self.per_minute else (0.05, 0.10)
        compute.oi_lag = self.oi_lag

    def predict(self, X):
        return sum(mm.predict_proba(X[self.cols])[:, 1] for mm in self.models) / len(self.models)


def mark_series(src=None):
    mk = pd.read_parquet((src or LIVE) / "BTCUSDT_markPriceKlines_1m.parquet")["close"]
    mk.index = mk.index + pd.Timedelta(minutes=1)  # T 时刻的标记价格 = 开盘时间 T-1 分钟那根的收盘
    return mk


def evaluate(model, b):
    """对特征表里所有完整的 K 线给出预测、分档和（已到期的）输赢。"""
    # 只保留模型训练截止之后的 K 线：之前的是模型见过的数据，预测会虚高，不能算战绩，也不能用来定阈值
    ok = b[fut.BASE].notna().all(axis=1) & (b.index > pd.Timestamp(model.meta["trained_to"]))
    g = b[ok].copy()
    g["p"] = model.predict(g)
    g["conf"] = (g["p"] - 0.5).abs()
    g["side"] = np.where(g["p"] >= 0.5, 1, -1)
    # 阈值：过去 30 天把握程度的 A/B 档分位（不含当前这一行）；上线不足 30 天时用回测样本外的分布补齐
    ref = model.conf_ref
    c = g["conf"].values
    hist = np.concatenate([ref, c])
    n0 = len(ref)
    hs = pd.Series(hist)
    t5 = hs.rolling(model.window, min_periods=1000).quantile(1 - model.top_a).shift(1).values[n0:]
    t10 = hs.rolling(model.window, min_periods=1000).quantile(1 - model.top_b).shift(1).values[n0:]
    g["thr5"], g["thr10"] = t5, t10
    g["tier"] = np.where(g["conf"] >= g["thr5"], "A", np.where(g["conf"] >= g["thr10"], "B", ""))
    mk = mark_series()
    g["mark0"] = mk.reindex(g.index).values
    g["mark10"] = mk.reindex(g.index + pd.Timedelta(minutes=10)).values
    g["mark1"] = mk.reindex(g.index + pd.Timedelta(minutes=1)).values
    g["mark11"] = mk.reindex(g.index + pd.Timedelta(minutes=11)).values
    mv = np.sign(g["mark10"] - g["mark0"]); mv1 = np.sign(g["mark11"] - g["mark1"])
    g["win"] = np.where(g["mark10"].notna(), (mv == g["side"]).astype(float), np.nan)
    g["win_d1"] = np.where(g["mark11"].notna(), (mv1 == g["side"]).astype(float), np.nan)
    # 同一波：过去 10 分钟内（含本分钟）同方向 A 档信号的个数，连续几分钟的信号押的是同一件事
    a_up = pd.Series(((g["tier"] == "A") & (g["side"] > 0)).astype(int).values, g.index).rolling("10min").sum()
    a_dn = pd.Series(((g["tier"] == "A") & (g["side"] < 0)).astype(int).values, g.index).rolling("10min").sum()
    g["wave"] = np.where(g["tier"] == "A", np.where(g["side"] > 0, a_up, a_dn), 0).astype(int)
    return g[["close", "p", "conf", "side", "thr5", "thr10", "tier", "wave", "mark0", "mark10", "win", "win_d1", "rsi_6", "ret_1", "imb_1"]]


if __name__ == "__main__":
    t0 = time.time()
    print(update(), "取数 %.1fs" % (time.time() - t0))
    t0 = time.time()
    b = compute()
    print(b.shape, b.index[-1], "缺失分钟", b.attrs["missing_minutes"], "计算 %.1fs" % (time.time() - t0))
