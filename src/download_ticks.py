"""BTC 永续：逐笔成交(aggTrades) → 每分钟微观特征；盘口深度(bookDepth, 约 30 秒一次) → 宽表。

逐笔原始文件每天约 22MB，全程约 23GB，所以边下边压缩成分钟特征，原始 zip 处理完即删除。
"""
import io
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.csv as pc

ROOT = Path(__file__).resolve().parent.parent
TK, BD = ROOT / "data" / "ticks_min", ROOT / "data" / "bookdepth"
BASE = "https://data.binance.vision/data/futures/um/daily/"
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-01-01", "2026-11-30")]


def get(url):
    err = None
    for i in range(6):
        try:
            return urlopen(url, timeout=120).read()
        except HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # noqa
            err = e
        time.sleep(2 + 2 * i)
    raise RuntimeError(f"{url} {err}")


def read_csv_zip(raw, names):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        data = z.read(z.namelist()[0])
    has_header = not data[:1].isdigit()
    opts = pc.ReadOptions(column_names=None if has_header else names)
    return pc.read_csv(io.BytesIO(data), read_options=opts).to_pandas()


def ticks(day):
    dst = TK / f"{day}.parquet"
    if dst.exists():
        return day, 0
    raw = get(f"{BASE}aggTrades/BTCUSDT/BTCUSDT-aggTrades-{day}.zip")
    if raw is None:
        return day, -1
    t = read_csv_zip(raw, ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"])
    d0 = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
    ts = t["transact_time"].values.astype(np.int64) - d0
    ok = (ts >= 0) & (ts < 86400000)
    ts, p, qty = ts[ok], t["price"].values[ok].astype(float), t["quantity"].values[ok].astype(float)
    bm = t["is_buyer_maker"].values[ok]
    buy = ~(bm if bm.dtype == bool else (pd.Series(bm).astype(str).str.lower() == "true").values)
    o = np.argsort(ts, kind="stable")
    ts, p, qty, buy = ts[o], p[o], qty[o], buy[o]
    q = p * qty
    m, s = ts // 60000, ts // 1000
    bc = lambda w, idx=m, n=1440: np.bincount(idx, weights=w, minlength=n)
    sec = s % 60
    f = {}
    f["n"], f["n_buy"] = bc(np.ones(len(q))), bc(buy.astype(float))
    f["q_buy"], f["q_sell"] = bc(q * buy), bc(q * ~buy)
    f["qty_buy"], f["qty_sell"] = bc(qty * buy), bc(qty * ~buy)
    for nm, lo in (("big1", 1e5), ("big5", 5e5)):
        k = q >= lo
        f[nm + "_buy"], f[nm + "_sell"] = bc(q * (k & buy)), bc(q * (k & ~buy))
        f[nm + "_n"] = bc(k.astype(float))
    k = q < 1e3
    f["small_buy"], f["small_sell"] = bc(q * (k & buy)), bc(q * (k & ~buy))
    f["small_n_buy"], f["small_n_sell"] = bc((k & buy).astype(float)), bc((k & ~buy).astype(float))
    for nm, lo in (("t10", 50), ("t30", 30)):
        k = sec >= lo
        f[nm + "_buy"], f[nm + "_sell"] = bc(q * (k & buy)), bc(q * (k & ~buy))
    mxb, mxs = np.zeros(1440), np.zeros(1440)
    np.maximum.at(mxb, m[buy], q[buy]); np.maximum.at(mxs, m[~buy], q[~buy])
    f["max_buy"], f["max_sell"] = mxb, mxs
    dp = np.sign(np.diff(p, prepend=p[0]))
    f["tick_up"], f["tick_dn"] = bc((dp > 0).astype(float)), bc((dp < 0).astype(float))
    # 每秒收盘价（向前填充）→ 秒级波动、棒尾 10/30 秒涨跌
    last = np.r_[s[1:] != s[:-1], True]
    ps = np.full(86400, np.nan); ps[s[last]] = p[last]
    ps = pd.Series(ps).ffill().bfill().values
    lp = np.log(ps)
    r = np.diff(lp, prepend=lp[0]).reshape(1440, 60)
    f["rv_1s"] = (r ** 2).sum(1)
    f["abs_1s"] = np.abs(r).sum(1)
    L = lp.reshape(1440, 60)
    f["close"] = ps.reshape(1440, 60)[:, 59]
    f["ret_t10"], f["ret_t30"] = L[:, 59] - L[:, 49], L[:, 59] - L[:, 29]
    ns = np.bincount(s, minlength=86400).reshape(1440, 60)
    f["sec_active"], f["sec_max_n"] = (ns > 0).sum(1), ns.max(1)
    out = pd.DataFrame(f, index=pd.date_range(day, periods=1440, freq="1min", tz="UTC")).astype("float32")
    out["close"] = f["close"]  # 价格保留 float64 精度
    out.to_parquet(dst)
    return day, len(q)


def depth(day):
    dst = BD / f"{day}.parquet"
    if dst.exists():
        return day, 0
    raw = get(f"{BASE}bookDepth/BTCUSDT/BTCUSDT-bookDepth-{day}.zip")
    if raw is None:
        return day, -1
    t = read_csv_zip(raw, ["timestamp", "percentage", "depth", "notional"])
    t["ts"] = pd.to_datetime(t["timestamp"], utc=True)
    w = t.pivot_table(index="ts", columns="percentage", values="notional", aggfunc="last")
    w.columns = [("b" if c < 0 else "a") + str(abs(float(c))).replace(".", "_") for c in w.columns]
    w.astype("float64").to_parquet(dst)
    return day, len(w)


def main():
    TK.mkdir(parents=True, exist_ok=True); BD.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        miss = [d for d, n in ex.map(depth, DAYS, chunksize=8) if n < 0]
    print("盘口深度完成，缺失天数", len(miss), miss[:10], flush=True)
    done, miss, t0 = 0, [], time.time()
    with ProcessPoolExecutor(6) as ex:
        for d, n in ex.map(ticks, DAYS, chunksize=2):
            done += 1
            if n < 0:
                miss.append(d)
            if done % 50 == 0:
                print(done, "/", len(DAYS), d, "%.0fs" % (time.time() - t0), flush=True)
    print("逐笔完成，缺失天数", len(miss), miss[:10], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR", repr(e), file=sys.stderr, flush=True)
        raise
