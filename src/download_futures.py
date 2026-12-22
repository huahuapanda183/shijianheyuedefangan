"""下载币安 U 本位永续合约公开数据：资金费率、溢价指数 1m、合约 1m K 线、5 分钟持仓量/多空比。"""
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_fut"
PROC = ROOT / "data" / os.environ.get("DL_OUT", "proc")
SYMBOLS = os.environ.get("DL_SYMS", "BTCUSDT,ETHUSDT,SOLUSDT").split(",")
START = os.environ.get("DL_START", "2024-01")
MONTHS = [str(p) for p in pd.period_range(START, "2026-11", freq="M")]
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range(START + "-01", "2026-11-30")]
BASE = "https://data.binance.vision/data/futures/um/"


def fetch(rel):
    dst = RAW / rel.replace("/", "__")
    if dst.exists():
        return dst if dst.stat().st_size > 0 else None
    err = None
    for _ in range(4):
        try:
            data = urlopen(BASE + rel, timeout=60).read()
            zipfile.ZipFile(io.BytesIO(data)).testzip()
            dst.write_bytes(data)
            return dst
        except HTTPError as e:
            if e.code == 404:
                dst.write_bytes(b"")  # 记住缺失
                return None
            err = e
        except Exception as e:  # noqa
            err = e
    print("FAILED", rel, err, file=sys.stderr)
    return None


def read(path, **kw):
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            return pd.read_csv(f, **kw)


def kl(paths):
    parts = []
    for p in paths:
        df = read(p, header=None, low_memory=False)
        if isinstance(df.iloc[0, 0], str):
            df = df.iloc[1:]
        parts.append(df.astype(float))
    df = pd.concat(parts)
    df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                  "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    df["ts"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return df.drop_duplicates("ts").sort_values("ts").set_index("ts")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for s in SYMBOLS:
        jobs[s, "fund"] = [f"monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip" for m in MONTHS]
        jobs[s, "prem"] = [f"monthly/premiumIndexKlines/{s}/1m/{s}-1m-{m}.zip" for m in MONTHS]
        jobs[s, "perp"] = [f"monthly/klines/{s}/1m/{s}-1m-{m}.zip" for m in MONTHS]
        jobs[s, "met"] = [f"daily/metrics/{s}/{s}-metrics-{d}.zip" for d in DAYS]
        jobs[s, "mark"] = [f"monthly/markPriceKlines/{s}/1m/{s}-1m-{m}.zip" for m in MONTHS]
    allrel = [r for v in jobs.values() for r in v]
    with ThreadPoolExecutor(16) as ex:
        got = dict(zip(allrel, ex.map(fetch, allrel)))
    for s in SYMBOLS:
        ok = lambda k: [got[r] for r in jobs[s, k] if got[r]]
        f = pd.concat([read(p) for p in ok("fund")])
        f["ts"] = pd.to_datetime(f["calc_time"] // 1000 * 1000, unit="ms", utc=True).dt.floor("min")
        if "funding_interval_hours" not in f:
            f["funding_interval_hours"] = 8
        f["funding_interval_hours"] = f["funding_interval_hours"].fillna(8)
        f = f.set_index("ts")[["last_funding_rate", "funding_interval_hours"]].sort_index()
        f.to_parquet(PROC / f"{s}_funding.parquet")
        pr = kl(ok("prem"))[["open", "high", "low", "close"]]
        pr.to_parquet(PROC / f"{s}_premium_1m.parquet")
        pp = kl(ok("perp"))[["close", "quote_volume", "trades", "taker_buy_quote"]]
        pp.to_parquet(PROC / f"{s}_perp_1m.parquet")
        kl(ok("mark"))[["close"]].to_parquet(PROC / f"{s}_markPriceKlines_1m.parquet")
        m = pd.concat([read(p) for p in ok("met")])
        m["ts"] = pd.to_datetime(m["create_time"], utc=True).dt.floor("5min")
        m = m.drop(columns=["create_time", "symbol"]).drop_duplicates("ts").set_index("ts").sort_index().astype(float)
        m.to_parquet(PROC / f"{s}_metrics_5m.parquet")
        exp5 = len(pd.date_range(m.index[0], m.index[-1], freq="5min"))
        print(s, "资金费率", len(f), "| 溢价1m", len(pr), "| 合约1m", len(pp),
              "| 持仓5m", len(m), "缺失", exp5 - len(m), "| 缺失日文件", len(jobs[s, "met"]) - len(ok("met")),
              "| 费率周期", sorted(f["funding_interval_hours"].unique()))


if __name__ == "__main__":
    main()
