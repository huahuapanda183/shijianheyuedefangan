"""下载币安现货 1 分钟 K 线月度包（data.binance.vision 公开数据），合并为 parquet。"""
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
START = os.environ.get("DL_START", "2024-01")  # 可用环境变量改起始月，DL_OUT 改输出目录
OUTDIR = ROOT / "data" / os.environ.get("DL_OUT", "proc")
MONTHS = [str(p) for p in pd.period_range(START, "2026-11", freq="M")]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def fetch(sym, month):
    dst = RAW / f"{sym}-1m-{month}.zip"
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1m/{sym}-1m-{month}.zip"
    for attempt in range(4):
        try:
            data = urlopen(url, timeout=60).read()
            zipfile.ZipFile(io.BytesIO(data)).testzip()
            dst.write_bytes(data)
            return dst
        except Exception as e:  # noqa
            err = e
    print("FAILED", sym, month, err, file=sys.stderr)
    return None


def load(path):
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None, names=COLS)
    if isinstance(df.iloc[0, 0], str):  # 个别文件带表头
        df = df.iloc[1:].astype(float)
    ot = df["open_time"].astype("int64")
    # 2025 年起现货时间戳改为微秒
    ot = ot.where(ot < 10**14, ot // 1000)
    df["ts"] = pd.to_datetime(ot, unit="ms", utc=True)
    return df[["ts", "open", "high", "low", "close", "volume", "quote_volume",
               "trades", "taker_buy_base", "taker_buy_quote"]].astype(
        {c: "float64" for c in ["open", "high", "low", "close", "volume", "quote_volume",
                                "trades", "taker_buy_base", "taker_buy_quote"]})


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(s, m) for s in SYMBOLS for m in MONTHS]
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(lambda a: fetch(*a), jobs))
    for sym in SYMBOLS:
        parts = [load(p) for (s, m), p in zip(jobs, paths) if s == sym and p]
        df = pd.concat(parts).drop_duplicates("ts").sort_values("ts").set_index("ts")
        OUTDIR.mkdir(exist_ok=True)
        df.to_parquet(OUTDIR / f"{sym}_1m.parquet")
        full = pd.date_range(df.index[0], df.index[-1], freq="1min")
        print(sym, len(df), df.index[0], df.index[-1], "缺失分钟:", len(full) - len(df))


if __name__ == "__main__":
    main()
