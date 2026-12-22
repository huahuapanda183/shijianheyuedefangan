"""通过 OKX 公开行情接口下载永续合约 1 分钟 K 线（history-candles，每次 300 根），按月缓存。"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_okx"
PROC = ROOT / "data" / "proc"
INSTS = ["BTC-USDT-SWAP"]
MONTHS = pd.period_range("2024-01", "2026-11", freq="M")
URL = "https://www.okx.com/api/v5/market/history-candles?instId={}&bar=1m&limit=300&after={}"
_lock, _next = threading.Lock(), [0.0]
GAP = 0.125  # 全局限速：每秒约 8 次（接口上限 20 次 / 2 秒）


def get(inst, after_ms):
    for attempt in range(8):
        with _lock:
            wait = _next[0] - time.time()
            _next[0] = max(time.time(), _next[0]) + GAP
        if wait > 0:
            time.sleep(wait)
        try:
            req = Request(URL.format(inst, after_ms), headers={"User-Agent": "python-research-client"})
            d = json.loads(urlopen(req, timeout=30).read())
            if d.get("code") == "0":
                return d["data"]
            err = d
        except Exception as e:  # noqa
            err = e
        time.sleep(1 + attempt)
    raise RuntimeError(f"{inst} {after_ms} {err}")


def month(inst, m):
    dst = RAW / f"{inst}-{m}.parquet"
    if dst.exists():
        return
    start = int(m.start_time.tz_localize("UTC").timestamp() * 1000)
    end = int((m + 1).start_time.tz_localize("UTC").timestamp() * 1000)
    cuts = list(range(start + 300 * 60000, end + 300 * 60000, 300 * 60000))  # after=t 返回 t 之前的 300 根
    rows = []
    for c in cuts:
        rows += get(inst, min(c, end))
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote", "confirm"])
    df = df.astype({"ts": "int64"}).drop_duplicates("ts")
    df = df[(df.ts >= start) & (df.ts < end)].sort_values("ts")
    for c in ["open", "high", "low", "close", "vol", "vol_ccy", "vol_quote"]:
        df[c] = df[c].astype(float)
    df.drop(columns="confirm").to_parquet(dst)
    print(inst, m, len(df), flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(i, m) for m in MONTHS for i in INSTS]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda a: month(*a), jobs))
    for inst in INSTS:
        df = pd.concat([pd.read_parquet(RAW / f"{inst}-{m}.parquet") for m in MONTHS])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df.drop_duplicates("ts").set_index("ts").sort_index()
        full = pd.date_range(df.index[0], df.index[-1], freq="1min")
        df.to_parquet(PROC / f"okx_{inst}_1m.parquet")
        print("完成", inst, len(df), df.index[0], df.index[-1], "缺失分钟:", len(full) - len(df))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR", e, file=sys.stderr)
        raise
