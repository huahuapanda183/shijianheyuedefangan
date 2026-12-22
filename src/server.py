"""BTC 事件合约实时信号服务。

启动:  .venv/bin/python src/server.py      然后浏览器打开 http://localhost:8791
每分钟收盘后约 10 秒给出信号（判断的是之后 10 分钟的涨跌）；只读取币安公开行情，不下单、不需要任何账号或密钥。
"""
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

import live

PORT = int(__import__("os").environ.get("PORT", 8791))
PAGE = Path(__file__).with_name("signal_page.html")
LOG = live.LIVE / "signals_1m.csv"
START = live.LIVE / "started_at.txt"
STATE, LOCK = {"status": "starting", "error": None}, threading.Lock()
PAYOUT, BE = live.PAYOUT, live.BE
# 回测（2025-01 ~ 2026-11 样本外，A 档）
BT = dict(win=0.600, win_d1=0.588, bets=4752)


def stats(g):
    g = g[g["win"].notna()]
    n = int(len(g))
    if n == 0:
        return dict(n=0, wins=0, win=None, units=0.0, win_d1=None)
    w = int(g["win"].sum())
    return dict(n=n, wins=w, win=w / n, units=round(w * PAYOUT - (n - w), 1),
                win_d1=float(g["win_d1"].mean()) if g["win_d1"].notna().any() else None)


def rec(ts, r):
    f = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
    return dict(ts=int(ts.timestamp()), p=round(float(r["p"]), 4), side=int(r["side"]), tier=r["tier"], wave=int(r.get("wave", 0)),
                mark0=f(r["mark0"]), mark10=f(r["mark10"]), win=f(r["win"]))


def cycle(model, target=None):
    """补数 → 算特征 → 预测。target 是刚收盘的时刻（每分钟模式为整分钟）；等它前一分钟的 K 线和该用的持仓快照到齐再算。"""
    t0 = time.time()
    need = None if target is None else target - pd.Timedelta(minutes=1)
    need_met = None if target is None else (target - pd.Timedelta(minutes=1)).floor("5min")
    for attempt in range(30):
        got = live.update()
        kl = [v for k, v in got.items() if k.endswith("_1m")]
        if need is None or (min(kl) >= need and (not model.per_minute or got["metrics"] >= need_met)):
            break
        if time.time() - t0 > 40:
            break
        time.sleep(1.0)
    b = live.compute(end=target, per_minute=model.per_minute)
    g = live.evaluate(model, b)
    last_ts, last = g.index[-1], g.iloc[-1]
    win30 = g[g.index > last_ts - pd.Timedelta(days=30)]
    trail = win30["conf"].iloc[:-1]
    # 落盘：把窗口内的分档信号合并进日志（保留窗口之外的旧记录）
    sig = g[g["tier"] != ""].copy()
    sig.index.name = "ts"
    out = sig.reset_index()
    if LOG.exists():
        old = pd.read_csv(LOG, parse_dates=["ts"])
        out = pd.concat([old[old["ts"] < g.index[0]], out])
    out.to_csv(LOG, index=False)
    if not START.exists():
        START.write_text(str(last_ts))
    started = pd.Timestamp(START.read_text().strip())
    since = g[g.index >= started]
    met_age = (last_ts - got["metrics"]).total_seconds() / 60
    if model.per_minute:
        metrics_ok = got["metrics"] >= (last_ts - pd.Timedelta(minutes=1)).floor("5min")
        stale_s = 90
    else:
        metrics_ok = met_age <= model.oi_lag + 5.1
        stale_s = 660
    stale = (pd.Timestamp.now(tz="UTC") - last_ts).total_seconds() > stale_s or min(kl) < last_ts - pd.Timedelta(minutes=1)
    st = dict(
        status="ok", error=None, computed_at=time.time(), latency=round(time.time() - (last_ts.timestamp()), 1),
        calc_seconds=round(time.time() - t0, 1),
        latest=dict(**rec(last_ts, last), conf_pct=float((trail < last["conf"]).mean()),
                    thr5=float(0.5 + last["thr5"]), thr10=float(0.5 + last["thr10"]), spot=float(last["close"]),
                    rsi_6=float(last["rsi_6"]), ret_1_bps=float(last["ret_1"] * 1e4), imb_1=float(last["imb_1"])),
        data=dict(missing_minutes=int(b.attrs["missing_minutes"]), metrics_age_min=met_age, stale=bool(stale),
                  metrics_ok=bool(metrics_ok)),
        bars=[rec(t, r) for t, r in g.iloc[-(120 if model.per_minute else 72):].iterrows()],
        signals=[rec(t, r) for t, r in sig.iloc[-80:][::-1].iterrows()],
        stats=dict(d30=dict(A=stats(win30[win30.tier == "A"]), B=stats(win30[win30.tier == "B"]), ALL=stats(win30)),
                   since=dict(A=stats(since[since.tier == "A"]), B=stats(since[since.tier == "B"]), start=int(started.timestamp()))),
        model=dict(trained_to=model.meta["trained_to"], oos=model.meta["oos"], per_minute=model.per_minute,
                   top_a=model.top_a, top_b=model.top_b, payout=PAYOUT, breakeven=BE, bt=BT),
    )
    with LOCK:
        STATE.clear(); STATE.update(st)
    print(time.strftime("%H:%M:%S"), "K线", last_ts.strftime("%m-%d %H:%M"), "p=%.3f" % last["p"], "档位", last["tier"] or "-",
          "延迟 %.1fs" % st["latency"], flush=True)


def loop():
    model = live.Model()
    target = None
    while True:
        try:
            cycle(model, target)
        except Exception as e:  # noqa
            traceback.print_exc()
            with LOCK:
                STATE["status"], STATE["error"] = "error", f"{type(e).__name__}: {e}"
        step = 60 if model.per_minute else 600
        nxt = (int(time.time()) // step + 1) * step
        time.sleep(max(0.0, nxt + 0.8 - time.time()))
        target = pd.Timestamp(nxt, unit="s", tz="UTC")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/api/state"):
            with LOCK:
                body = json.dumps({**STATE, "now": time.time()}, ensure_ascii=False).encode()
            ctype = "application/json; charset=utf-8"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.read_bytes(), "text/html; charset=utf-8"
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    threading.Thread(target=loop, daemon=True).start()
    print(f"信号服务已启动: http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
