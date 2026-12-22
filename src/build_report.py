"""把分析结果注入 HTML 模板，生成 report/index.html。"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
R = json.loads((OUT / "results.json").read_text())
s = pd.read_csv(OUT / "factor_summary.csv", index_col=0)
s.index.name = "factor"
cols = ["family", "ic_mean", "ic_BTC", "ic_ETH", "ic_SOL", "t_min_abs", "ic_is", "ic_oos",
        "ic_skip1m", "ic_off5", "ic_fwd6", "hit_top", "hit_bot", "pos_months", "ic_abs"]
R["factors"] = s[cols].round(4).reset_index().to_dict("records")
F = json.loads((OUT / "results_fut.json").read_text())
R["fut"] = {k: F[k] for k in ("factors", "ml", "monthly", "quadrant", "funding_event")}
O = json.loads((OUT / "results_okx.json").read_text())
R["okx"] = O
E1 = json.loads((OUT / "results_evt.json").read_text())
R["evt"] = {"rows": E1["rows"], "rule": E1["rule"]}
R["evt2"] = json.loads((OUT / "results_evt2.json").read_text())
O["curves"] = {k: v for k, v in O["curves"].items() if k.startswith("rsi_6|0.05|tomid|")}
O["backtest"] = [r for r in O["backtest"] if r["fill"] == "close" and r["period"] == "全样本"]
R["evt2"]["curves"] = {k: v for k, v in R["evt2"]["curves"].items() if k.startswith("10 分钟|现货+合约因子|")}
R["evt2"]["monthly"] = {k: v for k, v in R["evt2"]["monthly"].items() if k == "10 分钟|现货+合约因子|0.05"}
E3 = json.loads((OUT / "results_evt3.json").read_text())
R["evt3"] = {k: E3[k] for k in ("single", "overall", "rows")}
tpl = (ROOT / "src" / "report_template.html").read_text()
(ROOT / "report").mkdir(exist_ok=True)
(ROOT / "report" / "index.html").write_text(
    tpl.replace("__DATA__", json.dumps(R, ensure_ascii=False, default=float)))
print("ok", len(R["factors"]))
