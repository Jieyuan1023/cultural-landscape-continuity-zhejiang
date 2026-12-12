# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

rows = []
for on, tag in [(False, "基线（无人口控制, n=284）"), (True, "加府人口控制（n=275）")]:
    C.set_population_control(on)
    _, dc, _ = C.geo_baseline_322()
    m2 = dc[dc["模型"].str.startswith("M2") & dc["项"].isin(["ln1p存量", "ln1p进士同期", "ln府人口"])]
    for _, r in m2.iterrows():
        rows.append({"口径": tag, "模型": "M2 嵌套主模型", "项": r["项"],
                     "β": r["β"], "SE": r["SE(县聚类)"], "IRR": r["IRR"], "p": r["p"]})
    _, dm, _ = C.mech_longterm_323()
    for lab in ["存量·组内（剔除长期差异）", "存量·组间差（长期差异成分）"]:
        r = dm[dm["项"] == lab].iloc[0]
        rows.append({"口径": tag, "模型": "Mundlak 分解", "项": lab,
                     "β": r["β"], "SE": r["SE(县聚类)"], "IRR": r["IRR"], "p": r["p"]})
C.set_population_control(False)

df = pd.DataFrame(rows)
df.to_csv(OUT / "tab_population_control.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
