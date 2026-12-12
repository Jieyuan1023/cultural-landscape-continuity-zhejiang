# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

C.set_population_control(False)
df_fe, df_mun, df_sum = C.mech_longterm_323()
df_fe.to_csv(OUT / "tab_fe_ppml.csv", index=False, encoding="utf-8-sig")
df_mun.to_csv(OUT / "tab_mundlak.csv", index=False, encoding="utf-8-sig")
df_sum.to_csv(OUT / "tab_scale_summary.csv", index=False, encoding="utf-8-sig")

w = df_mun[df_mun["项"].str.contains("组内")].iloc[0]
b = df_mun[df_mun["项"].str.contains("组间")].iloc[0]
print(f"[tab02] Mundlak 存量·县内 β={w['β']}（p={w['p']}）；县际 β={b['β']}（p={b['p']}）")
