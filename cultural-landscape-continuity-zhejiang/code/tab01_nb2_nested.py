# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

C.set_population_control(False)  # 论文基线口径
fig, df_coef, df_fit = C.geo_baseline_322()
df_coef.to_csv(OUT / "tab_nb2_coef.csv", index=False, encoding="utf-8-sig")
df_fit.to_csv(OUT / "tab_nb2_fit.csv", index=False, encoding="utf-8-sig")
fig.savefig(OUT / "fig_m2_forest.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "fig_m2_forest.pdf", bbox_inches="tight")

m2 = df_coef[df_coef["模型"].str.startswith("M2")]
for t in ["ln1p存量", "ln1p进士同期"]:
    r = m2[m2["项"] == t].iloc[0]
    print(f"[tab01] M2 {t}: β={r['β']}, IRR={r['IRR']}, p={r['p']}")
