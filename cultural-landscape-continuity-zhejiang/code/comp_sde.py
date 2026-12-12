# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig, df_sde, df_mig = C.sde_analysis(grades=("A", "B", "C"))
fig.savefig(OUT / "comp_fig04_sde.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "comp_fig04_sde.pdf", bbox_inches="tight")
df_sde.to_csv(OUT / "comp_tab_sde.csv", index=False, encoding="utf-8-sig")
df_mig.to_csv(OUT / "comp_tab_migration.csv", index=False, encoding="utf-8-sig")
print("[fig04] 质心迁移：")
print(df_mig.to_string(index=False))
print("（论文：唐宋→元 31.2 km / 元→明 21.3 km / 明→清 22.8 km）")
