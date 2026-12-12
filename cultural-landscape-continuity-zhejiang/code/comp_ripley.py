# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig, df_det, df_sum = C.ripley_analysis(grades=("A", "B", "C"), n_sim=999, seed=42)
fig.savefig(OUT / "comp_fig05_ripley.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "comp_fig05_ripley.pdf", bbox_inches="tight")
df_det.to_csv(OUT / "comp_tab_ripley_detail.csv", index=False, encoding="utf-8-sig")
df_sum.to_csv(OUT / "comp_tab_ripley_summary.csv", index=False, encoding="utf-8-sig")
print("[fig05] Ripley L 峰值尺度：")
print(df_sum.to_string(index=False))
print("（论文：唐宋 17.5 km / 元 28.5 km / 明 2.0 km / 清 3.5 km）")
