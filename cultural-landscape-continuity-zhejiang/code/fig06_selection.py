# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

G2 = ("A", "B")  # R2 点位级主口径：C 级仅县级归属，不提取点位地理变量

_fig_uni, df_st, df_ac, df_bg = C.univariate_analysis(G2)
_fig_r, df_rob, df_river = C.dynasty_effect_spatial_robust(G2, df_ac=df_ac, df_bg=df_bg)
fig_cr, df_diffr = C.selection_composite_robust(G2, df_st=df_st, df_ac=df_ac,
                                                df_bg=df_bg, df_diff=df_rob)
fig_cr.savefig(OUT / "fig06_selection.png", dpi=600, bbox_inches="tight")
fig_cr.savefig(OUT / "fig06_selection.pdf", bbox_inches="tight")
df_st.to_csv(OUT / "tab06_univariate.csv", index=False, encoding="utf-8-sig")
df_rob.to_csv(OUT / "tab06_diff_robust.csv", index=False, encoding="utf-8-sig")
df_diffr.to_csv(OUT / "tab06_diff_bh.csv", index=False, encoding="utf-8-sig")
print("[fig06] 总体选择效应量 r（论文：海拔 0.51 / 坡度 0.56 / 起伏度 0.55，p<0.001）：")
print(df_st.head(12).to_string(index=False))
