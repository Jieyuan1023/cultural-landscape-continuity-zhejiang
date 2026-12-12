# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig, df_g, df_l = C.moran_analysis(grades=("A", "B", "C"))
assert df_l["County"].nunique() == 71, "Fig.7 必须输出 71 个合并县域"
fig.savefig(OUT / "comp_fig04_moran_gistar.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "comp_fig04_moran_gistar.pdf", bbox_inches="tight")
df_g.to_csv(OUT / "comp_tab_moran_global.csv", index=False, encoding="utf-8-sig")
df_l.to_csv(OUT / "comp_tab_gistar.csv", index=False, encoding="utf-8-sig")
print("[fig04] 全局 Moran's I：")
print(df_g.to_string(index=False))
print("（以上结果为 71 个合并县域；请据本表更新 Table 2 与 Fig.4，勿沿用旧打印值。）")
