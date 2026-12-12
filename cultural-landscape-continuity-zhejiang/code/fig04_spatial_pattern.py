# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig, df_g, df_l, df_sde, df_mig = C.compose_grid_B(C, grades=("A", "B", "C"), seed=42)
C.save_fig(fig, str(OUT / "fig04_spatial_pattern"))
df_g.to_csv(OUT / "tab04_moran_global.csv", index=False, encoding="utf-8-sig")
df_l.to_csv(OUT / "tab04_gistar_local.csv", index=False, encoding="utf-8-sig")
df_sde.to_csv(OUT / "tab04_sde.csv", index=False, encoding="utf-8-sig")
df_mig.to_csv(OUT / "tab04_centroid_migration.csv", index=False,
              encoding="utf-8-sig")

print("[fig04] 全局 Moran's I（71 合并县域，Queen 邻接，4999 次置换）：")
print(df_g.to_string(index=False))
print("[fig04] 质心迁移：")
print(df_mig.to_string(index=False))
print("（论文：Moran's I 0.061/0.071/-0.017/0.115；质心迁移 31.2/21.3/22.8 km）")
