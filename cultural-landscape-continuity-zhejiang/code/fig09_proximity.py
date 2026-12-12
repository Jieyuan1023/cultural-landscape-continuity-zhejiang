# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig, T = C.fig_main_323()
fig.savefig(OUT / "fig09_proximity.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "fig09_proximity.pdf", bbox_inches="tight")
print("[fig09] 邻近关系图 → fig09_proximity.png/pdf"
      "（论文：新增书院中位距离 0.9–1.0 km vs 背景 10.2–13.3 km；"
      "A+B+C 全协变量 OR=0.39***）")
