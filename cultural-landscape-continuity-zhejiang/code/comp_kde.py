# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig = C.fig_kde_dynasty(grades=("A", "B", "C"))
fig.savefig(OUT / "comp_fig04_kde.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "comp_fig04_kde.pdf", bbox_inches="tight")
print("[fig04] KDE 四宫格（A+B+C，带宽 20km）→ comp_fig04_kde.png/pdf")
