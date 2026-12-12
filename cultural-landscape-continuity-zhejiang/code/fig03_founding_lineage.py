# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

stats = C.founding_stats()
lst = C.lineage_stats()
fig = C.fig_combined(stats, lst)
fig.savefig(OUT / "fig03_evolution.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "fig03_evolution.pdf", bbox_inches="tight")

stats.to_csv(OUT / "tab_founding_stats.csv", index=False, encoding="utf-8-sig")
lst["trans"].to_csv(OUT / "tab_lineage_transition.csv", index=False, encoding="utf-8-sig")
print(f"[fig03] 历代新建合计={int(stats['新建'].sum())}（口径 A+B+C=1124）；"
      f"传承书院 {lst['n_total']} 组（四朝传承 {lst['n_span4']} 组）→ fig03_evolution.png/pdf")
