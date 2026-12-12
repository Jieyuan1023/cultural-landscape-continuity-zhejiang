# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

C.set_population_control(False)  # 论文基线口径
fig = C.fig_chain_322()
fig.savefig(OUT / "fig07_chain.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "fig07_chain.pdf", bbox_inches="tight")
print("[fig07] 证据链三联图 → fig07_chain.png/pdf"
      "（论文：存量 IRR=1.48***、进士 1.19***；CV Spearman 0.685/0.713/0.742）")
