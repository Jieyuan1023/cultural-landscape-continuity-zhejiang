# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

C.set_population_control(False)
fig = C.fig_chain_322_sup()
fig.savefig(OUT / "fig08_mechanism.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "fig08_mechanism.pdf", bbox_inches="tight")
print("[fig08] 机制补充四联图 → fig08_mechanism.png/pdf"
      "（论文：Stock·within −0.53*** / Stock·between 1.05***；"
      "官办占比唐宋 14%→清 40%）")
