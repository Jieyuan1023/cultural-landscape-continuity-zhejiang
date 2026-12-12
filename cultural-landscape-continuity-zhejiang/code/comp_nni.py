# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig, df_nni = C.nni_analysis(grades=("A", "B", "C"))
fig.savefig(OUT / "comp_fig05_nni.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "comp_fig05_nni.pdf", bbox_inches="tight")
df_nni.to_csv(OUT / "comp_tab_nni.csv", index=False, encoding="utf-8-sig")
r = df_nni.set_index("Dynasty")["R"]
print(f"[fig05] NNI: 唐宋={r.iloc[0]:.3f} 元={r.iloc[1]:.3f} 明={r.iloc[2]:.3f} 清={r.iloc[3]:.3f}"
      f"（论文：0.681/0.884/0.532/0.482）")
