# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

fig_n, df_nni = C.nni_analysis(grades=("A", "B", "C"), panel_letter="a")
fig_r, df_det, df_sum = C.ripley_analysis(grades=("A", "B", "C"),
                                          n_sim=999, seed=42, lab0=1)
png, pdf, info = C.stack_figures([fig_n, fig_r])
(OUT / "fig05_cluster.png").write_bytes(png)
(OUT / "fig05_cluster.pdf").write_bytes(pdf)
df_nni.to_csv(OUT / "tab05_nni.csv", index=False, encoding="utf-8-sig")
df_sum.to_csv(OUT / "tab05_ripley_summary.csv", index=False, encoding="utf-8-sig")
df_det.to_csv(OUT / "tab05_ripley_detail.csv", index=False, encoding="utf-8-sig")

r = df_nni.set_index("Dynasty")["R"]
print(f"[fig05] NNI: 唐宋={r.iloc[0]:.3f} 元={r.iloc[1]:.3f} "
      f"明={r.iloc[2]:.3f} 清={r.iloc[3]:.3f}（论文：0.681/0.884/0.532/0.482）")
print("[fig05] Ripley L 峰值尺度：")
print(df_sum.to_string(index=False))
print("（论文：唐宋 17.5 km / 元 28.5 km / 明 2.0 km / 清 3.5 km）")
print(f"[fig05] 合并图 {info}")
