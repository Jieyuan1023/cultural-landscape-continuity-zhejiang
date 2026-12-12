# -*- coding: utf-8 -*-
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)
CACHE = OUT / "_sim33_cache_71.pkl"

# ---- 预步骤：刷新三档口径的 NNI / Moran 基线缓存（robustness_analysis 的 (a)
# 记分卡读取 data/耦合数据/RQ1格局/ 下的这两个 CSV 作为基线；按当前数据重算，
# 保证与论文 Fig.5/Fig.7 同源）。约 3–5 分钟。----
RQ1 = C.BASE / "耦合数据" / "RQ1格局"
RQ1.mkdir(parents=True, exist_ok=True)
for tag, g in [("A", ("A",)), ("AB", ("A", "B")), ("ABC", ("A", "B", "C"))]:
    _f, df_nni = C.nni_analysis(grades=g)
    df_nni.to_csv(RQ1 / f"NNI_{tag}.csv", index=False, encoding="utf-8-sig")
    _fm, df_g, _df_l = C.moran_analysis(grades=g)
    df_g.to_csv(RQ1 / f"MoranI全局_{tag}.csv", index=False, encoding="utf-8-sig")
print("[fig10] 三档 NNI/Moran 基线缓存已按当前数据刷新")

if CACHE.exists():
    with open(CACHE, "rb") as f:
        out = pickle.load(f)
    print("[fig10] 读取模拟缓存（删除 output/_sim33_cache_71.pkl 可重跑）")
else:
    out = C.conclusion_sim_33(n_iter=1000, seed=42, n_jobs=-1)
    with open(CACHE, "wb") as f:
        pickle.dump(out, f)

fig, r = C.robustness_analysis(grades=("A", "B", "C"), seed=42, sim33=out)
fig.savefig(OUT / "fig10_uncertainty.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "fig10_uncertainty.pdf", bbox_inches="tight")
sf = r.get("supp_fig")
if sf is not None:
    sf.savefig(OUT / "fig10_uncertainty_supp.png", dpi=600, bbox_inches="tight")
    sf.savefig(OUT / "fig10_uncertainty_supp.pdf", bbox_inches="tight")
out["base"].to_csv(OUT / "tab10_sim_base.csv", index=False, encoding="utf-8-sig")
out["summary"].to_csv(OUT / "tab10_sim_summary.csv", index=False, encoding="utf-8-sig")
out["long"].to_csv(OUT / "tab10_sim_long.csv", index=False, encoding="utf-8-sig")
print("[fig10] 71 单元不确定性三联图 → fig10_uncertainty.png/pdf；"
      "请依据本次 tab10_sim_summary.csv 更新正文保持率，勿沿用旧百分比。")
