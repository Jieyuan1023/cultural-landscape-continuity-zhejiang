# -*- coding: utf-8 -*-
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

TRACKS = [(("A",), "A"), (("A", "B"), "A+B"), (("A", "B", "C"), "A+B+C")]
DYN_EN = ["Tang & Song Dynasties", "Yuan Dynasty", "Ming Dynasty",
          "Qing Dynasty"]
rows = []

def put(section, indicator, period, caliber, value, p="", env=""):
    rows.append({"部分": section, "指标": indicator, "时期变量": period,
                 "口径": caliber, "值": value, "p": p, "包络显著": env})

# ---------- 1) NNI ----------
print("[1/8] NNI 三档 …")
for g, gl in TRACKS:
    fig, df = C.nni_analysis(g)
    plt.close(fig)
    d = df[df["Dynasty"].isin(DYN_EN)]
    for _, r in d.iterrows():
        put("Spatial patterns", "NNI", r["Dynasty"], gl, r["R"], r["p"])

# ---------- 2) Moran's I ----------
print("[2/8] Moran's I 三档（4999 次置换 × 3 档）…")
for g, gl in TRACKS:
    fig, dg, _ = C.moran_analysis(g, n_perm=4999, seed=42)
    plt.close(fig)
    for _, r in dg.iterrows():
        put("Spatial patterns", "Moran's I", r["Dynasty"], gl,
            r["Moran_I"], r["p"])

# ---------- 3) Ripley's L 峰值尺度 ----------
print("[3/8] Ripley's L 三档（999 次 CSR × 3 档）…")
for g, gl in TRACKS:
    fig, det, summ = C.ripley_analysis(g, n_sim=999, seed=42)
    plt.close(fig)
    for _, r in summ.iterrows():
        sig = det[(det["Dynasty"] == r["Dynasty"])
                  & (det["d_km"] == r["Peak_d_km"])]["Significant"]
        put("Spatial patterns", "Ripley's L peak scale (km)", r["Dynasty"],
            gl, r["Peak_d_km"], "", bool(sig.iloc[0]) if len(sig) else "")

# ---------- 4) SDE 面积比 ----------
print("[4/8] SDE 面积比三档 …")
for g, gl in TRACKS:
    fig, dsde, _ = C.sde_analysis(g)
    plt.close(fig)
    a = dsde.set_index("Dynasty")
    area = math.pi * a["MajorAxis_km"] * a["MinorAxis_km"]
    for n_, d_ in [("Yuan", "Tang & Song"), ("Ming", "Yuan"), ("Qing", "Ming")]:
        put("Spatial patterns", "SDE area ratio", f"{n_}/{d_}", gl,
            round(float(area[n_] / area[d_]), 3))

# ---------- 5) 五因子选择效应 r（综合切片） ----------
print("[5/8] 地理选择效应 r 三档 …")
for g, gl in TRACKS:
    fig, df_st, _, _ = C.univariate_analysis(g)
    plt.close(fig)
    sub = df_st[df_st["切片"] == "综合"]
    for _, r in sub.iterrows():
        put("Cultural–geographical associations",
            f"{r['因子']} (r)", "", gl, r["r"], r["p"])

# ---------- 6) M2 文化变量 IRR 三档 ----------
print("[6/8] NB2 M2 IRR 三档 …")
from scipy import stats as _st
for g, gl in TRACKS:
    pan = C._mech_panel323(g)
    fit, cse, build_X = C._nb2_suite(pan)
    CUL2 = ["ln1p存量", "ln1p进士同期"]
    Xd, nm, off = build_X(pan, C._GEO5 + CUL2, True)
    M = fit(Xd, off, "M2")
    se, V = cse(M, Xd, off)
    for term, en in [("ln1p存量", "Prior academy foundings (IRR)"),
                     ("ln1p进士同期", "Jinshi (IRR)")]:
        i = nm.index(term)
        b, s = M["th"][i], se[i]
        p = 2 * (1 - _st.norm.cdf(abs(b / s))) if s > 0 else np.nan
        put("Cultural–geographical associations", en, "", gl,
            round(float(math.exp(b)), 3), round(float(p), 5))

# ---------- 7) 邻近 clogit OR 三档（C2 全协变量轨） ----------
print("[7/8] 邻近 clogit OR 三档 …")
fig, Tm = C.mech_match_323(seed=42, extra_tracks=[(("A", "B"), "AB")])
plt.close(fig)
cl = Tm["clogit_match"]
for tag, gl in [("仅A", "A"), ("AB", "A+B"), ("ABC", "A+B+C")]:
    r = cl[(cl["口径"] == tag)
           & (cl["模型"] == "C2 匹配·+区位协变量")].iloc[0]
    put("Cultural–geographical associations",
        "Distance to prior academies (OR)", "", gl,
        r["距离翻倍OR"], r["p"])

# ---------- 8) 转换期 NB 与份额回归三档 ----------
print("[8/8] 转换期关联三档 …")
for g, gl in TRACKS:
    fig, dft = C.mech_transition_clean_323(g)
    plt.close(fig)
    for _, r in dft.iterrows():
        if r["面板"] == "(a) 绝对水平":
            put("Cultural–geographical associations",
                "Transition NB: prior stock", r["转换期"], gl, r["β"], r["p"])
        elif r["面板"] == "(b) 相对增速" and r["n县"]:
            put("Cultural–geographical associations",
                "Share regression: prior stock", r["转换期"], gl, r["β"], r["p"])

df = pd.DataFrame(rows)
df.to_csv(OUT / "table3_sensitivity_long.csv", index=False, encoding="utf-8-sig")

# 宽表（指标×时期 为行，三档为列，值带星号）
def _fmt(v, p, env):
    if v == "" or (isinstance(v, float) and np.isnan(v)):
        return ""
    star = ("***" if p != "" and p < 0.001 else
            "**" if p != "" and p < 0.01 else
            "*" if p != "" and p < 0.05 else "")
    plus = "+" if env is True else ""
    return f"{v}{star}{plus}"

wide = []
for (sec, ind, per), grp in df.groupby(["部分", "指标", "时期变量"],
                                       sort=False):
    row = {"Indicator": ind, "Period": per}
    for _, r in grp.iterrows():
        row[r["口径"]] = _fmt(r["值"], r["p"], r["包络显著"])
    wide.append(row)
dfw = pd.DataFrame(wide)
dfw.to_csv(OUT / "table3_sensitivity_wide.csv", index=False, encoding="utf-8-sig")
print("\n[table3] 宽表预览：")
print(dfw.to_string(index=False))
