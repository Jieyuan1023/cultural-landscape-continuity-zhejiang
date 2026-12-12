# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats as st
import shuyuan_core as C

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)

def mundlak_fit(pan):
    pan_m = pan.copy()
    pan_m["存量_县均"] = pan_m.groupby("现代县")["ln1p存量"].transform("mean")
    pan_m["进士_县均"] = pan_m.groupby("现代县")["ln1p进士同期"].transform("mean")
    fit, cse, _ = C._nb2_suite(pan_m)
    cols = [np.ones(len(pan_m))]
    names = ["截距"]
    for d in ["唐宋", "明", "清"]:
        cols.append((pan_m["时期"] == d).values.astype(float))
        names.append(f"时期_{d}")
    cols.append(pan_m["ln_面积_km2"].values)
    names.append("ln面积")
    for c in C._GEO5:
        cols.append(pan_m[c].values)
        names.append(c)
    for c in ["ln1p存量", "存量_县均", "ln1p进士同期", "进士_县均"]:
        cols.append(pan_m[c].values.astype(float))
        names.append(c)
    Xd = np.column_stack(cols)
    M = fit(Xd, None, "")
    M["se"], M["V"] = cse(M, Xd, None)
    return M, names

rows = []
for grades, tag, n_pts in [(("A",), "A", 293), (("A", "B"), "A+B", 1035),
                           (("A", "B", "C"), "A+B+C", 1124)]:
    pan = C._mech_panel323(grades)
    M, names = mundlak_fit(pan)
    for nm, lab in [("ln1p存量", "存量·县内(组内)"), ("存量_县均", "存量·县际(组间差)"),
                    ("ln1p进士同期", "进士·县内(组内)"), ("进士_县均", "进士·县际(组间差)")]:
        i = names.index(nm)
        b, s = float(M["th"][i]), float(M["se"][i])
        z = b / s if s > 0 else np.nan
        p = float(2 * (1 - st.norm.cdf(abs(z)))) if np.isfinite(z) else np.nan
        lo, hi = np.exp(b - 1.96 * s), np.exp(b + 1.96 * s)
        rows.append({"口径": tag, "点位数": n_pts, "面板n": len(pan), "项": lab,
                     "β": round(b, 4), "SE": round(s, 4), "IRR": round(np.exp(b), 3),
                     "IRR_95%CI": f"[{lo:.3f}, {hi:.3f}]", "p": round(p, 4)})
    idx = [names.index(c) for c in ["存量_县均", "进士_县均"]]
    bg = np.array([M["th"][j] for j in idx])
    Vg = M["V"][np.ix_(idx, idx)]
    w = float(bg @ np.linalg.pinv(Vg) @ bg)
    pw = 1 - st.chi2.cdf(w, 2)
    rows.append({"口径": tag, "点位数": n_pts, "面板n": len(pan),
                 "项": "Wald H0: 县均项=0", "β": f"χ²(2)={w:.2f}",
                 "SE": f"p={pw:.2e}", "IRR": "", "IRR_95%CI": "", "p": ""})

df = pd.DataFrame(rows)
df.to_csv(OUT / "tab_mundlak_calibers.csv", index=False, encoding="utf-8-sig")
for tag in ["A", "A+B", "A+B+C"]:
    s = df[(df["口径"] == tag) & (df["项"] == "存量·县内(组内)")].iloc[0]
    t = df[(df["口径"] == tag) & (df["项"] == "存量·县际(组间差)")].iloc[0]
    print(f"[tab03] {tag}: 县内 β={s['β']}（p={s['p']}）；县际 β={t['β']}（p={t['p']}）")
