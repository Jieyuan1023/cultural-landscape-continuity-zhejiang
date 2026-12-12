# -*- coding: utf-8 -*-
"""一键复现入口：按顺序运行全部图表脚本，并与论文基线数字核对。

用法：
    python run_all.py              # 全部运行
    python run_all.py --skip-heavy # 跳过重模拟脚本（fig10、tab05）

产物统一输出到 ../output/。
"""
import math
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "output"

SCRIPTS = [
    ("fig03_founding_lineage.py",  "Fig.3 历史演化三联图", False),
    ("fig04_spatial_pattern.py",   "Fig.4 空间格局九宫格（KDE＋冷热点＋SDE）", False),
    ("fig05_cluster.py",           "Fig.5 集聚程度与多尺度格局（NNI＋Ripley）", False),
    ("fig06_selection.py",         "Fig.6 地理选择三联图", False),
    ("fig07_chain.py",             "Fig.7 文化证据链", False),
    ("fig08_mechanism.py",         "Fig.8 转换期关联与创建主体", False),
    ("fig09_proximity.py",         "Fig.9 邻近关系（clogit）", False),
    ("fig10_uncertainty.py",       "Fig.10 不确定性模拟（重）", True),
    ("tab01_nb2_nested.py",        "表：嵌套主模型 M0/M1/M2", False),
    ("tab02_mundlak.py",           "表：Mundlak 分解", False),
    ("tab03_mundlak_calibers.py",  "表：三档证据口径 Mundlak", False),
    ("tab04_population_control.py", "表：人口控制对照", False),
    ("tab05_table3_sensitivity.py", "Table 3 口径敏感性汇总（重）", True),
]

def _close(a, b, tol=5e-3, rel=5e-3) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= max(tol, rel * abs(b))

def verify() -> list:
    c = []

    def add(name, got, want, **kw):
        c.append((name, got, want, _close(got, want, **kw)))

    # Fig.3 历代新建合计
    fs = pd.read_csv(OUT / "tab_founding_stats.csv")
    got = int(fs["新建"].sum())
    c.append(("Fig.3 历代新建合计", got, 1124, got == 1124))
    # Fig.4 全局 Moran's I（A+B+C，71 县）
    mo = pd.read_csv(OUT / "tab04_moran_global.csv")
    for d, want in [("Tang & Song Dynasties", 0.061), ("Yuan Dynasty", 0.071),
                    ("Ming Dynasty", -0.017), ("Qing Dynasty", 0.115)]:
        got = float(mo.loc[mo["Dynasty"] == d, "Moran_I"].iloc[0])
        add(f"Fig.4 Moran {d[:12]}", got, want)
    # Fig.4 质心迁移距离
    mig = pd.read_csv(OUT / "tab04_centroid_migration.csv")
    for m, want in [("Tang & Song→Yuan", 31.2), ("Yuan→Ming", 21.3),
                    ("Ming→Qing", 22.8)]:
        got = float(mig.loc[mig["Migration"] == m, "Distance_km"].iloc[0])
        add(f"Fig.4 迁移 {m[:12]}", got, want, tol=0.051)
    # Fig.5 NNI（A+B+C）
    nni = pd.read_csv(OUT / "tab05_nni.csv")
    for d, want in [("Tang & Song Dynasties", 0.681), ("Yuan Dynasty", 0.884),
                    ("Ming Dynasty", 0.532), ("Qing Dynasty", 0.482)]:
        got = float(nni.loc[nni["Dynasty"] == d, "R"].iloc[0])
        add(f"Fig.5 NNI {d[:12]}", got, want)
    # Fig.5 Ripley 峰值尺度（A+B+C）
    rip = pd.read_csv(OUT / "tab05_ripley_summary.csv")
    for d, want in [("Tang & Song Dynasties", 17.5), ("Yuan Dynasty", 28.5),
                    ("Ming Dynasty", 2.0), ("Qing Dynasty", 3.5)]:
        got = float(rip.loc[rip["Dynasty"] == d, "Peak_d_km"].iloc[0])
        add(f"Fig.5 峰值 {d[:12]}", got, want, tol=0.51)
    # Fig.6 综合切片效应量 r（A+B 点位口径）
    uni = pd.read_csv(OUT / "tab06_univariate.csv")
    for f, want in [("Elevation (m)", 0.500), ("Slope (°)", 0.559),
                    ("Relief (m)", 0.534), ("Dist. to river 1820 (km)", 0.320),
                    ("Dist. to county seat (km)", 0.463)]:
        r = uni[(uni["切片"] == "综合") & (uni["因子"] == f)]
        add(f"Fig.6 综合 {f[:18]}", float(r.iloc[0]["r"]) if len(r) else math.nan,
            want, tol=0.02, rel=0.02)
    # 表：M2 主模型
    coef = pd.read_csv(OUT / "tab_nb2_coef.csv")
    m2 = coef[coef["模型"].str.startswith("M2")]
    for term, col, want in [("ln1p存量", "β", 0.3930), ("ln1p存量", "IRR", 1.481),
                            ("ln1p进士同期", "β", 0.1746)]:
        r = m2[m2["项"] == term]
        add(f"M2 {term} {col}", float(r.iloc[0][col]) if len(r) else math.nan, want)
    # 表：Mundlak 分解
    mun = pd.read_csv(OUT / "tab_mundlak.csv")
    for key, want in [("组内", -0.5345), ("组间", 1.587)]:
        r = mun[mun["项"].str.contains(key)]
        add(f"Mundlak 存量·{key} β",
            float(r.iloc[0]["β"]) if len(r) else math.nan, want)
    # 表：三档口径 Mundlak
    cal = pd.read_csv(OUT / "tab_mundlak_calibers.csv")
    for tag, w_in, w_bt in [("A", -1.0336, 2.5518), ("A+B", -0.5544, 1.5659),
                            ("A+B+C", -0.5345, 1.5870)]:
        for lab, want in [("存量·县内(组内)", w_in), ("存量·县际(组间差)", w_bt)]:
            r = cal[(cal["口径"] == tag) & (cal["项"] == lab)]
            add(f"{tag} {lab} β",
                float(r.iloc[0]["β"]) if len(r) else math.nan, want)
    # Table 3 抽查（A+B+C 列）：NNI / IRR / OR / 转换期
    t3 = pd.read_csv(OUT / "table3_sensitivity_long.csv").fillna(
        {"时期变量": ""})
    def _t3(ind, per, want, **kw):
        r = t3[(t3["指标"] == ind) & (t3["时期变量"] == per)
               & (t3["口径"] == "A+B+C")]
        add(f"Table3 {ind[:16]} {per[:10]}",
            float(r.iloc[0]["值"]) if len(r) else math.nan, want, **kw)
    _t3("NNI", "Tang & Song Dynasties", 0.681)
    _t3("Moran's I", "Qing Dynasty", 0.115)
    _t3("Ripley's L peak scale (km)", "Tang & Song Dynasties", 17.5, tol=0.51)
    _t3("SDE area ratio", "Yuan/Tang & Song", 1.069)
    _t3("Prior academy foundings (IRR)", "", 1.481)
    _t3("Jinshi (IRR)", "", 1.191)
    _t3("Distance to prior academies (OR)", "", 0.390)
    _t3("Dist. to county seat (km) (r)", "", 0.500, tol=0.02, rel=0.02)
    _t3("Transition NB: prior stock", "唐宋→元", 0.607, tol=0.02, rel=0.02)
    _t3("Transition NB: prior stock", "明→清", 0.501, tol=0.02, rel=0.02)
    _t3("Share regression: prior stock", "明→清", -0.304, tol=0.02, rel=0.05)
    return c

def main() -> int:
    skip_heavy = "--skip-heavy" in sys.argv
    n_fail = 0
    for name, desc, heavy in SCRIPTS:
        if heavy and skip_heavy:
            print(f"[SKIP] {name} — {desc}（--skip-heavy）")
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, name], cwd=HERE,
                           capture_output=True, text=True)
        dt = time.time() - t0
        ok = r.returncode == 0
        if not ok:
            n_fail += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name} — {desc}（{dt:.0f}s）")
        if r.stdout.strip():
            for line in r.stdout.strip().splitlines():
                print(f"      {line}")
        if not ok:
            print("      ---- stderr（末 15 行）----")
            for line in r.stderr.strip().splitlines()[-15:]:
                print(f"      {line}")
            print("前一个脚本失败，停止执行后续脚本。")
            break

    print()
    print("=" * 60)
    if n_fail:
        print(f"有脚本执行失败（{n_fail} 个），跳过数字核对。")
        print("=" * 60)
        return 1
    if skip_heavy:
        print("注意：--skip-heavy 模式下数字核对仅覆盖已运行脚本的产物。")

    checks = verify()
    print("数字核对（与论文基线比对）：")
    n_bad = 0
    for name, got, want, ok in checks:
        if not ok:
            n_bad += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:32s} 实测={got}  期望≈{want}")
    print("=" * 60)
    if n_bad == 0:
        print(f"全部通过：脚本执行成功，{len(checks)} 项关键数字全部吻合。")
        print("产物见 ../output/。")
    else:
        print(f"{n_bad} 项数字与基线不符，请检查数据文件或环境。")
    print("=" * 60)
    return 0 if n_bad == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
