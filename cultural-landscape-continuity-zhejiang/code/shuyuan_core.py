# -*- coding: utf-8 -*-
import io
import json
import math
import re
import warnings
from pathlib import Path
from pathlib import Path as _Path

MM2PT = 72.0 / 25.4  # mm → PDF points

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent / "data"
P_ACADEMY    = BASE / "耦合数据" / "分析总表" / "书院点位因子表.csv"        # 书院点位因子表（衍生数据）
P_MASTER     = BASE / "书院数据" / "01_主数据" / "浙江历史书院名录_定位结果.csv"  # 名录·定位分级（衍生数据）
P_COUNTY     = BASE / "耦合数据" / "分析总表" / "县域因子表.csv"            # 县域因子表（进士/府人口等）
P_COUNTY_GEO = BASE / "耦合数据" / "分析总表" / "县域地理指标_重建_v1.csv"  # 县域地理指标（30m DEM 重建）
P_BOUNDARY   = BASE / "耦合数据" / "行政边界" / "浙江县级边界.geojson"      # 浙江县级边界
P_LINEAGE    = BASE / "耦合数据" / "RQ1格局" / "传承书院_跨朝代.csv"        # 跨朝代传承书院 133 组
DEM_IMG      = str(BASE / "dem_hillshade.png")         # 山体阴影底图（论文 KDE 图垫底层）
DEM_BOUNDS   = [117.8, 26.11648, 123.2, 31.5]          # [W, S, E, N]

# ---- 人口控制开关（默认关闭＝论文基线口径；tab04 脚本演示开启后的稳健性） ----
_POP_CTRL = {"on": False}

def set_population_control(on):
    _POP_CTRL["on"] = bool(on)

P_ACADEMY  = BASE / "耦合数据" / "分析总表" / "书院点位因子表.csv"

P_MASTER   = BASE / "书院数据" / "01_主数据" / "浙江历史书院名录_定位结果.csv"  # 档案卡详情来源

P_FOUNDER_MANUAL = BASE / "书院数据" / "01_主数据" / "创建主体_人工校订.csv"  # 人工核查：纪念类52条＋寺院类105条（2026-10-17）

P_VILLAGE  = BASE / "耦合数据" / "传统村落" / "浙江省中国传统村落名录_六批701村_含坐标.xlsx"

P_GUDAO    = BASE / "耦合数据" / "古道" / "浙江古道_空间化_OSM.geojson"

P_BOUNDARY = P_BOUNDARY

P_COUNTY   = BASE / "耦合数据" / "分析总表" / "县域因子表.csv"

P_COUNTY_GEO = BASE / "耦合数据" / "分析总表" / "县域地理指标_重建_v1.csv"  # 3.2.2 新口径

P_YILU     = BASE / "耦合数据" / "CHGIS" / "浙江相关_明代驿路.geojson"

P_LINEAGE  = BASE / "耦合数据" / "RQ1格局" / "传承书院_跨朝代.csv"

_PROJ_TF = {}

def _proj_transformers():
    if "fwd" not in _PROJ_TF:
        from pyproj import Transformer
        _crs = ("+proj=tmerc +lat_0=0 +lon_0=120.5 +k=1 +x_0=500000 +y_0=0 "
                "+ellps=GRS80 +units=m +no_defs")
        _PROJ_TF["fwd"] = Transformer.from_crs("EPSG:4326", _crs, always_xy=True)
        _PROJ_TF["inv"] = Transformer.from_crs(_crs, "EPSG:4326", always_xy=True)
    return _PROJ_TF["fwd"], _PROJ_TF["inv"]

def ll2xy_m(lon, lat):
    fwd, _ = _proj_transformers()
    return fwd.transform(lon, lat)

def ll2xy_km(lon, lat):
    x, y = ll2xy_m(lon, lat)
    return np.asarray(x, dtype=float) / 1000.0, np.asarray(y, dtype=float) / 1000.0

def xy2ll_km(x_km, y_km):
    _, inv = _proj_transformers()
    lo, la = inv.transform(np.asarray(x_km, dtype=float) * 1000.0,
                           np.asarray(y_km, dtype=float) * 1000.0)
    return np.asarray(lo, dtype=float), np.asarray(la, dtype=float)

DYN_COLOR = {  # 朝代配色
    "宋及宋以前": [31, 119, 180],
    "元":         [148, 103, 189],
    "明":         [44, 160, 44],
    "清":         [214, 39, 40],
}

GRADE_RADIUS = {"A": 7, "B": 5.5, "C": 4.5, "D": 3.5}  # 精度等级 → 点半径（像素，不随缩放变化）

DYN_ORDER = ["宋及宋以前", "元", "明", "清"]

def load_academies() -> pd.DataFrame:
    df = pd.read_csv(P_ACADEMY, encoding="utf-8-sig")
    df = df.dropna(subset=["经度", "纬度"]).copy()
    df = df[~df["朝代"].isin(["明清（明建清名）", "南朝·刘宋"])].copy()
    # 并入主数据的考证字段（府/州、历史县、现代位置考证、定位推演证据、来源）
    master = pd.read_csv(
        P_MASTER, encoding="utf-8-sig",
        usecols=["ID", "府/州", "历史县", "modern_place", "location_evidence", "source", "证据来源类型"],
    )
    df = df.merge(master, on="ID", how="left")
    # 并入传承链（同名同县跨朝代书院）
    if P_LINEAGE.exists():
        lin = pd.read_csv(P_LINEAGE, encoding="utf-8-sig")
        lin_map = dict(zip(lin["书院|县"], lin["传承链"]))
        df["_lk"] = df["书院名称"].str.strip() + "|" + df["现代县"].fillna("").str.strip()
        df["传承链"] = df["_lk"].map(lin_map)
        df = df.drop(columns=["_lk"])
    df["_c"] = df["朝代"].map(DYN_COLOR).apply(lambda v: v if isinstance(v, list) else [120, 120, 120])
    df["_r"] = df["精度等级"].map(GRADE_RADIUS).fillna(4)
    df["标签"] = ("<b>" + df["书院名称"].fillna("") + "</b>"
                  + "<br/>朝代：" + df["朝代"].fillna("")
                  + "　等级：" + df["精度等级"].fillna("")
                  + "<br/>现代县：" + df["现代县"].fillna(""))
    df["_label"] = ""
    return df

def _load_points() -> pd.DataFrame:
    sy = pd.read_csv(P_MASTER, encoding="utf-8-sig")
    sy = sy[~sy["朝代"].isin(["明清（明建清名）", "南朝·刘宋"])].copy()
    sy = sy.dropna(subset=["经度", "纬度"]).copy()
    fac = pd.read_csv(P_ACADEMY, encoding="utf-8-sig")
    fcols = ["ID"] + [c for c in fac.columns if c not in sy.columns and c != "ID"]
    sy = sy.merge(fac[fcols], on="ID", how="left")
    return sy

DYN_KEY = {"宋及宋以前": "宋", "元": "元", "明": "明", "清": "清"}  # 界面朝代 → 因子表列后缀

def _boundary_units():
    data = json.loads(P_BOUNDARY.read_text(encoding="utf-8"))
    units = {}
    for ft in data["features"]:
        name = ft["properties"].get("name", "")
        city = (ft["properties"].get("city") or "").replace("市", "")
        geom = ft["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        if name in _ALL_UNITS:
            key = name
        elif f"{city}主城区" in _MAIN_UNITS:
            key = f"{city}主城区"
        else:
            key = name
        units.setdefault(key, []).extend(polys)
    return units

_FACTOR_UNITS = pd.read_csv(P_COUNTY, encoding="utf-8-sig", usecols=["现代县"])["现代县"].tolist()

_ALL_UNITS = set(_FACTOR_UNITS)

_MAIN_UNITS = {u for u in _FACTOR_UNITS if u.endswith("主城区")}

DYN_EN = {"宋及宋以前": "Tang & Song dynasties\n(618–1279)", "元": "Yuan dynasty\n(1271–1368)",
          "明": "Ming dynasty\n(1368–1644)", "清": "Qing dynasty\n(1644–1912)"}

DYN_YEARS = {"宋及宋以前": 319, "元": 97, "明": 276, "清": 268}  # 创建率年幅口径：首档虽含个别唐代始建（最早723年，≤5处），97%以上为宋代始建，年幅仍按宋代 960–1279=319 年计

DYN_REMAP = {"明清（明建清名）": "明", "南朝·刘宋": "宋及宋以前"}

def founding_stats():
    m = _load_points()
    m = m[m["精度等级"].isin(["A", "B", "C"])]
    dyn = m["朝代"]
    dyn = dyn[dyn.isin(DYN_ORDER)]
    new = dyn.value_counts().reindex(DYN_ORDER)
    stats = pd.DataFrame({
        "朝代": DYN_ORDER,
        "新建": new.values,
        "年数": [DYN_YEARS[d] for d in DYN_ORDER],
    })
    stats["年均创建率"] = (stats["新建"] / stats["年数"]).round(2)  # 列名沿用，处/年
    stats["累计存量上限"] = stats["新建"].cumsum()
    return stats

def _draw_founding(ax, stats):
    import matplotlib.patheffects as pe
    from matplotlib.patches import Patch
    DYN_BAR = {"宋及宋以前": "#4E79A7", "元": "#76B7B2", "明": "#59A14F", "清": "#F28E2B"}
    C_RATE, C_STOCK = "#E15759", "#444444"
    HALO = [pe.withStroke(linewidth=2.2, foreground="white")]  # 白描边防压线

    x = np.arange(len(stats))
    labels = [DYN_EN[d] for d in stats["朝代"]]
    ymax1, ymax2 = 1350, 230  # 右轴=每百年创建率(%)，线全程位于存量线上方
    pct = stats["年均创建率"] * 100  # 0.59处/年 → 59（每百年新建数）

    ax.bar(x, stats["新建"], width=0.5,
           color=[DYN_BAR[d] for d in stats["朝代"]], edgecolor="none", zorder=2)
    for xi, v in zip(x, stats["新建"]):
        ax.text(xi, v - 18, f"{v:,}", ha="center", va="top", fontsize=6.5,
                color="white", fontweight="bold")  # 数字一律标在柱子内部
    ax.plot(x, stats["累计存量上限"], "-s", color=C_STOCK, lw=1.3, ms=3.5,
            markerfacecolor="white", markeredgewidth=1.1,
            label="Cumulative stock (upper bound)", zorder=3)
    for xi, v in zip(x, stats["累计存量上限"]):
        if v == stats["新建"].iloc[xi]:
            continue  # 与柱标同值，不重复标
        ax.text(xi, v - 60, f"{v:,}", ha="center", va="top", fontsize=6, color=C_STOCK,
                path_effects=HALO)  # 标在存量点下方，避开创建率虚线
    ax.set_ylabel("Number of academies", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, ymax1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#333333")

    ax2 = ax.twinx()
    ax2.plot(x, pct, "--o", color=C_RATE, lw=1.3, ms=3.5,
             markerfacecolor="white", markeredgewidth=1.1,
             label="Founding rate per century", zorder=4)
    for xi, v in zip(x, pct):
        ax2.text(xi, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=6,
                 color=C_RATE, path_effects=HALO)  # 标注一律在圆圈正上方
    ax2.set_ylabel("Founding rate (academies per century)", fontsize=7)
    ax2.tick_params(axis="y", colors="#333333")
    ax2.set_ylim(0, ymax2)
    ax2.spines[["top"]].set_visible(False)

    h = [Patch(fc="#999999", label="Newly founded academies (bars)")]
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h + h1 + h2, [h[0].get_label()] + l1 + l2,
              loc="upper left", frameon=False, fontsize=6)
    return ax2

def fig_founding_rate(stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
    })
    fig, ax = plt.subplots(figsize=(160 / 25.4, 90 / 25.4))
    _draw_founding(ax, stats)
    fig.tight_layout(pad=0.4)
    return fig

COUNTY2CITY = {  # 现代区县 → 地级市（覆盖传承表 61 个区县）
    "上城区": "杭州", "拱墅区": "杭州", "西湖区": "杭州", "余杭区": "杭州",
    "临安区": "杭州", "建德市": "杭州", "桐庐县": "杭州", "淳安县": "杭州",
    "海曙区": "宁波", "江北区": "宁波", "镇海区": "宁波", "鄞州区": "宁波",
    "奉化区": "宁波", "余姚市": "宁波", "慈溪市": "宁波", "宁海县": "宁波", "象山县": "宁波",
    "鹿城区": "温州", "瓯海区": "温州", "乐清市": "温州", "瑞安市": "温州",
    "平阳县": "温州", "泰顺县": "温州",
    "南湖区": "嘉兴", "嘉善县": "嘉兴", "平湖市": "嘉兴", "海宁市": "嘉兴", "桐乡市": "嘉兴",
    "吴兴区": "湖州", "南浔区": "湖州", "德清县": "湖州", "长兴县": "湖州", "安吉县": "湖州",
    "越城区": "绍兴", "柯桥区": "绍兴", "上虞区": "绍兴", "嵊州市": "绍兴", "新昌县": "绍兴",
    "婺城区": "金华", "兰溪市": "金华", "东阳市": "金华", "永康市": "金华", "浦江县": "金华",
    "柯城区": "衢州", "江山市": "衢州", "开化县": "衢州", "龙游县": "衢州",
    "定海区": "舟山", "岱山县": "舟山",
    "临海市": "台州", "黄岩区": "台州", "温岭市": "台州", "仙居县": "台州",
    "莲都区": "丽水", "龙泉市": "丽水", "青田县": "丽水", "缙云县": "丽水",
    "遂昌县": "丽水", "松阳县": "丽水", "景宁畲族自治县": "丽水", "庆元县": "丽水",
}

CITY_EN = {"杭州": "Hangzhou", "宁波": "Ningbo", "温州": "Wenzhou", "嘉兴": "Jiaxing",
           "湖州": "Huzhou", "绍兴": "Shaoxing", "金华": "Jinhua", "衢州": "Quzhou",
           "舟山": "Zhoushan", "台州": "Taizhou", "丽水": "Lishui"}

def lineage_stats():
    t = pd.read_csv(P_LINEAGE, encoding="utf-8-sig")
    t.columns = ["name_county", "chain"]
    t["county"] = t["name_county"].str.split("|").str[1]
    t["dynasties"] = t["chain"].str.split("→")
    t["span"] = t["dynasties"].str.len()

    # 分母统一取 A+B+C=1124 口径的各朝新建数（与 founding_stats 一致）
    _abc = _load_points()
    _abc = _abc[_abc["精度等级"].isin(["A", "B", "C"])]
    _vc = _abc["朝代"].value_counts()
    newly = {"宋": int(_vc.get("宋及宋以前", 0)),
             "元": int(_vc.get("元", 0)),
             "明": int(_vc.get("明", 0)),
             "清": int(_vc.get("清", 0))}
    trans = []
    for a, b in [("宋", "元"), ("元", "明"), ("明", "清")]:
        n = int(t["dynasties"].apply(lambda s: a in s and b in s).sum())
        trans.append({"朝代对": f"{a}→{b}", "存续数": n,
                      "存续率%": round(n / newly[a] * 100, 1)})
    trans = pd.DataFrame(trans)

    cnt = t.copy()
    cnt["city"] = cnt["county"].map(COUNTY2CITY)
    g = cnt.groupby("city").agg(
        total=("span", "size"),
        n2=("span", lambda s: int((s == 2).sum())),
        n3=("span", lambda s: int((s == 3).sum())),
        n4=("span", lambda s: int((s == 4).sum())),
    )
    g = g.sort_values(["total", "n4", "n3"], ascending=False)
    g = g.iloc[::-1]  # 横向条形图：最大者在最上
    g["en"] = [CITY_EN[c] for c in g.index]
    return {"trans": trans, "county": g.reset_index(names="市"),
            "n_total": len(t), "n_span4": int((t["span"] == 4).sum())}

def _draw_persistence(a1, st):
    import matplotlib.patheffects as pe
    HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
    DYN_C = {"元": "#76B7B2", "明": "#59A14F", "清": "#F28E2B"}
    C_RATE = "#E15759"
    TRANS_EN = {"宋→元": "Tang&Song→Yuan", "元→明": "Yuan→Ming", "明→清": "Ming→Qing"}

    tr = st["trans"]
    x = np.arange(len(tr))
    later = [p.split("→")[1] for p in tr["朝代对"]]
    a1.bar(x, tr["存续数"], width=0.5, color=[DYN_C[d] for d in later],
           edgecolor="none", zorder=2)
    for xi, v in zip(x, tr["存续数"]):
        a1.text(xi, v - 2.5, str(v), ha="center", va="top", fontsize=6.5,
                color="white", fontweight="bold")
    a1.set_xticks(x)
    a1.set_xticklabels([TRANS_EN[p] for p in tr["朝代对"]], fontsize=6.5)
    a1.set_ylabel("Academies persisting across transition", fontsize=7)
    a1.set_ylim(0, 76)
    a1.spines[["top", "right"]].set_visible(False)
    a1.tick_params(colors="#333333")
    a2 = a1.twinx()
    a2.plot(x, tr["存续率%"], "--o", color=C_RATE, lw=1.3, ms=3.5,
            markerfacecolor="white", markeredgewidth=1.1,
            label="Continuation rate", zorder=4)
    for xi, v in zip(x, tr["存续率%"]):
        # 标签一律放圆点正上方（ylim 44 为峰值 40.0 预留了上方空间）
        a2.text(xi, v + 2.4, f"{v}%", ha="center", va="bottom",
                fontsize=6, color=C_RATE, path_effects=HALO)
    a2.set_ylabel("Continuation rate (% of newly founded)", fontsize=7)
    a2.set_ylim(0, 44)  # 存续率线全程在柱上方，不与柱相交（元→明 40.0%）
    a2.tick_params(axis="y", colors="#333333")
    a2.spines[["top"]].set_visible(False)
    a2.legend(loc="upper left", frameon=False, fontsize=6)
    return a2

def _draw_centers(b1, st):
    cy = st["county"]
    y = np.arange(len(cy))
    b1.barh(y, cy["n2"], height=0.62, color="#C6DBEF", edgecolor="none",
            label="2 dynasties", zorder=2)
    b1.barh(y, cy["n3"], left=cy["n2"], height=0.62, color="#6BAED6",
            edgecolor="none", label="3 dynasties", zorder=2)
    b1.barh(y, cy["n4"], left=cy["n2"] + cy["n3"], height=0.62, color="#2171B5",
            edgecolor="none", label="4 dynasties", zorder=2)
    for yi, tot in zip(y, cy["total"]):
        b1.text(tot + 0.15, yi, str(tot), va="center", fontsize=6, color="#444444")
    b1.set_yticks(y)
    b1.set_yticklabels(cy["en"], fontsize=6.5)
    b1.set_xlabel("Lineage academies (groups)", fontsize=7)
    b1.set_xlim(0, cy["total"].max() * 1.18)
    b1.spines[["top", "right"]].set_visible(False)
    b1.tick_params(colors="#333333")
    b1.legend(loc="lower right", frameon=False, fontsize=6)

def _pale(hexc, f=0.40):
    from matplotlib.colors import to_rgb as _tr, to_hex as _th
    r, g, b = _tr(hexc)
    return _th((r + (1 - r) * (1 - f), g + (1 - g) * (1 - f), b + (1 - b) * (1 - f)))

def _mpl_rc():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
    })
    return plt

def fig_combined(stats, st):
    plt = _mpl_rc()
    fig = plt.figure(figsize=(160 / 25.4, 152 / 25.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], width_ratios=[1, 1.15],
                          hspace=0.42, wspace=0.42)
    ax_top = fig.add_subplot(gs[0, :])
    a1 = fig.add_subplot(gs[1, 0])
    b1 = fig.add_subplot(gs[1, 1])
    _draw_founding(ax_top, stats)
    _draw_persistence(a1, st)
    _draw_centers(b1, st)
    ax_top.text(-0.06, 1.02, "(a)", transform=ax_top.transAxes, fontsize=9,
                fontweight="bold", va="bottom")
    a1.text(-0.28, 1.02, "(b)", transform=a1.transAxes, fontsize=9,
            fontweight="bold", va="bottom")
    b1.text(-0.22, 1.02, "(c)", transform=b1.transAxes, fontsize=9,
            fontweight="bold", va="bottom")
    fig.tight_layout(pad=0.4)
    return fig

def fig_to_bytes(fig, fmt, dpi=600):
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    return buf.getvalue()

def fig_kde_dynasty(grades=("A", "B"), bw_km=20.0, gamma=1.1, cmap_name=None, lab0=0, axs=None):
    import math as _math
    import json as _json
    import numpy as _np
    from scipy.stats import gaussian_kde as _gkde
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    from matplotlib.path import Path as _MplPath
    from shapely.geometry import shape as _shape, Polygon as _Poly
    from shapely.ops import unary_union as _uu

    plt = _mpl_rc()
    KM_LAT = 111.0
    KL = 111.0 * _math.cos(_math.radians(29.0))

    sy = _load_points()
    ab = sy[sy["精度等级"].isin(list(grades))].copy()

    gj = _json.load(open(P_BOUNDARY, encoding="utf-8-sig"))
    county_rings = []
    for ft in gj["features"]:
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            county_rings.append(_np.array(poly[0]))
    county_areas = [abs(_Poly(r).area) for r in county_rings]
    _prov = _uu([_shape(f["geometry"]) for f in gj["features"]])
    prov_rings, prov_islets = [], []
    for _g in ([_prov] if _prov.geom_type == "Polygon" else list(_prov.geoms)):
        # 面积 ≤0.002°² 的小岛（舟山群岛、台州温州外海岛屿等）单独收集，
        (prov_rings if _g.area > 0.002 else prov_islets).append(
            _np.array(_g.exterior.coords))

    xs = _np.concatenate([r[:, 0] for r in county_rings])
    ys = _np.concatenate([r[:, 1] for r in county_rings])
    xmin, xmax, ymin, ymax = xs.min(), xs.max(), ys.min(), ys.max()

    gx_km = _np.linspace((xmin - 117.8) * KL, (xmax - 117.8) * KL, 320)
    gy_km = _np.linspace((ymin - 27.0) * KM_LAT, (ymax - 27.0) * KM_LAT, 300)
    GX, GY = _np.meshgrid(gx_km, gy_km)
    GLON = GX / KL + 117.8
    GLAT = GY / KM_LAT + 27.0
    pts = _np.vstack([GLON.ravel(), GLAT.ravel()]).T
    mask = _np.zeros(len(pts), dtype=bool)
    for r in county_rings:
        mask |= _MplPath(r).contains_points(pts)
    mask = mask.reshape(GLON.shape)

    DYN = [("宋及宋以前", "Tang & Song (618\u20131279)"),
           ("元", "Yuan (1271\u20131368)"),
           ("明", "Ming (1368\u20131644)"), ("清", "Qing (1644\u20131912)")]

    def _sub(d):
        m = {"宋及宋以前": ["宋及宋以前", "南朝·刘宋"],
             "元": ["元"], "明": ["明", "明清（明建清名）"], "清": ["清"]}
        return ab[ab["朝代"].isin(m[d])]

    def _kde(sub):
        # 真·各向同性固定带宽高斯核（=ArcGIS「搜索半径 20km」口径）：
        # z(p) = Σ exp(-|p-x|²/2h²) / (2πh²)，四朝代/三口径共用同一把"圆规"，
        # 不随数据形状缩放（此前 scipy 标量 bw_method 会把带宽拉成 15.5~25.1km 椭圆）。
        xy = _np.array([[(lo - 117.8) * KL, (la - 27.0) * KM_LAT]
                        for lo, la in zip(sub["经度"], sub["纬度"])])
        gx, gy = GX.ravel(), GY.ravel()
        bw2 = bw_km ** 2
        z = _np.zeros(len(gx))
        for s in range(0, len(gx), 20000):  # 分块防内存峰值
            d2 = ((gx[s:s + 20000, None] - xy[None, :, 0]) ** 2
                  + (gy[s:s + 20000, None] - xy[None, :, 1]) ** 2)
            z[s:s + 20000] = _np.exp(-d2 / (2 * bw2)).sum(axis=1)
        z = z / (2 * _np.pi * bw2)        # Σ核 = 每 km² 点数（pdf×n）
        return z.reshape(GX.shape) * 1000  # 每 1000 km² 书院数

    Z = {}
    for d, _ in DYN:
        z = _kde(_sub(d))
        z[~mask] = _np.nan
        Z[d] = z
    vmax = 10.0  # 固定上限（数据峰值×0.85≈10.5），整体加深并固定色带刻度 0/2.5/5/7.5/10

    if cmap_name:
        cmap = plt.get_cmap(cmap_name)
    else:
        cmap = _LSC.from_list("kde", ["#f7fbff", "#c6dbef", "#6baed6",
                                      "#2171b5", "#08306b"])
    from matplotlib.colors import PowerNorm as _PN
    norm = _PN(gamma=gamma, vmin=0, vmax=vmax)  # gamma<1 提亮低密度区，增强波动感
    if axs is None:
        fig, axes = plt.subplots(2, 2, figsize=(174 / 25.4, 188 / 25.4))
        flat = list(axes.flat)
        _own = True
    else:
        flat = list(axs)
        fig = flat[0].figure
        _own = False
    _hs = plt.imread(DEM_IMG)  # 山体阴影垫底层
    for pi, (ax, (d, en)) in enumerate(zip(flat, DYN)):
        ax.set_facecolor("#fafafa")
        sub = _sub(d)
        # 地理纵横比 1/cos29°≈1.1434。注意 imshow 的 aspect 参数会【覆盖】axes
        # 纵横比："equal" 重置为 1、"auto" 放弃约束拉伸填满轴框（图面变胖 14%），
        ax.imshow(_hs, extent=[DEM_BOUNDS[0], DEM_BOUNDS[2],
                               DEM_BOUNDS[1], DEM_BOUNDS[3]],
                  origin="upper", zorder=1, aspect=KM_LAT / KL)
        ax.set_aspect(KM_LAT / KL)
        # 密度面：mask 外透明，低密度半透明，地形透出来
        zshow = _np.ma.masked_invalid(Z[d])
        ax.pcolormesh(GLON, GLAT, zshow, cmap=cmap, norm=norm,
                      shading="auto", zorder=2, alpha=0.78)
        for r, _a in zip(county_rings, county_areas):
            if _a > 0.002:
                ax.plot(r[:, 0], r[:, 1], color="#909090", lw=0.2, zorder=3)
            else:  # 小岛县界：细线勾出轮廓
                ax.plot(r[:, 0], r[:, 1], color="#909090", lw=0.15, zorder=3)
        for pr in prov_rings:
            ax.plot(pr[:, 0], pr[:, 1], color="#222222", lw=0.8, zorder=4)
        for pr in prov_islets:  # 海岛省界（海岸线）：细线勾出
            ax.plot(pr[:, 0], pr[:, 1], color="#222222", lw=0.3, zorder=4)
        ax.scatter(sub["经度"], sub["纬度"], s=3.2, c="#1a1a1a", alpha=0.85,
                   edgecolors="white", linewidths=0.25, zorder=5)
        # 上下留边与 SDE/冷热点面板统一（合成大图各面板框大小一致）
        ax.set_xlim(xmin - 0.08, xmax + 0.08)
        ax.set_ylim(ymin - 0.12, ymax + 0.14)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6); sp.set_color("#333333")
        # 面板字母 + 朝代标题：框内左上角同行
        ax.text(0.03, 0.97, f"({chr(97 + lab0 + pi)}) {en}\n(n={len(sub)})",
                transform=ax.transAxes, fontsize=7.5, fontweight="bold",
                va="top", color="#222222")
        # 指北针：经典细长三角针（左半白右半黑、底部向上凹口、顶端 N，整体收于框内）
        cx, cy, r0 = 0.935, 0.868, 0.070
        top, shy = cy + r0, cy - r0 * 0.45   # 肩部（针身最宽处）
        notch = shy + r0 * 0.22              # 底部凹口顶点（向上凹）
        w = r0 * 0.11
        ax.add_patch(plt.Polygon([(cx, top), (cx, notch), (cx - w, shy)],
                                 transform=ax.transAxes, closed=True,
                                 facecolor="white", edgecolor="#222222",
                                 lw=0.7, zorder=8, clip_on=False))
        ax.add_patch(plt.Polygon([(cx, top), (cx, notch), (cx + w, shy)],
                                 transform=ax.transAxes, closed=True,
                                 facecolor="#222222", edgecolor="#222222",
                                 lw=0.7, zorder=8, clip_on=False))
        ax.text(cx, top + 0.012, "N", transform=ax.transAxes, fontsize=7,
                fontweight="bold", ha="center", va="bottom", color="#222222")
        # 比例尺：黑白相间分段（0—50—100 km），右下角、图例正上方
        seg = 50 / KL
        x0, y0 = xmax - 0.25 - 2 * seg, ymin + 0.62   # 右下海面、图内图例正上方，避免叠压
        ax.add_patch(plt.Rectangle((x0, y0), seg, 0.05, facecolor="#222222",
                                   edgecolor="#222222", lw=0.6, zorder=8))
        ax.add_patch(plt.Rectangle((x0 + seg, y0), seg, 0.05, facecolor="white",
                                   edgecolor="#222222", lw=0.6, zorder=8))
        for xx, lab in [(x0, "0"), (x0 + seg, "50"), (x0 + 2 * seg, "100 km")]:
            ax.text(xx, y0 + 0.085, lab, ha="center", fontsize=5.5,
                    color="#222222", zorder=8)
        # 图内图例框（点=书院；粗线=省界；细线=县界）：右下角、比例尺正下方
        from matplotlib.lines import Line2D as _L2D
        handles = [_L2D([], [], marker="o", ls="", color="#222222", ms=2.5,
                        label="Academy"),
                   _L2D([], [], color="#222222", lw=0.8,
                        label="Province boundary"),
                   _L2D([], [], color="#909090", lw=0.5,
                        label="County boundary")]
        leg = ax.legend(handles=handles, loc="lower right",
                        bbox_to_anchor=(1.0, 0.008), fontsize=4.8,
                        frameon=True, edgecolor="#888888", framealpha=0.92,
                        borderpad=0.40, labelspacing=0.28, handlelength=1.4)
        leg.set_zorder(9)
        # 面板内横向色带（底部左侧留边区，固定刻度 0/2.5/5/7.5/10）
        caxp = ax.inset_axes([0.05, 0.055, 0.44, 0.024])
        caxp.patch.set_facecolor("white"); caxp.patch.set_alpha(0.85)
        _cbp = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm),
                            cax=caxp, orientation="horizontal")
        _cbp.ax.tick_params(labelsize=4.5, length=1.5, pad=1)
        _cbp.outline.set_linewidth(0.4)
        _cbp.set_ticks([0, 2.5, 5, 7.5, 10])
        _cbp.set_ticklabels(["0", "2.5", "5", "7.5", ">10"])  # 截断标注:≥10 统一为顶端色
    if _own:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02,
                            wspace=0.06, hspace=0.10)
    return fig

DYN_HEX = {"宋及宋以前": "#1f77b4", "元": "#9467bd", "明": "#2ca02c", "清": "#d62728"}

def sde_analysis(grades=("A", "B"), bw_km=None, panel_letter=None, ax=None):
    import math as _math
    import json as _json
    import numpy as _np
    from shapely.geometry import shape as _shape, Polygon as _Poly
    from shapely.ops import unary_union as _uu

    plt = _mpl_rc()

    sy = _load_points()
    ab = sy[sy["精度等级"].isin(list(grades))].copy()

    gj = _json.load(open(P_BOUNDARY, encoding="utf-8-sig"))
    county_rings = []
    for ft in gj["features"]:
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            county_rings.append(_np.array(poly[0]))
    county_areas = [abs(_Poly(r).area) for r in county_rings]
    _prov = _uu([_shape(f["geometry"]) for f in gj["features"]])
    prov_rings, prov_islets = [], []
    for _g in ([_prov] if _prov.geom_type == "Polygon" else list(_prov.geoms)):
        # 面积 ≤0.002°² 的小岛（舟山群岛、台州温州外海岛屿等）单独收集，
        (prov_rings if _g.area > 0.002 else prov_islets).append(
            _np.array(_g.exterior.coords))
    xs = _np.concatenate([r[:, 0] for r in county_rings])
    ys = _np.concatenate([r[:, 1] for r in county_rings])
    xmin, xmax, ymin, ymax = xs.min(), xs.max(), ys.min(), ys.max()

    DYN = [("宋及宋以前", "Tang & Song"), ("元", "Yuan"),
           ("明", "Ming"), ("清", "Qing")]

    def _sub(d):
        m = {"宋及宋以前": ["宋及宋以前", "南朝·刘宋"],
             "元": ["元"], "明": ["明", "明清（明建清名）"], "清": ["清"]}
        return ab[ab["朝代"].isin(m[d])]

    def _km(lo, la):
        return ll2xy_km(lo, la)

    # ---------- 计算 ----------
    rows, cents = [], {}
    for d, en in DYN:
        sub = _sub(d)
        xy = _np.array([_km(lo, la) for lo, la in zip(sub["经度"], sub["纬度"])])
        cx_, cy_ = xy[:, 0].mean(), xy[:, 1].mean()
        cov = _np.cov((xy - [cx_, cy_]).T)
        vals, vecs = _np.linalg.eigh(cov)          # 升序
        a, b = _np.sqrt(vals[1]), _np.sqrt(vals[0])  # 主轴/次轴（1σ，km）
        v = vecs[:, 1]                              # 主轴方向
        azim = (90 - _math.degrees(_math.atan2(v[1], v[0]))) % 180  # 自北顺时针
        clon, clat = (float(v) for v in xy2ll_km(cx_, cy_))
        cents[d] = (clon, clat, a, b, _math.atan2(v[1], v[0]))
        rows.append({"Dynasty": en, "N": len(sub),
                     "Centroid_Lon": round(clon, 4), "Centroid_Lat": round(clat, 4),
                     "MajorAxis_km": round(a, 1), "MinorAxis_km": round(b, 1),
                     "Azimuth_deg": round(azim, 1)})
    df_sde = pd.DataFrame(rows)

    COMPASS = [("N", 337.5, 360), ("N", 0, 22.5), ("NE", 22.5, 67.5),
               ("E", 67.5, 112.5), ("SE", 112.5, 157.5), ("S", 157.5, 202.5),
               ("SW", 202.5, 247.5), ("W", 247.5, 292.5), ("NW", 292.5, 337.5)]
    mig = []
    for i in range(len(DYN) - 1):
        d1, d2 = DYN[i][0], DYN[i + 1][0]
        x1, y1 = _km(cents[d1][0], cents[d1][1])
        x2, y2 = _km(cents[d2][0], cents[d2][1])
        dist = _math.hypot(x2 - x1, y2 - y1)
        brg = (90 - _math.degrees(_math.atan2(y2 - y1, x2 - x1))) % 360
        comp = next(c for c, lo, hi in COMPASS if lo <= brg < hi)
        mig.append({"Migration": f"{DYN[i][1]}→{DYN[i + 1][1]}",
                    "Distance_km": round(dist, 1),
                    "Azimuth_deg": round(brg, 1), "Direction": comp})
    df_mig = pd.DataFrame(mig)

    # ---------- 绘图（仿流域 SDE 参考版式：左栏=插图+指北针+比例尺+图注，右侧主图） ----------
    from matplotlib.lines import Line2D as _L2D
    from matplotlib.patches import Patch as _Patch
    DYN_YEARS = {"宋及宋以前": "Tang & Song Dynasties (AD 618–1279)",
                 "元": "Yuan Dynasty (AD 1271–1368)",
                 "明": "Ming Dynasty (AD 1368–1644)",
                 "清": "Qing Dynasty (AD 1644–1912)"}
    _own = ax is None
    if _own:
        fig = plt.figure(figsize=(174 / 25.4, 155 / 25.4))
        AXW = 0.74                       # 主图宽度（fig 分数）
        ax = fig.add_axes([0.24, 0.03, AXW, 0.94])
    else:
        fig = ax.figure
    ax.set_facecolor("white")
    ax.set_aspect(1.0 / _math.cos(_math.radians(29.0)))  # 1/cos29°≈1.1434 精确地理纵横比
    # 边界：县界浅蓝灰细线、省界深灰粗线（无山体阴影，白底干净版式）
    for r, _a in zip(county_rings, county_areas):
        if _a > 0.002:
            ax.plot(r[:, 0], r[:, 1], color="#c5d2de", lw=0.3, zorder=1)
        else:  # 小岛县界：细线勾出轮廓
            ax.plot(r[:, 0], r[:, 1], color="#c5d2de", lw=0.2, zorder=1)
    for pr in prov_rings:
        ax.plot(pr[:, 0], pr[:, 1], color="#333333", lw=1.0, zorder=2)
    for pr in prov_islets:  # 海岛省界（海岸线）：细线勾出
        ax.plot(pr[:, 0], pr[:, 1], color="#333333", lw=0.3, zorder=2)
    # 朝代椭圆＋质心圆点（白描边）
    tt = _np.linspace(0, 2 * _np.pi, 200)
    for d, en in DYN:
        col = DYN_HEX[d]
        clon, clat, a, b, th = cents[d]
        cxk, cyk = ll2xy_km(clon, clat)
        ex = cxk + a * _np.cos(tt) * _math.cos(th) - b * _np.sin(tt) * _math.sin(th)
        ey = cyk + a * _np.cos(tt) * _math.sin(th) + b * _np.sin(tt) * _math.cos(th)
        ex_ll, ey_ll = xy2ll_km(ex, ey)
        ax.plot(ex_ll, ey_ll, color=col, lw=1.5 if _own else 0.9,
                zorder=4)
    # 迁移箭头：圆边缘到圆边缘，细长锋利窄三角头（更锐利、头小）
    for i in range(len(DYN) - 1):
        c1 = cents[DYN[i][0]][:2]
        c2 = cents[DYN[i + 1][0]][:2]
        ax.annotate("", xy=c2, xytext=c1,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.15",
                                    color="#1a1a1a",
                                    lw=0.45 if _own else 0.5,
                                    shrinkA=3.8 if _own else 2.0,
                                    shrinkB=2.8 if _own else 1.6,
                                    mutation_scale=5 if _own else 3.5), zorder=4.5)
    # 质心圆点（纯色无描边），压在箭头之上
    for d, en in DYN:
        ax.scatter([cents[d][0]], [cents[d][1]], s=45 if _own else 7, c=DYN_HEX[d],
                   linewidths=0, zorder=5)
    # 主图质心朝代标注（朝代色＋白色描边，避开箭头方向）
    import matplotlib.patheffects as _pe0
    DYN_LAB = {"宋及宋以前": "Tang & Song Dynasties", "元": "Yuan Dynasty",
               "明": "Ming Dynasty", "清": "Qing Dynasty"}
    LAB_OFF = {"宋及宋以前": (-0.025, -0.155, "center"),
               "元": (0.0, 0.085, "center"),
               "明": (-0.07, 0.005, "right"),
               "清": (0.055, 0.0, "left")}
    for d, en in DYN:
        if not _own:
            break  # 合成小图模式下省略质心朝代文字标注（朝代色由大图底部图例承担）
        dx, dy, ha = LAB_OFF[d]
        t = ax.text(cents[d][0] + dx, cents[d][1] + dy, DYN_LAB[d],
                    fontsize=6, color=DYN_HEX[d], ha=ha, va="center",
                    zorder=6)
        t.set_path_effects([_pe0.withStroke(linewidth=1.8,
                                            foreground="white")])
    span_x = (xmax + 0.08) - (xmin - 0.08)
    ax.set_xlim(xmin - 0.08, xmax + 0.08)
    ax.set_ylim(ymin - 0.12, ymax + 0.14)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(not _own)     # 合成小图模式：加边框，与其他面板统一
        if not _own:
            sp.set_linewidth(0.6); sp.set_color("#333333")
    if panel_letter:
        ax.text(0.02, 0.985, f"({panel_letter})", transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="top", ha="left",
                color="#1a1a1a", zorder=10)

    # ---- 放大插图：独立模式放左栏；合成模式作主图左下 inset，保留局部放大 ----
    ZX = (119.70, 121.10)
    ZY = (28.78, 29.94)
    if _own:
        axi = fig.add_axes([0.028, 0.555, 0.195, 0.315])
    else:
        axi = ax.inset_axes([0.54, 0.035, 0.44, 0.44])
    axi.set_facecolor("white")
    axi.set_aspect(1.0 / _math.cos(_math.radians(29.0)))  # 与主图同一精确口径
    for r, _a in zip(county_rings, county_areas):
        if _a > 0.002:
            axi.plot(r[:, 0], r[:, 1], color="#b9c8d6", lw=0.4, zorder=1)
        else:  # 小岛县界：细线勾出轮廓
            axi.plot(r[:, 0], r[:, 1], color="#b9c8d6", lw=0.25, zorder=1)
    for pr in prov_rings:
        axi.plot(pr[:, 0], pr[:, 1], color="#333333", lw=0.9, zorder=2)
    for pr in prov_islets:  # 海岛省界（海岸线）：细线勾出
        axi.plot(pr[:, 0], pr[:, 1], color="#333333", lw=0.3, zorder=2)
    for i in range(len(DYN) - 1):
        c1 = cents[DYN[i][0]][:2]
        c2 = cents[DYN[i + 1][0]][:2]
        axi.annotate("", xy=c2, xytext=c1,
                     arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.15",
                                     color="#1a1a1a", lw=0.45,
                                     shrinkA=2.8, shrinkB=2.0,
                                     mutation_scale=4.5), zorder=3.5)
    for d, en in DYN:
        axi.scatter([cents[d][0]], [cents[d][1]], s=24 if _own else 14, c=DYN_HEX[d],
                    linewidths=0, zorder=4)
    # 市县名标注：取各自行政面域的代表点（保证落在边界内部居中）；
    # 东阳市标签往左下挪，避开质心点簇
    import matplotlib.patheffects as _pe
    NAME_EN = {"东阳市": "Dongyang City", "义乌市": "Yiwu City",
               "浦江县": "Pujiang County", "诸暨市": "Zhuji City",
               "磐安县": "Pan'an County", "永康市": "Yongkang City",
               "嵊州市": "Shengzhou City"}
    for ft in gj["features"]:
        nm_cn = ft["properties"].get("name", "")
        if nm_cn in NAME_EN:
            rp = _shape(ft["geometry"]).representative_point()
            dx, dy = (-0.11, -0.09) if nm_cn == "东阳市" else (0.0, 0.0)
            t = axi.text(rp.x + dx, rp.y + dy, NAME_EN[nm_cn], fontsize=4.2,
                         color="#444444", ha="center", va="center",
                         zorder=6, clip_on=True)
            t.set_path_effects([_pe.withStroke(linewidth=1.6,
                                               foreground="white")])
    axi.set_xlim(*ZX)
    axi.set_ylim(*ZY)
    axi.set_xticks([]); axi.set_yticks([])
    for sp in axi.spines.values():
        sp.set_linewidth(0.8); sp.set_color("#333333")

    # ---- 指北针：主图右上角（针形左白右黑底部上凹，收于框内，N 正下方） ----
    cx0, cy0, r0 = 0.955, 0.918, 0.050
    top, shy = cy0 + r0, cy0 - r0 * 0.45
    notch = shy + r0 * 0.22
    w0 = r0 * 0.11
    ax.add_patch(plt.Polygon([(cx0, top), (cx0, notch), (cx0 - w0, shy)],
                             transform=ax.transAxes, closed=True,
                             facecolor="white", edgecolor="#222222",
                             lw=0.7, zorder=9, clip_on=False))
    ax.add_patch(plt.Polygon([(cx0, top), (cx0, notch), (cx0 + w0, shy)],
                             transform=ax.transAxes, closed=True,
                             facecolor="#222222", edgecolor="#222222",
                             lw=0.7, zorder=9, clip_on=False))
    ax.text(cx0, top + 0.006, "N", transform=ax.transAxes, fontsize=7,
            fontweight="bold", ha="center", va="bottom", color="#222222")
    # ---- 比例尺：主图右下角海面（黑白分段 0—50—100 km） ----
    _xk0, _yk0 = ll2xy_km(119.5, 29.0)          # 以图幅中部为基准换算 50 km 对应的经度差
    _lon50, _ = xy2ll_km(_xk0 + 50.0, _yk0)
    seg = float(_lon50) - 119.5
    if _own:
        x0, y0 = xmax - 0.25 - 2 * seg, ymin + 0.04
    else:
        # 合成模式：比例尺移到左下（右下留给放大插图），垫半透明白底保证可读
        x0, y0 = xmin + 0.15, ymin + 0.08
        ax.add_patch(plt.Rectangle((x0 - 0.12, y0 - 0.09), 2 * seg + 0.30, 0.30,
                                   facecolor="white", alpha=0.75,
                                   edgecolor="none", zorder=7))
    ax.add_patch(plt.Rectangle((x0, y0), seg, 0.05, facecolor="#222222",
                               edgecolor="#222222", lw=0.6, zorder=8))
    ax.add_patch(plt.Rectangle((x0 + seg, y0), seg, 0.05, facecolor="white",
                               edgecolor="#222222", lw=0.6, zorder=8))
    for xx, lab in [(x0, "0"), (x0 + seg, "50"), (x0 + 2 * seg, "100 km")]:
        ax.text(xx, y0 + 0.085, lab, ha="center", fontsize=5.5,
                color="#222222", zorder=8)

    if _own:
        # ---- 左栏底部：Figure Legend ----
        from matplotlib.patches import FancyArrowPatch as _FAP
        from matplotlib.legend_handler import HandlerPatch as _HP

        class _HandlerArrow(_HP):
            def create_artists(self, legend, orig_handle, xdescent, ydescent,
                               width, height, fontsize, trans):
                p = _FAP((xdescent, height * 0.5 + ydescent),
                         (xdescent + width, height * 0.5 + ydescent),
                         arrowstyle="-|>,head_length=0.55,head_width=0.15",
                         mutation_scale=4, lw=0.9, color="#1a1a1a",
                         shrinkA=0, shrinkB=0)
                p.set_transform(trans)
                return [p]

        _route_proxy = _FAP((0, 0), (1, 0))  # 仅占位，实际由 handler 绘制
        _route_proxy.set_label("Centroid shift route")
        handles = [_route_proxy]
        handles += [_Patch(facecolor="none", edgecolor=DYN_HEX[d], lw=1.2,
                           label=DYN_YEARS[d])
                    for d, _ in DYN]
        handles += [_L2D([], [], marker="o", ls="", color="#888888", ms=4,
                         markeredgecolor="white", label="Centroid"),
                    _L2D([], [], color="#333333", lw=1.0,
                         label="Province boundary"),
                    _L2D([], [], color="#c5d2de", lw=0.8,
                         label="County boundary")]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.020, 0.045),
                   fontsize=5.2, frameon=False, title="Figure Legend",
                   title_fontsize=6.5, labelspacing=0.45, borderpad=0.1,
                   alignment="left",
                   handler_map={_FAP: _HandlerArrow()})
        fig.text(0.020, 0.012,
                 "Ellipses: 1σ standard deviational ellipse "
                 "(≈68% of points under bivariate normality)",
                 ha="left", va="bottom", fontsize=5, color="#444444")
    return fig, df_sde, df_mig

def moran_analysis(grades=("A", "B"), n_perm=4999, seed=42, lab0=0, axs=None):
    import math as _math
    import json as _json
    import numpy as _np
    from shapely.geometry import shape as _shape, Point as _Pt
    from shapely.ops import unary_union as _uu
    from shapely.prepared import prep as _prep

    plt = _mpl_rc()
    rng = _np.random.default_rng(seed)

    sy = _load_points()
    ab = sy[sy["精度等级"].isin(list(grades))].copy()

    # ---------- 71 个合并县域面与 Queen 邻接 ----------
    # 与 _geo_prep / _sim33_light_ctx 完全一致：市辖区并入对应“主城区”单元。
    from shapely.geometry import Polygon as _Poly
    units = _boundary_units()
    names = [u for u in _FACTOR_UNITS if u in units]
    polys = []
    for u in names:
        ps = []
        for ring in units[u]:
            try:
                ps.append(_Poly(ring[0]))
            except Exception:
                pass
        _p = _uu(ps)
        if not _p.is_valid:
            _p = _p.buffer(0)
        polys.append(_p)
    n = len(polys)
    assert n == 71, f"Moran/Gi* 应使用 71 个合并县域，实际为 {n} 个"
    W = _np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if polys[i].touches(polys[j]) or polys[i].overlaps(polys[j]):
                W[i, j] = W[j, i] = 1.0
    # 孤岛县（海岛）：接最近邻（质心距离）
    cents_xy = _np.array([[p.centroid.x, p.centroid.y] for p in polys])
    for i in range(n):
        if W[i].sum() == 0:
            d = _np.hypot(*(cents_xy - cents_xy[i]).T)
            d[i] = _np.inf
            j = int(_np.argmin(d))
            W[i, j] = W[j, i] = 1.0

    # ---------- 点→县 空间连接 ----------
    preps = [_prep(p) for p in polys]
    def _county_of(lo, la):
        pt = _Pt(lo, la)
        for k in range(n):
            if preps[k].covers(pt):
                return k
        d = _np.hypot(*(cents_xy - [lo, la]).T)
        return int(_np.argmin(d))  # 兜底：最近县

    ab["_ci"] = [_county_of(lo, la) for lo, la in zip(ab["经度"], ab["纬度"])]

    DYN = [("宋及宋以前", "Tang & Song Dynasties"), ("元", "Yuan Dynasty"),
           ("明", "Ming Dynasty"), ("清", "Qing Dynasty")]

    def _sub(d):
        m = {"宋及宋以前": ["宋及宋以前", "南朝·刘宋"],
             "元": ["元"], "明": ["明", "明清（明建清名）"], "清": ["清"]}
        return ab[ab["朝代"].isin(m[d])]

    # ---------- 全局 Moran's I（置换检验） ----------
    def _moran(x, Wrs):
        z = x - x.mean()
        den = (z ** 2).sum()
        if den == 0:
            return 0.0
        num = (Wrs @ z * z).sum()
        return n / Wrs.sum() * num / den

    rows_g, per_dyn = [], {}
    Wrs = W / W.sum(axis=1, keepdims=True)          # 行标准化
    Wb = W + _np.eye(n)                              # Gi*：二值含自身
    xbar_all = None
    for d, en in DYN:
        cnt = _np.zeros(n)
        vc = _sub(d)["_ci"].value_counts()
        for ci, c in vc.items():
            cnt[int(ci)] = c
        I_obs = _moran(cnt, Wrs)
        I_perm = _np.array([_moran(rng.permutation(cnt), Wrs)
                            for _ in range(n_perm)])
        mu, sdv = I_perm.mean(), I_perm.std(ddof=1)
        z_sc = (I_obs - mu) / sdv if sdv > 0 else 0.0
        p_hi = (1 + (I_perm >= I_obs).sum()) / (n_perm + 1)
        star = "***" if p_hi < 0.001 else ("**" if p_hi < 0.01 else
               ("*" if p_hi < 0.05 else ""))
        rows_g.append({"Dynasty": en, "N": int(cnt.sum()),
                       "Moran_I": round(I_obs, 3), "z": round(z_sc, 2),
                       "p": round(p_hi, 4),
                       "Pattern": ("显著集聚" if p_hi < 0.05 and I_obs > 0 else
                                   "不显著（近随机）")})
        # ---------- 局部 Gi* ----------
        xb = cnt.mean()
        S = _math.sqrt((cnt ** 2).mean() - xb ** 2)
        zs = _np.zeros(n)
        for i in range(n):
            Wi = Wb[i].sum()
            if S == 0 or Wi == 0:
                continue
            num = (Wb[i] * cnt).sum() - xb * Wi
            den = S * _math.sqrt((n * Wi - Wi ** 2) / (n - 1))
            zs[i] = num / den if den > 0 else 0.0
        per_dyn[d] = (cnt, zs)
    df_global = pd.DataFrame(rows_g)

    def _cls(z):
        if z >= 2.58: return "Hot 99%"
        if z >= 1.96: return "Hot 95%"
        if z >= 1.65: return "Hot 90%"
        if z <= -2.58: return "Cold 99%"
        if z <= -1.96: return "Cold 95%"
        if z <= -1.65: return "Cold 90%"
        return "Not significant"

    loc_rows = []
    from scipy.stats import norm as _norm
    for d, en in DYN:
        cnt, zs = per_dyn[d]
        # Gi* z → 双尾 p（正态近似），县域多重比较做 BH-FDR 校正（每朝代 n 个县）
        p_raw = 2 * _norm.sf(_np.abs(zs))
        order = _np.argsort(p_raw)
        p_fdr = _np.minimum.accumulate(
            (p_raw[order] * n / _np.arange(1, n + 1))[::-1])[::-1]
        fdr_full = _np.empty(n)
        fdr_full[order] = _np.minimum(p_fdr, 1.0)
        for i in range(n):
            loc_rows.append({"County": names[i], "Dynasty": en,
                             "Count": int(cnt[i]), "Gi_z": round(zs[i], 2),
                             "Gi_p": round(float(p_raw[i]), 4),
                             "Gi_p_FDR": round(float(fdr_full[i]), 4),
                             "Sig_FDR_0.05": bool(fdr_full[i] < 0.05),
                             "Class": _cls(zs[i])})
    df_local = pd.DataFrame(loc_rows)

    # ---------- 绘图：2×2 分面冷热点图 ----------
    CLS_COLOR = {"Hot 99%": "#a50f15", "Hot 95%": "#de2d26", "Hot 90%": "#fb6a4a",
                 "Not significant": "#efefef",
                 "Cold 90%": "#6baed6", "Cold 95%": "#3182bd", "Cold 99%": "#08519c"}
    _prov = _uu(polys)
    prov_rings, prov_islets = [], []
    for _g in ([_prov] if _prov.geom_type == "Polygon" else list(_prov.geoms)):
        # 面积 ≤0.002°² 的小岛（舟山群岛、台州温州外海岛屿等）单独收集，
        (prov_rings if _g.area > 0.002 else prov_islets).append(
            _np.array(_g.exterior.coords))

    if axs is None:
        fig, axes = plt.subplots(2, 2, figsize=(174 / 25.4, 188 / 25.4))
        flat = [axes[0][0], axes[0][1], axes[1][0], axes[1][1]]
        _own = True
    else:
        flat = list(axs)
        fig = flat[0].figure
        _own = False
    KL = 111.0 * _math.cos(_math.radians(29.0))
    xmin = min(p.bounds[0] for p in polys)
    ymin = min(p.bounds[1] for p in polys)
    xmax = max(p.bounds[2] for p in polys)
    ymax = max(p.bounds[3] for p in polys)

    for k, (d, en) in enumerate(DYN):
        ax = flat[k]
        ax.set_aspect(1.0 / _math.cos(_math.radians(29.0)))  # 1/cos29°≈1.1434 精确地理纵横比
        cnt, zs = per_dyn[d]
        for i in range(n):
            cls = _cls(zs[i])
            fc = CLS_COLOR[cls]
            for _g in ([polys[i]] if polys[i].geom_type == "Polygon"
                       else list(polys[i].geoms)):
                r = _np.array(_g.exterior.coords)
                ax.fill(r[:, 0], r[:, 1], facecolor=fc, edgecolor="#909090",
                        lw=0.2, zorder=1)
        for pr in prov_rings:
            ax.plot(pr[:, 0], pr[:, 1], color="#222222", lw=0.8, zorder=3)
        for pr in prov_islets:  # 海岛轮廓细线勾出（舟山群岛、台温外海岛屿）
            ax.plot(pr[:, 0], pr[:, 1], color="#222222", lw=0.4, zorder=3)
        I_row = rows_g[k]
        star = "***" if I_row["p"] < 0.001 else ("**" if I_row["p"] < 0.01 else
               ("*" if I_row["p"] < 0.05 else " ns"))
        ax.text(0.03, 0.97, f"({chr(97 + lab0 + k)}) {en}", transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="top", ha="left",
                color="#1a1a1a")
        ax.text(0.03, 0.90, f"n = {I_row['N']}   I = {I_row['Moran_I']:.3f}{star}",
                transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
                color="#444444")
        ax.set_xlim(xmin - 0.08, xmax + 0.08)
        ax.set_ylim(ymin - 0.12, ymax + 0.14)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6); sp.set_color("#666666")
        # 指北针（针形左白右黑底部上凹，收于框内）
        cx0, cy0, r0 = 0.90, 0.905, 0.050
        top, shy = cy0 + r0, cy0 - r0 * 0.45
        notch = shy + r0 * 0.22
        w0 = r0 * 0.11
        ax.add_patch(plt.Polygon([(cx0, top), (cx0, notch), (cx0 - w0, shy)],
                                 transform=ax.transAxes, closed=True,
                                 facecolor="white", edgecolor="#222222",
                                 lw=0.6, zorder=9, clip_on=False))
        ax.add_patch(plt.Polygon([(cx0, top), (cx0, notch), (cx0 + w0, shy)],
                                 transform=ax.transAxes, closed=True,
                                 facecolor="#222222", edgecolor="#222222",
                                 lw=0.6, zorder=9, clip_on=False))
        ax.text(cx0, top + 0.008, "N", transform=ax.transAxes, fontsize=6,
                fontweight="bold", ha="center", va="bottom", color="#222222")
        # 比例尺：右下角黑白分段 0—50—100 km
        seg = 50 / KL
        x0, y0 = xmax - 0.18 - 2 * seg, ymin - 0.02
        ax.add_patch(plt.Rectangle((x0, y0), seg, 0.045, facecolor="#222222",
                                   edgecolor="#222222", lw=0.5, zorder=8))
        ax.add_patch(plt.Rectangle((x0 + seg, y0), seg, 0.045, facecolor="white",
                                   edgecolor="#222222", lw=0.5, zorder=8))
        for xx, lab in [(x0, "0"), (x0 + seg, "50"), (x0 + 2 * seg, "100 km")]:
            ax.text(xx, y0 + 0.07, lab, ha="center", fontsize=5,
                    color="#222222", zorder=8)

    # 共享图例（底部横向，ncol=4 为列优先填充，输入顺序按列重排）
    from matplotlib.patches import Patch as _Pt2
    order = ["Hot 99%", "Hot 95%", "Hot 90%", "Not significant",
             "Cold 99%", "Cold 95%", "Cold 90%"]  # 期望的视觉行序
    lab_en = {"Hot 99%": "Hot spot (99%)", "Hot 95%": "Hot spot (95%)",
              "Hot 90%": "Hot spot (90%)", "Not significant": "Not significant",
              "Cold 90%": "Cold spot (90%)", "Cold 95%": "Cold spot (95%)",
              "Cold 99%": "Cold spot (99%)"}
    row1 = ["Hot 99%", "Hot 95%", "Hot 90%", "Not significant"]
    row2 = ["Cold 99%", "Cold 95%", "Cold 90%", None]
    fill = []
    for c in range(4):
        for r in (row1, row2):
            if r[c] is not None:
                fill.append(r[c])
    handles = [_Pt2(facecolor=CLS_COLOR[c], edgecolor="#909090", lw=0.3,
                    label=lab_en[c]) for c in fill]
    if _own:
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=5.5,
                   frameon=False, bbox_to_anchor=(0.5, 0.030),
                   columnspacing=0.8, handlelength=1.4, handletextpad=0.5)
    if _own:
        fig.text(0.985, 0.005,
             "* p ≤ 0.05  ** p ≤ 0.01  *** p ≤ 0.001  ns = not significant   "
             f"(global Moran's I; one-tailed permutation test, {n_perm:,} "
             "permutations; H0 = no spatial autocorrelation)",
                 ha="right", va="bottom", fontsize=5, color="#444444")
    if _own:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.075,
                            hspace=0.06, wspace=0.04)
    return fig, df_global, df_local

def nni_analysis(grades=("A", "B"), panel_letter=None):
    import math as _math
    import json as _json
    import numpy as _np
    from scipy.spatial import cKDTree as _KD
    from scipy.stats import norm as _norm
    from shapely.geometry import shape as _shape
    from shapely.ops import unary_union as _uu

    plt = _mpl_rc()

    sy = _load_points()
    ab = sy[sy["精度等级"].isin(list(grades))].copy()

    # 省域面积（km²，固定分母；高斯-克吕格米制投影）
    gj = _json.load(open(P_BOUNDARY, encoding="utf-8-sig"))
    polys = []
    for ft in gj["features"]:
        _p = _shape(ft["geometry"])
        if not _p.is_valid:
            _p = _p.buffer(0)
        polys.append(_p)
    prov = _uu(polys)
    from shapely.ops import transform as _tf
    prov_km = _tf(lambda x, y: ll2xy_km(x, y), prov)
    A = prov_km.area

    DYN = [("宋及宋以前", "Tang & Song Dynasties"), ("元", "Yuan Dynasty"),
           ("明", "Ming Dynasty"), ("清", "Qing Dynasty")]

    def _sub(d):
        m = {"宋及宋以前": ["宋及宋以前", "南朝·刘宋"],
             "元": ["元"], "明": ["明", "明清（明建清名）"], "清": ["清"]}
        return ab[ab["朝代"].isin(m[d])]

    def _nni(sub):
        _xx, _yy = ll2xy_km(sub["经度"].to_numpy(), sub["纬度"].to_numpy())
        xy = _np.column_stack([_xx, _yy])
        n = len(xy)
        if n < 2:
            return None
        tree = _KD(xy)
        d, _ = tree.query(xy, k=2)
        d_obs = d[:, 1].mean()
        lam = n / A
        d_exp = 0.5 / _math.sqrt(lam)
        R = d_obs / d_exp
        se = 0.26136 / _math.sqrt(n * lam)
        z = (d_obs - d_exp) / se
        p = float(_norm.cdf(z))          # 左尾：越负越集聚
        star = "***" if p < 0.001 else ("**" if p < 0.01 else
               ("*" if p < 0.05 else ""))
        pat = "显著集聚" if (p < 0.05 and R < 1) else ("显著离散" if (p < 0.05 and R > 1) else "近随机")
        return n, d_obs, d_exp, R, z, p, star, pat

    rows = []
    for d, en in DYN:
        r = _nni(_sub(d))
        if r:
            rows.append({"Dynasty": en, "N": r[0], "MeanNN_km": round(r[1], 2),
                         "Expected_km": round(r[2], 2), "R": round(r[3], 3),
                         "z": round(r[4], 2), "p": round(r[5], 4),
                         "Pattern": r[7], "_star": r[6]})
    r = _nni(ab)
    if r:
        rows.append({"Dynasty": "All periods", "N": r[0], "MeanNN_km": round(r[1], 2),
                     "Expected_km": round(r[2], 2), "R": round(r[3], 3),
                     "z": round(r[4], 2), "p": round(r[5], 4),
                     "Pattern": r[7], "_star": r[6]})
    df = pd.DataFrame(rows)

    # ---------- 绘图：R 值柱状图（仅四朝代时间序列；All periods 为全期合并口径，
    # 不参与历时比较，不入主图，完整统计量见返回表/补充材料） ----------
    df4 = df[df["Dynasty"] != "All periods"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(174 / 25.4, 95 / 25.4))
    colors = [DYN_HEX[d] for d, _ in DYN]
    xs = _np.arange(len(df4))
    bars = ax.bar(xs, df4["R"], width=0.62, color=colors[:len(df4)],
                  edgecolor="none", zorder=3)
    ax.axhline(1.0, color="#1a1a1a", lw=0.9, ls=(0, (5, 3)), zorder=2)
    ax.text(len(df4) - 0.4, 1.02, "Random (R = 1)", fontsize=6.5,
            ha="right", va="bottom", color="#1a1a1a", style="italic")
    for x, (_, row) in zip(xs, df4.iterrows()):
        ax.text(x, row["R"] + 0.018, f"{row['R']:.3f}{row['_star']}",
                ha="center", va="bottom", fontsize=7, color="#1a1a1a")
    ax.set_xticks(xs)
    ax.set_xticklabels([d.replace(" Dynasty", "\nDynasty") if "Dynasty" in d else d
                        for d in df4["Dynasty"]], fontsize=7.5)
    ax.set_ylabel("Nearest Neighbor Index (R)", fontsize=8)
    ax.set_ylim(0, max(1.12, df4["R"].max() + 0.12))
    ax.set_xlim(-0.6, len(df4) - 0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", color="#e5e5e5", lw=0.4, zorder=0)
    if panel_letter:
        ax.text(0.015, 0.97, f"({panel_letter})", transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="top", ha="left",
                color="#1a1a1a")
    fig.tight_layout(rect=(0, 0.055, 1, 1), pad=0.4)
    fig.text(0.975, 0.012,
             "* p ≤ 0.05    ** p ≤ 0.01    *** p ≤ 0.001   "
             "(left-tailed z test; H0 = complete spatial randomness, CSR)",
             fontsize=6, color="#555555", va="bottom", ha="right")
    return fig, df.drop(columns=["_star"])

def ripley_analysis(grades=("A", "B"), d_max=50.0, d_step=0.5, n_sim=999, seed=42, lab0=0):
    import math as _math
    import json as _json
    import numpy as _np
    import shapely as _shp
    from scipy.spatial.distance import pdist as _pdist
    from shapely.geometry import shape as _shape
    from shapely.ops import unary_union as _uu, transform as _tf

    plt = _mpl_rc()
    rng = _np.random.default_rng(seed)
    to_km = lambda x, y: ll2xy_km(x, y)  # 高斯-克吕格米制投影（km）

    sy = _load_points()
    ab = sy[sy["精度等级"].isin(list(grades))].copy()

    # 省域窗口（简化版用于快速采样与面积）
    gj = _json.load(open(P_BOUNDARY, encoding="utf-8-sig"))
    polys = []
    for ft in gj["features"]:
        _p = _shape(ft["geometry"])
        if not _p.is_valid:
            _p = _p.buffer(0)
        polys.append(_p.simplify(0.002, preserve_topology=True))
    polys_km = [_tf(to_km, p) for p in polys]
    A = _uu(polys_km).area
    carea = _np.array([p.area for p in polys_km])
    cumw = _np.cumsum(carea / carea.sum())

    def _sample(n):
        out = _np.empty((n, 2))
        cidx = _np.searchsorted(cumw, rng.random(n))
        # 按县分组批量采样
        for ci in _np.unique(cidx):
            k = int((cidx == ci).sum())
            bx = polys_km[ci].bounds
            got = _np.empty((0, 2))
            while len(got) < k:
                cand = rng.uniform([bx[0], bx[1]], [bx[2], bx[3]], size=(k * 4, 2))
                m = _shp.contains_xy(polys_km[ci], cand[:, 0], cand[:, 1])
                got = _np.vstack([got, cand[m]])
            out[cidx == ci] = got[:k]
        return out

    DYN = [("宋及宋以前", "Tang & Song Dynasties"), ("元", "Yuan Dynasty"),
           ("明", "Ming Dynasty"), ("清", "Qing Dynasty")]

    def _sub(d):
        m = {"宋及宋以前": ["宋及宋以前", "南朝·刘宋"],
             "元": ["元"], "明": ["明", "明清（明建清名）"], "清": ["清"]}
        return ab[ab["朝代"].isin(m[d])]

    bins = _np.arange(d_step, d_max + d_step, d_step)

    def _Lcurve(xy):
        n = len(xy)
        dd = _pdist(xy)
        cnt = _np.searchsorted(_np.sort(dd), bins, side="right")  # ≤d 的无序对数
        K = A / (n * n) * 2.0 * cnt
        return _np.sqrt(K / _np.pi) - bins

    fig, axes = plt.subplots(2, 2, figsize=(174 / 25.4, 132 / 25.4))
    det_rows, sum_rows = [], []
    for k, (d, en) in enumerate(DYN):
        ax = axes[k // 2][k % 2]
        sub = _sub(d)
        _xx, _yy = ll2xy_km(sub["经度"].to_numpy(), sub["纬度"].to_numpy())
        xy = _np.column_stack([_xx, _yy])
        n = len(xy)
        L_obs = _Lcurve(xy)
        L_sim = _np.array([_Lcurve(_sample(n)) for _ in range(n_sim)])
        lo, hi = L_sim.min(axis=0), L_sim.max(axis=0)

        col = DYN_HEX[d]
        ax.fill_between(bins, lo, hi, color="#bdbdbd", alpha=0.45, lw=0,
                        zorder=1, label=f"CSR envelope ({n_sim} sims)")
        ax.axhline(0, color="#888888", lw=0.7, ls=(0, (4, 3)), zorder=2)
        ax.plot(bins, L_obs, color=col, lw=1.6, zorder=3, label="Observed L(d)")
        ax.text(0.03, 0.97, f"({chr(97 + lab0 + k)}) {en} (n={n})",
                transform=ax.transAxes, fontsize=8, fontweight="bold",
                va="top", ha="left", color="#1a1a1a")
        ax.set_xlim(0, d_max)
        ax.set_xlabel("Distance d (km)", fontsize=7.5)
        ax.set_ylabel("L(d) (km)", fontsize=7.5)
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        sig = L_obs > hi
        # 显著集聚的连续区间
        segs, s0 = [], None
        for i, f in enumerate(sig):
            if f and s0 is None:
                s0 = i
            if s0 is not None and (not f or i == len(sig) - 1):
                e = i if f else i - 1
                segs.append(f"{bins[s0]:.1f}–{bins[e]:.1f}")
                s0 = None
        imax = int(_np.argmax(L_obs))
        sum_rows.append({"Dynasty": en, "N": n,
                         "Peak_L_km": round(float(L_obs[imax]), 2),
                         "Peak_d_km": round(float(bins[imax]), 1),
                         "显著集聚尺度_km": "; ".join(segs) if segs else "无"})
        for i in range(len(bins)):
            det_rows.append({"Dynasty": en, "d_km": round(float(bins[i]), 1),
                             "L_obs": round(float(L_obs[i]), 3),
                             "L_env_lo": round(float(lo[i]), 3),
                             "L_env_hi": round(float(hi[i]), 3),
                             "Significant": bool(sig[i])})

    from matplotlib.lines import Line2D as _L2D2
    from matplotlib.patches import Patch as _Ptch
    fig.legend(handles=[_L2D2([], [], color="#555555", lw=1.6, label="Observed L(d)"),
                        _Ptch(facecolor="#bdbdbd", alpha=0.45, lw=0,
                              label=f"CSR envelope ({n_sim} simulations)"),
                        _L2D2([], [], color="#888888", lw=0.7, ls=(0, (4, 3)),
                              label="Random expectation (L = 0)")],
               loc="lower center", ncol=3, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, 0.012))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.97, bottom=0.13,
                        hspace=0.28, wspace=0.18)
    return fig, pd.DataFrame(det_rows), pd.DataFrame(sum_rows)

def univariate_analysis(grades=("A", "B", "C"), seed=42):
    import math as _math
    import json as _json
    import numpy as _np
    from scipy import stats as _st
    from scipy.ndimage import maximum_filter as _maxf, minimum_filter as _minf
    from scipy.stats import gaussian_kde as _kde
    from shapely.geometry import shape as _shape, Point as _Pt
    from shapely.prepared import prep as _prep
    from shapely.ops import unary_union as _uu, transform as _shtf

    plt = _mpl_rc()
    from pathlib import Path as _Path
    _PKG = _Path(str(BASE))
    rng = _np.random.default_rng(seed)
    # 距离/面积统一走模块级米制投影 helper（ll2xy_km，见文件头部）

    def load_lines(path):
        gj = _json.load(open(path, encoding="utf-8-sig"))
        segs = []
        for f in gj["features"]:
            g = f.get("geometry")
            if not g: continue
            if g["type"] == "Point":
                x, y = g["coordinates"][:2]; segs.append((x, y, x, y)); continue
            geoms = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
            for ln in geoms:
                for a, b in zip(ln, ln[1:]):
                    segs.append((a[0], a[1], b[0], b[1]))
        return segs

    class _Seg:
        def __init__(self, segs, cell=0.1):
            self.cell = cell; self.buckets = {}
            for i, (x1, y1, x2, y2) in enumerate(segs):
                for gx in range(int(min(x1, x2)/cell), int(max(x1, x2)/cell)+1):
                    for gy in range(int(min(y1, y2)/cell), int(max(y1, y2)/cell)+1):
                        self.buckets.setdefault((gx, gy), []).append(i)
            self.segs = segs
            # 线段端点预投影为高斯-克吕格 km 坐标（米制口径）
            _sx1, _sy1 = ll2xy_km([s[0] for s in segs], [s[1] for s in segs])
            _sx2, _sy2 = ll2xy_km([s[2] for s in segs], [s[3] for s in segs])
            self.segs_km = list(zip(_sx1, _sy1, _sx2, _sy2))
        def dist(self, px, py):
            c = self.cell; gx, gy = int(px/c), int(py/c)
            pxk, pyk = ll2xy_km(px, py)
            for ring in range(0, 40):
                cand = []
                for dx in range(-ring, ring+1):
                    for dy in range(-ring, ring+1):
                        if max(abs(dx), abs(dy)) != ring: continue
                        cand.extend(self.buckets.get((gx+dx, gy+dy), []))
                if cand:
                    best = min(self._d(pxk, pyk, i) for i in cand)
                    if ring >= 1: return best
            return min(self._d(pxk, pyk, i) for i in range(len(self.segs_km)))
        def _d(self, pxk, pyk, i):
            x1, y1, x2, y2 = self.segs_km[i]
            ax, ay = x1-pxk, y1-pyk
            bx, by = x2-pxk, y2-pyk
            dx, dy = bx-ax, by-ay; L2 = dx*dx + dy*dy
            if L2 == 0: return _math.hypot(ax, ay)
            t = max(0, min(1, -(ax*dx+ay*dy)/L2))
            return _math.hypot(ax+t*dx, ay+t*dy)

    def pt_dist(lon, lat, pts):
        qxk, qyk = ll2xy_km([q[0] for q in pts], [q[1] for q in pts])
        pxk, pyk = ll2xy_km(lon, lat)
        return min(_math.hypot(qx-pxk, qy-pyk) for qx, qy in zip(qxk, qyk))

    # DEM —— ASTER GDEM 30m(gscloud,期刊同口径;重投影回经纬度网格)
    _PROD = _PKG / "耦合数据" / "DEM" / "aster30_products"
    meta = _json.load(open(_PROD / "meta.json", encoding="utf-8-sig"))
    ELEV = _np.load(_PROD / "aster30_zj.npy", mmap_mode="r")
    SLOPE = _np.load(_PROD / "slope30_zj.npy", mmap_mode="r")
    ASP30 = _np.load(_PROD / "aspect30_zj.npy", mmap_mode="r")
    REL = _np.load(_PROD / "relief30_zj.npy", mmap_mode="r")
    lon_min, lat_max, res = meta["left_lon"], meta["top_lat"], meta["px_deg"]
    H, W = ELEV.shape

    def bilinear(grid, lon, lat):
        c = (lon-lon_min)/res; r = (lat_max-lat)/res
        r0, c0 = int(_np.floor(r)), int(_np.floor(c))
        r0 = min(max(r0, 0), H-2); c0 = min(max(c0, 0), W-2)
        dr, dc = r-r0, c-c0
        q = _np.array([[grid[r0, c0], grid[r0, c0+1]],
                       [grid[r0+1, c0], grid[r0+1, c0+1]]], dtype=float)
        if _np.isnan(q).any():
            rr = min(max(int(round(r)), 0), H-1); cc = min(max(int(round(c)), 0), W-1)
            return float(grid[rr, cc])
        return float(q[0,0]*(1-dr)*(1-dc) + q[0,1]*(1-dr)*dc +
                     q[1,0]*dr*(1-dc) + q[1,1]*dr*dc)

    idx_r1820 = _Seg(load_lines(_PKG / "耦合数据" / "CHGIS" / "浙江_1820河流_WGS84.geojson"))
    idx_river = _Seg(load_lines(_PKG / "耦合数据" / "水系" / "浙江河流_省内.geojson"))
    idx_yilu  = _Seg(load_lines(_PKG / "耦合数据" / "CHGIS" / "浙江相关_明代驿路.geojson"))
    idx_osm   = _Seg(load_lines(_PKG / "耦合数据" / "古道" / "浙江古道_空间化_OSM.geojson"))

    vil = pd.read_excel(_PKG / "耦合数据" / "传统村落" / "浙江省中国传统村落名录_六批701村_含坐标.xlsx")
    VIL_PTS = list(zip(vil["经度(WGS84)"], vil["纬度(WGS84)"]))
    fz = pd.read_csv(_PKG / "耦合数据" / "CHGIS" / "浙江_1820府治.csv")
    FZ_PTS = list(zip(fz["X_COORD"], fz["Y_COORD"]))
    xz = pd.read_csv(_PKG / "耦合数据" / "CHGIS" / "浙江_历代县治.csv")
    DYN_YR = {"宋及宋以前": (-300, 1279), "元": (1280, 1368), "明": (1368, 1644), "清": (1644, 1912)}
    def county_seats(d):
        lo, hi = DYN_YR[d]
        sub = xz[(xz["BEG_YR"] <= hi) & (xz["END_YR"] >= lo)]
        return list(zip(sub["X_COORD"], sub["Y_COORD"]))

    DYN_LIST = ["宋及宋以前", "元", "明", "清"]
    DYN_EN = {"宋及宋以前": "Tang & Song", "元": "Yuan", "明": "Ming", "清": "Qing"}
    def dyn_map(d):
        if d in ("宋及宋以前", "南朝·刘宋"): return "宋及宋以前"
        if d in ("明", "明清（明建清名）"): return "明"
        return d

    sy = _load_points()
    ac = sy[sy["精度等级"].isin(list(grades))].copy()
    ac["_dyn"] = ac["朝代"].map(dyn_map)

    # 省界 + 背景点采样
    gj = _json.load(open(_PKG / "耦合数据" / "行政边界" / "浙江县级边界.geojson", encoding="utf-8-sig"))
    polys, areas = [], []
    for ft in gj["features"]:
        p = _shape(ft["geometry"])
        if not p.is_valid: p = p.buffer(0)
        polys.append(p)
        # 面积权重按米制投影面积（km²），消除纬度带畸变
        areas.append(_shtf(lambda x, y: ll2xy_km(x, y), p).area)
    wts = _np.array(areas) / sum(areas)
    def in_dem(lon, lat):
        c = (lon-lon_min)/res; r = (lat_max-lat)/res
        return 2 <= c <= W-3 and 2 <= r <= H-3
    r_ = _np.random.default_rng(seed)
    BG = []
    bounds = [p.bounds for p in polys]
    preps = [_prep(p) for p in polys]
    while len(BG) < len(ac):
        i = r_.choice(len(polys), p=wts)
        x0, y0, x1, y1 = bounds[i]
        x = r_.uniform(x0, x1); y = r_.uniform(y0, y1)
        if in_dem(x, y) and preps[i].covers(_Pt(x, y)):
            BG.append((x, y))

    def static_f(lon, lat):
        sl = bilinear(SLOPE, lon, lat)
        asp = bilinear(ASP30, lon, lat)
        flat = (not _np.isnan(sl)) and sl < 1.0
        return {"海拔_m": round(bilinear(ELEV, lon, lat), 1),
                "坡度_度": round(sl, 2) if sl == sl else _np.nan,
                "地形起伏_m": round(bilinear(REL, lon, lat), 1),
                "坡向cos": (round(_math.cos(_math.radians(asp)), 3)
                           if (asp == asp and not flat) else _np.nan),
                "平地": bool(flat),
                "距1820河流_km": round(idx_r1820.dist(lon, lat), 3),
                "距现代大河_km": round(idx_river.dist(lon, lat), 3),
                "距明代驿路_km": round(idx_yilu.dist(lon, lat), 3),
                "距OSM古道_km": round(idx_osm.dist(lon, lat), 3),
                "距1820府治_km": round(pt_dist(lon, lat, FZ_PTS), 3),
                "距最近传统村落_km": round(pt_dist(lon, lat, VIL_PTS), 3)}

    seat_cache = {d: county_seats(d) for d in DYN_LIST}
    ac_rows = []
    for _, r in ac.iterrows():
        f = static_f(r["经度"], r["纬度"])
        f["距本朝县治_km"] = round(pt_dist(r["经度"], r["纬度"], seat_cache[r["_dyn"]]), 3)
        f.update({"ID": r["ID"], "书院名称": r["书院名称"], "朝代": r["_dyn"],
                  "精度等级": r["精度等级"], "经度": r["经度"], "纬度": r["纬度"]})
        ac_rows.append(f)
    df_ac = pd.DataFrame(ac_rows)

    bg_rows = []
    for (x, y) in BG:
        f = static_f(x, y)
        f.update({"经度": round(x, 6), "纬度": round(y, 6)})
        bg_rows.append(f)
    df_bg = pd.DataFrame(bg_rows)
    for d in DYN_LIST:
        seats = seat_cache[d]
        df_bg[f"距县治_{d}_km"] = [round(pt_dist(x, y, seats), 3)
                                  for x, y in zip(df_bg["经度"], df_bg["纬度"])]
    props = ac["_dyn"].value_counts(normalize=True)
    assign = rng.choice(DYN_LIST, size=len(df_bg), p=[props[d] for d in DYN_LIST])
    df_bg["_assign_dyn"] = assign
    df_bg["距本朝县治_km"] = [df_bg.loc[i, f"距县治_{dd}_km"]
                             for i, dd in zip(df_bg.index, assign)]

    # —— 文化因子挂接（县域藏书家/府域刻书，朝代匹配；供 ml_attribution，
    #    单因子对比图仍只用 10 个点位环境因子）——
    from shapely.geometry import Polygon as _PolyC
    units_c = _boundary_units()
    unames_c = [u for u in _FACTOR_UNITS if u in units_c]
    upolys = []
    for u in unames_c:
        ps = []
        for ring in units_c[u]:
            try:
                ps.append(_PolyC(ring[0]))
            except Exception:
                pass
        g = _uu(ps)
        if not g.is_valid:
            g = g.buffer(0)
        upolys.append(g)
    ucents = _np.array([[p.centroid.x, p.centroid.y] for p in upolys])
    upreps = [_prep(p) for p in upolys]

    def unit_of(lon, lat):
        pt = _Pt(lon, lat)
        for k in range(len(upolys)):
            if upreps[k].covers(pt):
                return unames_c[k]
        dd = _np.hypot(*(ucents - [lon, lat]).T)
        return unames_c[int(_np.argmin(dd))]

    kfc = pd.read_csv(P_COUNTY, encoding="utf-8-sig").set_index("现代县")
    D2K = {"宋及宋以前": "宋", "元": "元", "明": "明", "清": "清"}

    def _cul(u, d, prefix):
        k = D2K[d]
        if u in kfc.index:
            return kfc.loc[u, f"{prefix}_{k}"]
        return _np.nan

    for df_, dcol in ((df_ac, "朝代"), (df_bg, "_assign_dyn")):
        uv = [unit_of(x, y) for x, y in zip(df_["经度"], df_["纬度"])]
        df_["_unit"] = uv
        df_["县藏书家_本朝"] = [_cul(u, d, "藏书家") for u, d in zip(uv, df_[dcol])]
        df_["府刻书_本朝"] = [_cul(u, d, "刻书") for u, d in zip(uv, df_[dcol])]
    for d in DYN_LIST:
        df_bg[f"藏书家_{d}"] = [_cul(u, d, "藏书家") for u in df_bg["_unit"]]
        df_bg[f"刻书_{d}"] = [_cul(u, d, "刻书") for u in df_bg["_unit"]]

    FACTORS = [("海拔_m", "Elevation (m)"), ("坡度_度", "Slope (°)"),
               ("地形起伏_m", "Relief (m)"), ("坡向cos", "Northness (cos aspect)"),
               ("距1820河流_km", "Dist. to river 1820 (km)"),
               ("距明代驿路_km", "Dist. to post route (km)"),
               ("距OSM古道_km", "Dist. to ancient trail (km)"),
               ("距本朝县治_km", "Dist. to county seat (km)"),
               ("距1820府治_km", "Dist. to prefecture seat (km)"),
               ("距最近传统村落_km", "Dist. to village (km)")]

    def mwu(x, y):
        x = pd.Series(x).dropna().values; y = pd.Series(y).dropna().values
        if len(x) < 5 or len(y) < 5: return _np.nan, _np.nan, len(x), len(y)
        U, p = _st.mannwhitneyu(x, y, alternative="two-sided")
        return p, 1 - 2*U/(len(x)*len(y)), len(x), len(y)

    rows = []
    slices = DYN_LIST + ["综合"]
    for d in slices:
        sub_ac = df_ac if d == "综合" else df_ac[df_ac["朝代"] == d]
        for col, en in FACTORS:
            yv = df_bg[f"距县治_{d}_km"] if (col == "距本朝县治_km" and d != "综合") else df_bg[col]
            p, rr, n1, n2 = mwu(sub_ac[col].values, yv.values)
            xa = sub_ac[col].values.astype(float)
            ya = yv.values.astype(float)
            q1a, q3a = _np.nanpercentile(xa, [25, 75])
            q1b, q3b = _np.nanpercentile(ya, [25, 75])
            rows.append({"切片": d, "因子": en,
                         "书院中位数": round(float(_np.nanmedian(xa)), 2),
                         "背景中位数": round(float(_np.nanmedian(ya)), 2),
                         "书院IQR": round(float(q3a - q1a), 2),
                         "背景IQR": round(float(q3b - q1b), 2),
                         "n_书院": n1, "n_背景": n2,
                         "书院缺失率": f"{float(_np.isnan(xa).mean()):.1%}",
                         "背景缺失率": f"{float(_np.isnan(ya).mean()):.1%}",
                         "p": p,
                         "r": round(rr, 3) if rr == rr else _np.nan})
    df_st = pd.DataFrame(rows)
    pvals = df_st["p"].values.copy(); ok = ~_np.isnan(pvals)
    order = _np.argsort(pvals[ok]); m = int(ok.sum())
    adj = _np.empty(m); prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        k = m - rank
        prev = min(prev, pvals[ok][idx] * m / k)
        adj[idx] = prev
    p_adj = _np.full(len(df_st), _np.nan); p_adj[ok] = adj
    df_st["p_BH"] = _np.round(p_adj, 5)
    df_st["显著"] = df_st["p_BH"] < 0.05
    df_st["实质偏好"] = df_st["显著"] & (df_st["r"].abs() >= 0.1)

    # ---------- 左: Overall 分半小提琴 + 右: 分时期效应量热图(终版2) ----------
    # (a) 总体环境选择(书院 vs 背景分布);(b) 分时期选择效应量矩阵
    # (period-specific effect sizes,非跨朝代差异检验);双向色 RdBu_r:
    # 红=书院端更低/更近(r>0),蓝=更高/更远(r<0);变量分三组(自然/交通/聚落行政)
    AC_C, BG_C = "#2171b5", "#c9c9c9"
    AC_PT, BG_PT = "#08519c", "#636363"   # 散点用更深一号同色
    from matplotlib.gridspec import GridSpec as _GS
    from matplotlib.patches import Patch as _Ptch
    from matplotlib.lines import Line2D as _L2
    from matplotlib.colors import TwoSlopeNorm as _TSN

    # 简洁因子名(距离类统一由图注说明 "distance to nearest")
    SHORT = {"海拔_m": "Elevation (m)", "坡度_度": "Slope (°)",
             "地形起伏_m": "Relief (m)", "坡向cos": "Northness",
             "距1820河流_km": "River", "距明代驿路_km": "Post route",
             "距OSM古道_km": "Ancient trail", "距本朝县治_km": "County seat",
             "距1820府治_km": "Prefecture seat", "距最近传统村落_km": "Village"}
    GROUPS = [(0, 3, "Natural\nenvironment", "#edf3ea"),
              (4, 6, "Accessibility &\ntransport", "#e9eff5"),
              (7, 9, "Settlement &\nadministration", "#f5efe8")]

    nrow = len(FACTORS)
    fig = plt.figure(figsize=(183/25.4, 126/25.4))
    gs = _GS(nrow, 3, width_ratios=[0.045, 1.08, 1.85], wspace=0.05,
             left=0.150, right=0.985, top=0.905, bottom=0.125, hspace=0.14)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f2f2f2")
    norm = _TSN(vmin=-0.65, vcenter=0, vmax=0.65)

    def _star(p):
        return ("***" if p < 0.001 else "**" if p < 0.01
                else "*" if p < 0.05 else "")

    def _stat_txt(row):
        star = _star(row["p_BH"]) or "n.s."
        return f"r = {row['r']:+.2f} {star}", bool(row["实质偏好"]), bool(row["显著"])

    # 变量分组色带(第 0 列)
    for r0, r1, glab, tint in GROUPS:
        axg = fig.add_subplot(gs[r0:r1 + 1, 0])
        axg.set_facecolor(tint)
        axg.text(0.5, 0.5, glab, rotation=90, ha="center", va="center",
                 fontsize=6, color="#666666", linespacing=1.4)
        axg.set_xticks([]); axg.set_yticks([])
        for sp in axg.spines.values():
            sp.set_visible(False)

    for i, (col, en) in enumerate(FACTORS):
        # —— 左: Overall 分半小提琴(分布为主体,散点降噪为背景) ——
        axl = fig.add_subplot(gs[i, 1])
        _rng = _np.random.default_rng(seed + i)
        for vals, side, color, ptc in ((df_bg[col].values, -1, BG_C, BG_PT),
                                       (df_ac[col].values, 1, AC_C, AC_PT)):
            v = pd.Series(vals).dropna().values
            if len(v) < 5 or _np.std(v) == 0:
                continue
            kde = _kde(v)
            xs = _np.linspace(v.min(), v.max(), 100)
            ys = kde(xs); ys = ys / ys.max() * 0.30
            axl.fill_betweenx(xs, 0, side * ys, color=color, alpha=0.85, lw=0, zorder=3)
            jx = side * _rng.uniform(0.015, 0.27, len(v))
            axl.scatter(jx, v, s=0.35, c=ptc, alpha=0.10, lw=0,
                        rasterized=True, zorder=4)
            med = _np.median(v)
            axl.plot([side * 0.09, side * 0.20], [med, med],
                     color="#111111", lw=1.0, solid_capstyle="butt", zorder=5)
        axl.axvline(0, color="#999999", lw=0.5, zorder=0)
        row_o = df_st[(df_st["切片"] == "综合") & (df_st["因子"] == en)].iloc[0]
        txt, subst, sig = _stat_txt(row_o)
        axl.text(0.97, 0.95, txt, transform=axl.transAxes, fontsize=6,
                 ha="right", va="top",
                 color="#1a1a1a" if sig else "#999999",
                 fontweight="bold" if subst else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0))
        axl.set_xlim(-0.34, 0.34); axl.set_xticks([])
        axl.set_ylabel(SHORT.get(col, en), fontsize=7.5, rotation=0, ha="right", va="center", labelpad=6)
        axl.tick_params(labelsize=5.5, length=1.5)
        for sp in axl.spines.values():
            sp.set_linewidth(0.5); sp.set_color("#aaaaaa")

        # —— 右: 分时期效应量热图行(色=r正负强度,数字=r,星号=BH显著) ——
        axd = fig.add_subplot(gs[i, 2])
        rrow, mrow = [], []
        for j, d in enumerate(DYN_LIST):
            row = df_st[(df_st["切片"] == d) & (df_st["因子"] == en)].iloc[0]
            rrow.append(row["r"])
            mrow.append((_star(row["p_BH"]), bool(row["实质偏好"]), bool(row["显著"])))
        arr = _np.ma.masked_invalid(_np.array(rrow, dtype=float)).reshape(1, -1)
        axd.imshow(arr, aspect="auto", cmap=cmap, norm=norm,
                   extent=[0, 4, 0, 1], zorder=2)
        for j in range(5):
            axd.axvline(j, color="white", lw=1.2, zorder=3)
        for j in range(4):
            r = rrow[j]
            if r != r:
                continue
            st, subst, sig = mrow[j]
            axd.text(j + 0.5, 0.5, f"{r:+.2f}{st}", ha="center", va="center",
                     fontsize=6.2, zorder=4,
                     color="white" if abs(r) > 0.32 else "#1a1a1a",
                     alpha=1.0 if sig else 0.55,
                     fontweight="bold" if subst else "normal")
        axd.set_xlim(0, 4); axd.set_ylim(0, 1)
        axd.set_xticks([]); axd.set_yticks([])
        for sp in axd.spines.values():
            sp.set_linewidth(0.4); sp.set_color("#dcdcdc")
        if i == 0:
            for j, d in enumerate(DYN_LIST):
                axd.text(j + 0.5, 1.16, DYN_EN[d], ha="center", va="bottom",
                         fontsize=8, fontweight="bold", color="#1a1a1a")

    # 面板标题
    pos_a = gs[0, 1].get_position(fig)
    pos_b = gs[0, 2].get_position(fig)
    fig.text(pos_a.x0, 0.972, "(a) Overall environmental selection",
             fontsize=8.5, fontweight="bold", ha="left", va="top")
    fig.text(pos_b.x0, 0.972, "(b) Period-specific selection effects",
             fontsize=8.5, fontweight="bold", ha="left", va="top")

    # 效应量色条(方向自明:左端更远/更高,右端更近/更低)
    cax = fig.add_axes([pos_b.x0 + 0.115, 0.078, 0.24, 0.015])
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax,
                        orientation="horizontal", ticks=[-0.6, -0.3, 0, 0.3, 0.6])
    cbar.ax.tick_params(labelsize=5.5, length=1.5)
    cbar.outline.set_linewidth(0.4)
    fig.text(pos_b.x0 + 0.110, 0.0855, "Farther /\nhigher", fontsize=5.5,
             ha="right", va="center", color="#555555", linespacing=1.3)
    fig.text(pos_b.x0 + 0.360, 0.0855, "Closer /\nlower", fontsize=5.5,
             ha="left", va="center", color="#555555", linespacing=1.3)
    fig.text(pos_b.x0 + 0.235, 0.105, "Effect size r (rank-biserial)",
             fontsize=6, ha="center", color="#555555")

    fig.legend(handles=[
        _Ptch(facecolor=BG_C, alpha=0.85, lw=0, label="Background"),
        _Ptch(facecolor=AC_C, alpha=0.85, lw=0, label="Academies"),
        _L2([0], [0], marker="o", ls="", ms=2.5, mfc="#636363", mec="none",
            alpha=0.4, label="Individual sites"),
        _L2([0], [0], color="#111111", lw=1.0, label="Median")],
        loc="lower left", ncol=4, fontsize=6.5, frameon=False,
        bbox_to_anchor=(0.150, 0.012), columnspacing=1.0,
        handlelength=1.2, handletextpad=0.4)
    fig.text(0.985, 0.014,
             "River … Village rows: distance to the nearest feature.  "
             "Bold: |r| ≥ 0.1 & BH p < 0.05.  "
             "* p<0.05  ** p<0.01  *** p<0.001 (BH-adjusted)",
             ha="right", va="bottom", fontsize=6, color="#555555")
    return fig, df_st, df_ac, df_bg

def dynasty_effect_spatial_robust(grades=("A", "B", "C"), n_boot=5000, seed=42,
                                  n_grid=5, df_ac=None, df_bg=None,
                                  progress=None):
    import math as _math
    import numpy as _np
    from scipy import stats as _st
    from matplotlib.lines import Line2D as _L2

    plt = _mpl_rc()
    if df_ac is None or df_bg is None:
        _, _, df_ac, df_bg = univariate_analysis(grades, seed=seed)

    DYNS = ["宋及宋以前", "元", "明", "清"]
    DYN_EN = {"宋及宋以前": "Tang & Song", "元": "Yuan", "明": "Ming", "清": "Qing"}
    FACTORS = [("海拔_m", "Elevation (m)"), ("坡度_度", "Slope (°)"),
               ("地形起伏_m", "Relief (m)"), ("坡向cos", "Northness"),
               ("距1820河流_km", "River"), ("距明代驿路_km", "Post route"),
               ("距OSM古道_km", "Ancient trail"), ("距本朝县治_km", "County seat"),
               ("距1820府治_km", "Prefecture seat"), ("距最近传统村落_km", "Village")]
    F = len(FACTORS)

    def _rbc(x, y):
        n1, n2 = len(x), len(y)
        if n1 < 5 or n2 < 5:
            return _np.nan
        ranks = _st.rankdata(_np.concatenate([x, y]))
        U1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2
        return 1 - 2 * U1 / (n1 * n2)

    # —— 空间网格（书院+背景合并范围） ——
    lon0 = min(df_ac["经度"].min(), df_bg["经度"].min())
    lon1 = max(df_ac["经度"].max(), df_bg["经度"].max())
    lat0 = min(df_ac["纬度"].min(), df_bg["纬度"].min())
    lat1 = max(df_ac["纬度"].max(), df_bg["纬度"].max())

    def _bid(lon, lat):
        gx = _np.minimum(((lon - lon0) / (lon1 - lon0 + 1e-9) * n_grid).astype(int),
                         n_grid - 1)
        gy = _np.minimum(((lat - lat0) / (lat1 - lat0 + 1e-9) * n_grid).astype(int),
                         n_grid - 1)
        return gx * n_grid + gy

    # 预取各(朝代,因子)干净数组 + 每行块号（书院、背景分别）
    clean = {}
    for d in DYNS:
        sub = df_ac[df_ac["朝代"] == d]
        for col, _ in FACTORS:
            bgcol = f"距县治_{d}_km" if col == "距本朝县治_km" else col
            xa = sub[[col, "经度", "纬度"]].dropna()
            yb = df_bg[[bgcol, "经度", "纬度"]].dropna()
            clean[(d, col)] = (xa[col].values, yb[bgcol].values,
                               _bid(xa["经度"].values, xa["纬度"].values),
                               _bid(yb["经度"].values, yb["纬度"].values))

    obs = _np.full((4, F), _np.nan)
    for j, d in enumerate(DYNS):
        for i2, (col, _) in enumerate(FACTORS):
            x, y, _, _ = clean[(d, col)]
            obs[j, i2] = _rbc(x, y)

    # 配对抽样的抽样框：书院块、背景块各自的全表唯一块号（跨朝代共用）
    ub_ac = _np.unique(_bid(df_ac["经度"].values, df_ac["纬度"].values))
    ub_bg = _np.unique(_bid(df_bg["经度"].values, df_bg["纬度"].values))

    rng = _np.random.default_rng(seed)
    reps = _np.full((n_boot, 4, F), _np.nan)      # iid（仅作对照）
    reps_b = _np.full((n_boot, 4, F), _np.nan)    # 配对空间分块
    for b in range(n_boot):
        # 配对设计：每个 replicate 书院块、背景块各抽一次，跨朝代跨因子共用
        pick_ac = ub_ac[rng.integers(0, len(ub_ac), len(ub_ac))]
        pick_bg = ub_bg[rng.integers(0, len(ub_bg), len(ub_bg))]
        for j, d in enumerate(DYNS):
            for i2, (col, _) in enumerate(FACTORS):
                x, y, bx, by = clean[(d, col)]
                xi = x[rng.integers(0, len(x), len(x))]
                yi = y[rng.integers(0, len(y), len(y))]
                reps[b, j, i2] = _rbc(xi, yi)
                reps_b[b, j, i2] = _rbc(x[_np.isin(bx, pick_ac)],
                                        y[_np.isin(by, pick_bg)])
        if progress:
            progress((b + 1) / n_boot)

    PAIRS = [(1, 0, "Tang & Song → Yuan"), (2, 1, "Yuan → Ming"),
             (3, 2, "Ming → Qing")]
    K = len(PAIRS)
    d_obs = _np.full((K, F), _np.nan)
    d_reps = _np.full((n_boot, K, F), _np.nan)
    d_reps_b = _np.full((n_boot, K, F), _np.nan)
    for k, (j2, j1, _) in enumerate(PAIRS):
        d_obs[k] = obs[j2] - obs[j1]
        d_reps[:, k, :] = reps[:, j2, :] - reps[:, j1, :]
        d_reps_b[:, k, :] = reps_b[:, j2, :] - reps_b[:, j1, :]
    d_lo = _np.nanpercentile(d_reps, 2.5, axis=0)
    d_hi = _np.nanpercentile(d_reps, 97.5, axis=0)
    b_lo = _np.nanpercentile(d_reps_b, 2.5, axis=0)
    b_hi = _np.nanpercentile(d_reps_b, 97.5, axis=0)
    # 双侧配对分块 bootstrap p（+1 校正；基于配对复制样本）
    p_lo = (_np.nansum(d_reps_b <= 0, axis=0) + 1) / (n_boot + 1)
    p_hi = (_np.nansum(d_reps_b >= 0, axis=0) + 1) / (n_boot + 1)
    p_two = _np.minimum(1.0, 2 * _np.minimum(p_lo, p_hi))
    # BH 校正（30 检验，手工实现避免版本依赖）
    pf = p_two.flatten()
    order = _np.argsort(pf)
    m = len(pf)
    q = _np.empty(m)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        prev = min(prev, pf[idx] * m / rank)
        q[idx] = prev
    p_bh = _np.minimum(q, 1.0).reshape(K, F)

    d_rows = []
    for k, (_, _, lab) in enumerate(PAIRS):
        for i2, (col, en) in enumerate(FACTORS):
            lo, hi = d_lo[k, i2], d_hi[k, i2]
            blo, bhi = b_lo[k, i2], b_hi[k, i2]
            sig = bool((lo > 0) or (hi < 0))            # iid 对照
            sig_p = bool((blo > 0) or (bhi < 0))        # 配对分块显著
            sig_bh = bool(p_bh[k, i2] < 0.05)           # BH(配对 p) 存活
            d_rows.append({"Comparison": lab, "Factor": en,
                           "delta_r": round(float(d_obs[k, i2]), 3),
                           "CI_lo": round(float(lo), 3),
                           "CI_hi": round(float(hi), 3),
                           "Sig": sig,
                           "paired_CI_lo": round(float(blo), 3),
                           "paired_CI_hi": round(float(bhi), 3),
                           "Sig_paired": sig_p,
                           "p_paired": round(float(p_two[k, i2]), 4),
                           "p_BH": round(float(p_bh[k, i2]), 4),
                           "Sig_BH": sig_bh,
                           "Robust": bool(sig_p and sig_bh)})
    df_diff = pd.DataFrame(d_rows)

    # —— 代理变量敏感性：河流 1820 vs 现代大河（分朝代 r 对比） ——
    srows = []
    for j, d in enumerate(DYNS):
        sub = df_ac[df_ac["朝代"] == d]
        for c_ac, c_bg, lab in (("距1820河流_km", "距1820河流_km", "River 1820"),
                                ("距现代大河_km", "距现代大河_km", "River modern")):
            x = sub[c_ac].dropna().values
            y = df_bg[c_bg].dropna().values
            srows.append({"Dynasty": DYN_EN[d], "Variant": lab,
                          "r": round(float(_rbc(x, y)), 3)})
    df_river_sens = pd.DataFrame(srows)

    # ---------- 单面板分组森林图:朝代色系,4 对照×10 因子 ----------
    GROUPS = [(0, 3, "Natural\nenvironment", "#edf3ea"),
              (4, 6, "Accessibility &\ntransport", "#e9eff5"),
              (7, 9, "Settlement &\nadministration", "#f5efe8")]
    # 对照配色=平台朝代色系(取较晚朝代)
    CMP_STYLE = [{"c": "#9467bd", "m": "o", "lab": "Tang & Song → Yuan"},
                 {"c": "#2ca02c", "m": "o", "lab": "Yuan → Ming"},
                 {"c": "#d62728", "m": "o", "lab": "Ming → Qing"}]
    # ---------- 三并列小森林图:每对照一面板,共享 Y 轴与 X 量程 ----------
    fig, axes = plt.subplots(1, 3, figsize=(174 / 25.4, 118 / 25.4),
                             sharex=True, sharey=True)
    xmax = float(_np.nanmax(_np.abs(_np.concatenate([d_lo, d_hi, b_lo, b_hi]))))
    xmax = _math.ceil(max(0.2, xmax) * 1.12 * 10) / 10  # 对称留边,不截断
    for k, ax in enumerate(axes):
        st_ = CMP_STYLE[k]
        for r0, r1, glab, tint in GROUPS:
            ax.axhspan(F - 1 - r1 - 0.5, F - 1 - r0 + 0.5, color=tint, zorder=0)
        for i2, (col, en) in enumerate(FACTORS):
            dv = d_obs[k, i2]
            if dv != dv:
                continue
            y = F - 1 - i2
            paired_sig = bool((b_lo[k, i2] > 0) or (b_hi[k, i2] < 0))
            robust = bool(paired_sig and p_bh[k, i2] < 0.05)
            ax.plot([d_lo[k, i2], d_hi[k, i2]], [y, y], color=st_["c"],
                    lw=0.9, alpha=0.45, zorder=3, solid_capstyle="round")
            ax.plot([b_lo[k, i2], b_hi[k, i2]], [y, y], color=st_["c"],
                    lw=2.2, zorder=3, solid_capstyle="round")
            ax.scatter([dv], [y], s=16, marker=st_["m"], zorder=4,
                       facecolor=(st_["c"] if robust else
                                  _pale(st_["c"]) if paired_sig else "white"),
                       edgecolor=st_["c"], linewidths=1.0)
        ax.axvline(0, color="#333333", lw=1.2, zorder=2)
        ax.set_xlim(-xmax, xmax)
        ax.set_ylim(-0.6, F - 0.5)
        ax.set_title(st_["lab"], fontsize=8, fontweight="bold",
                     color=st_["c"], pad=4)
        ax.tick_params(axis="x", labelsize=6.5, length=2)
        ax.grid(axis="x", color="#ececec", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for spn in ("top", "right", "left"):
            ax.spines[spn].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.spines["bottom"].set_color("#aaaaaa")
    axes[0].set_yticks(range(F))
    axes[0].set_yticklabels([en for _, en in FACTORS][::-1], fontsize=7.5)
    fig.subplots_adjust(left=0.205, right=0.985, top=0.900, bottom=0.200,
                        wspace=0.10)
    # 因子分组名置于首面板 y 轴标签左侧(纵排,图级定位避免与刻度标签重叠)
    _inv = fig.transFigure.inverted()
    for r0, r1, glab, tint in GROUPS:
        yc = (F - 1 - r1 - 0.5 + F - 1 - r0 + 0.5) / 2
        _x, _ym = _inv.transform(axes[0].transData.transform((0, yc)))
        fig.text(0.038, _ym, glab, rotation=90, fontsize=6.5, color="#555555",
                 ha="center", va="center", linespacing=1.4)
    fig.text(0.545, 0.108,
             r"Difference in selection effect  $\Delta r = r_{\mathrm{later}} - r_{\mathrm{earlier}}$",
             fontsize=8, ha="center")
    fig.suptitle("Robustness of cross-dynasty differences: paired spatial block "
                 "bootstrap & multiple-comparison adjustment",
                 fontsize=9, fontweight="bold", x=0.02, ha="left")
    fig.legend(handles=[
        _L2([0], [0], color="#555555", lw=2.2,
            label=f"paired spatial block bootstrap 95% CI ({n_grid}×{n_grid} grid)"),
        _L2([0], [0], color="#555555", lw=0.9, alpha=0.45,
            label="iid bootstrap 95% CI (reference)"),
        _L2([0], [0], marker="o", ls="", ms=4.5, mfc="#555555", mec="#555555",
            label="robust (paired + BH-adj.)"),
        _L2([0], [0], marker="o", ls="", ms=4.5, mfc="#9a9a9a",
            mec="#555555", label="not robust"),
        _L2([0], [0], marker="o", ls="", ms=4.5, mfc="white", mec="#888888",
            label="not significant")],
        loc="lower center", ncol=3, fontsize=6.5, frameon=False,
        bbox_to_anchor=(0.545, 0.004), columnspacing=1.2,
        handlelength=1.6, handletextpad=0.5)
    return fig, df_diff, df_river_sens

def selection_composite_robust(grades=("A", "B", "C"), n_boot=5000, seed=42,
                               df_st=None, df_ac=None, df_bg=None, df_diff=None):
    import math as _math
    import numpy as _np
    from matplotlib.gridspec import GridSpec as _GS
    from matplotlib.patches import Patch as _Ptch
    from matplotlib.lines import Line2D as _L2
    from matplotlib.colors import TwoSlopeNorm as _TSN
    from scipy.stats import gaussian_kde as _kde

    plt = _mpl_rc()
    if df_st is None or df_ac is None or df_bg is None:
        _f1, df_st, df_ac, df_bg = univariate_analysis(grades, seed=seed)
        plt.close(_f1)
    if df_diff is None:
        _f2, df_diff, _rv = dynasty_effect_spatial_robust(
            grades, n_boot=n_boot, seed=seed, df_ac=df_ac, df_bg=df_bg)
        plt.close(_f2)

    DYN_LIST = ["宋及宋以前", "元", "明", "清"]
    DYN_EN = {"宋及宋以前": "Tang & Song", "元": "Yuan", "明": "Ming", "清": "Qing"}
    FACTORS = [("海拔_m", "Elevation (m)"), ("坡度_度", "Slope (°)"),
               ("地形起伏_m", "Relief (m)"), ("坡向cos", "Northness"),
               ("距1820河流_km", "River (km)"), ("距明代驿路_km", "Post route (km)"),
               ("距OSM古道_km", "Ancient trail (km)"),
               ("距本朝县治_km", "County seat (km)"),
               ("距1820府治_km", "Prefecture seat (km)"),
               ("距最近传统村落_km", "Village (km)")]
    GROUPS = [(0, 3, "Natural\nenvironment", "#edf3ea"),
              (4, 6, "Accessibility &\ntransport", "#e9eff5"),
              (7, 9, "Settlement &\nadministration", "#f5efe8")]
    PAIRS = ["Tang & Song → Yuan", "Yuan → Ming", "Ming → Qing"]
    # 对照配色=平台朝代色系(取较晚朝代)
    CMP_STYLE = [{"c": "#9467bd", "m": "o"}, {"c": "#2ca02c", "m": "o"},
                 {"c": "#d62728", "m": "o"}]
    CMP_LAB = ["Tang & Song → Yuan", "Yuan → Ming", "Ming → Qing"]
    # 旧缓存表标签或列口径不一致时(如四对照旧版/非配对版)自动重算,避免查表崩溃
    if (not set(PAIRS).issubset(set(df_diff["Comparison"].astype(str)))
            or "Sig_paired" not in df_diff.columns):
        _f2, df_diff, _rv = dynasty_effect_spatial_robust(
            grades, n_boot=n_boot, seed=seed, df_ac=df_ac, df_bg=df_bg)
        plt.close(_f2)
    F = len(FACTORS)
    AC_C, BG_C = "#2171b5", "#c9c9c9"
    AC_PT, BG_PT = "#08519c", "#636363"

    fig = plt.figure(figsize=(183 / 25.4, 232 / 25.4))
    from matplotlib import ticker as _mtick
    from matplotlib.patches import Rectangle as _Rect
    plt.rcParams["axes.unicode_minus"] = True
    gs = _GS(F, 2, width_ratios=[1.15, 1.85], wspace=0.05,
             left=0.200, right=0.985, top=0.930, bottom=0.430, hspace=0.14)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f2f2f2")
    norm = _TSN(vmin=-0.65, vcenter=0, vmax=0.65)

    def _star(p):
        return ("***" if p < 0.001 else "**" if p < 0.01
                else "*" if p < 0.05 else "")

    for r0, r1, glab, tint in GROUPS:
        bb = gs[r0:r1 + 1, :].get_position(fig)
        fig.text(0.012, (bb.y0 + bb.y1) / 2, glab, rotation=90,
                 ha="center", va="center", fontsize=6, color="#666666",
                 linespacing=1.4)

    for i, (col, en) in enumerate(FACTORS):
        posl = gs[i, 0].get_position(fig)
        fig.text(0.040, (posl.y0 + posl.y1) / 2, en, fontsize=7,
                 ha="left", va="center", color="#1a1a1a")
        # —— (a) 分半小提琴 ——
        axl = fig.add_subplot(gs[i, 0])
        axl.set_facecolor("none")
        _rng = _np.random.default_rng(seed + i)
        for vals, side, color, ptc in ((df_bg[col].values, -1, BG_C, BG_PT),
                                       (df_ac[col].values, 1, AC_C, AC_PT)):
            v = pd.Series(vals).dropna().values
            if len(v) < 5 or _np.std(v) == 0:
                continue
            kde = _kde(v)
            xs = _np.linspace(v.min(), v.max(), 100)
            ys = kde(xs); ys = ys / ys.max() * 0.30
            axl.fill_betweenx(xs, 0, side * ys, color=color, alpha=0.85, lw=0, zorder=3)
            jx = side * _rng.uniform(0.015, 0.27, len(v))
            axl.scatter(jx, v, s=0.35, c=ptc, alpha=0.10, lw=0,
                        rasterized=True, zorder=4)
            med = _np.median(v)
            axl.plot([side * 0.09, side * 0.20], [med, med],
                     color="#111111", lw=1.0, solid_capstyle="butt", zorder=5)
        axl.axvline(0, color="#999999", lw=0.5, zorder=0)
        row_o = df_st[df_st["切片"] == "综合"].iloc[i]
        r_ov = row_o["r"]; st_ov = _star(row_o["p_BH"]) or "n.s."
        sig_ov = bool(row_o["显著"]); subst_ov = bool(row_o["实质偏好"])
        axl.text(0.97, 0.95, f"r = {r_ov:+.2f} {st_ov}", transform=axl.transAxes,
                 fontsize=6, ha="right", va="top",
                 color="#1a1a1a" if sig_ov else "#999999",
                 fontweight="bold" if subst_ov else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0))
        axl.set_xlim(-0.34, 0.34); axl.set_xticks([])
        if col == "坡向cos":
            axl.set_yticks([-1, 0, 1])
        else:
            axl.yaxis.set_major_locator(_mtick.MaxNLocator(3))
        axl.tick_params(axis="y", labelsize=5.5, length=1.5, pad=1.8)
        for sp in axl.spines.values():
            sp.set_linewidth(0.5); sp.set_color("#aaaaaa")

        # —— (b) 分时期效应量热图行 ——
        axd = fig.add_subplot(gs[i, 1])
        axd.set_facecolor("none")
        rrow, mrow = [], []
        rows_d = df_st[df_st["切片"].isin(DYN_LIST)]
        for j, d in enumerate(DYN_LIST):
            row = rows_d[(rows_d["切片"] == d)].iloc[i]
            rrow.append(row["r"])
            mrow.append((_star(row["p_BH"]), bool(row["实质偏好"]), bool(row["显著"])))
        arr = _np.ma.masked_invalid(_np.array(rrow, dtype=float)).reshape(1, -1)
        axd.imshow(arr, aspect="auto", cmap=cmap, norm=norm,
                   extent=[0, 4, 0, 1], zorder=2)
        for j in range(5):
            axd.axvline(j, color="white", lw=1.2, zorder=3)
        for j in range(4):
            r = rrow[j]
            if r != r:
                continue
            st, subst, sig = mrow[j]
            axd.text(j + 0.5, 0.47, f"{r:+.2f}", ha="center", va="center",
                     fontsize=6.2, zorder=4,
                     color="white" if abs(r) > 0.32 else "#1a1a1a",
                     alpha=1.0 if sig else 0.55,
                     fontweight="bold" if subst else "normal")
            if st:
                axd.text(j + 0.94, 0.90, st, ha="right", va="top",
                         fontsize=6, zorder=4, fontweight="bold",
                         color="white" if abs(r) > 0.32 else "#1a1a1a",
                         alpha=1.0)
        axd.set_xlim(0, 4); axd.set_ylim(0, 1)
        axd.set_xticks([]); axd.set_yticks([])
        for sp in axd.spines.values():
            sp.set_linewidth(0.4); sp.set_color("#dcdcdc")
        if i == 0:
            for j, d in enumerate(DYN_LIST):
                axd.text(j + 0.5, 1.16, DYN_EN[d], ha="center", va="bottom",
                         fontsize=8, fontweight="bold", color="#1a1a1a")

    pos_a = gs[0, 0].get_position(fig)
    pos_b = gs[0, 1].get_position(fig)
    fig.text(pos_a.x0, 0.986, "(a) Overall environmental selection",
             fontsize=8.5, fontweight="bold", ha="left", va="top")
    fig.text(pos_b.x0, 0.986, "(b) Period-specific selection effects",
             fontsize=8.5, fontweight="bold", ha="left", va="top")

    # ---------- 下层:(c) 空间稳健性 Δr——三并列小森林图(每对照一面板,朝代色系) ----------
    dsub = {p: df_diff[df_diff["Comparison"] == p].reset_index(drop=True)
            for p in PAIRS}
    xmax = float(_np.nanmax(_np.abs(
        df_diff[["CI_lo", "CI_hi", "paired_CI_lo", "paired_CI_hi"]].values)))
    xmax = _math.ceil(max(0.2, xmax) * 1.12 * 10) / 10  # 对称留边,不截断
    _cw = pos_b.x1 - pos_a.x0
    _gap = 0.030   # 加宽三并列小森林图间隔,避免相邻面板 ±0.4 刻度叠字
    _w3 = (_cw - 2 * _gap) / 3
    axcs = [fig.add_axes([pos_a.x0 + k * (_w3 + _gap), 0.150, _w3, 0.205])
            for k in range(3)]
    for k, axc in enumerate(axcs):
        p = PAIRS[k]
        st_ = CMP_STYLE[k]
        for r0, r1, glab, tint in GROUPS:
            axc.axhspan(F - 1 - r1 - 0.5, F - 1 - r0 + 0.5, color=tint, zorder=0)
        for i2 in range(F):
            row = dsub[p].iloc[i2]
            dv = row["delta_r"]
            if dv != dv:
                continue
            yy = F - 1 - i2
            robust = bool(row["Robust"])
            paired_sig = bool(row["Sig_paired"])
            axc.plot([row["CI_lo"], row["CI_hi"]], [yy, yy], color=st_["c"],
                     lw=0.9, alpha=0.45, zorder=3, solid_capstyle="round")
            axc.plot([row["paired_CI_lo"], row["paired_CI_hi"]], [yy, yy],
                     color=st_["c"], lw=2.2, zorder=3, solid_capstyle="round")
            axc.scatter([dv], [yy], s=15, marker=st_["m"], zorder=4,
                        facecolor=(st_["c"] if robust else
                                   _pale(st_["c"]) if paired_sig else "white"),
                        edgecolor=st_["c"], linewidths=1.0)
        axc.axvline(0, color="#333333", lw=1.2, zorder=2)
        axc.set_yticks([])
        axc.set_ylim(-0.6, F - 0.5)
        axc.set_xlim(-xmax, xmax)
        axc.set_title(CMP_LAB[k], fontsize=7.5, fontweight="bold",
                      color=st_["c"], pad=3)
        axc.tick_params(axis="x", labelsize=6, length=2)
        axc.grid(axis="x", color="#ececec", lw=0.4, zorder=0)
        axc.set_axisbelow(True)
        for spn in ("top", "right", "left"):
            axc.spines[spn].set_visible(False)
        axc.spines["bottom"].set_linewidth(0.5); axc.spines["bottom"].set_color("#aaaaaa")
    axc = axcs[0]  # 供下方因子名/组标签定位
    fig.text(pos_a.x0 + _cw / 2, 0.108,
             "Difference in selection effect "
             r"($\Delta r = r_{\mathrm{later}} - r_{\mathrm{earlier}}$);  "
             "thick: paired spatial block bootstrap 95% CI, "
             "thin: iid bootstrap 95% CI (reference)",
             fontsize=7, ha="center")
    _inv = fig.transFigure.inverted()
    for i2, (_, en) in enumerate(FACTORS):
        _x, _y = _inv.transform(axc.transData.transform((0, F - 1 - i2)))
        fig.text(0.040, _y, en, fontsize=7, ha="left", va="center",
                 color="#1a1a1a")
    for r0, r1, glab, tint in GROUPS:
        _x, _ym = _inv.transform(axc.transData.transform(
            (0, (F - 1 - r0 + F - 1 - r1) / 2)))
        fig.text(0.012, _ym, glab, rotation=90, ha="center", va="center",
                 fontsize=6, color="#666666", linespacing=1.4)
    posc = axc.get_position()
    fig.text(posc.x0, posc.y1 + 0.024,
             "(c) Cross-dynasty differences — spatially robust estimates",
             fontsize=8.5, fontweight="bold", ha="left", va="bottom")

    # ---------- (a) 图例 + (b) 色条(与旧版一致) ----------
    fig.legend(handles=[
        _Ptch(facecolor=BG_C, alpha=0.85, lw=0, label="Background"),
        _Ptch(facecolor=AC_C, alpha=0.85, lw=0, label="Academies"),
        _L2([0], [0], marker="o", ls="", ms=2.5, mfc="#636363", mec="none",
            alpha=0.4, label="Individual sites"),
        _L2([0], [0], color="#111111", lw=1.0, label="Median")],
        loc="lower left", ncol=4, fontsize=6.5, frameon=False,
        bbox_to_anchor=(pos_a.x0, 0.404), columnspacing=0.9,
        handlelength=1.2, handletextpad=0.4)
    cax = fig.add_axes([pos_b.x0 + 0.190, 0.404, 0.20, 0.008])
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax,
                        orientation="horizontal", ticks=[-0.6, 0, 0.6])
    cbar.ax.tick_params(labelsize=5, length=1.5)
    cbar.outline.set_linewidth(0.4)
    fig.text(pos_b.x0 + 0.185, 0.408, "Farther / higher", fontsize=5,
             ha="right", va="center", color="#555555")
    fig.text(pos_b.x0 + 0.395, 0.408, "Closer / lower", fontsize=5,
             ha="left", va="center", color="#555555")
    fig.text(pos_b.x0 + 0.290, 0.4165, "Effect size r (rank-biserial)",
             fontsize=5.5, ha="center", color="#555555")
    # ---------- (c) 图例:CI 含义 + 显著性三态(对照色由各小面板标题承担) ----------
    posc_all = [pos_a.x0, posc.y0, _cw, posc.height]
    fig.legend(handles=[
        _L2([0], [0], color="#555555", lw=2.2,
            label="paired spatial block bootstrap 95% CI"),
        _L2([0], [0], color="#555555", lw=0.9, alpha=0.45,
            label="iid bootstrap 95% CI (reference)"),
        _L2([0], [0], marker="o", ls="", ms=3.5, mfc="#555555",
            mec="#555555", label="robust (paired + BH-adj.)"),
        _L2([0], [0], marker="o", ls="", ms=3.5, mfc="#9a9a9a",
            mec="#555555", label="not robust"),
        _L2([0], [0], marker="o", ls="", ms=3.5, mfc="white",
            mec="#888888", label="not significant")],
        loc="upper center", ncol=5, fontsize=6, frameon=False,
        bbox_to_anchor=(pos_a.x0 + _cw / 2, posc.y0 - 0.054),
        columnspacing=1.0, handlelength=1.3, handletextpad=0.4)
    return fig, df_diff

_GEO_DYNF = {'合计': ('进士数_清', '府人口_清'),   # 合计截面以清代为代理基准
             '宋': ('进士数_宋', '府人口_宋'), '元': ('进士数_元', '府人口_元'),
             '明': ('进士数_明', '府人口_明'), '清': ('进士数_清', '府人口_清')}

_GEO_DYNK = {'合计': '刻书_合计', '宋': '刻书_宋', '元': '刻书_元',
             '明': '刻书_明', '清': '刻书_清'}

_GEO_YL = ['合计', '宋', '元', '明', '清']

def _q_stat(y, x_bin):
    y = np.asarray(y, float)
    x_bin = np.asarray(x_bin, float)
    m = ~np.isnan(y) & ~np.isnan(x_bin)
    y, x_bin = y[m], x_bin[m]
    N = len(y)
    if N < 10:
        return np.nan
    num = sum(len(y[x_bin == h]) * y[x_bin == h].var() for h in np.unique(x_bin))
    den = N * y.var()
    return 1 - num / den if den > 0 else np.nan

def _discretize(x, k=5):
    x = np.asarray(x, float)
    if len(np.unique(x[~np.isnan(x)])) < k:
        return x.astype(float)
    qs = np.nanquantile(x, np.linspace(0, 1, k + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    qs = np.unique(qs)
    return np.digitize(x, qs[1:-1]).astype(float)

def _geo_prep(grades):
    from shapely.geometry import Polygon as _Poly, Point as _Pt
    from shapely.ops import unary_union as _uu
    from shapely.prepared import prep as _prep

    units = _boundary_units()
    unames = [u for u in _FACTOR_UNITS if u in units]
    polys = []
    for u in unames:
        ps = []
        for ring in units[u]:
            try:
                ps.append(_Poly(ring[0]))
            except Exception:
                pass
        g = _uu(ps)
        if not g.is_valid:
            g = g.buffer(0)
        polys.append(g)
    cents = np.array([[p.centroid.x, p.centroid.y] for p in polys])
    preps = [_prep(p) for p in polys]

    sy = _load_points()
    ab = sy[sy["精度等级"].isin(list(grades))].copy()
    ab["朝代"] = ab["朝代"].replace(DYN_REMAP)

    def _unit_of(lo, la):
        pt = _Pt(lo, la)
        for k in range(len(polys)):
            if preps[k].covers(pt):
                return k
        d = np.hypot(*(cents - [lo, la]).T)
        return int(np.argmin(d))

    ab["_ui"] = [_unit_of(lo, la) for lo, la in zip(ab["经度"], ab["纬度"])]

    Y = {}
    cnt = ab.groupby("_ui").size()
    Y["合计"] = np.array([cnt.get(i, 0) for i in range(len(unames))], float)
    for lab, key in DYN_KEY.items():
        c = ab[ab["朝代"] == lab].groupby("_ui").size()
        Y[key] = np.array([c.get(i, 0) for i in range(len(unames))], float)

    kf = pd.read_csv(P_COUNTY, encoding="utf-8-sig").set_index("现代县").loc[unames]
    return unames, Y, kf

def _r3_prep(grades=("A", "B", "C")):
    import math as _math
    import json as _json
    from shapely.geometry import shape as _shape, Point as _Pt
    from shapely.ops import unary_union as _uu, transform as _tf

    to_km = lambda x, y: ll2xy_km(x, y)  # 高斯-克吕格米制投影（km）

    sy = _load_points()
    sy["朝代"] = sy["朝代"].replace(DYN_REMAP)
    ab = sy[sy["精度等级"].isin(list(grades))].copy()
    ab["_x"], ab["_y"] = zip(*[to_km(lo, la) for lo, la in zip(ab["经度"], ab["纬度"])])

    gj = _json.load(open(P_BOUNDARY, encoding="utf-8-sig"))
    polys, names = [], []
    for ft in gj["features"]:
        _p = _shape(ft["geometry"])
        if not _p.is_valid:
            _p = _p.buffer(0)
        polys.append(_p); names.append(ft["properties"].get("name", ""))
    prov = _uu(polys)
    A_prov = _tf(to_km, prov).area
    polys_km = [_tf(to_km, p) for p in polys]

    # C 类所在县（代表点落入；县域重撒时县不变，只改县内位置）
    from shapely.prepared import prep as _prep
    preps = [_prep(p) for p in polys_km]
    cents = np.array([[p.centroid.x, p.centroid.y] for p in polys_km])
    def _ci_of(x, y):
        pt = _Pt(x, y)
        for k in range(len(polys_km)):
            if preps[k].covers(pt):
                return k
        return int(np.argmin(np.hypot(*(cents - [x, y]).T)))
    ab["_ci"] = [_ci_of(x, y) for x, y in zip(ab["_x"], ab["_y"])]

    # 每个相关县预生成 600 个县内均匀点池（拒绝采样，一次性）
    rng0 = np.random.default_rng(7)
    pools = {}
    for ci in ab.loc[ab["精度等级"] == "C", "_ci"].unique():
        g = polys_km[ci]
        minx, miny, maxx, maxy = g.bounds
        pr = _prep(g)
        pts = []
        while len(pts) < 600:
            xs = rng0.uniform(minx, maxx, 4000)
            ys = rng0.uniform(miny, maxy, 4000)
            for x, y in zip(xs, ys):
                if pr.covers(_Pt(x, y)):
                    pts.append((x, y))
                if len(pts) >= 600:
                    break
        pools[ci] = np.array(pts[:600])
    return ab, A_prov, pools

def _r3_nni(xy, A):
    import math as _math
    from scipy.spatial import cKDTree as _KD
    from scipy.stats import norm as _norm
    n = len(xy)
    if n < 2:
        return np.nan, np.nan
    tree = _KD(xy)
    d, _ = tree.query(xy, k=2)
    d_obs = d[:, 1].mean()
    lam = n / A
    d_exp = 0.5 / _math.sqrt(lam)
    se = 0.26136 / _math.sqrt(n * lam)
    z = (d_obs - d_exp) / se
    return d_obs / d_exp, float(_norm.cdf(z))

_R3_DYNM = {"宋": ["宋及宋以前"], "元": ["元"], "明": ["明"], "清": ["清"]}

def robustness_analysis(n_iter=1000, b_radius=2.5, seed=42, progress=None,
                        grades=("A", "B", "C"), sim33=None):
    plt = _mpl_rc()

    rng = np.random.default_rng(seed)
    if sim33 is None:
        ab, A_prov, pools = _r3_prep(grades)

        # ---------- (b) 蒙特卡洛（NNI 口径，坐标重撒）----------
        is_b = ab["精度等级"].isin(["B"]).to_numpy()
        is_c = ab["精度等级"].isin(["C"]).to_numpy()
        xy0 = ab[["_x", "_y"]].to_numpy()
        ci_arr = ab["_ci"].to_numpy()
        dyn_arr = ab["朝代"].to_numpy()
        # 不再预设基线必为显著集聚；基线不显著时，模拟后变显著同样计为翻转）
        base_dec = {}
        for d, labs in _R3_DYNM.items():
            m0 = np.isin(dyn_arr, labs)
            r0, p0 = _r3_nni(xy0[m0], A_prov)
            base_dec[d] = (p0 < 0.05) and (r0 < 1)
        r0, p0 = _r3_nni(xy0, A_prov)
        base_dec["全"] = (p0 < 0.05) and (r0 < 1)
        mc_R = {d: [] for d in list(_R3_DYNM) + ["全"]}
        for it in range(n_iter):
            xy = xy0.copy()
            nb = is_b.sum()
            rr = b_radius * np.sqrt(rng.uniform(0, 1, nb))
            th = rng.uniform(0, 2 * np.pi, nb)
            xy[is_b, 0] += rr * np.cos(th)
            xy[is_b, 1] += rr * np.sin(th)
            for ci in np.unique(ci_arr[is_c]):
                m = is_c & (ci_arr == ci)
                pool = pools[ci]
                xy[m] = pool[rng.integers(0, len(pool), m.sum())]
            for d, labs in _R3_DYNM.items():
                m = np.isin(dyn_arr, labs)
                R, p = _r3_nni(xy[m], A_prov)
                mc_R[d].append((R, p))
            R, p = _r3_nni(xy, A_prov)
            mc_R["全"].append((R, p))
            if progress and (it + 1) % 100 == 0:
                progress(it + 1, n_iter)
        df_mc = pd.DataFrame([
            {"朝代": d, "基线判定": "显著集聚" if base_dec[d] else "非显著集聚",
             "R中位": round(float(np.median([r for r, _ in v])), 3),
             "R_P2.5": round(float(np.percentile([r for r, _ in v], 2.5)), 3),
             "R_P97.5": round(float(np.percentile([r for r, _ in v], 97.5)), 3),
             "判定翻转率": round(float(np.mean([((p < 0.05) and (r < 1)) != base_dec[d]
                                              for r, p in v])), 4)}
            for d, v in mc_R.items()])

        # ---------- (c) 删除实验（三口径计算：A+B+C 与 A+B 左右小面板入图，A 仅入导出表） ----------
        fracs = [0.4, 0.5, 0.6, 0.7, 0.8]
        del_rows = []
        for cal, gset in [("A+B+C", ("A", "B", "C")), ("A+B", ("A", "B")), ("A", ("A",))]:
            if tuple(gset) == tuple(grades):
                xy_c, dyn_c = xy0, dyn_arr
            else:
                ab_c, _, _ = _r3_prep(gset)
                xy_c = ab_c[["_x", "_y"]].to_numpy()
                dyn_c = ab_c["朝代"].to_numpy()
            for d, labs in _R3_DYNM.items():
                m = np.isin(dyn_c, labs)
                xyd = xy_c[m]
                n0 = len(xyd)
                R0, p0 = _r3_nni(xyd, A_prov)
                base_sig = (p0 < 0.05) and (R0 < 1)
                for f in fracs:
                    keep = max(2, int(round(n0 * (1 - f))))
                    ok = 0
                    for _ in range(1000):
                        idx = rng.choice(n0, keep, replace=False)
                        R, p = _r3_nni(xyd[idx], A_prov)
                        if ((p < 0.05) and (R < 1)) == base_sig:
                            ok += 1
                    del_rows.append({"口径": cal, "朝代": d, "删除比例": f,
                                     "判定维持率": round(ok / 1000, 3)})
        df_del = pd.DataFrame(del_rows)

        # ---------- (d) 府块置换（进士/府人口，5 截面）----------
        unames, Y, kf = _geo_prep(grades)
        pref = kf["对应1820府"].fillna("未知").astype(str).to_numpy()
        uprefs = np.unique(pref)
        blk_rows = []
        for yl in _GEO_YL:
            jcol, pcol = _GEO_DYNF[yl]
            yv = Y[yl]
            for f, fname in [(jcol, "进士数"), (pcol, "府人口"), (_GEO_DYNK[yl], "刻书")]:
                xv = kf[f].to_numpy().astype(float)
                xb = _discretize(xv)
                q = _q_stat(yv, xb)
                cnt_free = cnt_blk = 0
                # 府级取值表（府 → 该府的因子值，同府同值取首个）
                pf_val = {p_: xv[pref == p_][0] for p_ in uprefs}
                for _ in range(1000):
                    if _q_stat(rng.permutation(yv), xb) >= q:
                        cnt_free += 1
                    vals = rng.permutation(list(pf_val.values()))
                    xnew = np.array([dict(zip(uprefs, vals))[p_] for p_ in pref])
                    if _q_stat(yv, _discretize(xnew)) >= q:
                        cnt_blk += 1
                blk_rows.append({"Y": yl, "因子": fname, "q值": round(q, 3),
                                 "p_自由置换": round((cnt_free + 1) / 1001, 3),
                                 "p_府块置换": round((cnt_blk + 1) / 1001, 3)})
        df_blk = pd.DataFrame(blk_rows)
    else:
        df_mc = df_del = df_blk = pd.DataFrame()  # 扩展版：NNI 单指标表由 sim33 汇总表取代

    # 3.1 格局 12 行（NNI / Moran / Ripley L 峰值尺度 × 4 时期）
    # ＋ 3.2 机制 3 行（NB2 存量与进士 IRR、clogit C2 网络距离 OR）；
    # XGBoost AUC／Boyce／地理探测器 q 已随正文方法调整移除） ----------
    RQ1 = BASE / "耦合数据" / "RQ1格局"
    def _rd(p):
        return pd.read_csv(p, encoding="utf-8-sig")
    nni = {t: _rd(RQ1 / f"NNI_{t}.csv") for t in ("A", "AB", "ABC")}
    mor = {t: _rd(RQ1 / f"MoranI全局_{t}.csv") for t in ("A", "AB", "ABC")}
    # Ripley L 三档现跑（99 次 CSR 包络筛查；正文 0.5–50 km 全程显著的结论以 999 次为准）
    rip = {}
    for t, g in (("A", ("A",)), ("AB", ("A", "B")), ("ABC", ("A", "B", "C"))):
        _frip, _drip, _srip = ripley_analysis(grades=g, n_sim=99, seed=seed)
        plt.close(_frip)
        rip[t] = {"peak": _srip.set_index("Dynasty")["Peak_d_km"].to_dict(),
                  "full": _drip.groupby("Dynasty")["Significant"].all().to_dict()}
    # 3.2 机制三档：NB2 M2 文化系数（三档各自重建面板重拟合）＋ clogit C2（追加 AB 轨）
    cul = _m2_culture_irr_by_caliber()
    _, tabs_m = mech_match_323(seed=seed, extra_tracks=[(("A", "B"), "AB")])
    clf = tabs_m["clogit_match"]

    card = []   # (组, 行标签, {A,AB,ABC}, 判定列, {A,AB,ABC}显著性)
    dyn_en = ["Tang & Song Dynasties", "Yuan Dynasty", "Ming Dynasty", "Qing Dynasty"]
    dyn_sh = ["Tang&Song", "Yuan", "Ming", "Qing"]
    for de, de3 in zip(dyn_en, dyn_sh):
        vals = {t: float(nni[t].loc[nni[t]["Dynasty"] == de, "R"].iloc[0]) for t in ("A", "AB", "ABC")}
        sig = {t: bool(nni[t].loc[nni[t]["Dynasty"] == de, "p"].iloc[0] < 0.05) for t in ("A", "AB", "ABC")}
        ok = len(set(sig.values())) == 1
        card.append(("Pattern", f"NNI · {de3}", vals, ok, sig, "tri"))
    for de, de3 in zip(dyn_en, dyn_sh):
        vals = {t: float(mor[t].loc[mor[t]["Dynasty"] == de, "Moran_I"].iloc[0]) for t in ("A", "AB", "ABC")}
        sig = {t: bool(mor[t].loc[mor[t]["Dynasty"] == de, "p"].iloc[0] < 0.05) for t in ("A", "AB", "ABC")}
        ok = len(set(sig.values())) == 1
        card.append(("Pattern", f"Moran · {de3}", vals, ok, sig, "tri"))
    for de, de3 in zip(dyn_en, dyn_sh):
        vals = {t: float(rip[t]["peak"][de]) for t in ("A", "AB", "ABC")}
        sig = {t: bool(rip[t]["full"][de]) for t in ("A", "AB", "ABC")}
        # Ripley 红绿判定 = 峰值尺度相对离散度（max/min ≤ 1.2 为一致），不等同于显著性变化
        _vs = [vals["A"], vals["AB"], vals["ABC"]]
        ok = (max(_vs) / max(min(_vs), 1e-9)) <= 1.2
        card.append(("Pattern", f"Ripley L · {de3}", vals, ok, sig, "tri"))
    # Gi* 热点重叠度：A+B 与 A+B+C 两口径热点县集合（未校正 z≥1.65，90%+）的 Jaccard；
    # 属口径间比较指标，非三档独立统计量，用独立小区单菱形展示，不挂红绿判定
    import matplotlib.pyplot as _plt
    DEN_LOC = {"Tang & Song Dynasties": "Tang&Song", "Yuan Dynasty": "Yuan",
               "Ming Dynasty": "Ming", "Qing Dynasty": "Qing"}
    _hs = {}
    for tag, gset in [("AB", ("A", "B")), ("ABC", ("A", "B", "C"))]:
        _fm, _, _dloc = moran_analysis(grades=gset, n_perm=99, seed=seed)
        _plt.close(_fm)
        for d_en, d in DEN_LOC.items():
            _hs[(tag, d)] = set(_dloc[(_dloc["Dynasty"] == d_en) &
                                       (_dloc["Gi_z"] >= 1.65)]["County"])
    for d in ["Tang&Song", "Yuan", "Ming", "Qing"]:
        sa, sb = _hs[("AB", d)], _hs[("ABC", d)]
        jac = len(sa & sb) / len(sa | sb) if (sa | sb) else float("nan")
        card.append(("Pattern", f"Gi* overlap · {d}", {"J": jac}, True, {}, "jac"))
    # Ming/Yuan、Qing/Ming，参考线=1（<1 收缩、>1 扩张）；仅 Yuan/Tang&Song 跨线翻转，
    # 视觉焦点自然落在该行（回应「为何只检验元代收缩」）
    _areas = {}
    for tag, gset in [("A", ("A",)), ("AB", ("A", "B")), ("ABC", ("A", "B", "C"))]:
        _fs, _ds, _ = sde_analysis(grades=gset)
        _plt.close(_fs)
        _areas[tag] = {r["Dynasty"]: float(np.pi * r["MajorAxis_km"] * r["MinorAxis_km"])
                       for _, r in _ds.iterrows()}
    for _num, _den, _lbl in [("Yuan", "Tang & Song", "SDE area ratio · Yuan/Tang&Song"),
                             ("Ming", "Yuan", "SDE area ratio · Ming/Yuan"),
                             ("Qing", "Ming", "SDE area ratio · Qing/Ming")]:
        _rat = {t: _areas[t][_num] / _areas[t][_den] for t in _areas}
        _ok = len({v > 1.0 for v in _rat.values()}) == 1
        card.append(("Pattern", _lbl, _rat, _ok, {t: True for t in _rat}, "tri"))
    for term, lbl in [("ln1p存量", "Neg. binomial · Prior stock"),
                      ("ln1p进士同期", "Neg. binomial · Jinshi")]:
        vals = {t: float(cul[{"A": "A", "AB": "A+B", "ABC": "A+B+C"}[t]][term]["IRR"])
                for t in ("A", "AB", "ABC")}
        ps = {t: float(cul[{"A": "A", "AB": "A+B", "ABC": "A+B+C"}[t]][term]["p"])
              for t in ("A", "AB", "ABC")}
        ok = len({v > 1.0 for v in vals.values()}) == 1 and len({p < 0.05 for p in ps.values()}) == 1
        card.append(("Mechanism", lbl, vals, ok, {t: ps[t] < 0.05 for t in ps}, "tri"))
    sub = clf[(clf["匹配方式"] == "标准1:4") & (clf["模型"] == "C2 匹配·+区位协变量")].set_index("口径")
    vals = {"A": 2 ** float(sub.loc["仅A", "β(D_prior)"]),
            "AB": 2 ** float(sub.loc["AB", "β(D_prior)"]),
            "ABC": 2 ** float(sub.loc["ABC", "β(D_prior)"])}
    ps = {"A": float(sub.loc["仅A", "p"]), "AB": float(sub.loc["AB", "p"]),
          "ABC": float(sub.loc["ABC", "p"])}
    ok = len({v < 1.0 for v in vals.values()}) == 1 and len({p < 0.05 for p in ps.values()}) == 1
    card.append(("Mechanism", "Cond. logit · Prior network", vals, ok,
                 {t: ps[t] < 0.05 for t in ps}, "tri"))
    # 精确口径 univariate_analysis，会话级缓存避免重复计算） ----
    for _fn, _sh in _SIM33_GEO5:
        _v5, _s5 = {}, {}
        for _t, _g in (("A", ("A",)), ("AB", ("A", "B")), ("ABC", ("A", "B", "C"))):
            _k5 = tuple(_g)
            if _k5 not in _UNI_GEO_CACHE:
                _fu, _du, _, _ = univariate_analysis(grades=_g, seed=seed)
                plt.close(_fu)
                _UNI_GEO_CACHE[_k5] = _du[_du["切片"] == "综合"].set_index("因子")
            _row5 = _UNI_GEO_CACHE[_k5].loc[_fn]
            _v5[_t] = float(_row5["r"])
            _s5[_t] = bool(_row5["显著"])
        _ok5 = len({v > 0 for v in _v5.values()}) == 1 and len(set(_s5.values())) == 1
        card.append(("Geo", f"Geo r · {_sh}", _v5, _ok5, _s5, "tri"))
    _card_rows = []
    for _, lbl, v, ok, _sg, kind in card:
        if kind == "jac":
            _card_rows.append({"指标": lbl, "A": None, "A+B": None, "A+B+C": None,
                               "Jaccard(A+B,A+B+C)": round(v["J"], 3), "判定一致": "—"})
        else:
            _card_rows.append({"指标": lbl, "A": round(v["A"], 4), "A+B": round(v["AB"], 4),
                               "A+B+C": round(v["ABC"], 4), "Jaccard(A+B,A+B+C)": None,
                               "判定一致": "✓" if ok else "✗"})
    df_card = pd.DataFrame(_card_rows)

    # 记分卡维持撤出正文（三线表，df_card 即表源）；Fig.12 双栏宽两行——
    #   (a) 保持率矩阵蓝橙合一：单轴 21 行 × 2 口径（上 17 行判定保持率 Blues
    #       ＋下 4 行 Gi* 热点集合 Jaccard Oranges，白带分隔，单元格标百分比）；
    #   (b) 效应量变化三合一：三个文化变量共用一条横轴——逐迭代效应量 ÷
    #       同口径基线（无量纲比值，1.0＝无变化；三变量量纲不同，比值是共轴的
    #       唯一诚实做法），每变量两条小提琴（A+B / A+B+C，y 轴直标）；
    #   (c) 删除响应曲线三合一：NNI 蓝族／Moran 红族（族内朝代明度渐变，
    #       唐宋最深→清最浅，使最敏感的元代 NNI 与唐宋 Moran 线条最重）＋
    #       文化关联绿族三阶，共 11 线一图，图例置右侧条带。
    if sim33 is not None:
        fig5 = plt.figure(figsize=(174 / 25.4, 8.0), dpi=300)
        gs5 = fig5.add_gridspec(2, 1, height_ratios=[1.42, 0.62], hspace=0.04,
                                left=0.185, right=0.962, top=0.935, bottom=0.075)
        _sim33_panel_a7(gs5[0, 0], sim33)
        _sim33_panel_c7(gs5[1, 0], sim33)
        return fig5, {"caliber": df_card, "mc": df_mc, "del": df_del, "block": df_blk,
                      "supp_fig": _sim33_fig_supp(sim33)}

    # 实心=该口径显著(p<0.05；Ripley 为 99 次包络全程显著)，空心=n.s.；
    # 右列绿/红点=三档判定是否一致——NNI/Moran/NB2/clogit 按显著性，
    # Ripley L 按峰值尺度相对离散度 max/min≤1.2，规则见图注）----------
    from matplotlib.ticker import MaxNLocator as _MNL
    fig = plt.figure(figsize=(11.4, 11.8), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.80, 0.76], wspace=0.24, hspace=0.10,
                          left=0.165, right=0.975, top=0.965, bottom=0.055)

    # (a) 分组点图（整行通栏）
    axa = fig.add_subplot(gs[0, :])
    CAL = [("A", "#08519c", "^"), ("AB", "#e08214", "s"), ("ABC", "#8073ac", "o")]
    # 七区配置：(区名, card 起, card 止(不含), 单位标注, 参考线值, 固定lo, 固定hi)
    # Ripley 固定 0–40 km（元代 A 档峰值 35.5 km 须落在刻度范围内）；
    # Cond. logit 固定 0.3–1.05（覆盖 A 档 OR=0.36，保留 OR=1 参考线）；
    # Gi* overlap 固定 0–1（Jaccard，独立小区、单菱形，不挂红绿判定）；
    # SDE 面积比固定 0.8–1.12，参考线=1（<1 收缩、>1 扩张）
    # SDE 面积比固定 0.8–1.20（覆盖 Ming/Yuan A 档 1.179），参考线=1（<1 收缩、>1 扩张）
    BLOCKS = [("NNI",             0,  4, "R",       1.0,  None, None, False),
              ("Moran's I",       4,  8, "I",       0.0,  None, None, False),
              ("Ripley L peak",   8, 12, "km",      None, 0.0,  40.0, False),
              ("Gi* overlap",    12, 16, "Jaccard", None, 0.0,  1.0,  True),
              ("SDE area ratio", 16, 19, "ratio",   1.0,  0.8,  1.20, False),
              ("Neg. binomial",  19, 21, "IRR",     1.0,  None, None, False),
              ("Cond. logit",    21, 22, "OR",      1.0,  0.3,  1.05, False),
              ("Geo. selection", 22, 27, "r",       0.0, -0.7,  0.7,  False)]
    # 行 y 坐标：区首行在上，区末行下方留轴条位置；
    # 数值仍保留在导出的口径对照表 df_card 中
    rows_y, strips = {}, []
    y = 0.0
    for name, i0, i1, unit, ref, flo, fhi, hide in BLOCKS:
        if hide:
            continue
        for r in range(i0, i1):
            rows_y[r] = y
            y -= 1.0
        strips.append((name, i0, i1, unit, ref, flo, fhi, y + 0.40))
        y -= 0.62
    axa.set_xlim(-0.02, 1.14)
    axa.set_ylim(y + 0.55, 1.15)
    for name, i0, i1, unit, ref, flo, fhi, ys in strips:
        allv = [v for r in range(i0, i1) for v in card[r][2].values()]
        dlo, dhi = min(allv), max(allv)
        if ref is not None:
            dlo, dhi = min(dlo, ref), max(dhi, ref)
        if flo is not None:                 # 固定轴范围（Ripley / Cond. logit）
            lo, hi = flo, fhi
        else:
            pad = (dhi - dlo) * 0.10 + 1e-9
            lo, hi = dlo - pad, dhi + pad
        dlo, dhi = lo, hi                   # 刻度按最终轴范围取
        xf = lambda v: (v - lo) / (hi - lo)
        for r in range(i0, i1):
            _, lbl, vals, ok, sig, kind = card[r]
            yr = rows_y[r]
            if kind == "jac":
                # Gi* 热点重叠：口径间比较指标，单菱形、无显著性编码、不挂红绿判定
                v = vals["J"]
                xv = xf(v)
                axa.plot([0, 1], [yr, yr], color="#ececec", lw=7, zorder=1,
                         solid_capstyle="round")
                axa.plot(xv, yr, marker="D", ms=5.5, mfc="#4d4d4d",
                         mec="white", mew=0.6, zorder=3)
                axa.annotate(f"{v:.3f}", (xv, yr), textcoords="offset points",
                             xytext=(0, 6), ha="center", va="bottom",
                             fontsize=6.2, color="#4d4d4d")
                axa.text(-0.03, yr, lbl, va="center", ha="right", fontsize=8)
                continue
            vs = [vals["A"], vals["AB"], vals["ABC"]]
            xs = [xf(v) for v in vs]
            # 标记钉在真实值位置；实心=显著、空心=n.s.
            axa.plot([0, 1], [yr, yr], color="#ececec", lw=7, zorder=1,
                     solid_capstyle="round")
            for (tag, c, mk), xv in zip(CAL, xs):
                if sig.get(tag, True):      # 实心=显著
                    axa.plot(xv, yr, marker=mk, ms=6, mfc=c, mec=c, mew=1.0, zorder=3)
                else:                       # 空心=n.s.
                    axa.plot(xv, yr, marker=mk, ms=6, mfc="white", mec=c, mew=1.2, zorder=3)
            if not ok:                      # v4：仅标记结论随口径变化的行（中性灰菱形，
                axa.plot(1.045, yr, marker="D", ms=5.5, mfc="#666666",   # 稳定行留空）
                         mec="white", mew=0.7, clip_on=False, zorder=3)
            axa.text(-0.03, yr, lbl, va="center", ha="right", fontsize=8)
        # 参考线（NNI R=1 / Moran I=0 / IRR=1 / OR=1）
        if ref is not None:
            axa.plot([xf(ref)] * 2, [rows_y[i1 - 1] - 0.38, rows_y[i0] + 0.38],
                     color="#bbbbbb", lw=0.7, ls=(0, (3, 3)), zorder=2)
        # 区轴条：底线 + 刻度 + 单位
        axa.plot([0, 1], [ys, ys], color="#c8c8c8", lw=0.8, zorder=2)
        for tv in _MNL(4).tick_values(dlo, dhi):
            xt = xf(tv)
            if -0.02 <= xt <= 1.02:
                axa.plot([xt, xt], [ys, ys + 0.09], color="#c8c8c8", lw=0.7)
                axa.text(xt, ys - 0.13, f"{tv:g}", ha="center", va="top",
                         fontsize=5.8, color="#888888")
        axa.text(1.012, ys - 0.02, unit, ha="left", va="center",
                 fontsize=6, color="#999999", clip_on=False)
    axa.axis("off")
    # 顶部单行图例：三档口径 + 实心/空心 + 绿/红判定
    _CAL_LBL = {"A": "A", "AB": "A+B", "ABC": "A+B+C"}
    for x, (tag, c, mk) in zip([0.03, 0.11, 0.21], CAL):
        axa.plot(x, 0.80, marker=mk, ms=6, color=c, mec="white", mew=0.6, clip_on=False)
        axa.text(x + 0.02, 0.80, _CAL_LBL[tag], va="center", fontsize=7.5)
    axa.plot(0.36, 0.80, marker="o", ms=5.5, mfc="#666666", mec="#666666", clip_on=False)
    axa.text(0.378, 0.80, "p<0.05", va="center", fontsize=6.8, color="#555555")
    axa.plot(0.450, 0.80, marker="o", ms=5.5, mfc="white", mec="#666666",
             mew=1.1, clip_on=False)
    axa.text(0.468, 0.80, "p≥0.05 (n.s.)", va="center", fontsize=6.8, color="#555555")
    axa.plot(0.615, 0.80, marker="D", ms=5.5, mfc="#666666",
             mec="white", mew=0.7, clip_on=False)
    axa.text(0.635, 0.80, "grade-dependent inference",
             fontsize=6.8, va="center", color="#555555", clip_on=False)
    axa.set_title("(a)", fontsize=10, fontweight="bold",
                  loc="left", pad=14)

    if sim33 is None:
        # (b) 蒙特卡洛摆动（NNI R）：箱线图 + 抖动点云叠加
        axb = fig.add_subplot(gs[1, 0])
        labels = ["宋", "元", "明", "清", "全"]
        data = [[r for r, _ in mc_R[d]] for d in labels]
        rng_j = np.random.default_rng(0)
        for i, dvals in enumerate(data):
            arr = np.asarray(dvals)
            xj = i + rng_j.uniform(-0.15, 0.15, len(arr))
            axb.scatter(xj, arr, s=1.1, color="#9ecae1", alpha=0.14, lw=0,
                        zorder=1, rasterized=True)
        axb.boxplot(data, positions=range(5), widths=0.40, showfliers=False,
                    patch_artist=True, zorder=3,
                    medianprops=dict(color="#08519c", lw=1.6, zorder=4),
                    boxprops=dict(facecolor="#c6dbef", edgecolor="#08519c",
                                  lw=0.9, alpha=0.88, zorder=3),
                    whiskerprops=dict(color="#08519c", lw=0.9, zorder=3),
                    capprops=dict(color="#08519c", lw=0.9, zorder=3))
        base_R = {}
        for d, labs in _R3_DYNM.items():
            m0 = np.isin(dyn_arr, labs)
            base_R[d] = _r3_nni(xy0[m0], A_prov)[0]
        base_R["全"] = _r3_nni(xy0, A_prov)[0]
        for i, d in enumerate(labels):
            axb.plot(i, base_R[d], marker="D", ms=5, mfc="none", mec="#d62728", mew=1.2, zorder=5)
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        axb.legend(handles=[
            Line2D([0], [0], marker="D", ms=4.5, mfc="none", mec="#d62728", mew=1.1,
                   lw=0, label="Baseline (repr. points)"),
            Patch(facecolor="#c6dbef", edgecolor="#08519c", lw=0.8,
                  label="Median + IQR (box)"),
            Line2D([0], [0], marker="o", ms=2.6, mfc="#9ecae1", mec="none",
                   lw=0, alpha=0.55, label=f"{n_iter} MC resamples"),
        ], fontsize=5.6, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.90),
           handlelength=1.4, borderaxespad=0.1, labelspacing=0.35)
        axb.axhline(1.0, color="#888888", lw=0.7, ls=(0, (4, 3)))
        axb.set_xticks(range(5)); axb.set_xticklabels(["Tang&Song", "Yuan", "Ming", "Qing", "All"], fontsize=7)
        axb.set_ylabel("NNI R", fontsize=7)
        axb.tick_params(labelsize=6)
        axb.grid(color="#f0f0f0", lw=0.4); axb.set_axisbelow(True)
        for spn in ("top", "right"):
            axb.spines[spn].set_visible(False)
        axb.set_title("(b)", fontsize=10, fontweight="bold",
                      loc="left", pad=8)

        # (c) 删除实验：单面板 12 条曲线——颜色=朝代，明度=证据口径（A 最浅 → A+B+C 最深）
        axc = fig.add_subplot(gs[1, 1])
        # 每朝代三色阶：A（浅）/ A+B（中）/ A+B+C（深）
        DSH = {
            "宋": {"A": "#fcae91", "A+B": "#ef3b2c", "A+B+C": "#99000d"},
            "元": {"A": "#fdb863", "A+B": "#e08214", "A+B+C": "#a63603"},
            "明": {"A": "#cbc9e2", "A+B": "#8073ac", "A+B+C": "#54278f"},
            "清": {"A": "#9ecae1", "A+B": "#4292c6", "A+B+C": "#08519c"},
        }
        DEN = {"宋": "Tang&Song", "元": "Yuan", "明": "Ming", "清": "Qing"}
        CALS = ["A", "A+B", "A+B+C"]
        for d in ["宋", "元", "明", "清"]:
            for cal in CALS:
                sub = df_del[(df_del["口径"] == cal) & (df_del["朝代"] == d)]
                if len(sub) == 0:
                    continue
                axc.plot(sub["删除比例"] * 100, sub["判定维持率"] * 100, marker="o", ms=3.4,
                         lw=1.3, color=DSH[d][cal], mec="white", mew=0.4, zorder=3)
        axc.axhline(95, color="#aaaaaa", lw=0.6, ls=(0, (4, 3)))
        axc.set_ylim(-3, 103)
        axc.set_xlabel("Random deletion (%)", fontsize=7)
        axc.set_ylabel("Baseline NNI decision preserved (%)", fontsize=7)
        axc.tick_params(labelsize=6)
        axc.grid(color="#f0f0f0", lw=0.4); axc.set_axisbelow(True)
        for spn in ("top", "right"):
            axc.spines[spn].set_visible(False)
        axc.set_title("(c)", fontsize=10, fontweight="bold", loc="left", pad=8)
        # 双图例：朝代（取中间明度）＋ 口径（灰阶示意）
        h_dyn = [Line2D([0], [0], color=DSH[d]["A+B"], lw=1.6, marker="o", ms=3.6,
                        mec="white", mew=0.4, label=DEN[d])
                 for d in ["宋", "元", "明", "清"]]
        h_cal = [Line2D([0], [0], color=g, lw=1.6, marker="o", ms=3.6,
                        mec="white", mew=0.4, label=c)
                 for g, c in zip(["#c7c7c7", "#8c8c8c", "#3a3a3a"], CALS)]
        leg1 = axc.legend(handles=h_dyn, fontsize=6, frameon=False, loc="center left",
                          bbox_to_anchor=(0.015, 0.42), handlelength=1.4, labelspacing=0.35,
                          title="Dynasty", title_fontsize=6)
        leg1.get_title().set_fontweight("bold")
        axc.add_artist(leg1)
        leg2 = axc.legend(handles=h_cal, fontsize=6, frameon=False, loc="center left",
                          bbox_to_anchor=(0.015, 0.10), handlelength=1.4, labelspacing=0.35,
                          title="Evidence grade", title_fontsize=6)
        leg2.get_title().set_fontweight("bold")

    return fig, {"caliber": df_card, "mc": df_mc, "del": df_del, "block": df_blk,
                 "supp_fig": None}

_SIM33_CTX = {}   # 进程级缓存：joblib worker 复用进程时避免重复装载

_UNI_GEO_CACHE = {}  # 会话级缓存：univariate_analysis 综合切片（记分卡 Geo 行用）

def _sim33_moran(x, Wrs, rng, nperm):
    import numpy as _np
    z = x - x.mean()
    den = float(z @ z)
    if den == 0:
        return 0.0, 1.0
    I0 = float(z @ Wrs @ z) / den
    idx = _np.argsort(rng.random((nperm, len(x))), axis=1)
    Zp = z[idx]
    Ip = (Zp @ Wrs.T * Zp).sum(1) / den
    return I0, float((_np.sum(Ip >= I0) + 1) / (nperm + 1))

def _sim33_gi(x, WS, Wi):
    import numpy as _np
    n = float(len(x))
    xm, sd = x.mean(), x.std()
    if sd == 0:
        return set()
    num = WS @ x - xm * Wi
    den = sd * _np.sqrt(_np.maximum((n * (WS ** 2).sum(1) - Wi ** 2) / (n - 1), 0))
    z = _np.where(den > 0, num / _np.where(den == 0, 1, den), 0.0)
    z = _np.round(z, 2)  # 对齐 moran_analysis 的 Gi_z 两位小数口径
    return set(_np.where(z >= 1.65)[0].tolist())

_SIM33_BINS = None

def _sim33_ripley(xy, A_prov):
    import numpy as _np
    from scipy.spatial.distance import pdist as _pdist
    global _SIM33_BINS
    if _SIM33_BINS is None:
        _SIM33_BINS = _np.arange(0.5, 50.0 + 0.5, 0.5)
    n = len(xy)
    if n < 5:
        return _np.nan
    dd = _pdist(xy)
    cnt = _np.searchsorted(_np.sort(dd), _SIM33_BINS, side="right")
    L = _np.sqrt(A_prov / (n * n) * 2.0 * cnt / _np.pi) - _SIM33_BINS
    return float(_SIM33_BINS[int(_np.argmax(L))])

def _sim33_light_ctx():
    if "light" in _SIM33_CTX:
        return _SIM33_CTX["light"]
    import json as _json
    import numpy as _np
    from shapely.geometry import Polygon as _Poly, Point as _Pt
    from shapely.ops import unary_union as _uu, transform as _tf
    from shapely.prepared import prep as _prep

    rng = np.random.default_rng(20261020)
    units = _boundary_units()
    unames = [u for u in _FACTOR_UNITS if u in units]
    U = len(unames)
    polys = []
    for u in unames:
        ps = []
        for ring in units[u]:
            try:
                ps.append(_Poly(ring[0]))
            except Exception:
                pass
        g = _uu(ps)
        polys.append(g.buffer(0) if not g.is_valid else g)
    cents = np.array([[p.centroid.x, p.centroid.y] for p in polys])
    preps = [_prep(p) for p in polys]

    def _unit_of(lo, la):
        pt = _Pt(lo, la)
        for k in range(U):
            if preps[k].covers(pt):
                return k
        return int(np.argmin(np.hypot(*(cents - [lo, la]).T)))

    Wb = np.zeros((U, U))
    for i in range(U):
        for j in range(i + 1, U):
            if polys[i].touches(polys[j]) or polys[i].overlaps(polys[j]):
                Wb[i, j] = Wb[j, i] = 1.0
    for i in range(U):
        if Wb[i].sum() == 0:
            d = np.hypot(*(cents - cents[i]).T)
            d[i] = np.inf
            j = int(np.argmin(d))
            Wb[i, j] = Wb[j, i] = 1.0
    Wrs = Wb / Wb.sum(1, keepdims=True)
    WS = Wb + np.eye(U)
    Wi = WS.sum(1)

    polys_km = [_tf(ll2xy_km, p) for p in polys]
    A_prov = _uu(polys_km).area
    preps_km = [_prep(p) for p in polys_km]
    pools = {}
    for k in range(U):
        bx = polys_km[k].bounds
        got = np.empty((0, 2))
        while len(got) < 400:
            cand = rng.uniform([bx[0], bx[1]], bx[2:4], size=(1600, 2))
            m = np.array([preps_km[k].covers(_Pt(x, y)) for x, y in cand])
            got = np.vstack([got, cand[m]])
        pools[k] = got[:400]

    D2P = {"宋及宋以前": "唐宋", "元": "元", "明": "明", "清": "清"}
    sy = _load_points()
    sy["朝代"] = sy["朝代"].replace(DYN_REMAP)
    sy["时期"] = sy["朝代"].map(D2P)
    sy = sy.dropna(subset=["时期", "经度", "纬度"]).reset_index(drop=True)
    sy["_x"], sy["_y"] = ll2xy_km(sy["经度"].to_numpy(), sy["纬度"].to_numpy())
    sy["_ui"] = [_unit_of(lo, la) for lo, la in zip(sy["经度"], sy["纬度"])]

    ac = _load_points()
    ac["朝代"] = ac["朝代"].replace(DYN_REMAP)
    ac["时期"] = ac["朝代"].map(D2P)
    ac = ac.dropna(subset=["时期", "经度", "纬度", "海拔_m", "坡度_度", "距本朝县治_km",
                           "距最近传统村落_km", "距明代驿路_km", "距OSM古道_km",
                           "距1820河流_km", "距1820府治_km"]).reset_index(drop=True)
    ac["_x"], ac["_y"] = ll2xy_km(ac["经度"].to_numpy(), ac["纬度"].to_numpy())
    bg = pd.read_csv(BASE / "耦合数据" / "分析总表" / "329加密背景池_缓存.csv")
    bg_xy = np.column_stack(ll2xy_km(bg["经度"].to_numpy(), bg["纬度"].to_numpy()))

    # —— 90 县级单元（与 moran_analysis / nni_analysis / ripley_analysis 同口径）——
    from shapely.geometry import shape as _shape
    gj90 = _json.load(open(P_BOUNDARY, encoding="utf-8-sig"))
    names90, polys90 = [], []
    for ft in gj90["features"]:
        names90.append(ft["properties"].get("name", ""))
        _p = _shape(ft["geometry"])
        polys90.append(_p.buffer(0) if not _p.is_valid else _p)
    U90 = len(polys90)
    W90 = np.zeros((U90, U90))
    for i in range(U90):
        for j in range(i + 1, U90):
            if polys90[i].touches(polys90[j]) or polys90[i].overlaps(polys90[j]):
                W90[i, j] = W90[j, i] = 1.0
    cents90 = np.array([[p.centroid.x, p.centroid.y] for p in polys90])
    for i in range(U90):
        if W90[i].sum() == 0:
            d90 = np.hypot(*(cents90 - cents90[i]).T)
            d90[i] = np.inf
            j = int(np.argmin(d90))
            W90[i, j] = W90[j, i] = 1.0
    Wrs90 = W90 / W90.sum(1, keepdims=True)
    WS90 = W90 + np.eye(U90)
    Wi90 = WS90.sum(1)
    A90 = _uu([_tf(ll2xy_km, p) for p in polys90]).area
    preps90 = [_prep(p) for p in polys90]

    def _county_of90(lo, la):
        pt = _Pt(lo, la)
        for k in range(U90):
            if preps90[k].covers(pt):
                return k
        return int(np.argmin(np.hypot(*(cents90 - [lo, la]).T)))

    sy["_ci"] = [_county_of90(lo, la) for lo, la in zip(sy["经度"], sy["纬度"])]
    # C 类县内重撒池样本的 90 县预归属（71 合并单元内部可能跨 90 县界）
    pools_ci = {k: np.array([_county_of90(*xy2ll_km(x, y)) for x, y in pools[k]])
                for k in pools}

    _SIM33_CTX["light"] = {
        "unames": unames, "U": U, "Wrs": Wrs, "WS": WS, "Wi": Wi,
        "A_prov": A_prov, "pools": pools, "sy": sy, "ac": ac,
        "ac_ids": ac["ID"].astype(int).to_numpy(),
        "ac_per": ac["时期"].to_numpy(),
        "ac_xy": ac[["_x", "_y"]].to_numpy(),
        "ac_id2i": {v: i for i, v in enumerate(ac["ID"].astype(int))},
        "bg_xy": bg_xy, "_unit_of": _unit_of,
        "names90": names90, "U90": U90, "Wrs90": Wrs90, "WS90": WS90,
        "Wi90": Wi90, "A90": A90, "_county_of90": _county_of90,
        "pools_ci": pools_ci,
    }
    return _SIM33_CTX["light"]

def _sim33_perturb_ctx():
    if "pert" in _SIM33_CTX:
        return _SIM33_CTX["pert"]
    import json as _json
    import math as _mm
    import numpy as _np
    from pathlib import Path as _Pth
    from scipy.spatial import cKDTree as _KD

    _PROD = _Pth(str(BASE)) / "耦合数据" / "DEM" / "aster30_products"
    meta = _json.load(open(_PROD / "meta.json", encoding="utf-8-sig"))
    ELEV = np.load(_PROD / "aster30_zj.npy", mmap_mode="r")
    SLOPE = np.load(_PROD / "slope30_zj.npy", mmap_mode="r")
    REL = np.load(_PROD / "relief30_zj.npy", mmap_mode="r")
    ASP = np.load(_PROD / "aspect30_zj.npy", mmap_mode="r")
    lon_min, lat_max, px = meta["left_lon"], meta["top_lat"], meta["px_deg"]
    HH, WW = ELEV.shape

    def bilin(grid, lon, lat):
        c = (lon - lon_min) / px; r = (lat_max - lat) / px
        r0 = np.clip(np.floor(r).astype(int), 0, HH - 2)
        c0 = np.clip(np.floor(c).astype(int), 0, WW - 2)
        dr, dc = r - r0, c - c0
        q00 = grid[r0, c0].astype(float); q01 = grid[r0, c0 + 1].astype(float)
        q10 = grid[r0 + 1, c0].astype(float); q11 = grid[r0 + 1, c0 + 1].astype(float)
        v = (q00 * (1 - dr) * (1 - dc) + q01 * (1 - dr) * dc
             + q10 * dr * (1 - dc) + q11 * dr * dc)
        bad = np.isnan(q00) | np.isnan(q01) | np.isnan(q10) | np.isnan(q11)
        if bad.any():
            rr = np.clip(np.round(r).astype(int), 0, HH - 1)
            cc = np.clip(np.round(c).astype(int), 0, WW - 1)
            v[bad] = grid[rr[bad], cc[bad]].astype(float)
        return v

    def line_tree(path, step_km=0.3):
        gj = _json.load(open(path, encoding="utf-8-sig"))
        pts = []
        for f in gj["features"]:
            g = f.get("geometry")
            if not g:
                continue
            geoms = [g["coordinates"]] if g["type"] == "LineString" else \
                    (g["coordinates"] if g["type"] == "MultiLineString" else [])
            for ln in geoms:
                for a, b in zip(ln, ln[1:]):
                    ax, ay = ll2xy_km(a[0], a[1]); bx_, by_ = ll2xy_km(b[0], b[1])
                    L = _mm.hypot(bx_ - ax, by_ - ay)
                    nn = max(1, int(L / step_km))
                    for t in np.linspace(0, 1, nn + 1):
                        pts.append((ax + t * (bx_ - ax), ay + t * (by_ - ay)))
        return _KD(np.array(pts))

    def pt_tree(coords):
        return _KD(np.array([ll2xy_km(x, y) for x, y in coords], dtype=float))

    vil = pd.read_excel(P_VILLAGE)
    fz = pd.read_csv(BASE / "耦合数据" / "CHGIS" / "浙江_1820府治.csv")
    xz = pd.read_csv(BASE / "耦合数据" / "CHGIS" / "浙江_历代县治.csv")
    DYN_YR = {"宋及宋以前": (-300, 1279), "元": (1280, 1368),
              "明": (1368, 1644), "清": (1644, 1912)}
    _SIM33_CTX["pert"] = {
        "bilin": bilin, "ELEV": ELEV, "SLOPE": SLOPE, "REL": REL, "ASP": ASP,
        "dem_par": (lon_min, lat_max, px, HH, WW),
        "T_R1820": line_tree(BASE / "耦合数据" / "CHGIS" / "浙江_1820河流_WGS84.geojson"),
        "T_YILU": line_tree(P_YILU),
        "T_OSM": line_tree(P_GUDAO),
        "T_VIL": pt_tree(list(zip(vil["经度(WGS84)"], vil["纬度(WGS84)"]))),
        "T_FZ": pt_tree(list(zip(fz["X_COORD"], fz["Y_COORD"]))),
        "T_SEAT": {d: pt_tree(list(zip(sub["X_COORD"], sub["Y_COORD"])))
                   for d, (lo, hi) in DYN_YR.items()
                   for sub in [xz[(xz["BEG_YR"] <= hi) & (xz["END_YR"] >= lo)]]},
    }
    return _SIM33_CTX["pert"]

def _sim33_case_cov8(xykm, period, pc):
    import numpy as _np
    x, y = xykm[:, 0], xykm[:, 1]
    lon, lat = xy2ll_km(x, y)
    P = _np.c_[x, y]
    return _np.column_stack([
        pc["bilin"](pc["ELEV"], lon, lat),
        pc["bilin"](pc["SLOPE"], lon, lat),
        _np.log(pc["T_SEAT"][period].query(P)[0] + 0.05),
        _np.log(pc["T_VIL"].query(P)[0] + 0.05),
        _np.log(pc["T_YILU"].query(P)[0] + 0.05),
        _np.log(pc["T_OSM"].query(P)[0] + 0.05),
        _np.log(pc["T_R1820"].query(P)[0] + 0.05),
        _np.log(pc["T_FZ"].query(P)[0] + 0.05)])

_SIM33_GEO_FAC = ["Elevation (m)", "Slope (°)", "Relief (m)", "Northness (cos aspect)",
                  "Dist. to river 1820 (km)", "Dist. to post route (km)",
                  "Dist. to ancient trail (km)", "Dist. to county seat (km)",
                  "Dist. to prefecture seat (km)", "Dist. to village (km)"]

_SIM33_GEO_DYNS = ["宋及宋以前", "元", "明", "清"]

_SIM33_GEO_SLICES = _SIM33_GEO_DYNS + ["综合"]

def _sim33_geo_extract9(lon, lat, pc):
    import numpy as _np
    x, y = ll2xy_km(lon, lat)
    P = _np.c_[x, y]
    sl = pc["bilin"](pc["SLOPE"], lon, lat)
    asp = pc["bilin"](pc["ASP"], lon, lat)
    north = _np.where(sl >= 1.0, _np.cos(_np.radians(asp)), _np.nan)
    return _np.column_stack([
        pc["bilin"](pc["ELEV"], lon, lat), sl, pc["bilin"](pc["REL"], lon, lat),
        north, pc["T_R1820"].query(P)[0], pc["T_YILU"].query(P)[0],
        pc["T_OSM"].query(P)[0], pc["T_FZ"].query(P)[0], pc["T_VIL"].query(P)[0]])

def _sim33_geo_acmat(lon, lat, dyn_arr, pc):
    import numpy as _np
    fix9 = _sim33_geo_extract9(lon, lat, pc)
    x, y = ll2xy_km(lon, lat)
    P = _np.c_[x, y]
    seat = _np.full(len(lon), _np.nan)
    for d in _SIM33_GEO_DYNS:
        mk = dyn_arr == d
        if mk.any():
            seat[mk] = pc["T_SEAT"][d].query(P[mk])[0]
    return _np.column_stack([fix9[:, :7], seat, fix9[:, 7:]])

def _sim33_geo_setup(cal, n_ac, props, seed=42):
    key = ("geo", cal)
    if key in _SIM33_CTX:
        return _SIM33_CTX[key]
    import json as _json
    import numpy as _np
    from shapely.geometry import shape as _shape, Point as _Pt
    from shapely.prepared import prep as _prep
    from shapely.ops import transform as _shtf
    pc = _sim33_perturb_ctx()
    lon_min, lat_max, px, HH, WW = pc["dem_par"]

    gj = _json.load(open(P_BOUNDARY, encoding="utf-8-sig"))
    polys, areas = [], []
    for ft in gj["features"]:
        p = _shape(ft["geometry"])
        if not p.is_valid:
            p = p.buffer(0)
        polys.append(p)
        areas.append(_shtf(lambda a, b: ll2xy_km(a, b), p).area)
    wts = _np.array(areas) / sum(areas)
    bounds = [p.bounds for p in polys]
    preps = [_prep(p) for p in polys]

    def _in_dem(lo, la):
        c = (lo - lon_min) / px
        r = (lat_max - la) / px
        return 2 <= c <= WW - 3 and 2 <= r <= HH - 3

    r_ = _np.random.default_rng(seed)
    BG = []
    while len(BG) < n_ac:
        i = r_.choice(len(polys), p=wts)
        x0, y0, x1, y1 = bounds[i]
        bx = r_.uniform(x0, x1)
        by = r_.uniform(y0, y1)
        if _in_dem(bx, by) and preps[i].covers(_Pt(bx, by)):
            BG.append((bx, by))
    BG = _np.array(BG)
    bg9 = _sim33_geo_extract9(BG[:, 0], BG[:, 1], pc)
    bx, by_ = ll2xy_km(BG[:, 0], BG[:, 1])
    Pb = _np.c_[bx, by_]
    bg_seat4 = _np.column_stack([pc["T_SEAT"][d].query(Pb)[0]
                                 for d in _SIM33_GEO_DYNS])
    assign = _np.random.default_rng(seed).choice(
        4, size=len(BG), p=[float(props.get(d, 0.0)) for d in _SIM33_GEO_DYNS])
    bg_mix = bg_seat4[_np.arange(len(BG)), assign]
    out = {"bg9": bg9, "bg_seat4": bg_seat4, "bg_mix": bg_mix}
    _SIM33_CTX[key] = out
    return out

def _sim33_geo_eval(ac_mat, dyn_arr, gc):
    import numpy as _np
    from scipy import stats as _st
    rs = _np.full(50, _np.nan)
    ps = _np.full(50, _np.nan)
    for si, s in enumerate(_SIM33_GEO_SLICES):
        rows = _np.ones(len(dyn_arr), bool) if s == "综合" else (dyn_arr == s)
        X = ac_mat[rows]
        for j in range(10):
            x = X[:, j]
            x = x[_np.isfinite(x)]
            if j == 7:
                y = gc["bg_mix"] if s == "综合" else gc["bg_seat4"][:, si]
            else:
                y = gc["bg9"][:, j if j < 7 else j - 1]
            y = y[_np.isfinite(y)]
            k = si * 10 + j
            if len(x) < 5 or len(y) < 5:
                continue
            U_, p_ = _st.mannwhitneyu(x, y, alternative="two-sided")
            rs[k] = 1 - 2 * U_ / (len(x) * len(y))
            ps[k] = p_
    ok = _np.isfinite(ps)
    sig = _np.zeros(50, bool)
    if ok.any():
        pvals = ps[ok]
        order = _np.argsort(pvals)
        m = int(ok.sum())
        adj = _np.empty(m)
        prev = 1.0
        for rank, idx in enumerate(order[::-1]):
            kk = m - rank
            prev = min(prev, pvals[idx] * m / kk)
            adj[idx] = prev
        sig_full = _np.zeros(50, bool)
        sig_full[ok] = adj < 0.05
        sig = sig_full
    return rs, sig

def _sim33_clogit_fit(X5, clu):
    import numpy as _np
    from scipy import optimize as _opt, stats as _st2
    n, _, p_ = X5.shape

    def gh(beta):
        eta = _np.clip(X5 @ beta, -30, 30)
        w = _np.exp(eta)
        pi = w / w.sum(1, keepdims=True)
        xbar = (pi[:, :, None] * X5).sum(1)
        g = (X5[:, 0] - xbar).sum(0)
        H = _np.einsum("nk,nkj,nkl->jl", pi, X5, X5) - xbar.T @ xbar
        ll = float((eta[:, 0] - _np.log(w.sum(1))).sum())
        return ll, g, H, X5[:, 0] - xbar

    try:
        res = _opt.minimize(lambda b: -gh(b)[0], _np.zeros(p_), jac=lambda b: -gh(b)[1],
                            method="BFGS", options={"maxiter": 2000})
        beta = res.x
        _, _, H, S = gh(beta)
        bread = _np.linalg.pinv(H + 1e-10 * _np.eye(p_))
        _, clu = _np.unique(clu, return_inverse=True)  # 重编码为 0..G-1，防原始单元下标越界
        G = int(clu.max()) + 1
        Sg = _np.zeros((G, p_))
        _np.add.at(Sg, clu, S)
        V = bread @ (Sg.T @ Sg) @ bread * (G / (G - 1)) * ((n - 1) / max(n - p_, 1))
        se = _np.sqrt(_np.maximum(_np.diag(V), 0))
        pv = float(2 * (1 - _st2.norm.cdf(abs(beta[0] / se[0])))) if se[0] > 0 else 1.0
        return float(beta[0]), pv, n
    except Exception:
        return _np.nan, _np.nan, n

def _sim33_nb2_worker(grades, th0):
    import numpy as _np
    from scipy import optimize as _opt, stats as _st2
    from scipy.special import gammaln as _gammaln, digamma as _dig
    pan = _mech_panel323(grades)
    _, _, buildX = _nb2_suite(pan)
    Xd, nm, off = buildX(pan, _GEO5 + ["ln1p存量", "ln1p进士同期"], True)
    jS, jJ = nm.index("ln1p存量"), nm.index("ln1p进士同期")
    clu = pd.Categorical(pan["现代县"]).codes
    G = len(_np.unique(clu))
    cun = pan["现代县"].to_numpy()
    PERS = ["唐宋", "元", "明", "清"]
    ctx0 = _sim33_light_ctx()
    unames = ctx0["unames"]
    pan_ui = _np.array([unames.index(u) for u in pan["现代县"]])
    pan_pi = _np.array([PERS.index(t) for t in pan["时期"]])

    def nll_of(th, X2, yv):
        beta, lna = th[:-1], th[-1]
        r = _np.exp(-lna)
        mu = _np.exp(_np.clip(X2 @ beta + (off if off is not None else 0), -20, 20))
        return -float((_gammaln(yv + r) - _gammaln(r) - _gammaln(yv + 1)
                       + r * _np.log(r / (r + mu)) + yv * _np.log(mu / (r + mu))).sum())

    def refit(yv):
        yv = _np.asarray(yv, float)
        if yv.sum() < 5:
            return {lab: {"IRR": _np.nan, "p": _np.nan} for lab in ("ln1p存量", "ln1p进士同期")}
        stock = _np.zeros(len(pan))
        for u in _np.unique(cun):
            m = cun == u
            stock[m] = _np.cumsum(yv[m]) - yv[m]
        X2 = Xd.copy()
        X2[:, jS] = _np.log1p(stock)
        try:
            res = _opt.minimize(lambda th: nll_of(th, X2, yv), th0, method="BFGS",
                                options={"maxiter": 2000, "gtol": 1e-4})
            th = res.x
            p_ = len(th)
            H = _np.zeros((p_, p_)); f0 = nll_of(th, X2, yv); eps = 1e-4
            for i in range(p_):
                ei = _np.zeros(p_); ei[i] = eps
                H[i, i] = (nll_of(th + ei, X2, yv) - 2 * f0
                           + nll_of(th - ei, X2, yv)) / eps ** 2
                for j in range(i + 1, p_):
                    ej = _np.zeros(p_); ej[j] = eps
                    H[i, j] = H[j, i] = (
                        nll_of(th + ei + ej, X2, yv) - nll_of(th + ei - ej, X2, yv)
                        - nll_of(th - ei + ej, X2, yv)
                        + nll_of(th - ei - ej, X2, yv)) / (4 * eps ** 2)
            bread = _np.linalg.pinv(H)
            beta, lna = th[:-1], th[-1]
            r = _np.exp(-lna)
            mu = _np.exp(_np.clip(X2 @ beta + (off if off is not None else 0), -20, 20))
            sb = X2 * ((yv - mu) * r / (r + mu))[:, None]
            sl = -r * (_dig(yv + r) - _dig(r) + _np.log(r / (r + mu))
                       + (mu - yv) / (r + mu))
            S = _np.column_stack([sb, sl])
            Sg = _np.zeros((G, p_))
            _np.add.at(Sg, clu, S)
            V = bread @ (Sg.T @ Sg) @ bread
            se = _np.sqrt(_np.maximum(_np.diag(V), 0))
            out = {}
            for j, lab in [(jS, "ln1p存量"), (jJ, "ln1p进士同期")]:
                b, s = float(th[j]), float(se[j])
                pv = float(2 * (1 - _st2.norm.cdf(abs(b / s)))) if s > 0 else 1.0
                out[lab] = {"IRR": float(_np.exp(b)), "p": pv}
            return out
        except Exception:
            return {lab: {"IRR": _np.nan, "p": _np.nan} for lab in ("ln1p存量", "ln1p进士同期")}

    return refit, pan_ui, pan_pi

def _sim33_chunk(task):
    import numpy as _np
    from scipy.spatial import cKDTree as _KD
    ctx = _sim33_light_ctx()
    PERS = ["唐宋", "元", "明", "清"]
    DYNS = ["宋及宋以前", "元", "明", "清"]
    rng = _np.random.default_rng(task["seed"])
    rng_mor = _np.random.default_rng(task["seed"] + 9)
    sy, ac = ctx["sy"], ctx["ac"]
    unames, U = ctx["unames"], ctx["U"]
    Wrs, WS, Wi = ctx["Wrs"], ctx["WS"], ctx["Wi"]  # Moran/Gi*：71 合并县域
    pools = ctx["pools"]
    U90, A90 = ctx["U90"], ctx["A90"]  # NNI/Ripley：保留原有点格局口径
    pools_ci = ctx["pools_ci"]
    ac_ids, ac_per, ac_xy, ac_id2i, bg_xy = (ctx["ac_ids"], ctx["ac_per"], ctx["ac_xy"],
                                            ctx["ac_id2i"], ctx["bg_xy"])
    gset = task["gset"]
    cal = task["cal"]
    n_iter = task["n_iter"]
    b_radius = task["b_radius"]

    m = sy["精度等级"].isin(gset).to_numpy()
    sub = sy[m].reset_index(drop=True)
    xy0 = sub[["_x", "_y"]].to_numpy()
    ui0 = sub["_ui"].to_numpy()
    ci0 = sub["_ci"].to_numpy()
    dyn = sub["朝代"].to_numpy()
    ids = sub["ID"].astype(int).to_numpy()
    is_b = (sub["精度等级"] == "B").to_numpy()
    is_c = (sub["精度等级"] == "C").to_numpy()
    n0 = len(sub)
    c2u = {u: k for k, u in enumerate(unames)}

    acm = ac["精度等级"].isin(gset).to_numpy()
    ac_idx = _np.where(acm)[0]
    pool_idx = {t: ac_idx[_np.array([PERS.index(ac_per[i]) < k for i in ac_idx])]
                for k, t in enumerate(PERS[1:], 1)}
    st_rows = []
    for s in task["strata"]:
        ai = int(s["ai"])  # 驱动端已解析为 ac 行下标
        if not acm[ai]:
            continue
        st_rows.append({"ai": ai, "period": s["period"], "clu": c2u.get(s["county"], 0),
                        "ctrl": _np.array(list(s["cov_ctrl_index"]), dtype=int),
                        "x_cov": _np.asarray(s["x_case"][1:], float),
                        "x_ctrl_cov": _np.asarray(s["x_ctrl"], dtype=float)[:, 1:]})
    base_gi = {d: set(v) for d, v in task["base_gi"].items()}

    _props = pd.Series(dyn).value_counts(normalize=True).to_dict()
    _pc9 = _sim33_perturb_ctx()
    _gc = _sim33_geo_setup(cal, n0, _props)
    ac_mat0 = _sim33_geo_acmat(sub["经度"].to_numpy(), sub["纬度"].to_numpy(),
                               dyn, _pc9)
    geo_r0 = _np.asarray(task["geo_base_r"], float)
    geo_s0 = _np.asarray(task["geo_base_s"], bool)
    geo_R, geo_SG = [], []

    refit, pan_ui, pan_pi = _sim33_nb2_worker(gset, task["nb2_th0"])
    cnt_mat0 = _np.column_stack([_np.bincount(ui0[dyn == d], minlength=U) for d in DYNS])

    def clogit_eval(xy_ac, alive_mask, cov_override=None):
        Xs, cl = [], []
        trees = {t: _KD(xy_ac[idx[alive_mask[idx]]])
                 for t, idx in pool_idx.items() if alive_mask[idx].any()}
        for r in st_rows:
            if not alive_mask[r["ai"]] or r["period"] not in trees:
                continue
            tr = trees[r["period"]]
            dc = float(tr.query(xy_ac[r["ai"]])[0])
            cb_d = tr.query(bg_xy[r["ctrl"]])[0]
            xc = (cov_override[r["period"]][r["ai"]] if cov_override is not None
                  else r["x_cov"])
            if not _np.isfinite(xc).all():
                continue  # 扰动后位置溢出 DEM 覆盖（如入海），该层本次迭代剔除
            Xs.append(_np.vstack([_np.concatenate([[_np.log(dc + 0.1)], xc])]
                                 + [_np.concatenate([[_np.log(d + 0.1)], cc])
                                    for d, cc in zip(cb_d, r["x_ctrl_cov"])]))
            cl.append(r["clu"])
        if len(Xs) < 10:
            return _np.nan, _np.nan
        b, pv, _ = _sim33_clogit_fit(_np.stack(Xs), _np.array(cl))
        return b, pv

    rows = []

    def rec(lev, it, ind, obj, v, pv):
        rows.append({"实验": task["kind"], "口径": cal, "删除比例": lev, "迭代": it,
                     "指标": ind, "对象": obj, "值": v, "p": pv})

    if task["kind"] == "pert":
        pc = _sim33_perturb_ctx()
        ac_pos_in_sub = _np.array([ac_id2i.get(i, -1) for i in ids])
        case_ai_by_t = {t: _np.array([r["ai"] for r in st_rows if r["period"] == t])
                        for t in PERS[1:]}
        alive0 = _np.zeros(len(ac), bool)
        alive0[ac_idx] = True
        for it in range(n_iter):
            xy = xy0.copy()
            nb = int(is_b.sum())
            rr = b_radius * _np.sqrt(rng.uniform(0, 1, nb))
            th = rng.uniform(0, 2 * _np.pi, nb)
            xy[is_b, 0] += rr * _np.cos(th)
            xy[is_b, 1] += rr * _np.sin(th)
            ci = ci0.copy()
            for c71 in _np.unique(ui0[is_c]):
                mc = is_c & (ui0 == c71)
                jj = rng.integers(0, len(pools[c71]), int(mc.sum()))
                xy[mc] = pools[c71][jj]
                ci[mc] = pools_ci[c71][jj]  # 71 单元内重撒可能跨 90 县界
            ui = ui0.copy()
            if nb:
                lo_, la_ = xy2ll_km(xy[is_b, 0], xy[is_b, 1])
                ui[is_b] = [ctx["_unit_of"](a, b) for a, b in zip(lo_, la_)]
                ci[is_b] = [ctx["_county_of90"](a, b) for a, b in zip(lo_, la_)]
            pkd = {}
            for d in DYNS:
                md = dyn == d
                R, pv = _r3_nni(xy[md], A90)
                cnt = _np.bincount(ui[md], minlength=U).astype(float)
                I, pI = _sim33_moran(cnt, Wrs, rng_mor, 99)
                pk = _sim33_ripley(xy[md], A90)
                pkd[d] = pk
                hs = _sim33_gi(cnt, WS, Wi)
                jac = (len(hs & base_gi[d]) / len(hs | base_gi[d])
                       if (hs | base_gi[d]) else _np.nan)
                rec(None, it, "NNI", d, R, pv)
                rec(None, it, "Moran", d, I, pI)
                rec(None, it, "Ripley L 峰值", d, pk, None)
                rec(None, it, "Gi* 热点", d, len(hs), jac)
            if len(pkd) == 4 and _np.isfinite(list(pkd.values())).all():
                rec(None, it, "Ripley 元>明清", "四时期",
                    float(pkd["元"] > pkd["明"] and pkd["元"] > pkd["清"]), None)
            cnt_mat = _np.column_stack([_np.bincount(ui[dyn == d], minlength=U)
                                        for d in DYNS])
            if _np.array_equal(cnt_mat, cnt_mat0):
                nb2r = task["nb2_base"]
            else:
                nb2r = refit(cnt_mat[pan_ui, pan_pi])
            for lab in ("ln1p存量", "ln1p进士同期"):
                rec(None, it, f"NB2 · {lab}", "县域面板",
                    nb2r[lab]["IRR"], nb2r[lab]["p"])
            xy_ac = ac_xy.copy()
            ok = ac_pos_in_sub >= 0
            xy_ac[ac_pos_in_sub[ok]] = xy[ok]
            cov_ov = {}
            for t, ais in case_ai_by_t.items():
                if len(ais):
                    cov_ov[t] = {ai: row for ai, row in
                                 zip(ais, _sim33_case_cov8(xy_ac[ais], t, pc))}
            b_, pv_ = clogit_eval(xy_ac, alive0, cov_ov)
            rec(None, it, "clogit · 前期网络距离", "匹配样本",
                2 ** b_ if _np.isfinite(b_) else _np.nan, pv_)
            # 十因子地理选择效应：扰动后书院位置重提取因子值，背景固定
            lo_g, la_g = xy2ll_km(xy[:, 0], xy[:, 1])
            _rs, _sg = _sim33_geo_eval(_sim33_geo_acmat(lo_g, la_g, dyn, _pc9),
                                       dyn, _gc)
            geo_R.append(_rs)
            geo_SG.append(_sg)
    else:  # del
        f = task["lev"]
        keep = max(5, int(round(n0 * (1 - f))))
        for it in range(n_iter):
            sur = _np.zeros(n0, bool)
            sur[rng.choice(n0, keep, replace=False)] = True
            pkd = {}
            for d in DYNS:
                md = (dyn == d) & sur
                if md.sum() < 5:
                    continue
                R, pv = _r3_nni(xy0[md], A90)
                cnt = _np.bincount(ui0[md], minlength=U).astype(float)
                I, pI = _sim33_moran(cnt, Wrs, rng_mor, 99)
                pk = _sim33_ripley(xy0[md], A90)
                pkd[d] = pk
                hs = _sim33_gi(cnt, WS, Wi)
                jac = (len(hs & base_gi[d]) / len(hs | base_gi[d])
                       if (hs | base_gi[d]) else _np.nan)
                rec(f, it, "NNI", d, R, pv)
                rec(f, it, "Moran", d, I, pI)
                rec(f, it, "Ripley L 峰值", d, pk, None)
                rec(f, it, "Gi* 热点", d, len(hs), jac)
            if len(pkd) == 4 and _np.isfinite(list(pkd.values())).all():
                rec(f, it, "Ripley 元>明清", "四时期",
                    float(pkd["元"] > pkd["明"] and pkd["元"] > pkd["清"]), None)
            # 十因子地理选择效应：存活记录子集（位置不变，视为未被观察到）
            _rs, _sg = _sim33_geo_eval(ac_mat0[sur], dyn[sur], _gc)
            geo_R.append(_rs)
            geo_SG.append(_sg)
            cnt_mat = _np.column_stack([_np.bincount(ui0[(dyn == d) & sur],
                                                     minlength=U) for d in DYNS])
            nb2r = refit(cnt_mat[pan_ui, pan_pi])
            for lab in ("ln1p存量", "ln1p进士同期"):
                rec(f, it, f"NB2 · {lab}", "县域面板", nb2r[lab]["IRR"], nb2r[lab]["p"])
            alive = _np.zeros(len(ac), bool)
            sur_ids = ids[sur]
            am = _np.isin(ac_ids, sur_ids)
            alive[ac_idx[am[ac_idx]]] = True
            b_, pv_ = clogit_eval(ac_xy, alive)
            rec(f, it, "clogit · 前期网络距离", "匹配样本",
                2 ** b_ if _np.isfinite(b_) else _np.nan, pv_)
    # 十因子聚合（worker 内完成，长表不记逐迭代，控制 CSV 体量）：
    # 判定保持率 = 方向（r 同号）与显著性（BH<0.05 同值）同时保持
    df_rows = pd.DataFrame(rows)
    gro = []
    if geo_R:
        Rm = _np.asarray(geo_R, float)
        Sm = _np.asarray(geo_SG, bool)
        for si, s in enumerate(_SIM33_GEO_SLICES):
            for j, fn in enumerate(_SIM33_GEO_FAC):
                k = si * 10 + j
                if not _np.isfinite(geo_r0[k]):
                    continue
                rv = Rm[:, k]
                okk = _np.isfinite(rv)
                if not okk.any():
                    continue
                dir_ok = (_np.sign(rv[okk]) == _np.sign(geo_r0[k]))
                jug = dir_ok & (Sm[okk, k] == geo_s0[k])
                gro.append({"实验": task["kind"], "口径": cal,
                            "删除比例": task["lev"], "指标": f"GEO · {fn}", "对象": s,
                            "基线值": round(float(geo_r0[k]), 4),
                            "中位": round(float(_np.nanmedian(rv)), 4),
                            "P2.5": round(float(_np.nanpercentile(rv, 2.5)), 4),
                            "P97.5": round(float(_np.nanpercentile(rv, 97.5)), 4),
                            "方向保持率": round(float(dir_ok.mean()), 4),
                            "判定保持率": round(float(jug.mean()), 4)})
    return df_rows, pd.DataFrame(gro)

def conclusion_sim_33(n_iter=1000, b_radius=2.5, seed=42, progress=None,
                      levels=(0.4, 0.5, 0.6, 0.7, 0.8), n_jobs=-1):
    import numpy as _np
    from scipy import stats as _st2

    PERS = ["唐宋", "元", "明", "清"]
    DYNS = ["宋及宋以前", "元", "明", "清"]
    CALS = [("A", ("A",)), ("A+B", ("A", "B")), ("A+B+C", ("A", "B", "C"))]
    TAG323 = {"A": "仅A", "A+B": "AB", "A+B+C": "ABC"}

    ctx = _sim33_light_ctx()
    sy, ac = ctx["sy"], ctx["ac"]
    unames, U = ctx["unames"], ctx["U"]
    Wrs, WS, Wi = ctx["Wrs"], ctx["WS"], ctx["Wi"]  # Moran/Gi*：71 合并县域
    U90, A90 = ctx["U90"], ctx["A90"]  # NNI/Ripley：保留原有点格局口径

    # 基线 clogit 匹配集（主进程一次性）
    need = [("std", TAG323[c]) for c, _ in CALS]
    if any(k not in _MATCH323_CACHE for k in need):
        if progress:
            progress("基线匹配（mech_match_323，约 1–2 分钟）…")
        _fm, _ = mech_match_323(seed=seed, extra_tracks=[(("A", "B"), "AB")])
        import matplotlib.pyplot as _plt3
        _plt3.close(_fm)

    # 基线统计量（固定子种子，所有口径一次）
    rng_base = _np.random.default_rng(seed + 777)
    base_rows, tasks = [], []
    _S33_SEED = {"A": 11, "A+B": 22, "A+B+C": 33}
    for cal, gset in CALS:
        if progress:
            progress(f"口径 {cal}：基线计算 …")
        m = sy["精度等级"].isin(gset).to_numpy()
        sub = sy[m].reset_index(drop=True)
        xy0 = sub[["_x", "_y"]].to_numpy()
        ui0 = sub["_ui"].to_numpy()
        dyn = sub["朝代"].to_numpy()
        base_gi = {}
        pk0 = {}
        for d in DYNS:
            md = dyn == d
            cnt = _np.bincount(ui0[md], minlength=U).astype(float)
            R, pv = _r3_nni(xy0[md], A90)
            I, pI = _sim33_moran(cnt, Wrs, rng_base, 999)
            pk = _sim33_ripley(xy0[md], A90)
            pk0[d] = pk
            base_gi[d] = _sim33_gi(cnt, WS, Wi)
            base_rows.append({"口径": cal, "指标": "NNI", "对象": d,
                              "基线值": round(R, 4), "基线p": round(pv, 4),
                              "基线判定": "显著集聚" if (pv < .05 and R < 1) else "非显著集聚"})
            base_rows.append({"口径": cal, "指标": "Moran", "对象": d,
                              "基线值": round(I, 4), "基线p": round(pI, 4),
                              "基线判定": "显著" if (pI < .05 and I > 0) else "n.s."})
            base_rows.append({"口径": cal, "指标": "Ripley L 峰值", "对象": d,
                              "基线值": round(pk, 2), "基线p": None, "基线判定": "—"})
            base_rows.append({"口径": cal, "指标": "Gi* 热点", "对象": d,
                              "基线值": len(base_gi[d]), "基线p": None,
                              "基线判定": "热点县数"})
        # 元代优势尺度大于明清（核心空间演变关系）的基线判定
        base_rows.append({"口径": cal, "指标": "Ripley 元>明清", "对象": "四时期",
                          "基线值": float(pk0["元"] > pk0["明"] and pk0["元"] > pk0["清"]),
                          "基线p": None, "基线判定": "—"})

        # 3.2.1 十因子地理选择基线（与模拟同估计量：快速提取＋同批背景点，seed 固定 42）
        if progress:
            progress(f"口径 {cal}：十因子地理选择基线 …")
        _pc9m = _sim33_perturb_ctx()
        _props0 = sub["朝代"].value_counts(normalize=True).to_dict()
        _gcm = _sim33_geo_setup(cal, len(sub), _props0)
        _dyn0 = sub["朝代"].to_numpy()
        _m0 = _sim33_geo_acmat(sub["经度"].to_numpy(), sub["纬度"].to_numpy(),
                               _dyn0, _pc9m)
        g_r0, g_s0 = _sim33_geo_eval(_m0, _dyn0, _gcm)
        for si, _s in enumerate(_SIM33_GEO_SLICES):
            for j, _fn in enumerate(_SIM33_GEO_FAC):
                k = si * 10 + j
                if not _np.isfinite(g_r0[k]):
                    continue
                base_rows.append({"口径": cal, "指标": f"GEO · {_fn}", "对象": _s,
                                  "基线值": round(float(g_r0[k]), 4), "基线p": None,
                                  "基线判定": "显著" if g_s0[k] else "n.s."})

        # NB2 基线（论文口径慢路径）
        pan = _mech_panel323(gset)
        fit0, cse0, buildX = _nb2_suite(pan)
        Xd, nm, off = buildX(pan, _GEO5 + ["ln1p存量", "ln1p进士同期"], True)
        M0 = fit0(Xd, off, "base")
        se0, _ = cse0(M0, Xd, off)
        jS, jJ = nm.index("ln1p存量"), nm.index("ln1p进士同期")
        nb2_base = {}
        for lab, j in [("ln1p存量", jS), ("ln1p进士同期", jJ)]:
            pv = float(2 * (1 - _st2.norm.cdf(abs(M0["th"][j] / se0[j]))))
            nb2_base[lab] = {"IRR": float(_np.exp(M0["th"][j])), "p": pv}
            base_rows.append({"口径": cal, "指标": f"NB2 · {lab}", "对象": "县域面板",
                              "基线值": round(nb2_base[lab]["IRR"], 4),
                              "基线p": round(pv, 4),
                              "基线判定": "显著" if pv < .05 else "n.s."})

        # clogit 基线（向量化拟合，D 走 GK 投影重算，与模拟同尺度）
        acm = ac["精度等级"].isin(gset).to_numpy()
        ac_idx = _np.where(acm)[0]
        ac_xy = ctx["ac_xy"]
        pool_idx = {t: ac_idx[_np.array([PERS.index(ctx["ac_per"][i]) < k
                                         for i in ac_idx])]
                    for k, t in enumerate(PERS[1:], 1)}
        st_rows = []
        for s in _MATCH323_CACHE.get(("std", TAG323[cal]), []):
            ai = ctx["ac_id2i"].get(int(s["id"]))
            if ai is None or not acm[ai]:
                continue
            st_rows.append({"ai": ai, "period": s["period"], "county": s["county"],
                            "cov_ctrl_index": list(s["cov_ctrl"].index),
                            "x_case": _np.asarray(s["x_case"], float),
                            "x_ctrl": _np.asarray(s["x_ctrl"], dtype=float)})
        c2u = {u: k for k, u in enumerate(unames)}

        def clogit_eval0(xy_ac, alive_mask):
            Xs, cl = [], []
            trees = {t: __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(
                         xy_ac[idx[alive_mask[idx]]])
                     for t, idx in pool_idx.items() if alive_mask[idx].any()}
            for r in st_rows:
                if not alive_mask[r["ai"]] or r["period"] not in trees:
                    continue
                tr = trees[r["period"]]
                dc = float(tr.query(xy_ac[r["ai"]])[0])
                cb_d = tr.query(ctx["bg_xy"][_np.array(r["cov_ctrl_index"], dtype=int)])[0]
                Xs.append(_np.vstack(
                    [_np.concatenate([[_np.log(dc + 0.1)], r["x_case"][1:]])]
                    + [_np.concatenate([[_np.log(dd + 0.1)], cc[1:]])
                       for dd, cc in zip(cb_d, r["x_ctrl"])]))
                cl.append(c2u.get(r["county"], 0))
            if len(Xs) < 10:
                return _np.nan, _np.nan
            b, pv, _ = _sim33_clogit_fit(_np.stack(Xs), _np.array(cl))
            return b, pv

        alive0 = _np.zeros(len(ac), bool)
        alive0[ac_idx] = True
        b0, p0c = clogit_eval0(ac_xy, alive0)
        base_rows.append({"口径": cal, "指标": "clogit · 前期网络距离", "对象": "匹配样本",
                          "基线值": round(2 ** b0, 4) if _np.isfinite(b0) else None,
                          "基线p": round(p0c, 4) if _np.isfinite(p0c) else None,
                          "基线判定": "显著" if (_np.isfinite(p0c) and p0c < .05) else "n.s."})

        # 实验块任务
        common = {"cal": cal, "gset": gset, "n_iter": n_iter, "b_radius": b_radius,
                  "strata": st_rows, "nb2_th0": M0["th"], "nb2_base": nb2_base,
                  "base_gi": {d: sorted(v) for d, v in base_gi.items()},
                  "geo_base_r": g_r0.tolist(), "geo_base_s": g_s0.tolist()}
        if cal != "A":
            tasks.append({**common, "kind": "pert", "lev": None,
                          "seed": seed * 1000 + _S33_SEED[cal]})
        for li, f in enumerate(levels):
            tasks.append({**common, "kind": "del", "lev": f,
                          "seed": seed * 1000 + _S33_SEED[cal] + 100 * (li + 1)})

    # ---------- 多进程执行 ----------
    if progress:
        progress(f"并行模拟：{len(tasks)} 个实验块（每块 {n_iter} 次迭代）…")
    from joblib import Parallel as _Par, delayed as _del
    gen = _Par(n_jobs=n_jobs, return_as="generator")(_del(_sim33_chunk)(t) for t in tasks)
    dfs, geo_frames = [], []
    for k, (dfc, dge) in enumerate(gen):
        dfs.append(dfc)
        if len(dge):
            geo_frames.append(dge)
        if progress:
            progress(f"实验块完成 {k + 1}/{len(tasks)}")
    df_long = pd.concat(dfs, ignore_index=True)
    df_base = pd.DataFrame(base_rows)

    # ---------- 汇总 ----------
    sum_rows = []
    for (exp, cal, lev, ind, obj), g in df_long.groupby(
            ["实验", "口径", "删除比例", "指标", "对象"], dropna=False):
        v = g["值"].to_numpy(dtype=float)
        pv = g["p"].to_numpy(dtype=float)
        bro = df_base[(df_base["口径"] == cal) & (df_base["指标"] == ind)
                      & (df_base["对象"] == obj)]
        rec = {"实验": exp, "口径": cal, "删除比例": lev, "指标": ind, "对象": obj,
               "基线值": float(bro["基线值"].iloc[0]) if len(bro) else _np.nan,
               "中位": round(float(_np.nanmedian(v)), 4),
               "P2.5": round(float(_np.nanpercentile(v, 2.5)), 4),
               "P97.5": round(float(_np.nanpercentile(v, 97.5)), 4)}
        if ind in ("NNI", "Moran"):
            bsig = bro["基线判定"].iloc[0] in ("显著集聚", "显著")
            thr = (v < 1) if ind == "NNI" else (v > 0)
            rec["判定保持率"] = round(float(_np.nanmean(((pv < .05) & thr) == bsig)), 4)
        elif ind.startswith("NB2") or ind.startswith("clogit"):
            bsig = bro["基线判定"].iloc[0] == "显著"
            if ind.startswith("NB2"):
                dir_ok = (v > 1) == (bro["基线值"].iloc[0] > 1)
            else:
                dir_ok = (v < 1) == (bro["基线值"].iloc[0] < 1)
            rec["方向保持率"] = round(float(_np.nanmean(dir_ok)), 4)
            rec["判定保持率"] = round(float(_np.nanmean(dir_ok & ((pv < .05) == bsig))), 4)
        elif ind == "Gi* 热点":
            rec["Jaccard中位"] = round(float(_np.nanmedian(pv)), 4)
            rec["Jaccard_P5"] = round(float(_np.nanpercentile(pv, 5)), 4)
        elif ind == "Ripley 元>明清":
            bv = float(bro["基线值"].iloc[0]) if len(bro) else _np.nan
            rec["判定保持率"] = round(float(_np.nanmean(v == bv)), 4)
        sum_rows.append(rec)
    rip = df_long[df_long["指标"] == "Ripley L 峰值"]
    for (exp, cal, lev), g in rip.groupby(["实验", "口径", "删除比例"], dropna=False):
        tab = g.pivot_table(index="迭代", columns="对象", values="值")
        bro = df_base[(df_base["口径"] == cal) & (df_base["指标"] == "Ripley L 峰值")]
        border = list(bro.sort_values("基线值")["对象"])
        ok = tot = 0
        for _, row in tab.iterrows():
            if row[border].isna().any():
                continue
            tot += 1
            if list(row[border].sort_values().index) == border:
                ok += 1
        sum_rows.append({"实验": exp, "口径": cal, "删除比例": lev,
                         "指标": "Ripley 排序", "对象": "四时期",
                         "基线值": _np.nan, "中位": _np.nan, "P2.5": _np.nan,
                         "P97.5": _np.nan,
                         "判定保持率": round(ok / tot, 4) if tot else _np.nan})
    # 十因子地理选择：worker 内已聚合，直接并入汇总
    if geo_frames:
        sum_rows.extend(pd.concat(geo_frames, ignore_index=True).to_dict("records"))
    df_sum = pd.DataFrame(sum_rows)
    return {"base": df_base, "long": df_long, "summary": df_sum}

def _sim33_row(df_s, exp, cal, lev, ind, obj):
    q = df_s[(df_s["实验"] == exp) & (df_s["口径"] == cal)
             & (df_s["指标"] == ind) & (df_s["对象"] == obj)]
    q = q[q["删除比例"].isna()] if lev is None else q[q["删除比例"] == lev]
    return q.iloc[0] if len(q) else None

_SIM33_DYNS = ["宋及宋以前", "元", "明", "清"]

_SIM33_DEN = {"宋及宋以前": "Tang&Song", "元": "Yuan", "明": "Ming", "清": "Qing"}

_SIM33_CALS = ["A", "A+B", "A+B+C"]

_SIM33_C2 = {"A+B": "#4292c6", "A+B+C": "#08519c"}

_SIM33_DSH = {"宋及宋以前": {"A": "#fcae91", "A+B": "#ef3b2c", "A+B+C": "#99000d"},
              "元": {"A": "#fdb863", "A+B": "#e08214", "A+B+C": "#a63603"},
              "明": {"A": "#cbc9e2", "A+B": "#8073ac", "A+B+C": "#54278f"},
              "清": {"A": "#9ecae1", "A+B": "#4292c6", "A+B+C": "#08519c"}}

_SIM33_LEVS = [0.4, 0.5, 0.6, 0.7, 0.8]

_SIM33_GEO5 = [("Elevation (m)", "Elevation"),
               ("Slope (°)", "Slope"),
               ("Relief (m)", "Relief"),
               ("Dist. to river 1820 (km)", "River dist."),
               ("Dist. to county seat (km)", "County-seat dist.")]

_SIM33_ROWS_KEEP = (
    [(f"NNI · {_SIM33_DEN[d]}", "NNI", d, "keep") for d in _SIM33_DYNS]
    + [(f"Moran's I · {_SIM33_DEN[d]}", "Moran", d, "keep") for d in _SIM33_DYNS]
    + [("Neg. binomial · Prior stock", "NB2 · ln1p存量", "县域面板", "keep"),
       ("Neg. binomial · Jinshi", "NB2 · ln1p进士同期", "县域面板", "keep"),
       ("Cond. logit · Prior network", "clogit · 前期网络距离", "匹配样本", "keep"),
       ("Ripley L · Yuan>Ming&Qing", "Ripley 元>明清", "四时期", "keep")]
    + [(f"Gi* Jaccard · {_SIM33_DEN[d]}", "Gi* 热点", d, "jac") for d in _SIM33_DYNS]
    + [(f"Geo r · {sh}", f"GEO · {fn}", "综合", "keep") for fn, sh in _SIM33_GEO5])

_SIM33_ROWS_HEAT = (
    [(f"NNI · {_SIM33_DEN[d]}", "NNI", d) for d in _SIM33_DYNS]
    + [(f"Moran · {_SIM33_DEN[d]}", "Moran", d) for d in _SIM33_DYNS]
    + [("NB Prior stock", "NB2 · ln1p存量", "县域面板"),
       ("NB Jinshi", "NB2 · ln1p进士同期", "县域面板"),
       ("clogit Prior net.", "clogit · 前期网络距离", "匹配样本"),
       ("Ripley Yuan>M&Q", "Ripley 元>明清", "四时期")]
    + [(f"Geo · {sh}", f"GEO · {fn}", "综合") for fn, sh in _SIM33_GEO5])

_SIM33_ROWS_MAIN = (
    [(f"NNI · {_SIM33_DEN[d]}", "NNI", d, "keep") for d in _SIM33_DYNS]
    + [(f"Moran's I · {_SIM33_DEN[d]}", "Moran", d, "keep") for d in _SIM33_DYNS]
    + [("Ripley L · Yuan>Ming&Qing", "Ripley 元>明清", "四时期", "keep"),
       ("Neg. binomial · Prior stock", "NB2 · ln1p存量", "县域面板", "keep"),
       ("Neg. binomial · Jinshi", "NB2 · ln1p进士同期", "县域面板", "keep"),
       ("Cond. logit · Prior network", "clogit · 前期网络距离", "匹配样本", "keep")]
    + [(f"Geo r · {sh}", f"GEO · {fn}", "综合", "keep") for fn, sh in _SIM33_GEO5])

def _sim33_panel_keep(ax, out, letter):
    import numpy as _np
    from matplotlib.lines import Line2D
    df_s = out["summary"]
    rows_a = _SIM33_ROWS_KEEP
    for yi, (lab, ind, obj, kind) in enumerate(rows_a):
        y = len(rows_a) - 1 - yi
        for cal in ("A+B", "A+B+C"):
            r = _sim33_row(df_s, "pert", cal, None, ind, obj)
            if r is None:
                continue
            v = r["Jaccard中位"] if kind == "jac" else r["判定保持率"]
            if pd.isna(v):
                continue
            ax.plot(float(v) * 100, y, "o", ms=4.2, color=_SIM33_C2[cal],
                    mec="white", mew=0.5, zorder=3)
        if yi in (3, 7, 11, 15):
            ax.axhline(y - 0.5, color="#e6e6e6", lw=0.5, zorder=1)
    ax.axvline(95, color="#aaaaaa", lw=0.6, ls=(0, (4, 3)), zorder=2)
    ax.set_yticks([len(rows_a) - 1 - i for i in range(len(rows_a))])
    ax.set_yticklabels([r[0] for r in rows_a], fontsize=5.4)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Baseline decision preserved / Jaccard similarity (%)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color="#f0f0f0", lw=0.4)
    ax.set_axisbelow(True)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    ax.set_title(letter, fontsize=10, fontweight="bold", loc="left", pad=7)
    h2 = [Line2D([0], [0], color=_SIM33_C2[c], lw=0, marker="o", ms=4.2,
                 mec="white", mew=0.5, label=c) for c in ("A+B", "A+B+C")]
    ax.legend(handles=h2, fontsize=6, frameon=False, loc="lower left",
              bbox_to_anchor=(0.015, 0.02), handletextpad=0.3, borderpad=0.2,
              labelspacing=0.3,
              title="Locational-uncertainty simulation (Grade A anchored)",
              title_fontsize=5.6)

def _sim33_panel_mech(spec, out, letter):
    import numpy as _np
    from matplotlib.lines import Line2D
    from matplotlib.gridspec import GridSpecFromSubplotSpec as _GSS
    df_s, df_b = out["summary"], out["base"]
    fig = spec.get_gridspec().figure
    gsb = _GSS(2, 1, subplot_spec=spec, height_ratios=[1, 0.72], hspace=0.5)
    axb1 = fig.add_subplot(gsb[0])
    axb2 = fig.add_subplot(gsb[1])
    for axb, items, x0, x1, xlab in (
            (axb1, [("NB2 · ln1p存量", "Prior stock"),
                    ("NB2 · ln1p进士同期", "Jinshi")], 1.0, 1.75, "IRR"),
            (axb2, [("clogit · 前期网络距离", "Prior network")], 0.25, 0.75, "OR")):
        for yi, (ind, lab) in enumerate(items):
            y = len(items) - 1 - yi
            for cal in ("A+B", "A+B+C"):
                r = _sim33_row(df_s, "pert", cal, None, ind,
                               "县域面板" if ind.startswith("NB2") else "匹配样本")
                if r is None:
                    continue
                b = df_b[(df_b["口径"] == cal) & (df_b["指标"] == ind)]
                bv = float(b["基线值"].iloc[0]) if len(b) else _np.nan
                axb.plot([r["P2.5"], r["P97.5"]], [y, y], color=_SIM33_C2[cal],
                         lw=1.1, solid_capstyle="round", zorder=2)
                axb.plot(r["中位"], y, "o", ms=4.4, color=_SIM33_C2[cal],
                         mec="white", mew=0.5, zorder=3)
                axb.plot(bv, y, "D", ms=3.8, mfc="white", mec=_SIM33_C2[cal],
                         mew=0.9, zorder=3)
        axb.axvline(1.0, color="#aaaaaa", lw=0.6, ls=(0, (4, 3)), zorder=1)
        axb.set_yticks([len(items) - 1 - i for i in range(len(items))])
        axb.set_yticklabels([it[1] for it in items], fontsize=5.8)
        axb.set_ylim(-0.55, len(items) - 0.45)
        axb.set_xlim(x0, x1)
        axb.set_xlabel(xlab, fontsize=6)
        axb.tick_params(axis="x", labelsize=6)
        axb.grid(axis="x", color="#f0f0f0", lw=0.4)
        axb.set_axisbelow(True)
        for spn in ("top", "right"):
            axb.spines[spn].set_visible(False)
    hb = [Line2D([0], [0], color="#666666", lw=0, marker="D", ms=3.6, mfc="white",
                 mec="#666666", mew=0.9, label="Baseline"),
          Line2D([0], [0], color="#666666", lw=1.1, marker="o", ms=4.0,
                 mec="white", mew=0.4, label="Median + 95% interval")]
    axb1.legend(handles=hb, fontsize=5.6, frameon=False, loc="upper left",
                handletextpad=0.3, borderpad=0.1, labelspacing=0.3)
    axb1.set_title(letter, fontsize=10, fontweight="bold", loc="left", pad=7)

def _sim33_panel_heat(spec, out, letter, drop_nni=False):
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    from matplotlib.gridspec import GridSpecFromSubplotSpec as _GSS
    df_s = out["summary"]
    rows_h = _SIM33_ROWS_HEAT[4:] if drop_nni else _SIM33_ROWS_HEAT
    fig = spec.get_gridspec().figure
    gsh = _GSS(1, 3, subplot_spec=spec, wspace=0.10)
    cmap = _LSC.from_list("sim33", ["#f7fbff", "#08519c"])
    for k, cal in enumerate(_SIM33_CALS):
        axc = fig.add_subplot(gsh[k])
        M = _np.full((len(rows_h), len(_SIM33_LEVS)), _np.nan)
        for i, (_, ind, obj) in enumerate(rows_h):
            for j, lv in enumerate(_SIM33_LEVS):
                r = _sim33_row(df_s, "del", cal, lv, ind, obj)
                if r is not None and not pd.isna(r["判定保持率"]):
                    M[i, j] = float(r["判定保持率"]) * 100
        axc.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not _np.isnan(M[i, j]):
                    axc.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center",
                             fontsize=4.4,
                             color="white" if M[i, j] > 55 else "#333333")
        axc.set_xticks(range(len(_SIM33_LEVS)))
        axc.set_xticklabels([f"{int(l * 100)}" for l in _SIM33_LEVS], fontsize=5.4)
        if k == 0:
            axc.set_yticks(range(len(rows_h)))
            axc.set_yticklabels([r[0] for r in rows_h], fontsize=5.2)
        else:
            axc.set_yticks([])
        axc.set_xlabel("Deletion (%)", fontsize=6)
        ttl = (f"{letter}  Grade A".strip() if k == 0
               else ("Grade A+B" if k == 1 else "Grade A+B+C"))
        axc.set_title(ttl, fontsize=8 if k == 0 else 7,
                      fontweight="bold" if k == 0 else "normal", loc="left", pad=4)
        for spn in ("top", "right", "left", "bottom"):
            axc.spines[spn].set_visible(False)

def _sim33_panel_jac(ax, out, letter):
    from matplotlib.lines import Line2D
    df_s = out["summary"]
    for d in _SIM33_DYNS:
        for cal in _SIM33_CALS:
            xs, ys = [], []
            for lv in _SIM33_LEVS:
                r = _sim33_row(df_s, "del", cal, lv, "Gi* 热点", d)
                if r is not None and not pd.isna(r["Jaccard中位"]):
                    xs.append(lv * 100)
                    ys.append(float(r["Jaccard中位"]) * 100)
            if xs:
                ax.plot(xs, ys, marker="o", ms=3.2, lw=1.3, color=_SIM33_DSH[d][cal],
                        mec="white", mew=0.4, zorder=3)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Random deletion (%)", fontsize=7)
    ax.set_ylabel("Gi* hotspot Jaccard with baseline (%)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(color="#f0f0f0", lw=0.4)
    ax.set_axisbelow(True)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    ax.set_title(letter, fontsize=10, fontweight="bold", loc="left", pad=7)
    h_dyn = [Line2D([0], [0], color=_SIM33_DSH[d]["A+B"], lw=1.6, marker="o",
                    ms=3.4, mec="white", mew=0.4, label=_SIM33_DEN[d])
             for d in _SIM33_DYNS]
    h_cal = [Line2D([0], [0], color=g, lw=1.6, marker="o", ms=3.4, mec="white",
                    mew=0.4, label=c)
             for g, c in zip(["#c7c7c7", "#8c8c8c", "#3a3a3a"], _SIM33_CALS)]
    leg1 = ax.legend(handles=h_dyn, fontsize=6, frameon=False, loc="center left",
                     bbox_to_anchor=(0.015, 0.44), handlelength=1.4,
                     labelspacing=0.35, title="Dynasty", title_fontsize=6)
    leg1.get_title().set_fontweight("bold")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=h_cal, fontsize=6, frameon=False, loc="center left",
                     bbox_to_anchor=(0.015, 0.10), handlelength=1.4,
                     labelspacing=0.35, title="Evidence grade", title_fontsize=6)
    leg2.get_title().set_fontweight("bold")

def _sim33_panel_dellines(ax, out, letter="(c)"):
    from matplotlib.lines import Line2D
    df_s = out["summary"]
    for d in _SIM33_DYNS:
        for cal in _SIM33_CALS:
            xs, ys = [], []
            for lv in _SIM33_LEVS:
                r = _sim33_row(df_s, "del", cal, lv, "NNI", d)
                if r is not None and not pd.isna(r["判定保持率"]):
                    xs.append(lv * 100)
                    ys.append(float(r["判定保持率"]) * 100)
            if xs:
                ax.plot(xs, ys, marker="o", ms=3.4, lw=1.3, color=_SIM33_DSH[d][cal],
                        mec="white", mew=0.4, zorder=3)
    ax.axhline(95, color="#aaaaaa", lw=0.6, ls=(0, (4, 3)))
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Random deletion (%)", fontsize=7)
    ax.set_ylabel("Baseline NNI decision preserved (%)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(color="#f0f0f0", lw=0.4)
    ax.set_axisbelow(True)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    ax.set_title(letter, fontsize=10, fontweight="bold", loc="left", pad=7)
    h_dyn = [Line2D([0], [0], color=_SIM33_DSH[d]["A+B"], lw=1.6, marker="o",
                    ms=3.6, mec="white", mew=0.4, label=_SIM33_DEN[d])
             for d in _SIM33_DYNS]
    h_cal = [Line2D([0], [0], color=g, lw=1.6, marker="o", ms=3.6, mec="white",
                    mew=0.4, label=c)
             for g, c in zip(["#c7c7c7", "#8c8c8c", "#3a3a3a"], _SIM33_CALS)]
    leg1 = ax.legend(handles=h_dyn, fontsize=6, frameon=False, loc="center left",
                     bbox_to_anchor=(0.015, 0.42), handlelength=1.4,
                     labelspacing=0.35, title="Dynasty", title_fontsize=6)
    leg1.get_title().set_fontweight("bold")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=h_cal, fontsize=6, frameon=False, loc="center left",
                     bbox_to_anchor=(0.015, 0.10), handlelength=1.4,
                     labelspacing=0.35, title="Evidence grade", title_fontsize=6)
    leg2.get_title().set_fontweight("bold")

_SIM33_GEO5_A5 = [("Elevation (m)", "Elevation"), ("Slope (°)", "Slope"),
                  ("Relief (m)", "Relief"), ("Dist. to river 1820 (km)", "River"),
                  ("Dist. to county seat (km)", "County seat")]

_SIM33_ROWS_A6 = (
    [(f"NNI · {_SIM33_DEN[d]}", "NNI", d) for d in _SIM33_DYNS]
    + [(f"Moran's I · {_SIM33_DEN[d]}", "Moran", d) for d in _SIM33_DYNS]
    + [("Ripley L · Yuan>M&Q", "Ripley 元>明清", "四时期"),
       ("NB · Prior stock", "NB2 · ln1p存量", "县域面板"),
       ("NB · Jinshi", "NB2 · ln1p进士同期", "县域面板"),
       ("clogit · Prior network", "clogit · 前期网络距离", "匹配样本")]
    + [(f"Geo · {sh}", f"GEO · {fn}", "综合") for fn, sh in _SIM33_GEO5_A5])

def _sim33_panel_a7(spec, out):
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    from matplotlib.gridspec import GridSpecFromSubplotSpec as _GSS
    df_s = out["summary"]
    fig = spec.get_gridspec().figure
    gs = _GSS(1, 2, subplot_spec=spec, width_ratios=[1.04, 0.96], wspace=0.32)
    axm = fig.add_subplot(gs[0])
    cals = ("A+B", "A+B+C")
    cm_p = _LSC.from_list("a7p", ["#f7fbff", "#08519c"])
    rows = _SIM33_ROWS_A6
    rowsj = [(f"Gi* · {_SIM33_DEN[d]}", "Gi* 热点", d) for d in _SIM33_DYNS]
    n1, n2 = len(rows), len(rowsj)          # 17, 4
    M = _np.full((n1, 2), _np.nan)
    for i, (_, ind, obj) in enumerate(rows):
        for j, cal in enumerate(cals):
            r = _sim33_row(df_s, "pert", cal, None, ind, obj)
            if r is not None and not pd.isna(r["判定保持率"]):
                M[i, j] = float(r["判定保持率"]) * 100
    Mj = _np.full((n2, 2), _np.nan)
    # 迭代占比」——中位数 8 格全为 100% 掩盖了迭代间波动，易被误读为零变动；
    # 直接从长表按迭代统计 exact-match 比例（Jaccard==1），长表缺失时回退中位数。
    try:
        _dfl = out["long"]
        _gil = _dfl[(_dfl["实验"] == "pert") & (_dfl["指标"] == "Gi* 热点")]
    except Exception:
        _gil = None
    for i, (_, ind, obj) in enumerate(rowsj):
        for j, cal in enumerate(cals):
            if _gil is not None:
                _sub = _gil[(_gil["口径"] == cal) & (_gil["对象"] == obj)]["p"]
                if len(_sub):
                    Mj[i, j] = float((_sub >= 0.9999).mean()) * 100
                    continue
            r = _sim33_row(df_s, "pert", cal, None, ind, obj)
            if r is not None and not pd.isna(r["Jaccard中位"]):
                Mj[i, j] = float(r["Jaccard中位"]) * 100
    # 上块：行 i 中心 y = n1+n2−i（extent bottom=n2+0.5, top=n1+n2+0.5）
    axm.imshow(M, cmap=cm_p, vmin=0, vmax=100, origin="upper",
               extent=[-0.5, 1.5, n2 + 0.5, n1 + n2 + 0.5], aspect="auto")
    # 下块（Gi* Jaccard）：行 i 中心 y = n2−1−i（extent bottom=−0.5, top=n2−0.5）
    axm.imshow(Mj, cmap=cm_p, vmin=0, vmax=100, origin="upper",
               extent=[-0.5, 1.5, -0.5, n2 - 0.5], aspect="auto")
    for i in range(n1):
        for j in range(2):
            if not _np.isnan(M[i, j]):
                axm.text(j, n1 + n2 - i, f"{M[i, j]:.0f}", ha="center", va="center",
                         fontsize=7, color="white" if M[i, j] > 55 else "#333333")
    for i in range(n2):
        for j in range(2):
            if not _np.isnan(Mj[i, j]):
                axm.text(j, n2 - 1 - i, f"{Mj[i, j]:.0f}", ha="center", va="center",
                         fontsize=7, color="white" if Mj[i, j] > 55 else "#333333")
    for br in (4, 8, 12):                      # NNI×4 | Moran×4 | Ripley+NB+clogit×4 | Geo
        axm.axhline(n1 + n2 - br + 0.5, color="white", lw=1.2, zorder=2)
    # 下块 Jaccard 标注移到矩阵正下方，两块各有归属说明）
    axm.text(0.5, n2, "Decision preserved (%)", ha="center", va="center",
             fontsize=7, color="#666666", style="italic")
    axm.text(0.5, -1.05, "Gi* hotspot-set identical to baseline (%)", ha="center", va="center",
             fontsize=7, color="#666666", style="italic")
    axm.set_xlim(-0.5, 1.5)
    axm.set_ylim(-1.6, n1 + n2 + 0.5)
    axm.set_xticks([0, 1])
    axm.set_xticklabels(["A+B", "A+B+C"], fontsize=8)
    axm.xaxis.set_ticks_position("top")
    ypos = [n1 + n2 - i for i in range(n1)] + [n2 - 1 - i for i in range(n2)]
    axm.set_yticks(ypos)
    axm.set_yticklabels([r[0] for r in rows] + [r[0] for r in rowsj], fontsize=7.5)
    axm.tick_params(length=0)
    for spn in ("top", "right", "left", "bottom"):
        axm.spines[spn].set_visible(False)
    axm.set_title("(a)", fontsize=10, fontweight="bold", loc="left", pad=17)
    _sim33_panel_violin_ratio(gs[1], out)

def _sim33_panel_violin_ratio(spec, out):
    import numpy as _np
    df_l = out.get("long")
    df_b = out["base"]
    fig = spec.get_gridspec().figure
    ax = fig.add_subplot(spec)
    _pos = ax.get_position()
    ax.set_position([_pos.x0, _pos.y0 + 0.040, _pos.width, _pos.height - 0.040])
    groups = [("Prior stock", "IRR", "NB2 · ln1p存量", "县域面板"),
              ("Jinshi", "IRR", "NB2 · ln1p进士同期", "县域面板"),
              ("Prior network", "OR", "clogit · 前期网络距离", "匹配样本")]
    ylabs, ypos = [], []
    for gi, (gname, gtag, ind, obj) in enumerate(groups):
        for j, cal in enumerate(("A+B", "A+B+C")):
            y = (2 - gi) * 1.4 + (0.35 - j * 0.70)
            vals = None
            if df_l is not None:
                q = df_l[(df_l["实验"] == "pert") & (df_l["口径"] == cal)
                         & (df_l["指标"] == ind) & (df_l["对象"] == obj)]
                vals = q["值"].to_numpy(dtype=float)
            b0 = df_b[(df_b["口径"] == cal) & (df_b["指标"] == ind)]
            if vals is None or len(vals) < 10 or not len(b0):
                continue
            rat = vals / float(b0["基线值"].iloc[0])
            vp = ax.violinplot(rat, positions=[y], vert=False, widths=0.48,
                               showmedians=True, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor(_SIM33_C2[cal])
                b.set_edgecolor("none")
                b.set_alpha(0.45)
            vp["cmedians"].set_color(_SIM33_C2[cal])
            vp["cmedians"].set_linewidth(1.2)
            # 分布紧贴 1.0 时小提琴薄成细线，必须标出中位倍数才读得懂
            med = float(_np.median(rat))
            ax.text(min(med + 0.04, 1.80), y + 0.27, f"×{med:.2f}",
                    fontsize=6.5, color=_SIM33_C2[cal], ha="left", va="center")
            # 三行短标签（变量名/(IRR|OR)/口径）右对齐，最长行变短、不再与 (a) 相叠
            ylabs.append(f"{gname}\n({gtag})\n{cal}" if j == 0 else cal)
            ypos.append(y)
    ax.axvline(1.0, color="#888888", lw=0.8, ls=(0, (4, 3)), zorder=1)
    for gi in (0, 1):
        ax.axhline((2 - gi) * 1.4 - 0.70, color="#e6e6e6", lw=0.5, zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabs, fontsize=7, ha="right", multialignment="right")
    ax.set_ylim(-0.85, 3.65)
    ax.set_xlim(0.85, 1.85)
    ax.set_xlabel("Effect-size ratio (baseline = 1)", fontsize=7)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#f0f0f0", lw=0.4)
    ax.set_axisbelow(True)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    # pad=17 与 (a) 相同（像素级实测：两面板号 min-y 此时一致；pad=29 会高出 12pt）
    ax.set_title("(b)", fontsize=10, fontweight="bold", loc="left", pad=17)

def _sim33_panel_c7(spec, out):
    from matplotlib.gridspec import GridSpecFromSubplotSpec as _GSS
    from matplotlib.lines import Line2D
    df_s = out["summary"]
    fig = spec.get_gridspec().figure
    gsr = _GSS(1, 2, subplot_spec=spec, width_ratios=[1.0, 0.26], wspace=0.02)
    ax = fig.add_subplot(gsr[0])
    C_NNI, C_MOR = "#08519c", "#dd8452"
    C_NB, C_CL = "#55a868", "#8172b3"
    DYNMK = {"宋及宋以前": "o", "元": "s", "明": "^", "清": "D"}
    CULC = [("Prior stock (NB)", "NB2 · ln1p存量", "县域面板", C_NB, "o"),
            ("Jinshi (NB)", "NB2 · ln1p进士同期", "县域面板", C_NB, "s"),
            ("Prior network (clogit)", "clogit · 前期网络距离", "匹配样本", C_CL, "^")]
    for fam_c, ind in ((C_NNI, "NNI"), (C_MOR, "Moran")):
        for d in _SIM33_DYNS:
            xs, ys = [], []
            for lv in _SIM33_LEVS:
                r = _sim33_row(df_s, "del", "A+B+C", lv, ind, d)
                if r is not None and not pd.isna(r["判定保持率"]):
                    xs.append(lv * 100)
                    ys.append(float(r["判定保持率"]) * 100)
            if xs:
                ax.plot(xs, ys, marker=DYNMK[d], ms=4.0, lw=1.3, color=fam_c,
                        mec="white", mew=0.5, zorder=3)
    for lab, ind, obj, col, mk in CULC:
        xs, ys = [], []
        for lv in _SIM33_LEVS:
            r = _sim33_row(df_s, "del", "A+B+C", lv, ind, obj)
            if r is not None and not pd.isna(r["判定保持率"]):
                xs.append(lv * 100)
                ys.append(float(r["判定保持率"]) * 100)
        if xs:
            ax.plot(xs, ys, marker=mk, ms=4.0, lw=1.3, color=col,
                    mec="white", mew=0.5, zorder=3)
    ax.set_ylim(-3, 107)
    ax.set_xlim(37, 83)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks([40, 50, 60, 70, 80])
    ax.set_xlabel("Random deletion (%)", fontsize=7)
    ax.set_ylabel("Baseline decision preserved (%)", fontsize=7)
    ax.tick_params(labelsize=7.5)
    ax.grid(color="#f0f0f0", lw=0.4)
    ax.set_axisbelow(True)
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    ax.set_title("(c)", fontsize=10, fontweight="bold", loc="left", pad=7)
    ax.text(0.03, 0.06, "Geo selection (5 effects): 100% preserved at all levels",
            transform=ax.transAxes, fontsize=6.8, color="#555555", va="bottom")
    axl = fig.add_subplot(gsr[1])
    axl.axis("off")
    hd = ([Line2D([0], [0], color=C_NNI, lw=1.3, marker=DYNMK[d], ms=4.0,
                  mec="white", mew=0.5, label=f"NNI · {_SIM33_DEN[d]}")
           for d in _SIM33_DYNS]
          + [Line2D([0], [0], color=C_MOR, lw=1.3, marker=DYNMK[d], ms=4.0,
                    mec="white", mew=0.5, label=f"Moran · {_SIM33_DEN[d]}")
             for d in _SIM33_DYNS]
          + [Line2D([0], [0], color=c, lw=1.3, marker=mk, ms=4.0,
                    mec="white", mew=0.5, label=lab) for lab, _, _, c, mk in CULC])
    axl.legend(handles=hd, fontsize=6.8, frameon=False, loc="center left",
               handlelength=1.8, labelspacing=0.50)

def _sim33_fig_supp(out):
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    plt = _mpl_rc()
    df_s = out["summary"]
    rows_h = [(lab, ind, obj) for lab, ind, obj, _ in _SIM33_ROWS_MAIN]
    fig = plt.figure(figsize=(15.5, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.18, 1.0, 1.0, 0.82, 0.82],
                          wspace=0.22, left=0.082, right=0.985,
                          top=0.925, bottom=0.105)
    cmap = _LSC.from_list("sim33supp", ["#f7fbff", "#08519c"])
    for k, cal in enumerate(_SIM33_CALS):
        ax = fig.add_subplot(gs[k])
        M = _np.full((len(rows_h), len(_SIM33_LEVS)), _np.nan)
        for i, (_, ind, obj) in enumerate(rows_h):
            for j, lv in enumerate(_SIM33_LEVS):
                r = _sim33_row(df_s, "del", cal, lv, ind, obj)
                if r is not None and not pd.isna(r["判定保持率"]):
                    M[i, j] = float(r["判定保持率"]) * 100
        ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not _np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center",
                            fontsize=4.2,
                            color="white" if M[i, j] > 55 else "#333333")
        for br in (3, 7, 8, 11):
            ax.axhline(br + 0.5, color="white", lw=1.2, zorder=2)
        ax.set_xticks(range(len(_SIM33_LEVS)))
        ax.set_xticklabels([f"{int(l * 100)}" for l in _SIM33_LEVS], fontsize=5.4)
        if k == 0:
            ax.set_yticks(range(len(rows_h)))
            ax.set_yticklabels([r[0] for r in rows_h], fontsize=4.8)
        else:
            ax.set_yticks([])
        ax.set_xlabel("Random deletion (%)", fontsize=6)
        ax.set_title(f"({'abc'[k]})  Grade {cal}", fontsize=7.5,
                     fontweight="bold", loc="left", pad=4)
        for spn in ("top", "right", "left", "bottom"):
            ax.spines[spn].set_visible(False)
    _sim33_panel_dellines(fig.add_subplot(gs[3]), out, "(d)")
    _sim33_panel_jac(fig.add_subplot(gs[4]), out, "(e)")
    return fig

def fig_conclusion_sim_33(out, dpi=600):
    import io as _io
    plt = _mpl_rc()
    fig = plt.figure(figsize=(174 / 25.4, 168 / 25.4), dpi=300)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 0.95], wspace=0.55, hspace=0.32,
                          left=0.145, right=0.975, top=0.94, bottom=0.075)
    _sim33_panel_keep(fig.add_subplot(gs[0, 0:3]), out, "(a)")
    _sim33_panel_mech(gs[0, 3:6], out, "(b)")
    _sim33_panel_heat(gs[1, 0:3], out, "(c)")
    _sim33_panel_jac(fig.add_subplot(gs[1, 3:6]), out, "(d)")
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    png = buf.getvalue()
    buf2 = _io.BytesIO()
    fig.savefig(buf2, format="pdf", bbox_inches="tight")
    pdf = buf2.getvalue()
    return fig, png, pdf

_pd = pd  # 本模块函数统一经 _pd/_np 局部别名使用（与文件内其他函数风格一致）

_GEO5 = ["坡度均值_度", "ln_距1820河流均值_km", "ln_距驿路均值_km",
         "ln_距古道均值_km", "ln_距1820府治均值_km"]

_GEO5_EN = {"坡度均值_度": "Slope (per 1°)",
            "ln_距1820河流均值_km": "Dist. to 1820 rivers (ln km)",
            "ln_距驿路均值_km": "Dist. to Ming courier routes (ln km)",
            "ln_距古道均值_km": "Dist. to historical trails (ln km)",
            "ln_距1820府治均值_km": "Dist. to 1820 prefectural seats (ln km)"}

def _nb2_panel322(grades=("A", "B", "C")):
    import numpy as _np
    geo = _pd.read_csv(P_COUNTY_GEO, encoding="utf-8-sig")
    leg = _pd.read_csv(P_COUNTY, encoding="utf-8-sig")
    _STALE = ["海拔均值_m", "海拔标准差_m", "坡度均值_度", "距驿路均值_km",
              "书院数_宋", "书院数_元", "书院数_明", "书院数_清", "书院数_合计"]
    leg = leg.drop(columns=[c for c in _STALE if c in leg.columns])
    df = leg.merge(geo, on="现代县", suffixes=("", "_new"))
    assert len(df) == 71
    _un, _Y, _kf = _geo_prep(grades)
    cnt = _pd.DataFrame({"现代县": _un,
                         "书院数_宋": _Y["宋"], "书院数_元": _Y["元"],
                         "书院数_明": _Y["明"], "书院数_清": _Y["清"]})
    df = df.merge(cnt, on="现代县")
    assert len(df) == 71
    _expect = int(sum(int(v) for k in ("宋", "元", "明", "清") for v in _Y[k]))
    assert df[["书院数_宋", "书院数_元", "书院数_明", "书院数_清"]].sum().sum() == _expect
    rows = []
    for d, yc, pc in [("唐宋", "书院数_宋", "府人口_宋"), ("元", "书院数_元", "府人口_元"),
                      ("明", "书院数_明", "府人口_明"), ("清", "书院数_清", "府人口_清")]:
        t = df[["现代县", yc, pc]].copy()
        t.columns = ["现代县", "y", "府人口"]
        t["时期"] = d
        rows.append(t)
    pan = _pd.concat(rows, ignore_index=True).merge(
        df[["现代县", "面积_km2", "坡度均值_度", "距1820河流均值_km",
            "距驿路均值_km", "距古道均值_km", "距1820府治均值_km"]], on="现代县")
    for c in ["距1820河流均值_km", "距驿路均值_km", "距古道均值_km",
              "距1820府治均值_km", "面积_km2"]:
        pan["ln_" + c] = _np.log(pan[c])
    pan["ln_府人口"] = _np.log(pan["府人口"])
    return pan

_POP_CTRL = {"on": False}

def _nb2_suite(pan):
    import math as _m
    import numpy as _np
    from scipy import optimize as _opt
    yv = pan["y"].values.astype(float)
    cl = pan["现代县"].values
    _lg = _np.vectorize(_m.lgamma)

    def build_X(p, geo_cols, use_area=True, use_pop=False, offset_area=False):
        cols = [_np.ones(len(p))]; names = ["截距"]
        for d in ["唐宋", "明", "清"]:
            cols.append((p["时期"] == d).values.astype(float)); names.append(f"时期_{d}")
        if use_area and not offset_area:
            cols.append(p["ln_面积_km2"].values); names.append("ln面积")
        for c in geo_cols:
            cols.append(p[c].values); names.append(c)
        if use_pop:
            cols.append(p["ln_府人口"].values); names.append("ln府人口")
        off = p["ln_面积_km2"].values if offset_area else None
        return _np.column_stack(cols), names, off

    def nll(th, Xd, off):
        beta, lna = th[:-1], th[-1]
        a = _np.exp(lna); r = 1.0 / a
        eta = Xd @ beta + (off if off is not None else 0)
        mu = _np.exp(_np.clip(eta, -20, 20))
        ll = (_lg(yv + r) - _lg(r) - _lg(yv + 1)
              + r * _np.log(r / (r + mu)) + yv * _np.log(mu / (r + mu)))
        return -ll.sum()

    def fit(Xd, off=None, label=""):
        k = Xd.shape[1]
        b0 = _np.zeros(k); b0[0] = _np.log(max(yv.mean(), 0.1))
        res = _opt.minimize(nll, _np.concatenate([b0, [0.0]]), args=(Xd, off),
                            method="BFGS", options={"maxiter": 20000, "gtol": 1e-4})
        return {"th": res.x, "ll": -res.fun, "k": k, "label": label}

    def cluster_se(M, Xd, off):
        th = M["th"]; p = len(th); eps = 1e-4
        def obs_ll(t, i):
            beta, lna = t[:-1], t[-1]
            a = _np.exp(lna); r = 1.0 / a
            eta = Xd[i] @ beta + (off[i] if off is not None else 0)
            mu = _np.exp(_np.clip(eta, -20, 20))
            return (_m.lgamma(yv[i] + r) - _m.lgamma(r) - _m.lgamma(yv[i] + 1)
                    + r * _m.log(r / (r + mu)) + yv[i] * _m.log(mu / (r + mu)))
        H = _np.zeros((p, p)); f0 = nll(th, Xd, off)
        for i in range(p):
            ei = _np.zeros(p); ei[i] = eps
            H[i, i] = (nll(th + ei, Xd, off) - 2 * f0 + nll(th - ei, Xd, off)) / eps ** 2
            for j in range(i + 1, p):
                ej = _np.zeros(p); ej[j] = eps
                H[i, j] = H[j, i] = (nll(th + ei + ej, Xd, off) - nll(th + ei - ej, Xd, off)
                                     - nll(th - ei + ej, Xd, off) + nll(th - ei - ej, Xd, off)) / (4 * eps ** 2)
        bread = _np.linalg.pinv(H)
        S = _np.zeros((len(yv), p))
        for i in range(len(yv)):
            for j in range(p):
                ej = _np.zeros(p); ej[j] = eps
                S[i, j] = (obs_ll(th + ej, i) - obs_ll(th - ej, i)) / (2 * eps)
        meat = _np.zeros((p, p))
        for g in _pd.unique(cl):
            Sg = S[cl == g].sum(0)
            meat += _np.outer(Sg, Sg)
        V = bread @ meat @ bread
        return _np.sqrt(_np.maximum(_np.diag(V), 0)), V

    return fit, cluster_se, build_X

def geo_baseline_322():
    import math as _m
    import numpy as _np
    from scipy import stats as _st
    plt = _mpl_rc()
    pan = _mech_panel323()
    if _POP_CTRL["on"]:
        pan = pan.dropna(subset=["ln_府人口"]).reset_index(drop=True)  # 人口控制：样本限至府人口完整的 275 县-期
    fit, cse, build_X = _nb2_suite(pan)
    _CUL2 = ["ln1p存量", "ln1p进士同期"]
    specs = [("M0 时期FE＋ln面积", [], True),
             ("M1 ＋地理五因子", _GEO5, True),
             ("M2 ＋文化（存量＋同期进士）", _GEO5 + _CUL2, True)]
    Ms, names_all = [], []
    for label, gc, ua in specs:
        Xd, nm, off = build_X(pan, gc, ua, use_pop=_POP_CTRL["on"])
        M = fit(Xd, off, label)
        M["se"], M["V"] = cse(M, Xd, off)
        M["names"] = nm
        Ms.append(M); names_all.append(nm)
    # 系数表
    rows_c = []
    for M in Ms:
        beta, lna = M["th"][:-1], M["th"][-1]
        se_b = M["se"][:-1]
        for b, s, nm in zip(beta, se_b, M["names"]):
            z = b / s if s > 0 else _np.nan
            p = 2 * (1 - _st.norm.cdf(abs(z))) if _np.isfinite(z) else _np.nan
            lo, hi = b - 1.96 * s, b + 1.96 * s
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            rows_c.append({"模型": M["label"], "项": nm, "β": round(b, 4),
                           "SE(县聚类)": round(s, 4), "IRR": round(_m.exp(b), 3),
                           "IRR_95%CI": f"[{_m.exp(lo):.3f},{_m.exp(hi):.3f}]",
                           "p": round(p, 4), "": star})
        rows_c.append({"模型": M["label"], "项": "α(离散)", "β": round(_m.exp(lna), 4),
                       "SE(县聚类)": "", "IRR": "", "IRR_95%CI": "", "p": "", "": ""})
    df_coef = _pd.DataFrame(rows_c)
    # 拟合统计 + LR + 分块联合 Wald（M1=地理块，M2=文化块）
    rows_f = []
    for i, M in enumerate(Ms):
        aic = -2 * M["ll"] + 2 * (M["k"] + 1)
        bic = -2 * M["ll"] + _m.log(len(pan)) * (M["k"] + 1)
        lr = wald = ""
        if i:
            stat = 2 * (M["ll"] - Ms[i - 1]["ll"])
            dfd = M["k"] - Ms[i - 1]["k"]
            lr = f"χ²({dfd})={stat:.1f}, p={1 - _st.chi2.cdf(stat, dfd):.2e}"
        blk = None
        if M["label"].startswith("M1"):
            blk = ("地理块", _GEO5)
        elif M["label"].startswith("M2"):
            blk = ("文化块", _CUL2)
        if blk is not None:
            blab, bterms = blk
            idx = [j for j, nm in enumerate(M["names"]) if nm in bterms]
            bg = _np.array([M["th"][j] for j in idx])
            Vg = M["V"][_np.ix_(idx, idx)]
            w = float(bg @ _np.linalg.pinv(Vg) @ bg)
            wald = f"{blab} χ²({len(idx)})={w:.1f}, p={1 - _st.chi2.cdf(w, len(idx)):.2e}"
        rows_f.append({"模型": M["label"], "logLik": round(M["ll"], 1),
                       "McFadden_R²(vsM0)": round(1 - M["ll"] / Ms[0]["ll"], 4),
                       "AIC": round(aic, 1), "BIC": round(bic, 1),
                       "LR_vs上级(iid口径)": lr,
                       "新增块联合Wald(聚类稳健)": wald})
    df_fit = _pd.DataFrame(rows_f)
    # M2 IRR 森林图（地理五因子＋文化两项）
    _EN2 = dict(_GEO5_EN)
    _EN2.update({"ln1p存量": "Prior creation stock (ln1p)",
                 "ln1p进士同期": "Jinshi, same period (ln1p)"})
    _SHOW = list(_GEO5) + _CUL2
    M2 = Ms[2]; nm2 = M2["names"]
    beta, se = M2["th"][:-1], M2["se"][:-1]
    sel = [i for i, nm in enumerate(nm2) if nm in _SHOW]
    import matplotlib.ticker as _mt
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ys = _np.arange(len(sel))[::-1]
    for yi, i in zip(ys, sel):
        b, s = beta[i], se[i]
        lo, hi = _m.exp(b - 1.96 * s), _m.exp(b + 1.96 * s)
        irr = _m.exp(b)
        p = 2 * (1 - _st.norm.cdf(abs(b / s))) if s > 0 else 1
        col = "#b2182b" if nm2[i] in _CUL2 else ("#2166ac" if (lo > 1 or hi < 1) else "#7f7f7f")
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.6)
        ax.plot(irr, yi, "o", color=col, ms=6)
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.text(hi * 1.03, yi, f"{irr:.2f}{star}", va="center", fontsize=8.5)
    ax.axvline(1, color="black", lw=0.9, ls="--")
    ax.set_yticks(ys); ax.set_yticklabels([_EN2[nm2[i]] for i in sel], fontsize=9.5)
    ax.set_xscale("log"); ax.set_xlim(0.4, 3.2)
    ax.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
    ax.xaxis.set_major_formatter(_mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(_mt.NullFormatter())
    ax.set_xlabel("Incidence rate ratio (IRR), county-level NB2, cluster-robust 95% CI", fontsize=9)
    ax.set_title(f"M2 nested main model: geography + culture (n = {len(pan)} county-periods)\n"
                 "blue = geographic factors, red = cultural factors", fontsize=10)
    ax.text(0.99, -0.18, "* p<0.05, ** p<0.01, *** p<0.001", transform=ax.transAxes,
            ha="right", fontsize=8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig, df_coef, df_fit

def _mech_panel323(grades=("A", "B", "C")):
    import numpy as _np
    pan = _nb2_panel322(grades)
    leg = _pd.read_csv(P_COUNTY, encoding="utf-8-sig")
    JIN = {"唐宋": "进士数_宋", "元": "进士数_元", "明": "进士数_明", "清": "进士数_清"}
    long_j = []
    for d, c in JIN.items():
        t = leg[["现代县", c]].copy(); t.columns = ["现代县", "进士"]; t["时期"] = d
        long_j.append(t)
    pan = pan.merge(_pd.concat(long_j, ignore_index=True), on=["现代县", "时期"], how="left")
    _ord = {d: i for i, d in enumerate(["唐宋", "元", "明", "清"])}
    pan["_o"] = pan["时期"].map(_ord)
    pan = pan.sort_values(["现代县", "_o"]).reset_index(drop=True)
    pan["前代存量"] = pan.groupby("现代县")["y"].cumsum() - pan["y"]
    pan["进士滞后"] = pan.groupby("现代县")["进士"].shift(1)
    pan["ln1p存量"] = _np.log1p(pan["前代存量"])
    pan["ln1p进士同期"] = _np.log1p(pan["进士"])
    pan["ln1p进士滞后"] = _np.log1p(pan["进士滞后"])
    _YEARS = {"唐宋": 661, "元": 97, "明": 276, "清": 268}
    pan["ln时长"] = _np.log(pan["时期"].map(_YEARS).astype(float))
    return pan

def _m2_culture_irr_by_caliber():
    import math as _m
    import numpy as _np
    from scipy import stats as _st
    out = {}
    for grades, tag in [(("A",), "A"), (("A", "B"), "A+B"), (("A", "B", "C"), "A+B+C")]:
        pan = _mech_panel323(grades)
        if _POP_CTRL["on"]:
            pan = pan.dropna(subset=["ln_府人口"]).reset_index(drop=True)
        fit, cse, build_X = _nb2_suite(pan)
        Xd, nm, off = build_X(pan, _GEO5 + ["ln1p存量", "ln1p进士同期"], True,
                              use_pop=_POP_CTRL["on"])
        M = fit(Xd, off, "M2")
        M["se"], M["V"] = cse(M, Xd, off)
        rec = {}
        for term in ("ln1p存量", "ln1p进士同期"):
            j = nm.index(term)
            b, s = float(M["th"][j]), float(M["se"][j])
            p = float(2 * (1 - _st.norm.cdf(abs(b / s)))) if s > 0 else 1.0
            rec[term] = {"beta": b, "IRR": float(_m.exp(b)), "p": p}
        out[tag] = rec
    return out

def _ppml_fe(p, covars):
    import numpy as _np
    from scipy import optimize as _opt
    p = p.reset_index(drop=True)
    counties = sorted(p["现代县"].unique())
    periods = [d for d in ["唐宋", "元", "明", "清"] if (p["时期"] == d).any()]
    cols, names = [], []
    for u in counties:
        cols.append((p["现代县"] == u).values.astype(float)); names.append(f"县FE_{u}")
    for d in periods[1:]:
        cols.append((p["时期"] == d).values.astype(float)); names.append(f"时期_{d}")
    for c in covars:
        cols.append(p[c].values.astype(float)); names.append(c)
    X = _np.column_stack(cols)
    yv = p["y"].values.astype(float)

    def nll(b):
        eta = _np.clip(X @ b, -20, 20)
        return -(yv * eta - _np.exp(eta)).sum()

    b0 = _np.zeros(X.shape[1])
    for i, u in enumerate(counties):
        m = (p["现代县"] == u).values
        b0[i] = _np.log(max(yv[m].mean(), 0.05))
    res = _opt.minimize(nll, b0, method="BFGS", options={"maxiter": 30000, "gtol": 1e-3})
    b = res.x
    mu = _np.exp(_np.clip(X @ b, -20, 20))
    bread = _np.linalg.pinv((X * mu[:, None]).T @ X)
    S = (yv - mu)[:, None] * X
    cl = p["现代县"].values
    meat = _np.zeros((X.shape[1], X.shape[1]))
    for g in _np.unique(cl):
        Sg = S[cl == g].sum(0)
        meat += _np.outer(Sg, Sg)
    G = len(_np.unique(cl)); n = len(yv)
    V = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - X.shape[1]))
    se = _np.sqrt(_np.maximum(_np.diag(V), 0))
    return {"b": b, "se": se, "names": names, "n": n}

def mech_longterm_323():
    import math as _m
    import numpy as _np
    from scipy import stats as _st
    pan = _mech_panel323()
    GEO5x = list(_GEO5)

    # ---- F. PPML 县FE ----
    zero_u = pan.groupby("现代县")["y"].sum()
    drop_u = list(zero_u[zero_u == 0].index)
    pan_fe = pan[~pan["现代县"].isin(drop_u)].reset_index(drop=True)
    F1 = _ppml_fe(pan_fe, ["ln1p存量"])
    F2 = _ppml_fe(pan_fe, ["ln1p存量", "ln1p进士同期"])
    pan275 = pan_fe.dropna(subset=["府人口"]).reset_index(drop=True)
    F3 = _ppml_fe(pan275, ["ln1p存量", "ln1p进士同期", "ln_府人口"])
    rows_f = []
    for lab, M in [("F1 县FE+时期FE+存量", F1), ("F2 ＋同期进士", F2),
                   ("F3 ＋ln府人口(275)", F3)]:
        for nm in ["ln1p存量", "ln1p进士同期", "ln_府人口"]:
            if nm in M["names"]:
                i = M["names"].index(nm)
                b, s = M["b"][i], M["se"][i]
                pv = 2 * (1 - _st.norm.cdf(abs(b / s))) if s > 0 else _np.nan
                star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
                rows_f.append({"模型": lab, "项": nm, "β": round(b, 4),
                               "SE(县聚类)": round(s, 4), "IRR": round(_m.exp(b), 3),
                               "p": round(pv, 4), "": star})
    df_fe = _pd.DataFrame(rows_f)
    df_fe.attrs["note"] = (f"县FE吸收全部时间不变县域差异（含地理禀赋与文献完整性）；"
                           f"剔除全零县 {drop_u}（FE 下无似然贡献），n={F1['n']}；"
                           "斜率一致（Poisson-FE 无 incidental parameter 偏差），县聚类 SE 对过离散稳健")

    # ---- M. Mundlak 分解 ----
    pan_m = pan.copy()
    if _POP_CTRL["on"]:
        pan_m = pan_m.dropna(subset=["ln_府人口"]).reset_index(drop=True)  # 人口控制：限至 275 县-期
    pan_m["存量_县均"] = pan_m.groupby("现代县")["ln1p存量"].transform("mean")
    pan_m["进士_县均"] = pan_m.groupby("现代县")["ln1p进士同期"].transform("mean")
    if _POP_CTRL["on"]:
        pan_m["人口_县均"] = pan_m.groupby("现代县")["ln_府人口"].transform("mean")
    fit, cse, _ = _nb2_suite(pan_m)
    cols = [_np.ones(len(pan_m))]; names = ["截距"]
    for d in ["唐宋", "明", "清"]:
        cols.append((pan_m["时期"] == d).values.astype(float)); names.append(f"时期_{d}")
    cols.append(pan_m["ln_面积_km2"].values); names.append("ln面积")
    for c in GEO5x:
        cols.append(pan_m[c].values); names.append(c)
    for c in ["ln1p存量", "存量_县均", "ln1p进士同期", "进士_县均"]:
        cols.append(pan_m[c].values.astype(float)); names.append(c)
    if _POP_CTRL["on"]:
        for c in ["ln_府人口", "人口_县均"]:
            cols.append(pan_m[c].values.astype(float)); names.append(c)
    Xd = _np.column_stack(cols)
    MM = fit(Xd, None, "")
    MM["se"], MM["V"] = cse(MM, Xd, None)
    MM["names"] = names
    rows_m = []
    for nm, labx in [("ln1p存量", "存量·组内（剔除长期差异）"),
                     ("存量_县均", "存量·组间差（长期差异成分）"),
                     ("ln1p进士同期", "进士·组内"),
                     ("进士_县均", "进士·组间差")]:
        i = names.index(nm)
        b, s = MM["th"][i], MM["se"][i]
        pv = 2 * (1 - _st.norm.cdf(abs(b / s)))
        star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        rows_m.append({"项": labx, "β": round(b, 4), "SE(县聚类)": round(s, 4),
                       "IRR": round(_m.exp(b), 3), "p": round(pv, 4), "": star})
    idx = [names.index(c) for c in ["存量_县均", "进士_县均"]]
    bg = _np.array([MM["th"][j] for j in idx])
    Vg = MM["V"][_np.ix_(idx, idx)]
    w = float(bg @ _np.linalg.pinv(Vg) @ bg)
    pw = 1 - _st.chi2.cdf(w, 2)
    rows_m.append({"项": "Wald H0: 县均项=0（组间=组内）", "β": f"χ²(2)={w:.2f}",
                   "SE(县聚类)": f"p={pw:.4f}",
                   "IRR": "拒绝 ⇒ 混合关联含显著长期差异成分" if pw < 0.05
                   else "不拒绝 ⇒ 混合口径近似足够", "p": "", "": ""})
    df_mun = _pd.DataFrame(rows_m)

    # ---- 汇总对比 ----
    def nb2_pool():
        pan2 = pan.dropna(subset=["ln_府人口"]).reset_index(drop=True) if _POP_CTRL["on"] else pan
        fit2, cse2, _ = _nb2_suite(pan2)
        cols2 = [_np.ones(len(pan2))]; nm2 = ["截距"]
        for d in ["唐宋", "明", "清"]:
            cols2.append((pan2["时期"] == d).values.astype(float)); nm2.append(f"时期_{d}")
        cols2.append(pan2["ln_面积_km2"].values); nm2.append("ln面积")
        for c in GEO5x:
            cols2.append(pan2[c].values); nm2.append(c)
        for c in ["ln1p存量", "ln1p进士同期"]:
            cols2.append(pan2[c].values.astype(float)); nm2.append(c)
        if _POP_CTRL["on"]:
            cols2.append(pan2["ln_府人口"].values); nm2.append("ln_府人口")
        X2 = _np.column_stack(cols2)
        M = fit2(X2, None, "")
        M["se"], M["V"] = cse2(M, X2, None)
        M["names"] = nm2
        return M
    M_pool = nb2_pool()
    rows_s = []
    for lab, src, nm in [("混合 NB2（原 M3b）", ("nb2", M_pool), "ln1p存量"),
                         ("混合 NB2（原 M3b）", ("nb2", M_pool), "ln1p进士同期"),
                         ("Mundlak 组内", ("nb2", MM), "ln1p存量"),
                         ("Mundlak 组内", ("nb2", MM), "ln1p进士同期"),
                         ("县FE PPML", ("fe", F2), "ln1p存量"),
                         ("县FE PPML", ("fe", F2), "ln1p进士同期")]:
        kind, M = src
        i = M["names"].index(nm)
        if kind == "nb2":
            b, s = M["th"][i], M["se"][i]
        else:
            b, s = M["b"][i], M["se"][i]
        pv = 2 * (1 - _st.norm.cdf(abs(b / s)))
        rows_s.append({"口径": lab, "项": nm, "β": round(b, 4),
                       "IRR": round(_m.exp(b), 3), "p": round(pv, 5)})
    df_sum = _pd.DataFrame(rows_s)
    return df_fe, df_mun, df_sum

def mech_expansion_323(seed=42):
    import numpy as _np
    from scipy import stats as _st
    plt = _mpl_rc()

    # ---------- 县尺度：来源分解 + 队列追踪 ----------
    pan = _mech_panel323()
    PERIODS = ["唐宋", "元", "明", "清"]
    rows1 = []
    for d in PERIODS:
        t = pan[pan["时期"] == d]
        yes = int(t.loc[t["前代存量"] > 0, "y"].sum())
        no = int(t.loc[t["前代存量"] == 0, "y"].sum())
        tot = yes + no
        rows1.append({"时期": d, "新增总数": tot,
                      "既有创建地区(存量>0)": yes,
                      "占比": f"{yes / tot:.1%}",
                      "无记录地区(存量=0)": no,
                      "占比_": f"{no / tot:.1%}"})
    df_src = _pd.DataFrame(rows1)

    first_rec = {}
    for u in pan["现代县"].unique():
        fr = "始终无记录"
        for d in PERIODS:
            if int(pan.loc[(pan["现代县"] == u) & (pan["时期"] == d), "y"].iloc[0]) > 0:
                fr = d
                break
        first_rec[u] = fr
    mat = _pd.DataFrame(0, index=PERIODS + ["始终无记录"], columns=PERIODS)
    for _, r in pan.iterrows():
        mat.loc[first_rec[r["现代县"]], r["时期"]] += int(r["y"])
    YEARS = {"唐宋": 661, "元": 97, "明": 276, "清": 268}
    prov_mean = {d: pan.loc[pan["时期"] == d, "y"].sum() / 71 for d in PERIODS}
    rows2 = []
    for c in PERIODS:
        nc = sum(1 for v in first_rec.values() if v == c)
        for d in PERIODS:
            if PERIODS.index(d) < PERIODS.index(c):
                continue
            v = mat.loc[c, d] / nc
            rows2.append({"队列": c, "队列县数": nc, "时期": d,
                          "队列每县新增": round(v, 2),
                          "全省每县新增": round(prov_mean[d], 2),
                          "相对强度指数": round(v / prov_mean[d], 3),
                          "每县每百年": round(v / YEARS[d] * 100, 2)})
    df_int = _pd.DataFrame(rows2)
    df_src.attrs["note"] = ("县级覆盖在唐宋基本完成（58/71 县），元明清新增几乎全部来自既有创建地区；"
                            "此后扩展发生在县内点尺度而非县际。相对强度指数>1 表示高于全省同期均值；"
                            "唐宋队列占 58/71 县，指数被机械拉向 1，实际侵蚀被低估；"
                            "元/明/清队列县数极少（3/6/3），梯队数字按描述性呈现")

    # ---------- 点尺度：扩散检验 ----------
    from shapely.geometry import Polygon as _Poly, Point as _Pt
    from shapely.ops import unary_union as _uu
    from shapely.prepared import prep as _prep
    rng = _np.random.default_rng(seed)
    sy = _load_points()
    ab = sy[sy["精度等级"].isin(list("ABC"))].copy()
    ab["朝代"] = ab["朝代"].replace(DYN_REMAP)
    ab = ab.dropna(subset=["经度", "纬度"])
    ab["时期"] = ab["朝代"].map({"宋及宋以前": "唐宋", "元": "元", "明": "明", "清": "清"})
    ab = ab.dropna(subset=["时期"])

    def hav(lat1, lon1, lat2, lon2):
        R = 6371.0
        p1, p2 = _np.radians(lat1)[:, None], _np.radians(lat2)[None, :]
        dp = p2 - p1
        dl = _np.radians(lon2)[None, :] - _np.radians(lon1)[:, None]
        a = _np.sin(dp / 2) ** 2 + _np.cos(p1) * _np.cos(p2) * _np.sin(dl / 2) ** 2
        return 2 * R * _np.arcsin(_np.sqrt(_np.clip(a, 0, 1)))

    def nn_dist(pts, pool):
        if len(pool) == 0 or len(pts) == 0:
            return _np.full(len(pts), _np.nan)
        return hav(pts[:, 1], pts[:, 0], pool[:, 1], pool[:, 0]).min(1)

    units = _boundary_units()
    unames = [u for u in _FACTOR_UNITS if u in units]
    polys = {}
    for u in unames:
        ps = []
        for ring in units[u]:
            try:
                ps.append(_Poly(ring[0]))
            except Exception:
                pass
        g = _uu(ps)
        polys[u] = g.buffer(0) if not g.is_valid else g

    def sample_in(poly, n):
        minx, miny, maxx, maxy = poly.bounds
        out = []
        while len(out) < n:
            cand = _np.column_stack([rng.uniform(minx, maxx, n * 3),
                                     rng.uniform(miny, maxy, n * 3)])
            for lo, la in cand:
                if poly.contains(_Pt(lo, la)):
                    out.append((lo, la))
                if len(out) >= n:
                    break
        return _np.array(out[:n])

    cents = _np.array([[p.centroid.x, p.centroid.y] for p in polys.values()])
    preps = {u: _prep(p) for u, p in polys.items()}
    ulist = list(polys.keys())

    def county_of(lo, la):
        pt = _Pt(lo, la)
        for u in ulist:
            if preps[u].covers(pt):
                return u
        dd = _np.hypot(*(cents - [lo, la]).T)
        return ulist[int(_np.argmin(dd))]

    ab["现代县"] = [county_of(lo, la) for lo, la in zip(ab["经度"], ab["纬度"])]

    rows_d = []
    dist_store = {}
    for grades in [("A",), ("A", "B"), ("A", "B", "C")]:
        tag = "".join(grades)
        sub = ab[ab["精度等级"].isin(grades)]
        for i in range(1, 4):
            t = PERIODS[i]
            pool = sub[sub["时期"].isin(PERIODS[:i])][["经度", "纬度"]].values
            new = sub[sub["时期"] == t][["经度", "纬度"]].values
            d_new = nn_dist(new, pool)
            cts = sub[sub["时期"] == t]["现代县"].unique()
            bg = _np.concatenate([sample_in(polys[u], 20) for u in cts])
            d_bg = nn_dist(bg, pool)
            d_bg = d_bg[_np.isfinite(d_bg)]
            U, p_mw = _st.mannwhitneyu(d_new, d_bg, alternative="less")
            rb = 1 - 2 * U / (len(d_new) * len(d_bg))
            rows_d.append({"点位口径": tag, "时期": t, "新建点数": len(d_new),
                           "新建点距前代网络中位数_km": round(float(_np.median(d_new)), 1),
                           "背景点中位数_km": round(float(_np.median(d_bg)), 1),
                           "rank_biserial": round(float(rb), 3),
                           "MWU_p": round(float(p_mw), 5)})
            if tag == "ABC":
                dist_store[t] = (d_new, d_bg)
    df_dif = _pd.DataFrame(rows_d)
    df_dif.attrs["note"] = ("网络邻近性描述性检验：不能区分师承传播与同一胜地反复选址；"
                            "仅A轨排除 B/C 坐标代理机械性后仍显著，结论稳健；"
                            "背景=同期创建县内均匀随机点（距离到同一前代网络）")

    # 扩展趋势
    rows_t = []
    for i in range(1, 4):
        t = PERIODS[i]
        pool = ab[ab["时期"].isin(PERIODS[:i])][["经度", "纬度"]].values
        new = ab[ab["时期"] == t][["经度", "纬度"]].values
        d = nn_dist(new, pool)
        rows_t.append({"时期": t, "新建点数": len(d),
                       "最近距离中位数_km": round(float(_np.median(d)), 1),
                       "≤5km占比": round(float((d <= 5).mean()), 3),
                       "≤10km占比": round(float((d <= 10).mean()), 3),
                       "≥30km占比": round(float((d >= 30).mean()), 3)})
    df_trend = _pd.DataFrame(rows_t)

    # ---------- 图 ----------
    import matplotlib.ticker as _mt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.9))
    x = _np.arange(len(PERIODS))
    yes_v = [r["既有创建地区(存量>0)"] for _, r in df_src.iterrows()]
    no_v = [r["无记录地区(存量=0)"] for _, r in df_src.iterrows()]
    ax1.bar(x, yes_v, 0.58, color="#2171b5", label="Counties with prior records",
            edgecolor="white", linewidth=0.6)
    ax1.bar(x, no_v, 0.58, bottom=yes_v, color="#9ecae1",
            label="First-time counties", edgecolor="white", linewidth=0.6)
    for xi, (yv, nv) in enumerate(zip(yes_v, no_v)):
        tot = yv + nv
        ax1.text(xi, tot + 8, f"{tot}", ha="center", fontsize=9)
        if nv > 0:
            ax1.text(xi, yv + nv / 2, f"{nv}\n({nv / tot:.1%})", ha="center",
                     va="center", fontsize=7.5, color="#08519c")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Tang&Song", "Yuan", "Ming", "Qing"], fontsize=9.5)
    ax1.set_ylabel("New academies per period", fontsize=9)
    ax1.set_title("(a)", fontsize=10.5, fontweight="bold", loc="left")
    ax1.legend(fontsize=8, loc="upper left", frameon=False)
    for sp in ["top", "right"]:
        ax1.spines[sp].set_visible(False)

    # (b) 扩散距离：哑铃图（新建 vs 背景 中位数，log y）
    per3 = ["元", "明", "清"]
    EN_D = {"元": "Yuan", "明": "Ming", "清": "Qing"}
    xb = _np.arange(len(per3))
    for j, t in enumerate(per3):
        d_new, d_bg = dist_store[t]
        m_new, m_bg = float(_np.median(d_new)), float(_np.median(d_bg))
        ax2.plot([xb[j], xb[j]], [m_new, m_bg], color="#cccccc", lw=2.4,
                 solid_capstyle="round", zorder=1)
        ax2.plot(xb[j], m_bg, "o", color="#7f7f7f", ms=8, zorder=2)
        ax2.plot(xb[j], m_new, "o", color="#b2182b", ms=8, zorder=3)
        ax2.text(xb[j] + 0.09, m_bg, f"{m_bg:.1f}", va="center", fontsize=8.5,
                 color="#555555")
        ax2.text(xb[j] + 0.09, m_new, f"{m_new:.1f}", va="center", fontsize=8.5,
                 color="#b2182b", fontweight="bold")
        rb = float(df_dif[(df_dif["点位口径"] == "ABC") &
                          (df_dif["时期"] == t)]["rank_biserial"].iloc[0])
        ax2.text(xb[j], 0.42, f"rb={rb:.2f}***", ha="center", fontsize=7.5,
                 color="#999999")
    ax2.plot([], [], "o", color="#b2182b", ms=8, label="New academies (median)")
    ax2.plot([], [], "o", color="#7f7f7f", ms=8, label="Background in same counties (median)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.35, 30)
    ax2.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax2.yaxis.set_major_formatter(_mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.yaxis.set_minor_formatter(_mt.NullFormatter())
    ax2.set_xticks(xb); ax2.set_xticklabels([EN_D[t] for t in per3], fontsize=9.5)
    ax2.set_ylabel("Distance to prior network (km)", fontsize=9)
    ax2.set_title("(b)", fontsize=10.5, fontweight="bold", loc="left")
    ax2.legend(fontsize=8, loc="upper right", frameon=False)
    for sp in ["top", "right"]:
        ax2.spines[sp].set_visible(False)
    fig.tight_layout()

    tables = {"source": df_src, "cohort": mat.reset_index().rename(columns={"index": "队列"}),
              "intensity": df_int, "diffusion": df_dif, "trend": df_trend,
              "dist_arrays": dist_store,  # ABC 口径各时期 (新建, 背景) 距离数组，供 Fig.11 分布图
              "note_src": df_src.attrs["note"], "note_dif": df_dif.attrs["note"]}
    return fig, tables

_MATCH323_CACHE = {}  # {(mode, tag): strata} mech_match_323 运行时填充，供交互检验复用

def mech_match_323(seed=42, extra_tracks=()):
    import json as _json
    import math as _mm
    import numpy as _np
    import pandas as _pd
    from scipy import stats as _st
    from scipy.spatial import cKDTree as _KD
    from shapely.geometry import Polygon as _Poly, Point as _Pt
    from shapely.ops import unary_union as _uu
    from shapely.prepared import prep as _prep
    plt = _mpl_rc()

    # 距离统一走高斯-克吕格米制投影（ll2xy_km）

    def load_line_pts(path, step=0.0005):
        gj = _json.load(open(path, encoding="utf-8"))
        pts = []
        def add_line(coords):
            for i in range(len(coords) - 1):
                x1, y1 = coords[i][:2]; x2, y2 = coords[i + 1][:2]
                n = max(1, int(_np.hypot(x2 - x1, y2 - y1) / step))
                for tt in _np.linspace(0, 1, n + 1):
                    pts.append((x1 + (x2 - x1) * tt, y1 + (y2 - y1) * tt))
        for ft in gj["features"]:
            g = ft["geometry"]
            if g["type"] == "LineString":
                add_line(g["coordinates"])
            elif g["type"] == "MultiLineString":
                for ln in g["coordinates"]:
                    add_line(ln)
        return _np.array(pts)

    def kd_dist(pts_xy, tree_pts):
        tx, ty = ll2xy_km(tree_pts[:, 0], tree_pts[:, 1])
        q = _np.asarray(pts_xy, dtype=float)
        qx, qy = ll2xy_km(q[:, 0], q[:, 1])
        tr = _KD(_np.column_stack([tx, ty]))
        d, _ = tr.query(_np.column_stack([qx, qy]))
        return d

    LN_YILU = load_line_pts(P_YILU)
    LN_GUDAO = load_line_pts(P_GUDAO)

    units = _boundary_units()
    unames = [u for u in _FACTOR_UNITS if u in units]
    polys = {}
    for u in unames:
        ps = []
        for ring in units[u]:
            try:
                ps.append(_Poly(ring[0]))
            except Exception:
                pass
        g = _uu(ps)
        polys[u] = g.buffer(0) if not g.is_valid else g
    PREP = {u: _prep(g) for u, g in polys.items()}

    CACHE = BASE / "耦合数据" / "分析总表" / "329加密背景池_缓存.csv"
    if CACHE.exists():
        bg = _pd.read_csv(CACHE)
    else:
        _PROD = BASE / "耦合数据" / "DEM" / "aster30_products"
        meta = _json.load(open(_PROD / "meta.json", encoding="utf-8-sig"))
        ELEV = _np.load(_PROD / "aster30_zj.npy", mmap_mode="r")
        SLOPE = _np.load(_PROD / "slope30_zj.npy", mmap_mode="r")
        lon_min, lat_max, res = meta["left_lon"], meta["top_lat"], meta["px_deg"]
        HH, WW = ELEV.shape

        def bilinear(grid, lon, lat):
            c = (lon - lon_min) / res; r = (lat_max - lat) / res
            r0, c0 = int(_np.floor(r)), int(_np.floor(c))
            r0 = min(max(r0, 0), HH - 2); c0 = min(max(c0, 0), WW - 2)
            dr, dc = r - r0, c - c0
            q = _np.array([[grid[r0, c0], grid[r0, c0 + 1]],
                           [grid[r0 + 1, c0], grid[r0 + 1, c0 + 1]]], dtype=float)
            if _np.isnan(q).any():
                return float(grid[min(max(int(round(r)), 0), HH - 1),
                                 min(max(int(round(c)), 0), WW - 1)])
            return float(q[0, 0] * (1 - dr) * (1 - dc) + q[0, 1] * (1 - dr) * dc +
                         q[1, 0] * dr * (1 - dc) + q[1, 1] * dr * dc)

        def pt_dist_arr(xy, pts):
            tx, ty = ll2xy_km(pts[:, 0], pts[:, 1])
            qx, qy = ll2xy_km(xy[:, 0], xy[:, 1])
            out = _np.empty(len(xy))
            for i in range(len(xy)):
                d = _np.hypot(tx - qx[i], ty - qy[i])
                out[i] = d.min()
            return out

        LN_RIVER = load_line_pts(BASE / "耦合数据" / "CHGIS" / "浙江_1820河流_WGS84.geojson")
        vil = _pd.read_excel(P_VILLAGE)
        VIL = vil[["经度(WGS84)", "纬度(WGS84)"]].values
        FZ = _pd.read_csv(BASE / "耦合数据" / "CHGIS" / "浙江_1820府治.csv")[["X_COORD", "Y_COORD"]].values
        xzq = _pd.read_csv(BASE / "耦合数据" / "CHGIS" / "浙江_历代县治.csv")
        DYN_YR = {"元": (1280, 1368), "明": (1368, 1644), "清": (1644, 1912)}
        SEATS = {d: xzq[(xzq["BEG_YR"] <= hi) & (xzq["END_YR"] >= lo)][["X_COORD", "Y_COORD"]].values
                 for d, (lo, hi) in DYN_YR.items()}
        rng0 = _np.random.default_rng(seed)
        rows = []
        for u, poly in polys.items():
            minx, miny, maxx, maxy = poly.bounds
            pts, tries = [], 0
            while len(pts) < 250 and tries < 250 * 80:
                tries += 1
                x = rng0.uniform(minx, maxx); y = rng0.uniform(miny, maxy)
                c = (x - lon_min) / res; r = (lat_max - y) / res
                if not (2 <= c <= WW - 3 and 2 <= r <= HH - 3):
                    continue
                if not poly.contains(_Pt(x, y)):
                    continue
                e = bilinear(ELEV, x, y); s = bilinear(SLOPE, x, y)
                if not (_np.isfinite(e) and _np.isfinite(s)):
                    continue
                pts.append((x, y, e, s))
            arr = _np.array([(p[0], p[1]) for p in pts])
            if len(arr) == 0:
                continue
            blk = _pd.DataFrame({"现代县": u, "经度": arr[:, 0], "纬度": arr[:, 1],
                                 "海拔_m": [p[2] for p in pts], "坡度_度": [p[3] for p in pts]})
            blk["距1820河流_km"] = kd_dist(arr, LN_RIVER)
            blk["距明代驿路_km"] = kd_dist(arr, LN_YILU)
            blk["距OSM古道_km"] = kd_dist(arr, LN_GUDAO)
            blk["距最近传统村落_km"] = pt_dist_arr(arr, VIL)
            blk["距1820府治_km"] = pt_dist_arr(arr, FZ)
            for d in ["元", "明", "清"]:
                blk[f"距县治_{d}_km"] = pt_dist_arr(arr, SEATS[d])
            rows.append(blk)
        bg = _pd.concat(rows, ignore_index=True)
        bg.to_csv(CACHE, index=False, encoding="utf-8-sig")

    # 描述性表格用：池点地形起伏（仅展示，不参与匹配；缓存无此列时现场双线性提取，不写回缓存）
    if "地形起伏_m" not in bg.columns:
        _PROD = BASE / "耦合数据" / "DEM" / "aster30_products"
        _meta = _json.load(open(_PROD / "meta.json", encoding="utf-8-sig"))
        _REL = _np.load(_PROD / "relief30_zj.npy", mmap_mode="r")
        _HH2, _WW2 = _REL.shape
        _cc = (bg["经度"].to_numpy() - _meta["left_lon"]) / _meta["px_deg"]
        _rr = (_meta["top_lat"] - bg["纬度"].to_numpy()) / _meta["px_deg"]
        _r0 = _np.clip(_np.floor(_rr).astype(int), 0, _HH2 - 2)
        _c0 = _np.clip(_np.floor(_cc).astype(int), 0, _WW2 - 2)
        _dr, _dc = _rr - _r0, _cc - _c0
        _q00 = _np.asarray(_REL[_r0, _c0], float)
        _q01 = _np.asarray(_REL[_r0, _c0 + 1], float)
        _q10 = _np.asarray(_REL[_r0 + 1, _c0], float)
        _q11 = _np.asarray(_REL[_r0 + 1, _c0 + 1], float)
        bg["地形起伏_m"] = (_q00 * (1 - _dr) * (1 - _dc) + _q01 * (1 - _dr) * _dc
                            + _q10 * _dr * (1 - _dc) + _q11 * _dr * _dc)

    ac = _load_points()
    ac["朝代"] = ac["朝代"].replace(DYN_REMAP)
    ac["时期"] = ac["朝代"].map({"宋及宋以前": "唐宋", "元": "元", "明": "明", "清": "清"})
    for col, ln in [("距明代驿路_km", LN_YILU), ("距OSM古道_km", LN_GUDAO)]:
        m = ac[col] < 0
        if m.any():
            ac.loc[m, col] = kd_dist(ac.loc[m, ["经度", "纬度"]].values, ln)

    def _county_of(lo, la):
        p = _Pt(lo, la)
        for u in unames:
            if PREP[u].contains(p):
                return u
        return None
    ac["分析县"] = [_county_of(lo, la) for lo, la in zip(ac["经度"], ac["纬度"])]
    ac = ac.dropna(subset=["时期", "经度", "纬度", "海拔_m", "坡度_度", "距本朝县治_km",
                           "距最近传统村落_km", "距明代驿路_km", "距OSM古道_km",
                           "距1820河流_km", "距1820府治_km", "分析县"]).reset_index(drop=True)

    MATCH_VARS = ["海拔_m", "坡度_度", "ln距县治", "ln距村落", "ln距驿路",
                  "ln距古道", "ln距河流", "ln距府治"]
    PRI = ["坡度_度", "ln距县治"]
    OTH = [v for v in MATCH_VARS if v not in PRI]

    # 县域内部描述性比较表的 9 个原始变量（原单位；仅展示，不参与匹配与检验）
    DESC_VARS = ["海拔_m", "坡度_度", "地形起伏_m", "距县治_km", "距府治_km",
                 "距村落_km", "距河流_km", "距古道_km", "距驿路_km"]

    def _raw_case_arr(row):
        return _np.array([row["海拔_m"], row["坡度_度"], row["地形起伏_m"],
                          row["距本朝县治_km"], row["距1820府治_km"],
                          row["距最近传统村落_km"], row["距1820河流_km"],
                          row["距OSM古道_km"], row["距明代驿路_km"]], dtype=float)

    def _raw_ctrl_arr(bgdf, c, t):
        r = bgdf.loc[c]
        return [r["海拔_m"], r["坡度_度"], r["地形起伏_m"],
                r[f"距县治_{t}_km"], r["距1820府治_km"], r["距最近传统村落_km"],
                r["距1820河流_km"], r["距OSM古道_km"], r["距明代驿路_km"]]

    def hav_min(pts, pool):
        R = 6371.0
        p1, p2 = _np.radians(pts[:, 1])[:, None], _np.radians(pool[:, 1])[None, :]
        dp = p2 - p1
        dl = _np.radians(pool[:, 0])[None, :] - _np.radians(pts[:, 0])[:, None]
        a = _np.sin(dp / 2) ** 2 + _np.cos(p1) * _np.cos(p2) * _np.sin(dl / 2) ** 2
        return 2 * R * _np.arcsin(_np.sqrt(_np.clip(a, 0, 1))).min(1)

    def hav_argmin(pts, pool):
        R = 6371.0
        p1, p2 = _np.radians(pts[:, 1])[:, None], _np.radians(pool[:, 1])[None, :]
        dp = p2 - p1
        dl = _np.radians(pool[:, 0])[None, :] - _np.radians(pts[:, 0])[:, None]
        a = _np.sin(dp / 2) ** 2 + _np.cos(p1) * _np.cos(p2) * _np.sin(dl / 2) ** 2
        d = 2 * R * _np.arcsin(_np.sqrt(_np.clip(a, 0, 1)))
        j = d.argmin(1)
        return d[_np.arange(len(pts)), j], j

    def cov_ac(df):
        return _pd.DataFrame({
            "海拔_m": df["海拔_m"], "坡度_度": df["坡度_度"],
            "ln距县治": _np.log(df["距本朝县治_km"] + 0.05),
            "ln距村落": _np.log(df["距最近传统村落_km"] + 0.05),
            "ln距驿路": _np.log(df["距明代驿路_km"] + 0.05),
            "ln距古道": _np.log(df["距OSM古道_km"] + 0.05),
            "ln距河流": _np.log(df["距1820河流_km"] + 0.05),
            "ln距府治": _np.log(df["距1820府治_km"] + 0.05)}, index=df.index)

    def cov_bg(df, period):
        return _pd.DataFrame({
            "海拔_m": df["海拔_m"], "坡度_度": df["坡度_度"],
            "ln距县治": _np.log(df[f"距县治_{period}_km"] + 0.05),
            "ln距村落": _np.log(df["距最近传统村落_km"] + 0.05),
            "ln距驿路": _np.log(df["距明代驿路_km"] + 0.05),
            "ln距古道": _np.log(df["距OSM古道_km"] + 0.05),
            "ln距河流": _np.log(df["距1820河流_km"] + 0.05),
            "ln距府治": _np.log(df["距1820府治_km"] + 0.05)}, index=df.index)

    SD = _pd.concat([cov_bg(bg, "清"), cov_ac(ac)]).std().replace(0, 1)
    PERIODS = ["唐宋", "元", "明", "清"]

    def prep_track(grades):
        a = ac[ac["精度等级"].isin(grades)]
        pre = {}
        for i in range(1, 4):
            t = PERIODS[i]
            pool_df = a[a["时期"].isin(PERIODS[:i])]
            pool = pool_df[["经度", "纬度"]].values
            new = a[a["时期"] == t]
            if len(pool) == 0 or len(new) == 0:
                continue
            d_min, j_min = hav_argmin(new[["经度", "纬度"]].values, pool)
            pre[t] = {"new": new,
                      "d_new": d_min,
                      "prior_name": pool_df["书院名称"].fillna("").astype(str).str.strip().values[j_min],
                      "ca": cov_ac(new), "cb": cov_bg(bg, t),
                      "d_bg_prior": hav_min(bg[["经度", "纬度"]].values, pool)}
        return pre

    def run_track(pre, mode):
        strata, zero_n = [], 0
        tiers = {"严格τ≤0.2SD": 0, "放宽τ≤0.5SD": 0, "放宽τ≤1.0SD": 0,
                 "兜底(优先级最近)": 0, "无共同支撑(剔除)": 0}
        for t in ["元", "明", "清"]:
            if t not in pre:
                continue
            P = pre[t]
            new, d_new, ca, cb, d_bg_prior = P["new"], P["d_new"], P["ca"], P["cb"], P["d_bg_prior"]
            for k, (ai, row) in enumerate(new.iterrows()):
                cand = bg.index[bg["现代县"] == row["分析县"]]
                if len(cand) < 4:
                    continue
                diff = ((cb.loc[cand] - ca.loc[ai]) / SD).dropna()
                if len(diff) < 4:
                    continue
                if mode == "std":
                    dists = (diff ** 2).sum(1) ** 0.5
                    ctrl = list(dists.nsmallest(4).index)
                else:
                    pri = diff[PRI].abs()
                    oth = (diff[OTH] ** 2).sum(1) ** 0.5
                    ctrl = None
                    for tau, tlab in [(0.2, "严格τ≤0.2SD"), (0.5, "放宽τ≤0.5SD"), (1.0, "放宽τ≤1.0SD")]:
                        ok = pri.index[(pri <= tau).all(1)]
                        if len(ok) >= 4:
                            ctrl = list(oth.loc[ok].nsmallest(4).index)
                            tiers[tlab] += 1
                            break
                    if ctrl is None:
                        if mode == "strict_trim":
                            tiers["无共同支撑(剔除)"] += 1
                            continue
                        score = (pri ** 2).sum(1) + 0.1 * oth ** 2
                        ctrl = list(score.nsmallest(4).index)
                        tiers["兜底(优先级最近)"] += 1
                if d_new[k] < 0.1:
                    zero_n += 1
                strata.append({"period": t, "county": row["分析县"],
                               "id": int(row["ID"]),
                               "grade": row["精度等级"],
                               "D_case": float(d_new[k]),
                               "same_site": bool(d_new[k] < 0.1 and
                                                 P["prior_name"][k] == str(row["书院名称"]).strip()),
                               "D_ctrl": [float(d_bg_prior[bg.index.get_loc(c)]) for c in ctrl],
                               "x_case": _np.concatenate([[_np.log(d_new[k] + 0.1)],
                                                          ca.loc[ai].values]),
                               "x_ctrl": [_np.concatenate([[_np.log(d_bg_prior[bg.index.get_loc(c)] + 0.1)],
                                                           cb.loc[c].values]) for c in ctrl],
                               "cov_case": ca.loc[ai], "cov_ctrl": cb.loc[ctrl],
                               "cov_cand": cb.loc[cand],
                               "raw_case": _raw_case_arr(row),
                               "raw_ctrl": _np.array([_raw_ctrl_arr(bg, c, t) for c in ctrl],
                                                     dtype=float)})
        return strata, zero_n, tiers

    def clogit(strata, use_cov=True, drop_zero=False, drop_sn=False):
        rows = []
        for s in strata:
            if drop_zero and s["D_case"] < 0.1:
                continue
            if drop_sn and s.get("same_site"):
                continue
            Xs = _np.array([s["x_case"]] + s["x_ctrl"])
            if not use_cov:
                Xs = Xs[:, :1]
            rows.append({"X": Xs, "county": s["county"]})
        n_par = rows[0]["X"].shape[1]

        def gh(beta):
            g = _np.zeros(n_par); H = _np.zeros((n_par, n_par)); ll = 0.0; S = []
            for r in rows:
                eta = _np.clip(r["X"] @ beta, -30, 30)
                w = _np.exp(eta); pi = w / w.sum()
                xbar = pi @ r["X"]
                g += r["X"][0] - xbar
                Exx = (r["X"] * pi[:, None]).T @ r["X"]
                H += Exx - _np.outer(xbar, xbar)
                ll += eta[0] - _np.log(w.sum())
                S.append((r["X"][0] - xbar, r["county"]))
            return ll, g, H, S

        from scipy import optimize as _opt
        res = _opt.minimize(lambda b: -gh(b)[0], _np.zeros(n_par),
                            jac=lambda b: -gh(b)[1], method="BFGS", options={"maxiter": 5000})
        beta = res.x
        ll, g, H, S = gh(beta)
        bread = _np.linalg.pinv(H + 1e-10 * _np.eye(n_par))
        by = {}
        for sv, c in S:
            by.setdefault(c, _np.zeros(n_par))
            by[c] += sv
        meat = _np.zeros((n_par, n_par))
        for sv in by.values():
            meat += _np.outer(sv, sv)
        G = len(by); n = len(rows)
        V = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - n_par))
        se = _np.sqrt(_np.maximum(_np.diag(V), 0))
        return beta, se, n

    def smd_rows(strata, tag, mlab, sample_lab="全匹配样本"):
        out = []
        for v in MATCH_VARS:
            case_v = _np.array([s["cov_case"][v] for s in strata], dtype=float)
            ctrl_v = _np.array([s["cov_ctrl"][v].mean() for s in strata], dtype=float)
            sd = _np.sqrt((case_v.var() + ctrl_v.var()) / 2)
            bef = float(_np.mean([s["cov_case"][v] - s["cov_cand"][v].mean()
                                  for s in strata]) / SD[v])
            aft = float((case_v.mean() - ctrl_v.mean()) / sd) if sd > 0 else 0.0
            out.append({"口径": tag, "匹配方式": mlab, "样本": sample_lab, "协变量": v,
                        "匹配前SMD(全局sd)": round(bef, 3), "匹配后SMD": round(aft, 3)})
        return out

    def desc_rows(strata, tag, mlab):
        out = []
        if not strata:
            return out
        C = _np.array([s["raw_case"] for s in strata], dtype=float)
        B = _np.concatenate([s["raw_ctrl"] for s in strata])
        D = _np.array([s["raw_case"] - _np.nanmean(s["raw_ctrl"], axis=0)
                       for s in strata], dtype=float)

        def _q(v):
            return float(_np.nanpercentile(v, 75) - _np.nanpercentile(v, 25))

        for j, vn in enumerate(DESC_VARS):
            ca_, cb_, dd = C[:, j], B[:, j], D[:, j]
            out.append({"口径": tag, "匹配方式": mlab, "变量": vn,
                        "n_书院": int(_np.isfinite(ca_).sum()),
                        "n_匹配背景": int(_np.isfinite(cb_).sum()),
                        "书院中位数": round(float(_np.nanmedian(ca_)), 2),
                        "书院IQR": round(_q(ca_), 2),
                        "匹配背景中位数": round(float(_np.nanmedian(cb_)), 2),
                        "匹配背景IQR": round(_q(cb_), 2),
                        "层内配对差中位数": round(float(_np.nanmedian(dd)), 2),
                        "层内配对差IQR": round(_q(dd), 2)})
        return out

    MODES = [("std", "标准1:4"), ("strict", "县治坡度优先"), ("strict_trim", "县治坡度优先·仅共同支撑")]
    smd_all, summary, zero_rows, ret_rows, desc_all = [], [], [], [], []
    smd_plot = {}   # {(mode, tag): (rows, n)}
    for grades, tag in [(("A", "B", "C"), "ABC"), (("A",), "仅A")] + list(extra_tracks):
        pre = prep_track(grades)
        for mode, mlab in MODES:
            strata, zero_n, tiers = run_track(pre, mode)
            _MATCH323_CACHE[(mode, tag)] = strata  # 供创建主体交互检验复用（同一匹配）
            n_str = len(strata)
            # SMD 按最终分析样本报告：全匹配样本 + C2nz 剔除零距离样本
            st_nz = [s for s in strata if s["D_case"] >= 0.1]
            smd_all += smd_rows(strata, tag, mlab, "全匹配样本")
            smd_all += smd_rows(st_nz, tag, mlab, "C2nz剔除零距离")
            desc_all += desc_rows(strata, tag, mlab)
            smd_plot[(mode, tag)] = (smd_rows(strata, tag, mlab), n_str)
            tot_cases = sum(tiers.values())
            r = {"口径": tag, "匹配方式": mlab, "匹配保留层数": n_str}
            for kk in ["严格τ≤0.2SD", "放宽τ≤0.5SD", "放宽τ≤1.0SD", "兜底(优先级最近)", "无共同支撑(剔除)"]:
                if mode == "std":
                    r[kk] = "—"
                else:
                    v = tiers.get(kk, 0)
                    r[kk] = f"{v}（{v / max(tot_cases, 1):.1%}）"
            ret_rows.append(r)
            if mode == "std":
                zero_rows.append({"口径": tag, "病例层数": n_str,
                                  "D_prior<0.1km层数": zero_n,
                                  "占比": f"{zero_n / max(n_str, 1):.1%}"})
            for use_cov, lab, dz, dsn in [(False, "C1 匹配·仅D_prior", False, False),
                                          (True, "C2 匹配·+区位协变量", False, False),
                                          (True, "C2nz 剔除零距离", True, False),
                                          (True, "C2sn 剔除同名同址", False, True)]:
                beta, se, n = clogit(strata, use_cov, dz, dsn)
                pv = 2 * (1 - _st.norm.cdf(abs(beta[0] / se[0])))
                star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
                summary.append({"口径": tag, "匹配方式": mlab, "模型": lab,
                                "β(D_prior)": round(beta[0], 4), "SE(县聚类)": round(se[0], 4),
                                "OR_ln(D+0.1)每单位": round(_mm.exp(beta[0]), 3),
                                "距离翻倍OR": round(2 ** beta[0], 3), "p": round(pv, 5),
                                "显著性": star, "n层": n})

    df_smd = _pd.DataFrame(smd_all)
    df_cl = _pd.DataFrame(summary)
    df_zero = _pd.DataFrame(zero_rows)
    df_ret = _pd.DataFrame(ret_rows)
    df_desc = _pd.DataFrame(desc_all)

    # 零距离（D_prior<0.1km）病例层构成诊断：同名同址重建 vs 不同名（多为 B/C 代理坐标撞车）
    ss_rows = []
    for _g, _tag in [(("A", "B", "C"), "ABC"), (("A",), "仅A")] + list(extra_tracks):
        for per in ["元", "明", "清"]:
            ss = [s for s in _MATCH323_CACHE.get(("std", _tag), []) if s["period"] == per]
            z = [s for s in ss if s["D_case"] < 0.1]
            sn = [s for s in z if s.get("same_site")]
            ss_rows.append({"口径": _tag, "时期": per, "新建层数": len(ss),
                            "零距离层数": len(z),
                            "其中同名同址重建": len(sn),
                            "其中不同名（代理撞车为主）": len(z) - len(sn),
                            "零距离中B/C级": sum(1 for s in z if s.get("grade") in ("B", "C"))})
    df_ss = _pd.DataFrame(ss_rows)

    # ---- Love plot：行=标准 / 仅共同支撑，列=ABC / 仅A ----
    EN_V = {"海拔_m": "Elevation (m)", "坡度_度": "Slope (°)",
            "ln距县治": "ln(Distance to county seat)", "ln距村落": "ln(Distance to village)",
            "ln距驿路": "ln(Distance to post route)", "ln距古道": "ln(Distance to ancient trail)",
            "ln距河流": "ln(Distance to river)", "ln距府治": "ln(Distance to prefecture seat)"}
    EN_T = {"ABC": "Grades A+B+C", "仅A": "Grade A only"}
    EN_M = {"std": "Standard 1:4", "strict_trim": "Caliper (common support)"}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4), sharey="row")
    lett = "abcd"
    for ri, mode in enumerate(["std", "strict_trim"]):
        for ci, tag in enumerate(["ABC", "仅A"]):
            ax = axes[ri, ci]
            rows_s, n_str = smd_plot[(mode, tag)]
            sdf = _pd.DataFrame(rows_s)
            y = _np.arange(len(sdf))[::-1]
            for yi, b, a2 in zip(y, sdf["匹配前SMD(全局sd)"], sdf["匹配后SMD"]):
                ax.plot([b, a2], [yi, yi], color="#d9d9d9", lw=1.4, zorder=1)
            ax.plot(sdf["匹配前SMD(全局sd)"], y, "o", color="#9ecae1", ms=6.5,
                    label="Before matching", zorder=2)
            ax.plot(sdf["匹配后SMD"], y, "o", color="#2171b5", ms=6.5,
                    label="After matching", zorder=3)
            ax.axvline(0, color="#333333", lw=0.8)
            ax.axvline(-0.1, color="#999999", lw=0.7, ls="--")
            ax.axvline(0.1, color="#999999", lw=0.7, ls="--")
            if ci == 0:
                ax.set_yticks(y)
                ax.set_yticklabels([EN_V[v] for v in sdf["协变量"]], fontsize=8.5)
            ax.set_xlabel("Standardized mean difference", fontsize=9)
            ax.set_title(f"({lett[ri * 2 + ci]})", fontsize=10, fontweight="bold", loc="left")
            if ri == 0:  # 列头：口径
                ax.set_title(f"{EN_T[tag]} ({n_str} strata)", fontsize=9.5, loc="center")
            if ci == 0:  # 行头：匹配方式
                ax.set_ylabel(EN_M[mode], fontsize=9.5)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
    axes[0, 0].legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()

    note_match = ("变量形式：D_prior=ln(最近距离_km+0.1)——表中 OR 为该变换变量增加 1 个单位的条件优势比，"
                  "并非距离每增加 1 km 的优势比；「距离翻倍 OR」=2^β 更直观（如 C2 仅共同支撑 ABC："
                  "距前代网络每远一倍，成为新建点的条件优势 ×0.44）。"
                  "SMD 平衡按最终分析样本报告（全匹配样本与 C2nz 剔除零距离样本分开列）。"
                  "两层分解：匹配前 SMD 显示书院强烈偏向县治周边平坦区位（ln距县治 −1.45、坡度 −0.89）"
                  "——这是「一般区位吸引」层；匹配消除该层差异后，D_prior 仍显著为负——"
                  "这是独立于区位吸引的「历史文化空间关联」层。"
                  "卡尺优先（坡度+县治距离 τ≤0.2SD 起步逐级放宽）下，50.9%/48.0% 病例获得严格匹配；"
                  "剔除无共同支撑病例后（ABC 保留 684/937=73.0%，仅A 保留 170/246=69.1%），"
                  "C2nz 分析样本的全部协变量 |SMD|≤0.20（关键变量 ≤0.14），D_prior 关联依旧"
                  "（C2：ABC OR=0.308***，仅A OR=0.195***；剔除零距离后仍显著）。"
                  "结论适用范围：县内存在可比区位背景的病例子集；"
                  "被剔除的 27–31% 为县治周边平地高度集聚的病例，县内共同支撑不足。"
                  "边界：匹配设计下的统计关联，非因果识别；未观测的家族网络、文献传承等因素"
                  "仍可能解释部分残余关联。")
    tables = {"smd_match": df_smd, "clogit_match": df_cl, "zero_match": df_zero,
              "retention_match": df_ret, "desc_match": df_desc, "note_match": note_match,
              "samesite_diag": df_ss}
    return fig, tables

def fig_main_323(seed=42, c_new="#4292c6", c_bg="#f9c9a6"):
    import numpy as _np
    import matplotlib.ticker as _mt
    from matplotlib.patches import Patch
    plt = _mpl_rc()
    # 复用两个分析的结果（图关闭，只取表与分布数组）；AB 轨经 extra_tracks 追加
    fige, Te = mech_expansion_323(seed)
    figm, Tm = mech_match_323(seed, extra_tracks=[(("A", "B"), "AB")])
    plt.close(fige); plt.close(figm)
    dif, cl = Te["diffusion"], Tm["clogit_match"]
    dist_arrays = Te["dist_arrays"]

    fig = plt.figure(figsize=(150 / 25.4, 76 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.62)

    # ---------- (a) 分布比较：小提琴（log10(d+0.1) 空间）＋IQR＋中位点 ----------
    axa = fig.add_subplot(gs[0])
    C_NEW, C_BG = c_new, c_bg
    TICKS = [0.1, 0.5, 1, 2, 5, 10, 20, 50]
    for j, t in enumerate(["元", "明", "清"]):
        d_new, d_bg = dist_arrays[t]
        for arr, off, col in [(d_bg, -0.19, C_BG), (d_new, 0.19, C_NEW)]:
            yv = _np.log10(_np.asarray(arr, dtype=float) + 0.1)
            parts = axa.violinplot(yv, positions=[j + off], widths=0.30,
                                   showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(col); pc.set_alpha(0.35); pc.set_edgecolor("none")
            q1, med, q3 = _np.percentile(yv, [25, 50, 75])
            axa.plot([j + off, j + off], [q1, q3], color=col, lw=2.0,
                     solid_capstyle="round", zorder=4)
            axa.plot(j + off, med, "o", ms=4.5, mfc="white", mec=col, mew=1.2,
                     zorder=5)
    # 中位数标注（与表 9 一致，原始 km）
    d_abc = dif[dif["点位口径"] == "ABC"].set_index("时期")
    for j, t in enumerate(["元", "明", "清"]):
        m_new = float(d_abc.loc[t, "新建点距前代网络中位数_km"])
        m_bg = float(d_abc.loc[t, "背景点中位数_km"])
        import math as _mm2
        axa.text(j + 0.19 + 0.17, _mm2.log10(m_new + 0.1), f"{m_new:.1f}",
                 va="center", fontsize=6, color=C_NEW, fontweight="bold")
        axa.text(j - 0.19 - 0.15, _mm2.log10(m_bg + 0.1), f"{m_bg:.1f}",
                 va="center", ha="right", fontsize=6, color="#c77c4f")
    axa.set_yticks(_np.log10(_np.array(TICKS) + 0.1))
    axa.set_yticklabels([f"{v:g}" for v in TICKS], fontsize=6.5)
    axa.set_ylim(_np.log10(0.08 + 0.1), _np.log10(60 + 0.1))
    axa.set_xticks(range(3)); axa.set_xticklabels(["Yuan", "Ming", "Qing"], fontsize=7)
    axa.set_xlim(-0.74, 2.6)
    axa.set_ylabel("Distance to prior network (km)", fontsize=7.5)
    axa.legend(handles=[Patch(fc=C_NEW, alpha=0.5, label="New academies"),
                        Patch(fc=C_BG, alpha=0.5, label="Same-county background")],
               fontsize=6, loc="lower right", bbox_to_anchor=(1.06, 1.02),
               ncol=1, frameon=False, handlelength=1.4, labelspacing=0.3)
    axa.set_title("(a)", fontsize=9, fontweight="bold", loc="left")
    for sp in ["top", "right"]:
        axa.spines[sp].set_visible(False)

    # ---------- (b) clogit 森林图：主效应置信带＋分组层次＋对齐数值列 ----------
    axb = fig.add_subplot(gs[1])
    rows_b = []
    for g_lab, g_tag in [("A+B+C", "ABC"), ("A+B", "AB"), ("A", "仅A")]:
        for mlab, mname, disp in [
                ("标准1:4", "C2 匹配·+区位协变量", "Full covariates"),
                ("标准1:4", "C2nz 剔除零距离", "Excluding co-located"),
                ("县治坡度优先·仅共同支撑", "C2 匹配·+区位协变量", "Common support")]:
            r = cl[(cl["口径"] == g_tag) & (cl["匹配方式"] == mlab) &
                   (cl["模型"] == mname)].iloc[0]
            b, s = float(r["β(D_prior)"]), float(r["SE(县聚类)"])
            rows_b.append((g_lab, disp, 2 ** b, 2 ** (b - 1.96 * s),
                           2 ** (b + 1.96 * s), r["显著性"]))
    # 主效应（ABC 全协变量）置信带贯穿全图
    pri = rows_b[0]
    axb.axvspan(pri[3], pri[4], color="#deebf7", alpha=0.7, zorder=0)
    ypos, labels = [], []
    y = 0.0
    GAP = 1.2
    X_TXT = 1.45  # 数值列位置（对齐）
    GCOL = {"A+B+C": "#08589f", "A+B": "#4292c6", "A": "#e08214"}
    for i, (g, disp, orr, lo, hi, star) in enumerate(rows_b):
        if i in (3, 6):
            y -= GAP
        primary = (i == 0)
        col = GCOL[g]
        axb.plot([lo, hi], [y, y], color=col, lw=2.0 if primary else 1.4,
                 zorder=3)
        axb.plot(orr, y, "o", color=col, ms=6.5 if primary else 4.5,
                 mec="white" if primary else col, mew=0.8 if primary else 0,
                 zorder=4)
        axb.text(X_TXT, y, f"{orr:.2f}{star}", va="center", fontsize=6.5,
                 fontweight="bold" if primary else "normal", color="#333333")
        ypos.append(y); labels.append(disp)
        y -= 1.0
    axb.axvline(1, color="black", lw=0.8, ls="--", zorder=2)
    axb.set_xscale("log"); axb.set_xlim(0.15, 2.3)
    axb.set_xticks([0.2, 0.3, 0.5, 0.7, 1.0, 2.0])
    axb.xaxis.set_major_formatter(_mt.FuncFormatter(lambda v, _: f"{v:g}"))
    axb.xaxis.set_minor_formatter(_mt.NullFormatter())
    axb.set_yticks(ypos); axb.set_yticklabels(labels, fontsize=7)
    # 分组标题：加粗彩色，分别放在三个组块上方
    axb.text(0.16, ypos[0] + 0.55, "A+B+C", fontsize=7.5, fontweight="bold",
             color="#08589f", va="bottom")
    axb.text(0.16, ypos[3] + 0.55, "A+B", fontsize=7.5, fontweight="bold",
             color="#4292c6", va="bottom")
    axb.text(0.16, ypos[6] + 0.55, "A", fontsize=7.5, fontweight="bold",
             color="#e08214", va="bottom")
    axb.text(X_TXT, ypos[0] + 0.55, "OR", fontsize=6.5, color="#555555",
             va="bottom")
    axb.set_ylim(ypos[-1] - 0.8, ypos[0] + 1.3)
    axb.set_xlabel("Odds ratio per doubling of distance to prior network\n"
                   "(log scale, 95% CI)", fontsize=7.5)
    axb.set_title("(b)", fontsize=9, fontweight="bold", loc="left")
    for sp in ["top", "right"]:
        axb.spines[sp].set_visible(False)

    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.20, wspace=0.62)

    _rb = "／".join(f"{ {'元':'Yuan','明':'Ming','清':'Qing'}[t] } "
                    f"rb={d_abc.loc[t, 'rank_biserial']:.2f}" for t in ["元", "明", "清"])
    note = (f"Fig. 11 口径：(a) 新建书院与同县背景位置距前期书院网络的距离分布"
            f"（小提琴为 log10(距离+0.1) 空间，粗线=IQR，白点=中位数；标注为中位距离 km；"
            f"秩二列相关 {_rb}，均 p<0.001；背景=同期创建县内均匀随机点，距离到同一前期网络）。"
            "(b) 距前期网络距离的条件Logit结果（距离翻倍OR，县聚类95%CI；"
            "Full covariates=控制8项区位协变量；Excl. co-located=剔除 D_prior<0.1km 记录；"
            "Common support=坡度+县治卡尺匹配且仅共同支撑子样本；"
            "浅蓝带=A+B+C 全协变量主效应的95%CI；A+B／A 轨为三口径稳健性对照）。"
            "九组模型样本与估计条件不完全相同，OR 大小差异不可直接解释为效应随证据等级变化。"
            "历史交通通道逐步控制模型见补充材料（按钮⑥）。"
            "解释边界：匹配设计下的统计关联，非因果识别；宜表述为「历史教育空间的局地延续性」。")
    return fig, {"fig11_note": note}

_FOUNDER_RULES = [
    ("官办/官员创建", r"知县|知府|知州|县令|县尹|郡守|太守|刺史|县丞|主簿|通判|"
                    r"提学|巡按|布政|按察|官建|官立|官办|邑宰|县官|府官"),
    ("官民合办/官绅合建", r"(?!)"),  # 已停用：7 条合办 2026-10-18 按主导创建方改判（官办4/士人2/家族1），类型取消
    ("家族/宗族/后裔", r"氏|宗族|裔孙|后裔|子孙|家塾|族塾|义塾|其孙|其子|后人|先祖"),
    ("寺院/宗教", r"僧|寺|庵|观|道士|禅院|方丈|住持|梵刹"),
    ("士人/学者创建或讲学", r"讲学|创办|倡建|捐建|捐资|募建|隐居|创立|兴办"),
    ("民间/乡众合建", r"乡人|里人|众人|邑人|合众|公建|集资"),
]

_FOUNDER_MANUAL_MAP = {"官办": "官办/官员创建", "合办": "官民合办/官绅合建",
                       "家族": "家族/宗族/后裔",
                       "寺院": "寺院/宗教", "士人": "士人/学者创建或讲学",
                       "民间": "民间/乡众合建", "未识别": "未识别"}

def _founder_classify(df):
    import re as _re
    df = df.copy()
    df = df[df["精度等级"].isin(["A", "B", "C"])].copy()
    df["时期"] = df["朝代"].map({"宋及宋以前": "唐宋", "元": "元", "明": "明", "清": "清"})
    txt = (df["书院名称"].fillna("") + "。" + df["location_evidence"].fillna(""))
    prim, nlab, kw = [], [], []
    for s in txt:
        hit = []
        for lab, pat in _FOUNDER_RULES:
            m = _re.search(pat, s)
            if m:
                hit.append((lab, m.group(0)))
        prim.append(hit[0][0] if hit else "未识别")
        nlab.append(len(hit))
        kw.append(hit[0][1] if hit else "")
    df["创建主体_初分"] = prim
    df["_n标签"] = nlab
    df["_命中词"] = kw
    df["分类来源"] = ["关键词初分" if p != "未识别" else "未识别" for p in prim]
    df["_校订把握度"] = ""
    if P_FOUNDER_MANUAL.exists():
        man = pd.read_csv(P_FOUNDER_MANUAL, encoding="utf-8-sig")
        man = man[man["人工判定"].isin(_FOUNDER_MANUAL_MAP)]
        lut = dict(zip(man["ID"].astype(int), man["人工判定"]))
        conf = dict(zip(man["ID"].astype(int), man["把握度"].fillna("")))
        hit_mask = df["ID"].astype(int).isin(lut)
        df.loc[hit_mask, "创建主体_初分"] = [
            _FOUNDER_MANUAL_MAP[lut[int(i)]] for i in df.loc[hit_mask, "ID"]]
        df.loc[hit_mask, "分类来源"] = "人工校订"
        df.loc[hit_mask, "_校订把握度"] = [
            conf.get(int(i), "") for i in df.loc[hit_mask, "ID"]]
    return df

def _founder_cmap():
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    return (_LSC.from_list("blue_seq",
                           ["#ffffff", "#deebf7", "#c6dbef", "#6baed6",
                            "#2171b5", "#08519c", "#08306b"]), 0.0, 90.0)

def _founder_heat_ax(ax, cnt, shr, row_lab, TYPES, EN_T, cmap, vmin, vmax,
                     col_pos="top"):
    import numpy as _np
    M = shr.values * 100.0
    C = cnt.values
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if C[i, j] == 0:
                ax.text(j, i, "–", ha="center", va="center",
                        fontsize=6, color="#969696")
            else:
                col = "white" if M[i, j] > 0.55 * vmax else "#08306b"
                ax.text(j, i - 0.14, f"{M[i, j]:.0f}%", ha="center",
                        va="center", fontsize=6.5, color=col)
                ax.text(j, i + 0.26, f"({int(C[i, j])})", ha="center",
                        va="center", fontsize=5, color=col, alpha=0.85)
    ax.set_xticks(range(len(TYPES)))
    if col_pos == "top":
        ax.set_xticklabels([EN_T[t] for t in TYPES], fontsize=6.0,
                           rotation=45, ha="left")
        ax.xaxis.set_ticks_position("top")
    else:
        ax.set_xticklabels([EN_T[t] for t in TYPES], fontsize=6.0,
                           rotation=45, ha="right")
        ax.xaxis.set_ticks_position("bottom")
    ax.set_yticks(range(len(row_lab)))
    ax.set_yticklabels(row_lab, fontsize=7)
    ax.set_xticks(_np.arange(-0.5, len(TYPES), 1), minor=True)
    ax.set_yticks(_np.arange(-0.5, len(row_lab), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

def _founder_nbar_ax(ax, nvals):
    import numpy as _np
    y = _np.arange(len(nvals))
    ax.barh(y, nvals, height=0.62, color="#c7c7c7", edgecolor="none")
    for yi, nv in zip(y, nvals):
        ax.text(nv + max(nvals) * 0.05, yi, str(int(nv)),
                va="center", ha="left", fontsize=5.5, color="#525252")
    ax.set_ylim(len(nvals) - 0.5, -0.5)
    ax.set_xlim(0, max(nvals) * 1.4)
    ax.text(0, -0.9, "n", fontsize=6.5, color="#525252",
            ha="left", va="bottom")
    ax.axis("off")

def _founder_heat_data():
    import numpy as _np
    from shapely.geometry import Polygon as _Poly, Point as _Pt
    from shapely.ops import unary_union as _uu
    from shapely.prepared import prep as _prep

    df = _founder_classify(load_academies())
    df = df.dropna(subset=["时期"]).copy()

    units = _boundary_units()
    unames = [u for u in _FACTOR_UNITS if u in units]
    polys = []
    for u in unames:
        ps = []
        for ring in units[u]:
            try:
                ps.append(_Poly(ring[0]))
            except Exception:
                pass
        g = _uu(ps)
        if not g.is_valid:
            g = g.buffer(0)
        polys.append(g)
    cents = _np.array([[p.centroid.x, p.centroid.y] for p in polys])
    preps = [_prep(p) for p in polys]

    def _unit_of(lo, la):
        pt = _Pt(lo, la)
        for k in range(len(polys)):
            if preps[k].covers(pt):
                return k
        return int(_np.argmin(_np.hypot(*(cents - [lo, la]).T)))

    ok = df.dropna(subset=["经度", "纬度"]).copy()
    ok["_ui"] = [_unit_of(lo, la) for lo, la in zip(ok["经度"], ok["纬度"])]
    ok["现代县"] = [unames[i] for i in ok["_ui"]]
    kf = _pd.read_csv(P_COUNTY, encoding="utf-8-sig")
    county2pref = kf.set_index("现代县")["对应1820府"].to_dict()
    ok["府1820"] = ok["现代县"].map(county2pref)

    DYN4 = ["唐宋", "元", "明", "清"]
    DYN_EN = {"唐宋": "Tang–Song", "元": "Yuan", "明": "Ming", "清": "Qing"}
    # 构成图剔除「寺院/宗教」（仅 2 条确认，占可识别 0.3%，不单列）与
    # 「官民合办/官绅合建」（7 条已按主导创建方改判官办4/士人2/家族1，类型取消）；
    # 数据层分类保留，明细表/⑦类型表仍可查。
    TYPES = [t for t, _ in _FOUNDER_RULES
             if t not in ("寺院/宗教", "官民合办/官绅合建")]
    EN_T = {"官办/官员创建": "Official-led",
            "家族/宗族/后裔": "Lineage-led",
            "寺院/宗教": "Temples",
            "士人/学者创建或讲学": "Scholar-gentry-led",
            "民间/乡众合建": "Community-led"}
    EN_PREF = {"杭州府": "Hangzhou", "嘉兴府": "Jiaxing", "湖州府": "Huzhou",
               "宁波府": "Ningbo", "绍兴府": "Shaoxing", "台州府": "Taizhou",
               "温州府": "Wenzhou", "金华府": "Jinhua", "衢州府": "Quzhou",
               "严州府": "Yanzhou", "处州府": "Lishui"}

    _EXC = ("未识别", "寺院/宗教", "官民合办/官绅合建")
    idf = df[~df["创建主体_初分"].isin(_EXC)]
    iok = ok[~ok["创建主体_初分"].isin(_EXC)]

    cnt_a = (idf.pivot_table(index="时期", columns="创建主体_初分", values="ID",
                             aggfunc="count", fill_value=0)
               .reindex(DYN4).reindex(columns=TYPES, fill_value=0))
    shr_a = cnt_a.div(cnt_a.sum(1), axis=0)
    cnt_b = (iok.pivot_table(index="府1820", columns="创建主体_初分", values="ID",
                             aggfunc="count", fill_value=0)
               .reindex(columns=TYPES, fill_value=0)).dropna(how="all").fillna(0)
    cnt_b = cnt_b.loc[cnt_b.sum(1) > 0]
    shr_b = cnt_b.div(cnt_b.sum(1), axis=0)
    order_b = shr_b.sort_values("官办/官员创建", ascending=False).index.tolist()
    cnt_b, shr_b = cnt_b.loc[order_b], shr_b.loc[order_b]

    cov = df.groupby("时期")["创建主体_初分"].agg(
        n="size", 可识别=lambda s: int((s != "未识别").sum())).reindex(DYN4)

    return {"cnt_a": cnt_a, "shr_a": shr_a, "cnt_b": cnt_b, "shr_b": shr_b,
            "order_b": order_b, "cov": cov, "DYN4": DYN4, "DYN_EN": DYN_EN,
            "TYPES": TYPES, "EN_T": EN_T, "EN_PREF": EN_PREF}

def fig_founder_heat():
    import numpy as _np
    plt = _mpl_rc()

    D = _founder_heat_data()
    cnt_a, shr_a = D["cnt_a"], D["shr_a"]
    cnt_b, shr_b, order_b = D["cnt_b"], D["shr_b"], D["order_b"]
    cov = D["cov"]
    DYN4, DYN_EN, TYPES, EN_T, EN_PREF = (D["DYN4"], D["DYN_EN"], D["TYPES"],
                                          D["EN_T"], D["EN_PREF"])

    # ---- 绘图（Nature portfolio 风格：Arial 5–7pt、8pt 加粗面板标、
    #      fonttype 42、宽矩形单元格纵向排列、列标签置顶、行 n 边际灰条、
    #      共享 0–90% 细色标；识别率与方法说明放论文图注/平台说明，不进图内）----
    rc = {"font.family": "sans-serif",
          "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
          "pdf.fonttype": 42, "ps.fonttype": 42,
          "axes.linewidth": 0.6}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(183 / 25.4, 108 / 25.4))
        gs = fig.add_gridspec(2, 1, height_ratios=[4.6, 11.0], hspace=0.78,
                              left=0.088, right=0.915, top=0.845, bottom=0.055)
        cmap, VMIN, VMAX = _founder_cmap()

        # a：时期×类型
        ga = gs[0].subgridspec(1, 2, width_ratios=[1, 0.14], wspace=0.03)
        axa = fig.add_subplot(ga[0])
        _founder_heat_ax(axa, cnt_a, shr_a, [DYN_EN[d] for d in DYN4],
                         TYPES, EN_T, cmap, VMIN, VMAX)
        _founder_nbar_ax(fig.add_subplot(ga[1]), cnt_a.sum(1).values)
        axa.text(-0.115, 1.19, "(a)", transform=axa.transAxes, fontsize=8,
                 fontweight="bold", va="top", ha="left")

        # b：1820府×类型（按官办份额降序）
        gb = gs[1].subgridspec(1, 2, width_ratios=[1, 0.14], wspace=0.03)
        axb = fig.add_subplot(gb[0])
        _founder_heat_ax(axb, cnt_b, shr_b, [EN_PREF.get(p, p) for p in order_b],
                         TYPES, EN_T, cmap, VMIN, VMAX)
        _founder_nbar_ax(fig.add_subplot(gb[1]), cnt_b.sum(1).values)
        axb.text(-0.115, 1.02, "(b)", transform=axb.transAxes, fontsize=8,
                 fontweight="bold", va="top", ha="left")

        # 共享细色标（右侧，跨两面板）
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(VMIN, VMAX))
        cax = fig.add_axes([0.928, 0.055, 0.011, 0.79])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks([0, 30, 60, 90])
        cb.ax.tick_params(labelsize=5.5, length=2, width=0.5)
        cb.set_label("Share of identified records (%)", fontsize=6.5)
        cb.outline.set_linewidth(0.4)

    t_a = cnt_a.reset_index().rename(columns={"时期": "朝代"})
    t_b = cnt_b.reset_index().rename(columns={"府1820": "府（1820）"})
    t_cov = cov.reset_index().rename(columns={"时期": "朝代"})
    t_cov["覆盖率"] = (t_cov["可识别"] / t_cov["n"]).round(3)
    return fig, {"fd_heat_dyn": t_a, "fd_heat_pref": t_b, "fd_heat_cov": t_cov}

def _founder_siting_fit():
    import numpy as _np
    from scipy import stats as _st
    from scipy.spatial import cKDTree as _KD

    df = _founder_classify(load_academies())
    df = df.dropna(subset=["时期", "经度", "纬度"]).copy()

    # ---- D_prior：距前期书院网络最近距离（朝代先后严格递进；唐宋无前期网络）----
    ORDER = ["唐宋", "元", "明", "清"]
    df["D_prior_km"] = _np.nan
    px, py = ll2xy_km(df["经度"].values, df["纬度"].values)
    PXY = _np.column_stack([px, py])
    for i in range(1, 4):
        prior_idx = df["时期"].isin(ORDER[:i]).values
        cur_idx = (df["时期"] == ORDER[i]).values
        if prior_idx.sum() and cur_idx.sum():
            tr = _KD(PXY[prior_idx])
            d, _ = tr.query(PXY[cur_idx])
            df.loc[cur_idx, "D_prior_km"] = d

    # ---- 因变量（全部 ln 变换，系数≈相对官办的百分比差异）----
    df["ln距县治"] = _np.log(df["距本朝县治_km"] + 0.05)
    df["ln距府治"] = _np.log(df["距1820府治_km"] + 0.05)
    df["ln距村落"] = _np.log(df["距最近传统村落_km"] + 0.05)
    df["ln海拔"] = _np.log(df["海拔_m"] + 1.0)
    df["ln坡度"] = _np.log(df["坡度_度"] + 0.1)
    df["lnD_prior"] = _np.log(df["D_prior_km"] + 0.1)

    MODEL_TYPES = ["官办/官员创建", "士人/学者创建或讲学", "家族/宗族/后裔"]
    SHORT = {"官办/官员创建": "官办", "士人/学者创建或讲学": "士人",
             "家族/宗族/后裔": "家族", "民间/乡众合建": "民间",
             "官民合办/官绅合建": "合办"}
    OUTS = [("ln距县治", "Dist. county seat", False),
            ("ln距府治", "Dist. prefecture seat", False),
            ("ln距村落", "Dist. village", False),
            ("lnD_prior", "Dist. prior network", True),
            ("ln海拔", "Elevation", False),
            ("ln坡度", "Slope", False)]

    md = df[df["创建主体_初分"].isin(MODEL_TYPES)].dropna(
        subset=["对应1820府", "现代县"]).copy()
    md["类型"] = md["创建主体_初分"].map(SHORT)

    def _ols_cluster(sub, ycol):
        sub = sub.dropna(subset=[ycol])
        n = len(sub)
        y = sub[ycol].values.astype(float)
        cols = [_np.ones(n)]
        names = ["截距"]
        for t in ["士人", "家族"]:  # 参照=官办
            cols.append((sub["类型"] == t).values.astype(float)); names.append(t)
        for d in ORDER[1:]:
            cols.append((sub["时期"] == d).values.astype(float)); names.append(f"时期_{d}")
        prefs = sorted(sub["对应1820府"].unique())
        for p in prefs[1:]:
            cols.append((sub["对应1820府"] == p).values.astype(float)); names.append(f"府_{p}")
        X = _np.column_stack(cols)
        XtX_i = _np.linalg.pinv(X.T @ X)
        beta = XtX_i @ X.T @ y
        u = y - X @ beta
        meat = _np.zeros((X.shape[1], X.shape[1]))
        for g in sub["现代县"].unique():
            m = (sub["现代县"] == g).values
            Xg, ug = X[m], u[m]
            s = Xg.T @ ug
            meat += _np.outer(s, s)
        G = sub["现代县"].nunique()
        V = XtX_i @ meat @ XtX_i
        V *= (G / (G - 1)) * ((n - 1) / (n - X.shape[1]))  # 有限样本校正
        se = _np.sqrt(_np.maximum(_np.diag(V), 0))
        out = {}
        for t in ["士人", "家族"]:
            j = names.index(t)
            b, s = beta[j], se[j]
            pv = 2 * (1 - _st.norm.cdf(abs(b / s))) if s > 0 else _np.nan
            out[t] = (b, s, pv)
        return out, n

    # ---- 逐指标拟合 ----
    rows = []
    for ycol, ylab, prior_only in OUTS:
        sub = md[md["时期"] != "唐宋"] if prior_only else md
        res, n = _ols_cluster(sub, ycol)
        for t in ["士人", "家族"]:
            b, s, pv = res[t]
            rows.append({"指标": ylab, "类型(vs 官办)": t, "β": round(b, 3),
                         "SE": round(s, 3), "p": round(pv, 4),
                         "差异%": round((_np.exp(b) - 1) * 100, 1),
                         "95%CI": f"[{b - 1.96 * s:.3f}, {b + 1.96 * s:.3f}]",
                         "n": n})
    t_coef = _pd.DataFrame(rows)

    # ---- 描述性中位数表（含民间，探索性对照；附同址记录占比）----
    desc = df[df["创建主体_初分"].isin(
        MODEL_TYPES + ["民间/乡众合建"])].copy()
    desc["类型"] = desc["创建主体_初分"].map(SHORT)
    desc["_同址"] = _np.where(desc["D_prior_km"].notna(),
                          (desc["D_prior_km"] < 0.1).astype(float), _np.nan)
    t_med = (desc.groupby("类型")
             .agg(n=("ID", "size"),
                  距县治中位_km=("距本朝县治_km", "median"),
                  距府治中位_km=("距1820府治_km", "median"),
                  距村落中位_km=("距最近传统村落_km", "median"),
                  距前期网络中位_km=("D_prior_km", "median"),
                  同址记录占比=("_同址", "mean"),
                  海拔中位_m=("海拔_m", "median"),
                  坡度中位_度=("坡度_度", "median"))
             .round(2).reset_index())

    # ---- D_prior 稳健性：剔除同址记录（D_prior<0.1km，同址重建/改名所致）----
    sub_s = md[(md["时期"] != "唐宋") & (md["D_prior_km"] >= 0.1)]
    res_s, n_s = _ols_cluster(sub_s, "lnD_prior")
    sens_dprior = {"n": n_s}
    for t in ["士人", "家族"]:
        b, s, pv = res_s[t]
        sens_dprior[t] = (round(b, 3), round(pv, 4))

    # ---- 类型×时期 交互检验（仅距县治/距村落两个最有解释价值的指标）----
    # 回应 3.1 历史空间演变：不同主体的区位差异是否随历史时期变化？
    # 参照=官办×唐宋；每期类型差异 = β_类型 + β_类型×时期（delta 法线性组合，聚类稳健 V）。
    def _ols_interact(sub, ycol):
        sub = sub.dropna(subset=[ycol])
        n = len(sub)
        y = sub[ycol].values.astype(float)
        cols = [_np.ones(n)]; names = ["截距"]
        for t in ["士人", "家族"]:
            cols.append((sub["类型"] == t).values.astype(float)); names.append(t)
        for d in ORDER[1:]:
            cols.append((sub["时期"] == d).values.astype(float)); names.append(f"时期_{d}")
        for t in ["士人", "家族"]:
            for d in ORDER[1:]:
                cols.append(((sub["类型"] == t) & (sub["时期"] == d)).values.astype(float))
                names.append(f"{t}×{d}")
        prefs = sorted(sub["对应1820府"].unique())
        for p in prefs[1:]:
            cols.append((sub["对应1820府"] == p).values.astype(float)); names.append(f"府_{p}")
        X = _np.column_stack(cols)
        XtX_i = _np.linalg.pinv(X.T @ X)
        beta = XtX_i @ X.T @ y
        u = y - X @ beta
        meat = _np.zeros((X.shape[1], X.shape[1]))
        for g in sub["现代县"].unique():
            m = (sub["现代县"] == g).values
            s = X[m].T @ u[m]
            meat += _np.outer(s, s)
        G = sub["现代县"].nunique()
        V = XtX_i @ meat @ XtX_i
        V *= (G / (G - 1)) * ((n - 1) / (n - X.shape[1]))
        return beta, V, names, n

    inter_rows = []
    for ycol, ylab in [("ln距县治", "Dist. county seat"), ("ln距村落", "Dist. village")]:
        beta, V, names, n_i = _ols_interact(md, ycol)
        for t in ["士人", "家族"]:
            j_t = names.index(t)
            for d in ORDER:
                if d == "唐宋":
                    b = beta[j_t]
                    s = _np.sqrt(max(V[j_t, j_t], 0.0))
                else:
                    j_i = names.index(f"{t}×{d}")
                    b = beta[j_t] + beta[j_i]
                    s = _np.sqrt(max(V[j_t, j_t] + V[j_i, j_i]
                                     + 2 * V[j_t, j_i], 0.0))
                pv = 2 * (1 - _st.norm.cdf(abs(b / s))) if s > 0 else _np.nan
                inter_rows.append({"指标": ylab, "时期": d, "类型(vs 官办)": t,
                                   "β": round(b, 3), "SE": round(s, 3),
                                   "p": round(pv, 4),
                                   "差异%": round((_np.exp(b) - 1) * 100, 1),
                                   "95%CI": f"[{b - 1.96 * s:.3f}, {b + 1.96 * s:.3f}]",
                                   "n": n_i})
    t_inter = _pd.DataFrame(inter_rows)
    return t_coef, t_med, int(len(md)), OUTS, sens_dprior, t_inter

def _founder_siting_ax(ax, t_coef, OUTS):
    import numpy as _np
    NS_C = "#909090"
    TCOL = {"士人": "#08589f", "家族": "#6baed6"}
    ylabels = [lab for _, lab, _ in OUTS]
    ypos = _np.arange(len(OUTS))[::-1] * 1.0
    off = {"士人": 0.14, "家族": -0.14}
    for t in ["士人", "家族"]:
        for yi, (ycol, ylab, _) in zip(ypos, OUTS):
            r = t_coef[(t_coef["指标"] == ylab)
                       & (t_coef["类型(vs 官办)"] == t)].iloc[0]
            b = r["β"]; lo, hi = (float(x) for x in r["95%CI"].strip("[]").split(","))
            pv = r["p"]
            col = TCOL[t] if pv < 0.05 else NS_C
            ax.plot([lo, hi], [yi + off[t]] * 2, color=col, lw=1.6, zorder=2)
            ax.plot(b, yi + off[t], "o", color=col, ms=5.5, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.6)
    ax.axvline(0, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(ypos); ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_xlabel("Regression coefficient (β)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", color="#e8e8e8", lw=0.5, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for t in ["士人", "家族"]:
        ax.plot([], [], "o-", color=TCOL[t], ms=5.5, lw=1.6,
                label="Scholar-gentry-led" if t == "士人" else "Lineage-led")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.text(0.995, 0.02, "Ref = Official-led; grey = n.s.",
            transform=ax.transAxes, fontsize=5.5, ha="right", va="bottom",
            color="#555555")

def founder_siting():
    plt = _mpl_rc()
    t_coef, t_med, _n_model, OUTS, sens, t_inter = _founder_siting_fit()
    rc = {"font.family": "sans-serif",
          "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
          "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(183 / 25.4, 100 / 25.4))
        fig.subplots_adjust(left=0.225, right=0.985, top=0.90, bottom=0.16)
        _founder_siting_ax(ax, t_coef, OUTS)

    _tz = t_med.set_index("类型")["同址记录占比"].to_dict()
    _tz_txt = "、".join(f"{k} {v:.0%}" for k, v in _tz.items() if v == v)
    note = (f"探索性机制检验（3.2.2 第三步）：OLS＋时期FE＋1820府FE，现代县聚类稳健SE；"
            f"因变量为 ln 变换区位指标，图中直接展示 β，百分比差异=(e^β−1)×100 "
            f"见系数表「差异%」列（对数系数不等于百分比变化，正文解释）；"
            f"参照＝官方主导（Official-led）；模型样本={_n_model}（官方主导/士绅主导/家族主导），"
            f"D_prior 仅元明清（唐宋无前期网络）；"
            f"民间 56 条仅描述性中位数不进模型，寺院 2 条剔除；"
            f"原官民合办 7 条已按主导创建方改判（官办4/士人2/家族1），不单列共同创建类型；"
            f"「同址记录占比」=D_prior<0.1km 记录占该类有前期网络记录的份额（同址重建/改名所致，"
            f"{_tz_txt}）；"
            f"剔除同址记录后 D_prior 稳健性（n={sens['n']}）："
            f"士人 β={sens['士人'][0]}（p={sens['士人'][1]}）、"
            f"家族 β={sens['家族'][0]}（p={sens['家族'][1]}）——"
            f"网络距离差异不宜解释为不同主体对既有教育网络的依赖程度；"
            f"结果仅代表可识别样本（识别率约 69%，773/1124），且识别偏倚与类型相关——"
            f"属关联证据而非机制验证；时期×府严格分层样本不足（140 格仅 38 格≥5），"
            f"故以固定效应等效控制。"
            f"类型×时期交互检验（仅距县治/距村落，表 3）：回应 3.1 历史空间演变——"
            f"不同时期各类型相对官办的区位差异是否变化；参照=官办×唐宋，"
            f"每期差异经 delta 法线性组合（聚类稳健 V）合成；"
            f"最小单元格=元×家族 12 条，交互项估计精度有限，CI 较宽属预期。")
    return fig, {"fs_coef": t_coef, "fs_median": t_med, "fs_interact": t_inter,
                 "fs_note": note}

def fig_chain_322(seed=42):
    import math as _m
    import numpy as _np
    from scipy import stats as _st
    plt = _mpl_rc()

    pan = _mech_panel323()
    EXTRA = ["ln1p存量", "ln1p进士同期"]

    def build_Xx(p, extra):
        cols = [_np.ones(len(p))]; names = ["截距"]
        for d in ["唐宋", "明", "清"]:
            cols.append((p["时期"] == d).values.astype(float)); names.append(f"时期_{d}")
        cols.append(p["ln_面积_km2"].values); names.append("ln面积")
        for c in _GEO5:
            cols.append(p[c].values); names.append(c)
        for c in extra:
            cols.append(p[c].values.astype(float)); names.append(c)
        return _np.column_stack(cols), names

    # ---- A：文化全模型（＝模块② M2）系数 ----
    fit, cse, _ = _nb2_suite(pan)
    Xf, names = build_Xx(pan, EXTRA)
    M = fit(Xf, None, "")
    M["se"], M["V"] = cse(M, Xf, None)

    SHOW = ["ln1p存量", "ln1p进士同期", "ln面积"] + _GEO5
    LAB = {"ln1p存量": "Prior academy stock",
           "ln1p进士同期": "Jinshi",
           "ln面积": "County area",
           "坡度均值_度": "Slope",
           "ln_距1820河流均值_km": "Distance to rivers",
           "ln_距驿路均值_km": "Distance to courier routes",
           "ln_距古道均值_km": "Distance to historical trails",
           "ln_距1820府治均值_km": "Distance to prefectural seats"}
    CULT = {"ln1p存量", "ln1p进士同期"}
    A_rows = []
    for nm in SHOW:
        i = names.index(nm)
        b, s = M["th"][i], M["se"][i]
        pv = 2 * (1 - _st.norm.cdf(abs(b / s))) if s > 0 else _np.nan
        A_rows.append((nm, _m.exp(b), _m.exp(b - 1.96 * s), _m.exp(b + 1.96 * s), pv))

    # ---- B：三模型县分组 5 折 CV（与模块④ D4 同设定同种子）----
    rng = _np.random.default_rng(seed)
    counties = sorted(pan["现代县"].unique())
    folds = _np.array_split(rng.permutation(counties), 5)
    B_rows = []
    for lab, extra in [("Geographic\nbaseline", []), ("Prior\nstock", ["ln1p存量"]),
                       ("Stock\n& Jinshi", EXTRA)]:
        y_true, y_hat, rho_folds = [], [], []
        for f in folds:
            te_m = pan["现代县"].isin(f)
            tr = pan[~te_m].reset_index(drop=True)
            te = pan[te_m]
            ffit, _, _ = _nb2_suite(tr)
            Xtr, _ = build_Xx(tr, extra)
            Mv = ffit(Xtr, None, "")
            Xte, _ = build_Xx(te, extra)
            mu = _np.exp(_np.clip(Xte @ Mv["th"][:-1], -20, 20))
            y_true.extend(te["y"].values); y_hat.extend(mu)
            rho_folds.append(float(_st.spearmanr(te["y"].values, mu).statistic))
        y_true = _np.array(y_true, float); y_hat = _np.array(y_hat)
        B_rows.append((lab, float(_st.spearmanr(y_true, y_hat).statistic),
                       float(_np.abs(y_true - y_hat).mean()),
                       min(rho_folds), max(rho_folds)))

    # ---- C：分期 既有/无积累 县域新增比例 ----
    PERS = ["唐宋", "元", "明", "清"]
    P_EN = {"唐宋": "Tang–Song", "元": "Yuan", "明": "Ming", "清": "Qing"}
    C_rows = {True: [], False: []}
    for d in PERS:
        t = pan[pan["时期"] == d]
        for pool in [True, False]:
            tt = t[t["前代存量"] > 0] if pool else t[t["前代存量"] == 0]
            C_rows[pool].append(None if len(tt) == 0
                                else (float((tt["y"] > 0).mean()), len(tt)))

    # ---------- 绘图（平台视觉语言：与 R1/R2/R322②/R323⑤ 一致——
    #             (a) 加粗面板题、显著红蓝/不显著灰、值标签随 CI、
    #             双轴柱线组合、浅色 CV 波动带、朝代年份标注）----------
    CUL_C, GEO_C = "#E76F51", "#2171b5"
    NS_C = "#909090"
    rc = {"font.family": "sans-serif",
          "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
          "pdf.fonttype": 42, "ps.fonttype": 42,
          "axes.linewidth": 0.8, "xtick.direction": "out",
          "ytick.direction": "out", "xtick.major.size": 3,
          "ytick.major.size": 3, "xtick.major.width": 0.8,
          "ytick.major.width": 0.8}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(183 / 25.4, 140 / 25.4))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08],
                              width_ratios=[1.3, 1.0],
                              hspace=0.45, wspace=0.28,
                              left=0.232, right=0.975, top=0.93, bottom=0.09)

        # a：IRR 森林图（平台②口径：显著＝红/蓝，不显著＝灰，值标签随 CI 右端）
        axA = fig.add_subplot(gs[0, 0])
        y = _np.arange(len(A_rows))[::-1]
        for yi, (nm, irr, lo, hi, pv) in zip(y, A_rows):
            star = ("***" if pv < 0.001 else "**" if pv < 0.01
                    else "*" if pv < 0.05 else "")
            col = (NS_C if pv >= 0.05
                   else (CUL_C if nm in CULT else GEO_C))
            axA.plot([lo, hi], [yi, yi], color=col, lw=1.8, zorder=2)
            axA.plot(irr, yi, "o", color=col, ms=6.5, zorder=3,
                     markeredgecolor="white", markeredgewidth=0.7)
            axA.text(hi * 1.08, yi, f"{irr:.2f}{star}", fontsize=7.5,
                     va="center", ha="left",
                     color="#222222" if pv < 0.05 else "#666666")
        axA.axvline(1.0, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=1)
        axA.set_xscale("log")
        hi_max = max(hi for _, _, _, hi, _ in A_rows)
        axA.set_xlim(min(lo for _, _, lo, _, _ in A_rows) * 0.8, hi_max * 2.1)
        from matplotlib.ticker import FuncFormatter as _FF, FixedLocator as _FL
        axA.xaxis.set_major_locator(_FL([0.5, 0.75, 1.0, 1.5, 2.0, 3.0]))
        axA.xaxis.set_major_formatter(_FF(lambda v, _: f"{v:g}"))
        axA.xaxis.set_minor_locator(_FL([]))
        axA.set_ylim(-0.7, len(A_rows) - 0.3)
        axA.set_yticks(y)
        axA.set_yticklabels([LAB[nm] for nm, *_ in A_rows], fontsize=8)
        axA.set_xlabel("Incidence rate ratio (log scale)", fontsize=8)
        axA.tick_params(axis="x", labelsize=7.5)
        axA.grid(axis="x", color="#e8e8e8", lw=0.5, zorder=0)
        for sp in ("top", "right"):
            axA.spines[sp].set_visible(False)
        axA.set_title("(a)", fontsize=9, fontweight="bold", loc="left", pad=8)

        # b：三模型样本外预测（均值线＋逐折 min–max 波动带，平台 R2c 口径）
        axB = fig.add_subplot(gs[0, 1])
        xs = list(range(len(B_rows)))
        rho = [r[1] for r in B_rows]
        lo_f = [r[3] for r in B_rows]
        hi_f = [r[4] for r in B_rows]
        axB.fill_between(xs, lo_f, hi_f, color="#c6dbef", alpha=0.6, zorder=1)
        axB.plot(xs, rho, "-", color=GEO_C, lw=1.6, zorder=2)
        axB.plot(xs, rho, "o", color=GEO_C, ms=7, zorder=3,
                 markeredgecolor="white", markeredgewidth=0.8)
        span = max(hi_f) - min(lo_f)
        off = max(span * 0.10, 0.006)
        for x, (lab, r, mae, lf, hf) in enumerate(B_rows):
            axB.text(x, hf + off, f"{r:.3f}", ha="center", va="bottom",
                     fontsize=8, color="#1a1a1a", fontweight="bold")
            axB.text(x, lf - off, f"MAE {mae:.2f}", ha="center", va="top",
                     fontsize=6.5, color="#737373")
        axB.set_xticks(xs)
        axB.set_xticklabels([r[0] for r in B_rows], fontsize=7.5)
        axB.set_xlim(-0.45, len(B_rows) - 0.55)
        axB.set_ylim(min(lo_f) - 3.0 * off, max(hi_f) + 3.4 * off)
        axB.set_ylabel("Out-of-sample Spearman ρ", fontsize=8)
        axB.tick_params(axis="y", labelsize=7.5)
        axB.grid(axis="y", color="#e8e8e8", lw=0.5, zorder=0)
        for sp in ("top", "right"):
            axB.spines[sp].set_visible(False)
        axB.set_title("(b)", fontsize=9, fontweight="bold", loc="left", pad=8)

        # c：双轴柱线组合（平台 R1 口径）：堆叠柱＝新增书院数量及来源构成（左轴，
        #    段内白字计数＋柱顶总数）；折线＝县域新增比例＋Wilson 95% CI（右轴）
        def _wilson(p, n, z=1.959964):
            d = 1 + z * z / n
            ctr = (p + z * z / (2 * n)) / d
            half = z * _np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
            return ctr - half, ctr + half

        vol = {True: [], False: []}
        for d in PERS:
            t = pan[pan["时期"] == d]
            for pool in [True, False]:
                tt = t[t["前代存量"] > 0] if pool else t[t["前代存量"] == 0]
                vol[pool].append(int(tt["y"].sum()))
        tot = [a + b for a, b in zip(vol[True], vol[False])]
        P_EN2 = {"唐宋": "Tang–Song\n(618–1279)", "元": "Yuan\n(1271–1368)",
                 "明": "Ming\n(1368–1644)", "清": "Qing\n(1644–1912)"}

        axC = fig.add_subplot(gs[1, :])
        xs4 = _np.arange(len(PERS))
        wbar = 0.36
        axC.bar(xs4 - wbar / 2 - 0.02, vol[True], width=wbar, color=CUL_C,
                alpha=0.92, zorder=2,
                label="Count — prior-stock counties")
        axC.bar(xs4 + wbar / 2 + 0.02, vol[False], width=wbar, color=GEO_C,
                alpha=0.92, zorder=2,
                label="Count — first-time counties")
        for xi, (vp, vf) in enumerate(zip(vol[True], vol[False])):
            for xoff, vv in [(-wbar / 2 - 0.02, vp), (wbar / 2 + 0.02, vf)]:
                if vv >= 18:
                    axC.text(xi + xoff, vv / 2, str(vv), ha="center",
                             va="center", fontsize=7.5, color="white",
                             fontweight="bold", zorder=3)
                elif vv > 0:
                    axC.text(xi + xoff, vv + max(tot) * 0.02, str(vv),
                             ha="center", va="bottom", fontsize=7.5,
                             color="#555555", zorder=3)
                else:
                    axC.text(xi + xoff, max(tot) * 0.02, "0", ha="center",
                             va="bottom", fontsize=7.5, color="#969696",
                             zorder=3)
        axC.set_ylim(0, max(tot) * 1.26)
        axC.set_ylabel("New academies (count)", fontsize=8)
        axC.tick_params(axis="y", labelsize=7.5)
        axC.set_xticks(xs4)
        axC.set_xticklabels([P_EN2[d] for d in PERS], fontsize=7.5)
        axC.set_xlim(-0.6, len(PERS) - 0.4)
        axC.grid(axis="y", color="#e8e8e8", lw=0.5, zorder=0)
        axC.spines["top"].set_visible(False)

        axC2 = axC.twinx()
        for pool, lab, col in [(True, "Share of counties with new founding — prior-stock",
                                CUL_C),
                               (False, "Share of counties with new founding — first-time",
                                GEO_C)]:
            pts = [(i, v[0], v[1]) for i, v in enumerate(C_rows[pool])
                   if v is not None]
            xx = [p[0] for p in pts]
            yy = [p[1] for p in pts]
            lo = [_wilson(r, n)[0] for _, r, n in pts]
            hi = [_wilson(r, n)[1] for _, r, n in pts]
            axC2.errorbar(xx, yy, yerr=[_np.array(yy) - _np.array(lo),
                                        _np.array(hi) - _np.array(yy)],
                          fmt="none", ecolor=col, elinewidth=0.9,
                          capsize=2.2, capthick=0.9, alpha=0.55, zorder=4)
            axC2.plot(xx, yy, "--" if pool else "-", color=col, lw=1.6,
                      zorder=4)
            axC2.plot(xx, yy, "o", color=col, ms=6.5, zorder=5,
                      markeredgecolor="white", markeredgewidth=0.8, label=lab)
            for i, rate, n in pts:
                axC2.text(i + 0.27, rate + 0.03, f"{rate:.2f}", ha="left",
                          va="bottom", fontsize=7.5, color=col,
                          fontweight="bold", zorder=6,
                          bbox=dict(facecolor="white", edgecolor="none",
                                    pad=1.6, alpha=1.0))
                axC2.text(i + 0.27, rate - 0.045, f"n = {n}", ha="left",
                          va="top", fontsize=6.5, color="#969696", zorder=6,
                          bbox=dict(facecolor="white", edgecolor="none",
                                    pad=1.2, alpha=1.0))
        axC2.set_ylim(0, 1.18)
        axC2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axC2.tick_params(axis="y", labelsize=7.5)
        axC2.spines["top"].set_visible(False)
        axC2.grid(False)

        h1, l1 = axC.get_legend_handles_labels()
        h2, l2 = axC2.get_legend_handles_labels()
        axC.legend(h2 + h1, l2 + l1, fontsize=7, loc="upper left",
                   bbox_to_anchor=(0.015, 1.03), ncol=2, frameon=False,
                   handlelength=1.6, borderaxespad=0.0, labelspacing=0.5,
                   columnspacing=1.4)
        axC.set_title("(c)", fontsize=9, fontweight="bold", loc="left", pad=8)
    return fig

def fig_chain_322_sup():
    import numpy as _np
    from scipy import stats as _st
    plt = _mpl_rc()

    pan = _mech_panel323()

    # ---- a 数据：Mundlak 组内/县际分解（与模块④ M 口径一致，县聚类稳健 SE）----
    # 参数化为「原值＋县均值」：coef(原值)=组内效应 β_w，coef(县均值)=β_b−β_w。
    # 县际效应 β_b = β_w + (β_b−β_w)，SE 由聚类稳健协方差矩阵 V 的线性组合（delta 法）给出；
    # 图中直接展示 β_w 与 β_b 两个可解释系数，差值检验（β_b−β_w）以图内标注呈现。
    pan_m = pan.copy()
    pan_m["存量_县均"] = pan_m.groupby("现代县")["ln1p存量"].transform("mean")
    pan_m["进士_县均"] = pan_m.groupby("现代县")["ln1p进士同期"].transform("mean")
    fitm, csem, _ = _nb2_suite(pan_m)
    colm = [_np.ones(len(pan_m))]; namem = ["截距"]
    for d in ["唐宋", "明", "清"]:
        colm.append((pan_m["时期"] == d).values.astype(float)); namem.append(f"时期_{d}")
    colm.append(pan_m["ln_面积_km2"].values); namem.append("ln面积")
    for c in _GEO5:
        colm.append(pan_m[c].values); namem.append(c)
    for c in ["ln1p存量", "存量_县均", "ln1p进士同期", "进士_县均"]:
        colm.append(pan_m[c].values.astype(float)); namem.append(c)
    Xm = _np.column_stack(colm)
    Mm = fitm(Xm, None, "")
    Mm["se"], Mm["V"] = csem(Mm, Xm, None)
    Vm = _np.asarray(Mm["V"])

    def _star(pv):
        return ("***" if pv < 0.001 else "**" if pv < 0.01
                else "*" if pv < 0.05 else " n.s.")

    D_rows, D_diff = [], {}
    for nm_w, nm_m, pair in [("ln1p存量", "存量_县均", "Stock"),
                             ("ln1p进士同期", "进士_县均", "Jinshi")]:
        iw, im = namem.index(nm_w), namem.index(nm_m)
        bw, sw = Mm["th"][iw], Mm["se"][iw]                    # 组内效应
        bb = bw + Mm["th"][im]                                # 县际效应 = β_w + (β_b−β_w)
        sb = _np.sqrt(max(Vm[iw, iw] + Vm[im, im] + 2 * Vm[iw, im], 0.0))
        bd, sd = Mm["th"][im], Mm["se"][im]                   # 差值 β_b−β_w
        for lab, b, s in [(f"{pair} · within", bw, sw),
                          (f"{pair} · between", bb, sb)]:
            pv = 2 * (1 - _st.norm.cdf(abs(b / s))) if s > 0 else _np.nan
            D_rows.append((lab, b, b - 1.96 * s, b + 1.96 * s, pv))
        pvd = 2 * (1 - _st.norm.cdf(abs(bd / sd))) if sd > 0 else _np.nan
        D_diff[pair] = (bd, pvd)

    # ---- b/c 数据：创建者构成（⑦b 同口径同函数）；d 数据：⑦c 选址系数 ----
    FD = _founder_heat_data()
    FS_COEF, _, _, FS_OUTS, _, _ = _founder_siting_fit()

    SIG_C, NS_C = "#2171b5", "#909090"
    rc = {"font.family": "sans-serif",
          "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
          "pdf.fonttype": 42, "ps.fonttype": 42,
          "axes.linewidth": 0.8, "xtick.direction": "out",
          "ytick.direction": "out", "xtick.major.size": 3,
          "ytick.major.size": 3, "xtick.major.width": 0.8,
          "ytick.major.width": 0.8}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(183 / 25.4, 250 / 25.4))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.45, 1.0],
                              width_ratios=[1.0, 1.15],
                              hspace=0.48, wspace=0.30,
                              left=0.175, right=0.925, top=0.92, bottom=0.075)

        # a：Mundlak 组内/县际分解森林图（直接展示 β_within 与 β_between，差值检验图内标注）
        axD = fig.add_subplot(gs[0, 0])
        yd = _np.arange(len(D_rows))[::-1]
        for yi, (lab, b, lo, hi, pv) in zip(yd, D_rows):
            star = ("***" if pv < 0.001 else "**" if pv < 0.01
                    else "*" if pv < 0.05 else "")
            col = NS_C if pv >= 0.05 else SIG_C
            axD.plot([lo, hi], [yi, yi], color=col, lw=1.8, zorder=2)
            axD.plot(b, yi, "o", color=col, ms=6.5, zorder=3,
                     markeredgecolor="white", markeredgewidth=0.7)
            axD.text(hi + 0.08, yi, f"{b:.2f}{star}", fontsize=7.5,
                     va="center", ha="left", zorder=6,
                     color="#222222" if pv < 0.05 else "#666666",
                     bbox=dict(facecolor="white", edgecolor="none",
                               pad=1.2, alpha=1.0))
        axD.axvline(0.0, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=1)
        xlo = min(lo for _, _, lo, _, _ in D_rows)
        xhi = max(hi for _, _, _, hi, _ in D_rows)
        xr = xhi - xlo
        axD.set_xlim(xlo - 0.10 * xr, xhi + 0.38 * xr)
        axD.set_ylim(-0.7, len(D_rows) - 0.15)
        axD.set_yticks(yd)
        axD.set_yticklabels([lab for lab, *_ in D_rows], fontsize=7)
        axD.set_xlabel("β coefficient", fontsize=8)
        axD.tick_params(axis="x", labelsize=7.5)
        axD.grid(axis="x", color="#e8e8e8", lw=0.5, zorder=0)
        for sp in ("top", "right"):
            axD.spines[sp].set_visible(False)
        axD.set_title("(a)", fontsize=9, fontweight="bold", loc="left", pad=8)
        _ann = "; ".join(f"{p}: Δ = {d:.2f}{_star(pv)}"
                         for p, (d, pv) in D_diff.items())
        axD.text(0.97, 0.03, "between − within test:\n" + _ann,
                 transform=axD.transAxes, fontsize=6, ha="right", va="bottom",
                 color="#555555")

        # b：时期×创建主体类型热图
        cmapf, VMINF, VMAXF = _founder_cmap()
        ge = gs[0, 1].subgridspec(1, 2, width_ratios=[1, 0.14], wspace=0.03)
        axe = fig.add_subplot(ge[0])
        _founder_heat_ax(axe, FD["cnt_a"], FD["shr_a"],
                         [FD["DYN_EN"][d] for d in FD["DYN4"]],
                         FD["TYPES"], FD["EN_T"], cmapf, VMINF, VMAXF)
        _founder_nbar_ax(fig.add_subplot(ge[1]), FD["cnt_a"].sum(1).values)
        axe.text(-0.42, 1.13, "(b)", transform=axe.transAxes, fontsize=9,
                 fontweight="bold", va="top", ha="left")

        # c：1820府×创建主体类型热图（通栏，列标签置底）
        gf = gs[1, :].subgridspec(1, 2, width_ratios=[1, 0.07], wspace=0.015)
        axf = fig.add_subplot(gf[0])
        _founder_heat_ax(axf, FD["cnt_b"], FD["shr_b"],
                         [FD["EN_PREF"].get(p, p) for p in FD["order_b"]],
                         FD["TYPES"], FD["EN_T"], cmapf, VMINF, VMAXF,
                         col_pos="bottom")
        _founder_nbar_ax(fig.add_subplot(gf[1]), FD["cnt_b"].sum(1).values)
        axf.text(-0.075, 1.035, "(c)", transform=axf.transAxes, fontsize=9,
                 fontweight="bold", va="top", ha="left")

        # d：创建主体选址特征森林图（⑦c 同口径同模型，通栏）
        axg = fig.add_subplot(gs[2, :])
        _founder_siting_ax(axg, FS_COEF, FS_OUTS)
        axg.set_title("(d)", fontsize=9, fontweight="bold", loc="left", pad=8)

        # 共享细色标（右侧，只跨 b/c 两个热图面板，不压 d）
        fig.canvas.draw()
        _pb, _pc = axe.get_position(), axf.get_position()
        sm = plt.cm.ScalarMappable(cmap=cmapf, norm=plt.Normalize(VMINF, VMAXF))
        cax = fig.add_axes([0.952, _pc.y0, 0.010, _pb.y1 - _pc.y0])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks([0, 30, 60, 90])
        cb.ax.tick_params(labelsize=5.5, length=2, width=0.5)
        cb.set_label("Share of identified records (%)", fontsize=6.5)
        cb.outline.set_linewidth(0.4)
    return fig

# =====================================================================
# =====================================================================

def _fig_pdf_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    return buf.getvalue()

def _fig_png_image(fig, dpi=600):
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    return im

def stack_figures(figs, gap_mm=4.0, pad_mm=2.0):
    # ---- PDF（矢量） ----
    from pypdf import PdfReader, PdfWriter
    from pypdf import Transformation
    # 地图类页面内容流 token 极多（默认上限 200 万），补丁跳过解析预算检查；
    # 仅处理本平台自生成的可信 PDF，无安全风险
    from pypdf.generic import _data_structures as _ds
    _ds.ContentStream._check_limits = staticmethod(
        lambda *, remaining_elements=None, parsing_budget=None, token_decrement=1:
        remaining_elements)
    from pypdf.generic import RectangleObject

    src_pdf = [_fig_pdf_bytes(f) for f in figs]
    readers = [PdfReader(io.BytesIO(b)) for b in src_pdf]
    pages = [r.pages[0] for r in readers]
    sizes = [(float(p.mediabox.width), float(p.mediabox.height)) for p in pages]
    W = max(w for w, _ in sizes)
    gap = gap_mm * MM2PT
    pad = pad_mm * MM2PT
    H = sum(h for _, h in sizes) + gap * (len(sizes) - 1) + 2 * pad

    writer = PdfWriter()
    canvas = writer.add_blank_page(width=W + 2 * pad, height=H)
    y = H - pad                     # PDF 坐标系 y 向上：从顶部开始，第一个图放最上方
    for p, (w, h) in zip(pages, sizes):
        x = pad + (W - w) / 2.0
        y -= h
        t = Transformation().translate(x, y)
        canvas.merge_transformed_page(p, t)
        y -= gap
    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()

    # ---- PNG（600 DPI 位图） ----
    ims = [_fig_png_image(f, dpi=600) for f in figs]
    gap_px = int(round(gap_mm / 25.4 * 600))
    pad_px = int(round(pad_mm / 25.4 * 600))
    Wpx = max(im.width for im in ims) + 2 * pad_px
    Hpx = sum(im.height for im in ims) + gap_px * (len(ims) - 1) + 2 * pad_px
    from PIL import Image
    canvas_im = Image.new("RGB", (Wpx, Hpx), "white")
    y = pad_px
    for im in ims:
        canvas_im.paste(im, (pad_px + (Wpx - 2 * pad_px - im.width) // 2, y))
        y += im.height + gap_px
    buf2 = io.BytesIO()
    canvas_im.save(buf2, format="PNG", dpi=(600, 600))
    png_bytes = buf2.getvalue()

    info = f"总尺寸 ≈ {W / MM2PT:.0f}×{H / MM2PT:.0f} mm（{len(figs)} 块拼合）"
    return png_bytes, pdf_bytes, info

_HS_COLOR = {"Hot 99%": "#a50f15", "Hot 95%": "#de2d26", "Hot 90%": "#fb6a4a",
             "Not significant": "#efefef",
             "Cold 90%": "#6baed6", "Cold 95%": "#3182bd", "Cold 99%": "#08519c"}

_HS_ORDER = [("Hot 99%", "Hot spot (99%)"), ("Hot 95%", "Hot spot (95%)"),
             ("Hot 90%", "Hot spot (90%)"), ("Cold 99%", "Cold spot (99%)"),
             ("Cold 95%", "Cold spot (95%)"), ("Cold 90%", "Cold spot (90%)"),
             ("Not significant", "Not significant")]

def compose_grid_B(L71, grades=("A", "B", "C"), seed=42):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D as _L2D
    from matplotlib.patches import Patch
    from matplotlib.patches import FancyArrowPatch as _FAP
    from matplotlib.legend_handler import HandlerPatch as _HP

    plt = _mpl_rc()
    fig = plt.figure(figsize=(174 / 25.4, 196 / 25.4))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.13],
                          hspace=0.01, wspace=0.06,
                          left=0.015, right=0.985, top=0.995, bottom=0.008)
    axs = [fig.add_subplot(gs[r, c]) for r in range(3) for c in range(3)]

    # (a)–(d) 核密度、(e)–(h) 冷热点、(i) 质心椭圆：全部矢量绘制进网格
    fig_kde_dynasty(grades, lab0=0, axs=axs[0:4])
    _, df_g, df_l = moran_analysis(grades, n_perm=4999, seed=seed,
                                       lab0=4, axs=axs[4:8])
    _, df_sde, df_mig = sde_analysis(grades, panel_letter="i", ax=axs[8])

    # ---- 底部通栏图例：左=冷热点 Gi*，右=SDE ----
    class _HandlerArrow(_HP):
        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            p = _FAP((xdescent, height * 0.5 + ydescent),
                     (xdescent + width, height * 0.5 + ydescent),
                     arrowstyle="-|>,head_length=0.55,head_width=0.15",
                     mutation_scale=4, lw=0.9, color="#1a1a1a",
                     shrinkA=0, shrinkB=0)
            p.set_transform(trans)
            return [p]

    axl = fig.add_subplot(gs[3, :])
    axl.axis("off")
    hs_handles = [Patch(facecolor=_HS_COLOR[c], edgecolor="#909090", lw=0.3,
                        label=lab) for c, lab in _HS_ORDER]
    leg1 = axl.legend(handles=hs_handles, loc="center left",
                      bbox_to_anchor=(0.0, 0.5), fontsize=5.6, frameon=False,
                      ncol=4, labelspacing=0.5, handlelength=1.3,
                      columnspacing=1.0, borderaxespad=0,
                      title="Getis-Ord $G_i^*$", title_fontsize=6.2)
    axl.add_artist(leg1)
    _route_proxy = _FAP((0, 0), (1, 0))
    _route_proxy.set_label("Centroid shift route")
    DYN_ORDER = [("宋及宋以前", "Tang & Song"), ("元", "Yuan"),
                 ("明", "Ming"), ("清", "Qing")]
    sde_handles = [_L2D([], [], color=DYN_HEX[d], lw=1.4, label=en)
                   for d, en in DYN_ORDER]
    sde_handles += [_route_proxy,
                    _L2D([], [], marker="o", ls="", color="#888888", ms=4,
                         markeredgecolor="white", label="Centroid")]
    axl.legend(handles=sde_handles, loc="center right",
               bbox_to_anchor=(1.0, 0.5), fontsize=5.6, frameon=False,
               ncol=3, labelspacing=0.5, handlelength=1.6,
               columnspacing=1.0, borderaxespad=0,
               title="SDE", title_fontsize=6.2,
               handler_map={_FAP: _HandlerArrow()})
    return fig, df_g, df_l, df_sde, df_mig

def save_fig(fig, out_base, dpi=600):
    import io
    b1 = io.BytesIO()
    fig.savefig(b1, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white")
    b2 = io.BytesIO()
    fig.savefig(b2, format="pdf", bbox_inches="tight", facecolor="white")
    if out_base:
        open(out_base + ".png", "wb").write(b1.getvalue())
        open(out_base + ".pdf", "wb").write(b2.getvalue())
    return b1.getvalue(), b2.getvalue()

def jinshi_lag_robustness():
    import math as _m
    import numpy as _np
    from scipy import stats as _st

    def _build(p0, covars, dyn_dummies):
        cols = [_np.ones(len(p0))]; names = ["截距"]
        for d in dyn_dummies:
            cols.append((p0["时期"] == d).values.astype(float)); names.append(f"时期_{d}")
        cols.append(p0["ln_面积_km2"].values); names.append("ln面积")
        for c in covars:
            cols.append(p0[c].values); names.append(c)
        return _np.column_stack(cols), names, None

    rows = []
    for grades, tag in [(("A",), "A"), (("A", "B"), "A+B"), (("A", "B", "C"), "A+B+C")]:
        pan = _mech_panel323(grades)
        specs = [("同期进士·四期(主模型)", "ln1p进士同期", pan, ["唐宋", "明", "清"]),
                 ("同期进士·元明清", "ln1p进士同期", pan[pan["时期"] != "唐宋"], ["明", "清"]),
                 ("滞后进士·元明清", "ln1p进士滞后", pan[pan["时期"] != "唐宋"], ["明", "清"])]
        for lab, jvar, p0, dd in specs:
            p0 = p0.dropna(subset=[jvar]).reset_index(drop=True)
            fit, cse, _ = _nb2_suite(p0)
            Xd, nm, off = _build(p0, _GEO5 + ["ln1p存量", jvar], dd)
            M = fit(Xd, off, "M2")
            M["se"], M["V"] = cse(M, Xd, off)
            rec = {"口径": tag, "设定": lab, "n": len(p0)}
            for term, key in [("ln1p存量", "存量"), (jvar, "进士")]:
                j = nm.index(term)
                b, s = float(M["th"][j]), float(M["se"][j])
                pv = float(2 * (1 - _st.norm.cdf(abs(b / s)))) if s > 0 else 1.0
                rec[f"{key}_beta"] = round(b, 4)
                rec[f"{key}_IRR"] = round(float(_m.exp(b)), 4)
                rec[f"{key}_p"] = round(pv, 4)
            rows.append(rec)
    return _pd.DataFrame(rows)

# =====================================================================
# =====================================================================

def mech_transition_clean_323(grades=("A", "B", "C")):
    import math as _m
    import numpy as _np
    from scipy import optimize as _opt
    from scipy import stats as _st
    plt = _mpl_rc()

    pan = _mech_panel323(grades)
    ord4 = ["唐宋", "元", "明", "清"]
    pv = pan.pivot_table(index="现代县", columns="时期", values="y",
                         aggfunc="sum").reindex(columns=ord4).fillna(0)
    geo = pan.groupby("现代县")[["ln_面积_km2"] + list(_GEO5)].first()
    _lg = _np.vectorize(_m.lgamma)

    def nbfit(X, y):
        def nll(th):
            b, lna = th[:-1], th[-1]
            a = _np.exp(lna); r = 1.0 / a
            mu = _np.exp(_np.clip(X @ b, -20, 20))
            return -(_lg(y + r) - _lg(r) - _lg(y + 1)
                     + r * _np.log(r / (r + mu)) + y * _np.log(mu / (r + mu))).sum()
        res = _opt.minimize(nll, _np.zeros(X.shape[1] + 1), method="BFGS",
                            options={"maxiter": 20000})
        b = res.x[:-1]
        # 完整 Hessian（含交叉项），模型法 SE
        eps = 1e-4; n = len(res.x); H = _np.zeros((n, n)); f0 = res.fun
        for i in range(n):
            ei = _np.zeros(n); ei[i] = eps
            H[i, i] = (nll(res.x + ei) - 2 * f0 + nll(res.x - ei)) / eps ** 2
            for j in range(i + 1, n):
                ej = _np.zeros(n); ej[j] = eps
                H[i, j] = H[j, i] = (nll(res.x + ei + ej) - nll(res.x + ei - ej)
                                     - nll(res.x - ei + ej) + nll(res.x - ei - ej)) / (4 * eps ** 2)
        se = _np.sqrt(_np.maximum(_np.diag(_np.linalg.pinv(H)), 0))[:-1]
        return b, se

    def qbinfit(x, succ, total):
        m = total > 0
        x, y, n = x[m], succ[m].astype(float), total[m].astype(float)
        X = _np.column_stack([_np.ones(len(x)), x])

        def nll(b):
            eta = _np.clip(X @ b, -20, 20); p = 1 / (1 + _np.exp(-eta))
            return -(y * _np.log(p) + (n - y) * _np.log(1 - p)).sum()
        res = _opt.minimize(nll, _np.zeros(2), method="BFGS")
        b = res.x
        p = 1 / (1 + _np.exp(-(X @ b)))
        W = n * p * (1 - p)
        XtWX_inv = _np.linalg.inv(X.T @ (X * W[:, None]))
        phi = max(((y - n * p) ** 2 / _np.maximum(n * p * (1 - p), 1e-9)).sum()
                  / max(len(x) - 2, 1), 1e-9)
        se = _np.sqrt(_np.diag(XtWX_inv) * phi)
        return b, se, int(m.sum())

    # (a) 绝对水平：三转换期
    rows = []
    for lab, prevc, nxt in [("唐宋→元", ["唐宋"], "元"),
                            ("元→明", ["唐宋", "元"], "明"),
                            ("明→清", ["唐宋", "元", "明"], "清")]:
        stock = pv[prevc].sum(1)
        X = _np.column_stack([_np.ones(len(pv)), geo["ln_面积_km2"].values,
                              *[geo[c].values for c in _GEO5],
                              _np.log1p(stock.values)])
        b, se = nbfit(X, pv[nxt].values.astype(float))
        p = 2 * (1 - _st.norm.cdf(abs(b[-1] / se[-1])))
        rows.append({"面板": "(a) 绝对水平", "转换期": lab, "存量口径": "+".join(prevc),
                     "n县": len(pv), "β": round(float(b[-1]), 4),
                     "SE": round(float(se[-1]), 4), "p": round(float(p), 5)})
    # (b) 相对增速：退一期 S_{t-2}，唐宋→元不可识别
    rows.append({"面板": "(b) 相对增速", "转换期": "唐宋→元", "存量口径": "—",
                 "n县": 0, "β": "N/A（无 S_{t-2}，避免回归均值假象）", "SE": "", "p": ""})
    for lab, s2cols, tprev, t in [("元→明", ["唐宋"], "元", "明"),
                                  ("明→清", ["唐宋", "元"], "明", "清")]:
        s2 = pv[s2cols].sum(1).values
        b, se, n = qbinfit(_np.log1p(s2), pv[t].values, (pv[tprev] + pv[t]).values)
        p = 2 * (1 - _st.norm.cdf(abs(b[1] / se[1])))
        rows.append({"面板": "(b) 相对增速", "转换期": lab,
                     "存量口径": "+".join(s2cols) + "（S_{t-2}）", "n县": n,
                     "β": round(float(b[1]), 4), "SE": round(float(se[1]), 4),
                     "p": round(float(p), 5)})
    df_trans = _pd.DataFrame(rows)

    _TLAB = {"唐宋→元": "Tang–Song → Yuan", "元→明": "Yuan → Ming", "明→清": "Ming → Qing"}
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 80 / 25.4))
    specs = [("(a) Level effect", rows[0:3], "(controlled: area + 5 geographic factors)"),
             ("(b) Relative-growth effect", rows[3:6], "(S$_{t-2}$, quasi-binomial share model)")]
    for ax, (ttl, rws, sub) in zip(axes, specs):
        ys = list(range(len(rws)))[::-1]
        labs = []
        for yi, r in zip(ys, rws):
            labs.append(_TLAB[r["转换期"]])
            if isinstance(r["β"], str):
                ax.annotate("n/a (no pre-$t$$_{-1}$ stock)", (0.5, yi), xycoords=("axes fraction", "data"),
                            ha="center", fontsize=7.5, color="#999999")
                continue
            b, s, p = r["β"], r["SE"], r["p"]
            col = "#2166AC" if p < 0.05 else "#999999"
            ax.errorbar(b, yi, xerr=1.96 * s, fmt="o", color=col, ecolor=col,
                        elinewidth=1.4, capsize=3, ms=5)
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            _dy = -13 if yi == ys[0] else 7
            ax.annotate(f"{b:+.3f}{star}", (b, yi), xytext=(0, _dy),
                        textcoords="offset points", ha="center", fontsize=7.5)
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_yticks(ys)
        ax.set_yticklabels(labs, fontsize=8)
        ax.set_title(ttl + "\n" + sub, fontsize=8.5)
        ax.set_xlabel("β (95% CI)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_ylim(-0.6, len(rws) - 0.4)
    fig.suptitle("Clean transition tests: frozen stock → next-period creations (n=71 counties)",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig, df_trans