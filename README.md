# cultural-landscape-continuity-zhejiang


# Reproduction Package: Cultural–geographical mechanisms of historical cultural landscapes under uncertain evidence — Evidence from traditional academies in Zhejiang, China

本包复现论文的**全部计算生成的图（Fig.3–Fig.10）与统计表（Table 2、Table 3 及正文各模型表）**。所有分析代码逐字提取自作者的分析管线（依赖闭包自动剥离，未做人工改写），数据与论文口径一致。

All computationally generated figures (Figs. 3–10) and statistical tables (Table 2, Table 3 and the in-text model tables) of the paper. Analysis code is extracted verbatim from the authors' pipeline; data follow the paper's calibers.

---

## 1. 运行方法 / Quick start

```bash
# 1) 准备环境（Python ≥ 3.9）
pip install -r requirements.txt

# 2) 解压 DEM 伴随包（Fig.6 / Fig.9 / Fig.10 需要；约 4 GB，单独分发）
#    将 data_dem.zip 解压到本包根目录，使 data/耦合数据/DEM/aster30_products/ 下出现 4 个 .npy

# 3) 一键复现 + 自动校验（全程约 25–60 分钟，Fig.10 与 Table 3 为重模拟，占大头）
cd code
python run_all.py              # 全部
python run_all.py --skip-heavy # 跳过重模拟脚本（约 15 分钟）
```

`run_all.py` 跑完自动与论文基线数字逐项比对（约 40 项：NNI、Ripley 峰值、Moran's I、质心迁移、NB2/Mundlak 系数、三档口径稳健性、Table 3 抽查等），全部 PASS 即复现成功。

也可以单独运行任意脚本，例如 `python fig05_cluster.py`。

## 2. 论文图表与脚本对照 / Figure–script map

| 论文图表 | 脚本 | 核心函数 | 口径 |
|---|---|---|---|
| Fig.3 历史演化三联图 | `fig03_founding_lineage.py` | `fig_combined` | A+B+C (n=1124) |
| Fig.4 空间格局九宫格（KDE＋县域冷热点＋SDE/质心迁移） | `fig04_spatial_pattern.py` | `compose_grid_B`（底层 `fig_kde_dynasty`／`moran_analysis`／`sde_analysis`） | A+B+C |
| Fig.5 集聚程度与多尺度格局（NNI＋Ripley's L） | `fig05_cluster.py` | `nni_analysis`＋`ripley_analysis`（999 次 CSR 包络）＋`stack_figures` | A+B+C |
| Fig.6 地理区位选择三联图 | `fig06_selection.py` | `univariate_analysis`→`dynasty_effect_spatial_robust`→`selection_composite_robust` | A+B（点位级口径） |
| Fig.7 文化证据链 | `fig07_chain.py` | `fig_chain_322` | A+B+C |
| Fig.8 转换期关联与创建主体 | `fig08_mechanism.py` | `fig_chain_322_sup` | A+B+C |
| Fig.9 新增书院邻近关系（条件 Logit） | `fig09_proximity.py` | `fig_main_323` | A+B+C／A+B／A |
| Fig.10 不确定性检验（位置扰动＋口径错分＋随机删除） | `fig10_uncertainty.py` | `conclusion_sim_33`→`robustness_analysis` | 三档 |
| Table 2 全局 Moran's I | 见 `fig04` 产物 `tab04_moran_global.csv` | `moran_analysis`（4999 次置换） | A+B+C，71 县 |
| Table 3 口径敏感性汇总 | `tab05_table3_sensitivity.py` | 上述各函数三档重算 | A／A+B／A+B+C |
| 表（M0–M2 嵌套主模型） | `tab01_nb2_nested.py` | `geo_baseline_322` | A+B+C |
| 表（Mundlak 分解） | `tab02_mundlak.py` | `mech_longterm_323` | A+B+C |
| 表（三档口径 Mundlak 稳健性） | `tab03_mundlak_calibers.py` | 同上模型族 | A／A+B／A+B+C |
| 表（人口控制对照） | `tab04_population_control.py` | 开关关/开各一次 | A+B+C |

**非代码生成的图表**：Fig.1（研究区区位图）、Fig.11（运河分布图）为 ArcGIS 制图；Fig.2（技术路线图）、Fig.12（机制框架图）为手工绘制；Table 1（数据集汇总）为手工整理。这些内容不属于计算复现范围，论文附件中单独提供。

**组件脚本（可选）**：`comp_kde.py`、`comp_moran_gistar.py`、`comp_nni.py`、`comp_ripley.py`、`comp_sde.py` 分别单独生成 Fig.4/Fig.5 的各组件子图，便于检查，不影响主流程。

## 3. 目录结构 / Structure

```
复现包_浙江书院/
├── README.md / requirements.txt
├── code/
│   ├── shuyuan_core.py          核心库（分析管线逐字剥离，78 函数 + 常量）
│   ├── fig03_…fig10_*.py        一图一脚本
│   ├── tab01_…tab05_*.py        配套统计表
│   ├── comp_*.py                组件子图脚本（可选）
│   └── run_all.py               一键运行＋数字校验
├── data/                        目录结构镜像分析管线 数据/，保证代码零改动
│   ├── 书院数据/01_主数据/          名录定位分级（A/B/C/D）、创建主体人工校订
│   └── 耦合数据/
│       ├── 分析总表/                点位因子表、县域因子表（含府人口）、背景池缓存
│       ├── CHGIS/                  历代县治、1820 府治、1820 河流、明代驿路
│       ├── RQ1格局/ 行政边界/ 古道/ 水系/ 传统村落/
│       └── DEM/aster30_products/   （仅 meta.json；4 个 .npy 在伴随包 data_dem.zip）
└── output/                      运行产物（已含一次完整运行的结果供对照）
```

## 4. 数据来源说明 / Data provenance

本包含**作者加工后的衍生数据**；原始第三方数据出处：

| 数据 | 来源 |
|---|---|
| 书院名录与定位分级 | 浙江省地方志、教育志等，作者整理考证（A/B/C/D 分级） |
| 创建主体标注 | 名录文本关键词初分＋人工核查（纪念类、寺院类逐条校订） |
| 历史县治/府治点位、1820 河流、明代驿路 | CHGIS（复旦大学中国历史地理信息系统）|
| 县级人口（府级分朝代） | 曹树基《中国人口史》体系重构 |
| 传统村落 | 住建部等六批中国传统村落名录（701 村，作者地理编码） |
| DEM | ASTER GDEM 30 m（NASA/METI） |
| 古道 | OpenStreetMap 历史道路要素整理 |
| 现代水系 | 公开地理数据 |

坐标系 WGS84；距离在高斯-克吕格米制投影（km）下计算。

## 5. 口径与开关

- **证据口径**：格局类图（Fig.3–5、7–10）用 A+B+C（n=1124）；点位地理变量（Fig.6）用 A+B（C 级仅县级归属，不提取点位变量，与论文方法节一致）。
- **县域单元**：全部县域级分析基于 71 个历史县域单元（县级行政界线整合口径）。
- **人口控制开关**：`shuyuan_core.set_population_control(True/False)`，默认关闭＝论文基线；`tab04` 给出关/开对照（开启后 n=275）。
- **Fig.10 缓存**：首次运行后将模拟结果缓存至 `output/_sim33_cache_71.pkl`，再次运行秒出；删除缓存可完全重跑。

## 6. 引用 / Citation

> Cultural–geographical mechanisms of historical cultural landscapes under uncertain evidence: Evidence from traditional academies in Zhejiang, China（manuscript under review）。

*Questions / 问题反馈：请联系作者。*
