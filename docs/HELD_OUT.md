# Held-out family evaluation

此 workflow 从原始 embedding 和 metadata 计算 family-centroid NAE、独立 test 校准的 rejection、配对 bootstrap、k/M sensitivity，以及局部 t-SNE/MDS。迁移自 `normpca100/held-out/heldout_family_evaluation`，保留原算法、分数持久化精度、排序、随机数顺序和绘图风格。旧 unseen 的 PCA 聚类质量计算、入口和 summary 已删除；`unseen` 输入角色保留，在本实验映射为 `held_out`。不接入 paper。

## 运行

在仓库根目录运行。Python 3.10+，依赖统一列于 `requirements.txt`，包括 FAISS CPU、adjustText、threadpoolctl 和 Pillow。Arial 必须安装；找不到字体时明确报错，不静默换字体。

```bash
.venv/bin/python workflows/validate.py --config configs/cazy_held_out.json
bash workflows/held-out.sh configs/cazy_held_out.json all
```

Shell 参数为 `CONFIG STEP [VERSION]`。这是多模型比较，不传单个 route；模型和路线映射在配置中声明。可以用 `PYTHON=/path/to/python` 指定 shell 入口的解释器。

| Step | 输入 | 产物 |
| --- | --- | --- |
| `metrics` | 原始 train/test/unseen embedding 和标签 | Family-centroid NAE、rejection、NIE、bootstrap、配对表、k/M sensitivity |
| `metric-plots` | 完成的 statistics 结果 | 6 张主结果 + 14 张 sensitivity |
| `local` | 启用 rejection 的模型的原始 train/unseen embedding 和标签 | 全量 train 代表、邻域名单、t-SNE/MDS 坐标和诊断 |
| `local-plots` | 同一版本的 statistics 和 local 结果 | 21 张 t-SNE + 21 张 MDS，接受/拒绝标记与 statistics 一致 |
| `gallery` | 已发布且哈希有效的图片 | 三个互相链接的图集、系统和 workflow RESULTS 索引 |
| `all` | 上述原始输入 | 按 metrics → metric-plots → local → local-plots 执行 |

单步不自动补跑上游。每个成功步骤会刷新图集和索引。局部坐标本身可以先计算；局部绘图需要两个阶段的完整结果。重画不读取原始 embedding，不重新拟合坐标。

```bash
bash workflows/held-out.sh configs/cazy_held_out.json metrics
bash workflows/held-out.sh configs/cazy_held_out.json metric-plots
bash workflows/held-out.sh configs/cazy_held_out.json local
bash workflows/held-out.sh configs/cazy_held_out.json local-plots

# Python 等价入口；版本内所有依赖均独立，不借用默认结果。
.venv/bin/python workflows/held-out.py metrics --config configs/cazy_held_out.json --version trial_v2
```

## 配置与输入

`configs/cazy_held_out.json` 与 `configs/defaults.json` 合并。`experiments.held_out` 管理计算，`plot.held_out` 管理样式。共享 PCA、openTSNE/UMAP 参数不参与 held-out。此配置只包含本实验所需输入，不检查或加载其他 workflow 的 multi/OOD/non-target 数据。

| 模型别名 | Repository route | 原生维度 | 分析 |
| --- | --- | --- | --- |
| `esm2` | `esm2` | 1280 | Centroid NAE、rejection、local |
| `direct_nca` | `esm2__l2-frozen-nca` | 256 | Centroid NAE、rejection、local |
| `l1_conditioned_nca` | `esm2__l1-ft-ce__l2-frozen-nca` | 256 | Centroid NAE、rejection、local |

支持 CAZy 的 `sequence_id,cazy_class,cazy_family` 和 Peptidase 的 `sequence_id,peptidase_class,peptidase_family`。为兼容已有结果，内部表仍沿用 `cazy_class/cazy_family` 列名；Peptidase 中分别表示 catalytic type 和 family，原始字段映射写入审计配置。原始标签按 sequence ID 排序，保留原流程去除 `-new` 后缀的行为；embedding 必须与 metadata 的唯一 ID 集合完全一致。CSV 无表头，首列 ID，其余为向量。保留分块 CSV 读取、float32 行 L2 归一化、零范数/非有限值检查。输入路径遵守仓库 `data/` 软链接允许列表，输出始终限制在项目内。

默认 train 为 92,416 条、416 个 known families；held-out 为 1,744 条、21 个 families。26,409 条独立 test 中，2 条非 known-family 样本排除，其余按 family 内 SHA256(seed TAB sequence ID) 排序，前 floor(n/2) 进入 calibration，共 13,105 条，剩余 13,302 条进入 known evaluation。校准不占用 train。

两个 NCA 模型的 test embedding 位于各自 `data/cazy/embeddings/<route>/cazy_test.embeddings.csv`；test 标签为 `data/cazy/metadata/cazy_test.labels.tsv`。输入来源、源仓库提交和完整 SHA256 见 [held_out_SOURCE.json](../data/cazy/held_out_SOURCE.json)。Metadata 随 Git 保存，每个系统的 9 份 embedding 需在迁移机器时另行提供。2026-12-02 输入来源和 SHA256 见 `data/<system>/held_out_inputs_20261202.json`；本机输入链接经 organized-v2 指向 OOD2/ProRes 的对应数据，允许列表限定到实际输入目录；迁移后可用普通文件替代。CAZy 原有 8 份 embedding 与原迁移记录逐一验证一致。

| 参数 | 默认值 | 定义 |
| --- | --- | --- |
| `seed` | 42 | 配置顶层；split 和 paired bootstrap |
| `normalization` | `row_l2_float32` | 原生空间归一化，无 PCA100 |
| `parent_M` | 1, 3, 5, 10, 15, 20, 50 | 计算网格 |
| `parent_curve_M` | 1, 3, 5, 10, 15 | 三模型质心 NAE 曲线 |
| `sensitivity_M` | 1, 3, 5, 10, 20, 50 | M sensitivity 图 |
| `paired_parent_M` | 10 | 配对主结果 |
| `rejection_ks` | 1, 3, 5, 10, 20, 50 | 每个 k、模型独立校准 |
| `rejection_k` | 10 | 主结果和局部接受/拒绝标记 |
| `calibration_target` / `quantile_method` | 0.95 / higher | 仅用 known calibration；阈值相等时接受 |
| `parent_bootstrap_replicates` | 50000 | 配对 family bootstrap |
| `rejection_bootstrap_replicates` | 2000 | 校准 family 内蛋白重采样，再重采样 held-out families |
| `local.family_count` | 10 | 各模型独立选择最近 known families |
| `local.tsne` | perplexity 30, max_iter 1000, seed 42 | sklearn TSNE、PCA init、auto learning rate |
| `local.mds` | max_iter 500, eps 1e-6, seed 42 | 原生 Euclidean 距离、PCA init、metric MDS、n_init=1 |
| `threads` / `query_batch_size` / `csv_chunk_size` | 4 / 256 / 2048 | 与源流程一致 |

更换输入时应更新 `expected_counts`；显式空字典关闭固定数量约束，其余 ID、标签和泄漏校验仍然执行。Baseline 必须在模型顺序中位于 conditioned 之前，二者均须启用 rejection；其他模型也可启用 rejection。完整统计定义、family weighting、置信区间与距离解释见 [HELD_OUT_METHODS.md](HELD_OUT_METHODS.md)。

## 输出与图集

默认根目录是 `outputs/cazy/held-out/`；指定版本后是 `outputs/cazy/_versions/<version>/held-out/`。同一版本只有一个比较配置，保留不同参数结果时使用不同版本。

```text
held-out/
├── RESULTS.md
├── index.html                     # 11 张主结果
├── index_sensitivity.html          # k/M sensitivity
├── index_local.html                # 每行一个 family，左 MDS、右 t-SNE
├── figures/
│   ├── *.png
│   ├── k_sensitivity/              # rejection
│   ├── k_sensitivity_nie/          # mean NIE
│   ├── m_sensitivity/
│   ├── local_tsne_shared_scale/
│   └── local_mds_shared_scale/
├── tables/                         # 统计表 + 局部选择/诊断表
│   └── supplement/                 # 原始 parent support，仅供核对
└── artifacts/
    ├── <model>/                    # known-family 均值质心
    ├── parent_bootstrap_indices.npz
    ├── scores/<model>/             # 质心 NAE、centroid neighbors、六个 k 的蛋白距离
    ├── local/{tsne,mds}/            # 坐标、诊断、缓存签名
    ├── local/heldout_plot_decisions.csv
    ├── audit/                      # split、配置、输入/代码/环境/结果/图片 manifest
    ├── cache/                      # 归一化数组、字体缓存
    ├── workflow/                   # 每个步骤拥有的文件与 SHA256
    ├── logs/                       # 步骤日志及失败日志
    └── .work/                      # 未完成的临时结果，用于中断后续算
```

11 张主图：

- `centroid_nae_bands`、`acceptance_rejection_{full,zoom}`（另有 PDF、SVG）、`rejection95_errorbars.png`、`nie_mean_errorbars.png`；
- `paired_family_effects.png`、`paired_absolute_values.png`（右侧为 R95）及同名 `_nie` 版（右侧为 mean NIE，家族顺序相同）；
- `arrows_centroid_nae_rejection95`、`arrows_centroid_nae_mean_nie`（另有 PDF、SVG）：每个家族一条从 Direct（空心圆）到 L1-conditioned（箭头）的箭头。

样式中 `parent_label` 是图例和注释里父层级的名称（默认 `Parent class`，Peptidase 配置为 `Parent type`，与 NAE survival 标题 `Parent class/type (held-out → train)` 一致）。`arrow_color` 默认 `class`（按父类着色）；设为 `direction` 时只画 R95 版 `arrows_centroid_nae_rejection95_direction`：ΔNAE > 0 且 ΔR95 ≥ −5 pp 为红，ΔNAE > 0 且 ΔR95 < −5 pp 为蓝，ΔNAE ≤ 0 为浅灰，黑色箭头为家族等权宏平均。该样式不在默认 workflow 中，需另指定输出目录渲染，例如：

```bash
PYTHONPATH=src .venv/bin/python -c "import json; from embedding_analysis.experiments.held_out.arrow_plot import plot_arrows; \
s = json.load(open('configs/cazy_held_out.json'))['plot']['held_out']; s['arrow_color'] = 'direction'; \
plot_arrows('outputs/cazy/held-out', s, destination='outputs/cazy/_versions/arrow_direction')"
```

三组 sensitivity（rejection、NIE、质心 NAE）各有 6 张单参数图和 1 张总览；局部图每种方法 21 张，CAZy 共 74 张 PNG。

NIE 的表：`nie_summary.csv`（均值、区间、两种 AUROC、known acceptance、R95）、`nie_per_family.csv`、`nie_paired_effects.csv`、`nie_per_protein.csv.gz`（held-out 与 known evaluation 逐蛋白的 U 和 NIE）。图例中的 AUROC 比较 known evaluation 与 held-out；NIE 均值对应 calibration 与 held-out 的 AUROC，二者略有差别。保留 Arial、300 dpi、画布尺寸、图内图例、family 顺序和配色。

局部图使用各 known family 距均值最近的真实蛋白作为代表，按整个 held-out cohort 的平均距离选邻域；质心 NAE 使用均值向量，两者不能互换。各模型面板独立拟合，仅统一显示轴范围、刻度和单位长度，不做 Procrustes。实心/空心星形来自原生空间 rejection；t-SNE KDE 是样本密度第 30 百分位等高线，不是 rejection 边界。MDS 保存全体、held-out-involving 和 held-out-reference Stress-1。

## 重跑与校验

每个步骤在临时目录计算，通过结果校验后发布，仅替换本步骤拥有的文件；异常时保留已发布结果，发布异常会回滚。整个 workflow 使用版本内锁，防止两个步骤同时写同一份结果。

失败的 metrics/local 工作目录保留已完成的逐文件缓存，重跑时依据绑定信息和 SHA256 决定是否复用。归一化缓存、精确 kNN 距离、局部坐标均绑定各自输入和相关计算代码；源码移植后的首次运行会重新计算，不冒用原目录的旧签名。只改变主 k、保持 k 网格及输入不变时，可以复用距离及局部坐标；需要重跑 metrics 和相关绘图。修改局部参数仅需重跑 local/local-plots。

绘图读取持久化分析配置与经过哈希校验的结果，当前配置提供绘图样式。修改科学参数后必须显式重跑计算；只执行绘图不会改变已有统计定义。Local 绘图还核对两阶段模型映射、输入哈希和归一化方式，禁止混用不匹配结果。图集只列出 manifest 中仍有效的 PNG，系统索引也使用这些有效产物。

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

迁入的 20 项原始测试覆盖 split、ties、第 k 距离、配对 bootstrap、family weighting、大 M 分母、完整 query cohort 邻域选择、k 切换及绘图检查。另有仓库集成测试覆盖多模型配置、独立步骤、只重画、版本隔离、失败后距离缓存续算和发布回滚。验证不依赖外部原项目；真实数据对照结果保存在本地输出的 `artifacts/audit/migration_validation.json`。

2026-11-26 迁移验收：从本仓库原始输入重新执行了完整统计计算与 84 组局部拟合。13 张主统计表和 12 份逐蛋白/邻居分数表的共有字段与原结果在 $10^{-12}$ 容差内一致；局部家族选择一致，84 组坐标的最大差为 0；62 张 PNG 全部逐像素一致。t-SNE KL 诊断的最大末位差为 $1.1921\times10^{-7}$，其迭代次数、坐标和图片不变，MDS stress 一致。距离缓存按当前源代码保存至第 50 个邻居；原存量分数文件只保留前 10 个邻居 ID，共有列已逐项比对。

仓库 47 项测试全部通过。本机 macOS 验证使用 `TMPDIR=/private/tmp`，避免已有 `test_config` 的 `/var` 与 `/private/var` 别名比较问题；没有修改该测试或公共输入解析规则。源目录及 paper 文件均未修改。

## 三路线与 Peptidase 扩展（2026-12-02）

```bash
bash workflows/held-out.sh configs/cazy_held_out.json all
bash workflows/held-out.sh configs/peptidase_held_out.json all
```

两个配置均启用 ESM2 raw、Direct NCA、L1-conditioned NCA 的 family-centroid NAE、test 校准 rejection、k/M sensitivity 表和 local t-SNE/MDS。每个 family 的局部图为三个模型横向拼接，所有模型的坐标范围一致。配对差值、配对绝对值和 sensitivity 配对图仍比较 Direct 与 L1-conditioned NCA；raw 的全部 sensitivity 数值在对应 CSV 中。旧的 raw 仅 parent-support 配置仍可使用。

Peptidase 使用 157,161 条 train（259 families）、19,549 条独立 test、1,994 条 held-out（10 families）。test 按相同规则分为 9,722 条 calibration、9,827 条 known evaluation；没有非 known-family test。Fig. 6 全套图中 Peptidase 的父层级统一写 `Parent type`；图注写明 Peptidase 的 parent type 即 catalytic type（如 “For peptidases, the parent type is the catalytic type.”）。test 标签由 ProRes 的 `peptidase_protein_test.tsv` 的 classes/families 列导出。输出位于 `outputs/peptidase/held-out/`，局部图每种方法 10 张。CAZy 的 test 与划分保持不变，新增 raw test embedding 不从 shuffled 数据取值。

### Slurm 续算局部图

在仓库根目录提交（日志目录需先存在）：

```bash
mkdir -p outputs/handoff/held-out-slurm
sbatch --job-name=cazy-held-out-local --mem=128G workflows/held-out.slurm cazy
sbatch --job-name=peptidase-held-out-local --mem=64G workflows/held-out.slurm peptidase
```

脚本申请 4 CPU、48 小时，依次执行 local、local-plots、gallery；复用有效坐标缓存，保持完整邻域与原统计参数。已有 metrics 必须完整。完成后校验并打包 `outputs/handoff/<system>_held_out_all_figures.zip`（CAZy 62 张，Peptidase 40 张）。当前输入中最大的局部样本集为 CAZy 39,709、Peptidase 24,189；MDS 内存按样本数平方增长，不能用节点空闲内存代替 Slurm 作业内存配额。
