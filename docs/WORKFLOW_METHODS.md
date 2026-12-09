# 实验 workflows：设计、计算方法与复现说明

本文对应本仓库当前实现，核对日期为 2026-12-01，覆盖 overview、binary、boundary、multilabel、held-out、centroid 和 performance，不包含 NAE。用途是帮助解释实验结果、调整实验设置及整理方法定义；held-out 暂不接入 paper。

本文描述的是**已导出的 embedding 的分析方法**。本仓库不训练 backbone、分类头或 NCA 投影网络；训练超参数、序列划分和 embedding 提取方式应从上游训练记录补充，不能从 route 名称推断完整训练方法。参数表给出当前共享默认值；实际复现实验应使用对应 checkpoint 的配置快照。

相关文档：[分步运行手册](../workflows/README.md)、[逐子图绘制说明](../paper/FIGURE_METHODS.md)、[输入数据说明](../data/README.md)。前者侧重操作，逐子图文档侧重论文选图；本文侧重实验单位、对照设置和计算定义。

## 1. 实验体系与比较对象

| Workflow | 要回答的问题 | 必需输入角色 | 定量分析单位 / 空间 |
| --- | --- | --- | --- |
| overview | 单标签训练序列的 class / family 结构如何组织？ | train | 二维可视化，不计算聚类指标 |
| binary | 目标酶与非目标训练序列在表示空间中如何分布？ | train、non_target_train | 两组联合拟合 PCA 后二维展示 |
| boundary | 目标训练分布与三类探测序列的分离程度如何？ | train、ood、shuffled、idr | 每条探测序列；train-fit PCA 空间 |
| multilabel | 多标签序列是否接近其所属大类质心的重心？ | train、multi | 每条多标签序列；train-fit PCA 空间 |
| held-out | 未见 family 是否保留 parent class 组织，并能否通过校准阈值识别？ | train、test、unseen | 蛋白 query / family 汇总；逐行 L2 原生空间 |
| centroid | 不同 family 之间是否保留更高层级 class 结构？ | train | 全部非空 family 质心；逐行 L2 原生空间 |
| performance | 不同表示在测试集上的 1-NN 分类性能如何？ | 已生成的测试报告 | 上游原始 embedding；本流程仅导入指标 |

CAZy 的 L1 标签是 AA、CBM、CE、GH、GT、PL；Peptidase 的 L1 标签是 A、C、G、M、N、S、T（type）。内部均用 `class_label` 表示。L0 是 target / non-target membership，L2 是 family。Peptidase 的 clan 不属于本流程计算的额外层级。

常用 route：

| Route | 解释 |
| --- | --- |
| `esm2` | 原始 ESM2 表示 |
| `esm2__l0-ft-ce` | L0 cross-entropy 微调表示 |
| `esm2__l1-ft-ce` | L1 cross-entropy 微调表示 |
| `esm2__l2-ft-ce` | L2 cross-entropy 微调表示 |
| `esm2__l2-frozen-nca` | Direct L2 NCA |
| `esm2__l1-ft-ce__l2-frozen-nca` | L1-conditioned L2 NCA |

当前 L0/L1/L2 FT-CE 是不同任务的路线，不应写成依次执行 L0 → L1 → L2 的训练链。NCA 两条路线才明确区分直接使用原始表示与使用 L1 微调表示。其他 backbone 使用完整 route 前缀区分；同名 route 不应被用于不同 embedding 批次而不记录版本。

## 2. 输入、预处理及公平比较

### 2.1 输入角色与标签

| 角色 | 在分析中的含义 |
| --- | --- |
| `train` | 目标系统单标签训练序列；公共 PCA 和 class / family 质心的参考集合 |
| `non_target_train` | 非目标训练序列；仅供 binary 联合 PCA |
| `ood` | 非目标 test 序列；Boundary 中的 non-target 探测组 |
| `shuffled` | 上游提供的打乱序列 embedding |
| `idr` | 上游提供的 intrinsically disordered region embedding |
| `multi` | 多标签目标序列；以 `\|` 分隔 class 标签 |
| `unseen` | 所属 class 已知、family 未出现在训练参考中的序列 |
| `test` | held-out 的独立 known-family calibration / evaluation 来源 |

输入经 [`data.py`](../src/embedding_analysis/data.py) 和 [`prepared.py`](../src/embedding_analysis/prepared.py) 对齐为 `sequence_id`、`class_label`、`family_label`、`dataset_role`。CSV、NPZ、NPY 的解释由配置声明；NPY 通过 `ids_reference` 取得行 ID。相同行数不等于已证明 NPY 行序正确，行序仍依赖上游导出约定。

运行前应检查 ID 唯一性、数值有效性、metadata 对齐和不允许重叠的角色。Held-out 使用独立输入适配器，保留 `unseen` 角色并映射为 `held_out`，还检查 train 与 held-out 的 family 是否重叠。代码检查不能替代上游的序列同源去重、划分泄漏审计或生物学注释核查。

```bash
.venv/bin/python workflows/validate.py --config configs/cazy.json --deep
.venv/bin/python workflows/validate.py --config configs/peptidase.json --deep
```

是否具备某个实验的输入，应以当前配置的 `routes.<route>.datasets` 和实际文件为准；不应假定所有路线都有全部角色。新增模型可复用相同 metadata，但必须保证 embedding ID 与其匹配。

### 2.2 公共 train-fit PCA

overview、boundary 和 multilabel 共用每个系统、每条 route 独立拟合的 Normalizer + PCA pipeline。原始向量 $e_i$ 先逐行 L2 归一化，再在目标 train 上拟合 PCA：

$$
u_i=\frac{e_i}{\|e_i\|_2},\qquad z_i=W^\top(u_i-\bar u_{\mathrm{train}}).
$$

零向量由 sklearn Normalizer 保持为零。默认保留 100 个主成分，`random_state=42`，不 whitening，不对 PCA 输出再次 L2 归一化，保存为 float32。PCA solver 使用 sklearn 默认选择，不能在论文中未经核查就指定为某个固定 solver。

同路线 multi、unseen、ood、shuffled、idr 使用这个已拟合的 pipeline 转换；它们不参与 PCA 拟合。`non_target_train` 不纳入公共 PCA。成分数超过样本数或原始维度所允许的上限时，程序报错而不是自动减小。

```bash
.venv/bin/python workflows/pca.py prepare --config configs/cazy.json --route esm2__l0-ft-ce
```

产物位于 `outputs/<system>/_shared/pca/<route>/`，包括模型、各角色 `ids/values`、对齐 metadata、解释方差和 manifest。各路线的 PCA 基底独立，因此可比较指标，但不能把不同路线同一 PC 坐标值直接解释为共同坐标轴。

**例外一：binary** 在 target train + non-target train 联合数据上拟合独立 PCA。**例外二：performance** 的上游 1-NN 使用原始 embedding，不使用这里的 Normalizer 或 PCA。

**原生空间实验：centroid 和 held-out** 对原始 embedding 逐行 L2 归一化，不经过共享 PCA；各自的质心、距离和统计定义见第 7、8 节。

### 2.3 二维降维的统一设置

实现见 [`reduction.py`](../src/embedding_analysis/reduction.py)。

| 方法 | 当前设置 |
| --- | --- |
| t-SNE | openTSNE；PerplexityBasedNN，perplexity=30；PCA 初始化；先 250 次迭代、exaggeration=12、momentum=0.5，再 500 次、exaggeration=1、momentum=0.8；seed=42，n_jobs=1 |
| UMAP | umap-learn；2 维，n_neighbors=30，min_dist=0.5，metric=euclidean；seed=42，n_jobs=1 |

其余未显式指定的参数使用所安装库的默认值，应在复现时保存版本。不同 workflow 的降维样本集合不同：overview 仅 train，binary 两组 train，boundary 为 train + 三类采样探测序列，multilabel 为 train + multi。Held-out 使用独立的 sklearn t-SNE / MDS 设置，逐 held-out family 拟合局部图，见第 7 节。

这些集合均**联合拟合二维坐标**，不是先固定 train 的二维映射再把 query 投影进去。t-SNE / UMAP 不使用 class / family 标签进行监督拟合；标签用于上色和注释。各 route 独立拟合，旋转、方向、坐标尺度和簇间空隙不能直接跨图定量比较。

Boundary 和 multilabel 的定量空间指标从 PCA 特征计算，centroid 和 held-out 则使用归一化原生特征，均不使用二维图坐标。更换二维算法或调节绘图参数不会改变已保存的空间指标。

## 3. Overview：单标签训练空间

**设计。** 对全部 target train 的 PCA 特征进行 t-SNE 或 UMAP，展示 class 级组织及其内部 family 结构。没有额外抽样，也没有监督投影。

同一套坐标生成两个视图：`<method>_classes` 按 class 上色并标注 class；`<method>_class_label_family` 仍按 class 上色，但标注选中的 family。后者不表示每个 family 使用不同颜色。

Family 注释规则是在每个 class 内，按 family 序列数降序排序，取 family 种类数的前 15%，向上取整且至少一个。这个阈值控制注释密度，不会删除未标注 family 的点，也不是只保留 15% 序列。文字默认置于相应组二维坐标的分量中位数处。

```bash
bash workflows/overview.sh configs/cazy.json esm2__l1-ft-ce pca
bash workflows/overview.sh configs/cazy.json esm2__l1-ft-ce tsne
bash workflows/overview.sh configs/cazy.json esm2__l1-ft-ce visualization-tsne
```

要使用 UMAP，将后两步改为 `umap` 和 `visualization-umap`。`coordinates.csv` 和 `annotated_families.json` 分别保存坐标和实际标注列表。默认图例显示 class 序列数。

**可支持的结论。** 该图展示训练表示的局部组织；它本身不能证明测试集泛化、簇间真实距离或分类准确率。核心代码：[compute.py](../src/embedding_analysis/experiments/overview/compute.py)、[plotting.py](../src/embedding_analysis/experiments/overview/plotting.py)。

## 4. Binary：目标与非目标训练分布

**设计。** 将 target train 与 non-target train 全量合并，逐行归一化，在联合集合上拟合 PCA100，再联合 t-SNE / UMAP。两组 ID 不允许重叠。

这个实验用于 membership 层级的训练分布展示。non-target 来自 train；它与 Boundary 使用的 non-target test 不同。它不输出 silhouette、分类准确率或其他定量指标。

```bash
bash workflows/binary.sh configs/cazy.json esm2__l0-ft-ce pca
bash workflows/binary.sh configs/cazy.json esm2__l0-ft-ce tsne
bash workflows/binary.sh configs/cazy.json esm2__l0-ft-ce visualization-tsne
```

联合 PCA 位于 `binary/artifacts/<route>/pca/`，包含 `joint.npz`、metadata、模型及解释方差。二维 checkpoint 保存 `coordinates.csv`；图中 target 红色、non-target 灰色，图例人数来自输入。

**比较注意。** 与 overview / boundary 比较时，应明确 PCA 拟合集合已经改变，不要把两种图的差异全部归因于监督训练。核心代码：[compute.py](../src/embedding_analysis/experiments/binary/compute.py)。

## 5. Boundary：分布边界与探测组分离

### 5.1 对照设计与确定性采样

train 是全量目标训练集合。探测组分别为 non-target test、shuffled 和 IDR。三组分别与 train 比较，而不是把三个探测组混成一个类别。

对每种探测角色，取**当前配置中所有具有该角色的路线**的 ID 交集，按 `SHA256(seed:role:ID)` 排序，选至多 3,145 个 ID；默认 seed=42。交集不足目标数量时保留实际数量，少于 2 个时报错。train 不下采样。

采样清单在系统 / 版本内共享，保证比较路线使用相同探测序列。添加 route 或切换配置可能改变交集，必须重跑 sample；若保留旧比较，应使用独立 version。这里 balanced 指三类探测组按相同目标数采样，不表示 train 与探测组等量。

### 5.2 逐样本 silhouette

对于探测组 $Q$ 中的样本 $x_i$ 和目标 train 集合 $T$，在公共 PCA 空间计算 Euclidean 距离：

$$
a_i=\frac{1}{|Q|-1}\sum_{j\in Q,j\ne i}\|z_i-z_j\|_2,\qquad
b_i=\frac{1}{|T|}\sum_{j\in T}\|z_i-z_j\|_2,
$$

$$
s_i=\frac{b_i-a_i}{\max(a_i,b_i)}.
$$

分母为零时实现返回零。每种 $Q$ 独立计算，仅保存探测样本的分数；其他两类探测组不参与这一次 silhouette。默认按 512 行分块，进行精确距离求和，不是最近邻近似；分块减少内存占用，不减少距离计算总量。

较高值表示探测样本相对于目标 train 更接近本探测组；负值表示其平均到目标 train 的距离更小。它不是目标识别概率，也不是基于阈值的 OOD 检测 AUROC。

### 5.3 可视化与产物

二维降维使用 train + 同一清单中的三组探测样本。balanced 图用 hexbin 表示 train 密度，叠加探测散点和 KDE 轮廓。90% 轮廓采用探测样本自身 KDE 密度第 10 百分位作阈值；分面图的 80% 轮廓取第 20 百分位。这不是积分概率质量边界或统计置信区间。

```bash
bash workflows/boundary.sh configs/cazy.json esm2__l0-ft-ce pca
bash workflows/boundary.sh configs/cazy.json esm2__l0-ft-ce sample
bash workflows/boundary.sh configs/cazy.json esm2__l0-ft-ce metrics
bash workflows/boundary.sh configs/cazy.json esm2__l0-ft-ce umap
bash workflows/boundary.sh configs/cazy.json esm2__l0-ft-ce visualization-umap
bash workflows/boundary.sh configs/cazy.json esm2__l0-ft-ce metric-plots
```

主要输出：共享 `sampling.json`、`silhouette_samples.csv`、`silhouette_summary.csv`、二维 `coordinates.csv`、balanced / per_ood_panels 空间图和 silhouette 箱线图。箱体为 Q1–Q3，中线为中位数，须为常规 1.5 IQR 范围，保留离群点。默认纵轴 [-0.2, 1] 可能裁掉更低的点，CSV 和统计仍保留全部数值。

核心代码：[sampling.py](../src/embedding_analysis/experiments/boundary/sampling.py)、[metrics.py](../src/embedding_analysis/experiments/boundary/metrics.py)、[plotting.py](../src/embedding_analysis/experiments/boundary/plotting.py)。

## 6. Multilabel：class-level Barycentric Alignment

### 6.1 指标定义

使用单标签 train 计算每个 class 的均值质心 $c_j$。对多标签样本 $x$，将其标签去重并排序，得到 $K$ 个 class。各 class 质心等权构造重心和尺度：

$$
c_j=\frac{1}{n_j}\sum_{i:y_i=j}z_i,\qquad
b=\frac{1}{K}\sum_{j=1}^{K}c_j,\qquad
r=\frac{1}{K}\sum_{j=1}^{K}\|c_j-b\|_2,
$$

$$
\mathrm{BA}(x)=1-\frac{\|z_x-b\|_2}{r}.
$$

所有距离均在 train-fit PCA 空间。class 内序列等权求均值，多个 class 之间也等权，不按各 class 的训练样本数加权。Multi 不参与 PCA 拟合或 class 质心估计。

BA=1 表示位于重心，BA=0 表示距重心等于平均质心半径，负值表示更远。指标上界为 1、没有有限下界，不是概率；接近重心并不自动证明多功能机制。只有一个不同标签、缺少 class 质心或 $r=0$ 时返回 NaN，并记录 `invalid_reason`。不实现 family-level BA。

### 6.2 空间图和分布图

train + 全量 multi 联合降至二维；不同组合视图使用同一套坐标和范围，不为每个组合重新拟合。父 class 用淡色、多标签组合用高亮色、其他点为灰色。边际 KDE 是二维 x / y 坐标各自的密度，不是 BA 分布：默认 Scott 带宽、400 点网格，少于 10 个点或无方差时跳过并记录原因。

BA 图读取 PCA 空间算出的逐样本 BA。单路线只绘制有限分数至少 5 个的组合；跨路线默认筛选规则另行定义：未显式配置组合时，以第一条输入 route 为参考，选择两标签且有效样本数大于 30 的组合，按频数排序。显式组合清单可以覆盖自动选择，因此论文选中的六组不等于 workflow 总共只有六组。

```bash
bash workflows/multilabel.sh configs/cazy.json esm2__l1-ft-ce pca
bash workflows/multilabel.sh configs/cazy.json esm2__l1-ft-ce metrics
bash workflows/multilabel.sh configs/cazy.json esm2__l1-ft-ce umap
bash workflows/multilabel.sh configs/cazy.json esm2__l1-ft-ce visualization-umap
bash workflows/multilabel.sh configs/cazy.json esm2__l1-ft-ce metric-plots
```

输出包含 `ba_samples.csv`（含无效原因）、`ba_summary.csv`、二维坐标、单组合 / 多组合空间图、BA KDE 和单组合直方图。跨路线 summary 保留逐样本表来画 violin；中位数由横线表示，无置信区间。默认纵轴 [-7, 1] 仅裁切显示，不能据此将 BA 小于 -7 的样本删去。

核心代码：[metrics.py](../src/embedding_analysis/experiments/multilabel/metrics.py)、[spatial.py](../src/embedding_analysis/experiments/multilabel/spatial.py)、[summary.py](../src/embedding_analysis/experiments/multilabel/summary.py)。

## 7. Held-out：未见 family 的 family-centroid NAE 与 rejection

此流程替代旧 unseen 的 PCA 聚类质量分析，联合比较 ESM2、Direct NCA 和 L1-conditioned NCA。原始 embedding 按 float32 逐行 L2 归一化，定量分析不做 PCA。完整 train 同时提供 known-family 均值质心和蛋白 kNN 参考；held-out family 不出现在 train 中。

**Family-centroid NAE。** 每条 held-out 蛋白查询全部 known-family 均值质心，由最近 $M$ 个质心中 parent class 一致的个数计算 NAE（0 为随机期望，1 为该 parent 可达的最大值，不截断）。原始比例（parent support）只保留在 `tables/supplement/`。先在每个 held-out family 内平均，再对 family 等权平均；质心不二次归一化，也不预先按 parent class 筛选邻居。三个模型共用配对 family bootstrap，默认 50,000 次，报告逐点 95% 区间。

**Rejection。** 两个 NCA 模型以完整 train 做精确 FAISS 蛋白 kNN，分数是第 $k$ 个邻居的 Euclidean 距离。独立 test 的 known families 内按 seed 与 ID 的 SHA256 排序，前一半向下取整作 calibration，其余作 known evaluation。每个模型、每个 $k$ 单独以 calibration 的蛋白加权 95% `higher` 分位数定阈值；阈值相等时接受。Known acceptance 按蛋白加权，held-out rejection 按 family 等权。默认 2,000 次配对 bootstrap 同时纳入 calibration family 内蛋白重采样与 held-out family 重采样；不使用 held-out 或 evaluation 结果选择阈值。

**NIE。** 同一距离在 calibration 分布中的 mid-rank 分位 $U_k$ 换算为 $2U_k-1$：0 相当于 known 蛋白的中位数，1 表示比全部 calibration 蛋白更远。先 family 内平均再 family 等权；$(\overline{\mathrm{NIE}}+1)/2$ 等于 calibration 对 held-out 的 AUROC，$U_{10}>0.95$ 等价于 95% 工作点的拒识。

**局部图。** 每个 known family 用距均值最近的真实 train 蛋白作代表；按整个 held-out cohort 到这些代表的平均距离选择最近 10 个 known families，保留所选家族的全部 train 和全部 held-out 蛋白，分别拟合 sklearn t-SNE / metric MDS。代表蛋白与质心 NAE 的均值质心定义不同。共享显示范围不改变独立拟合的坐标；图上的接受/拒绝标记来自原生空间的 $k=10$ 分数。

```bash
bash workflows/held-out.sh configs/cazy_held_out.json all
```

Shell 参数为 `CONFIG STEP [VERSION]`，不传单 route。单步依次为 `metrics`、`metric-plots`、`local`、`local-plots`，另有 `gallery`。默认输出 6 张主图、14 张 k/M sensitivity 图和 42 张局部图，共 62 张 PNG；三套图集分别为 `index.html`、`index_sensitivity.html`、`index_local.html`。计算与绘图分离，保留原绘图样式，暂不接入 paper。

完整参数、缓存与输入规则见 [HELD_OUT.md](HELD_OUT.md)，统计公式、分母、配对区间和解释限制见 [HELD_OUT_METHODS.md](HELD_OUT_METHODS.md)。当前比较组仅配置 CAZy 原三模型。核心入口：[workflow.py](../src/embedding_analysis/experiments/held_out/workflow.py)、[pipeline.py](../src/embedding_analysis/experiments/held_out/pipeline.py)、[local.py](../src/embedding_analysis/experiments/held_out/local.py)。

## 8. Centroid：family 间高层级结构

保留 train 中全部非空 family，对原始 embedding 逐序列 L2 归一化后，取各 family 全部序列的均值作为质心。质心不二次归一化，不做 PCA。每个 family 必须对应唯一 class，否则报错。

设保留 $F$ 个 family，质心 $c_f$ 的 class 为 $y_f$，其 Euclidean 最近 $k$ 个其他 family 质心集合为 $\mathcal N_k(f)$：

$$
h_f=\sum_{g\in\mathcal N_k(f)}\mathbf 1[y_g=y_f],\qquad
\mathrm{NAE}_f(k)=\frac{N h_f-kM_f}{N\min(k,M_f)-kM_f},\qquad N=F-1.
$$

$M_f$ 是其余 family 中与 $f$ 同 class 的个数。0 为随机期望，1 为可达最大值，负值不截断；$M_f=0$ 时无定义，排除并计数，不记为 0。报告值为 family 等权平均。

默认 $k=1,3,5,10,15$。自身按样本索引排除，避免重合质心时误删邻居；family 数必须大于最大 $k$，程序不会自动缩小 $k$，也不按 class 大小截断。每个 family 等权，不按其序列数加权。距离并列时按 family 名字典序。

另计算三个方面：质心按 class 分组的 Euclidean silhouette；同 class family 质心对距离的中位数；不同 class 质心对距离的中位数及二者之比。每个无序质心对计一次，分母为零时距离比为 NaN。这里 pairwise 中位数并非各 class 中位数的等权平均。

```bash
bash workflows/centroid.sh configs/cazy.json esm2__l2-frozen-nca all
```

这里 `all` 依次执行 metrics、visualization、metric-plots。Centroid 的 visualization 是归一化原生空间的质心距离热图，不运行 t-SNE / UMAP。`centroids.csv` 保存 family、class、样本数和原生坐标 E1…En；`metrics.csv` 保存 NAE 曲线（`family_centroid_nae`）、同一邻居的原始比例（`same_class_fraction`，仅供核对）、置信区间及其他指标；`centroid_nae_by_family.csv` 保存逐 family 计数与分数，summary 另给出路线间配对差 `paired_effects.csv`。

跨 route 比较应检查 family 集合是否相同；当前算法不自动取 family 交集。NAE 的逐点 95% percentile 区间对 query families 做 50,000 次有放回重采样，seed=42；各 $k$ 共用抽样，不按 class 分层、不重建邻居图、不重复训练，因此不表示训练不确定性。核心代码：[metrics.py](../src/embedding_analysis/experiments/centroid/metrics.py)、[plotting.py](../src/embedding_analysis/experiments/centroid/plotting.py)。

## 9. Performance：测试集 1-NN 报告导入

### 9.1 本流程与上游评估的边界

本 workflow 读取 `data/<system>/performance/reports/*_no_head.md` 和来源记录，解析百分数并画图。它不重新读取 embedding、寻找最近邻、生成预测或计算测试指标。以下评估定义来自仓库保存的[CAZy 报告](../data/cazy/performance/reports/cazy_no_head.md)和[Peptidase 报告](../data/peptidase/performance/reports/peptidase_no_head.md)。

上游以 train 为参考、test 为 query，在各模型导出的原始 embedding 上做精确 Euclidean 1-NN，不额外归一化或 PCA。距离并列时按参考 ID 字典序决定，预测标签为最近训练样本的标签。报告为 no-head 比较，不能把这些值写成分类头预测性能。

### 9.2 指标口径

Accuracy 为正确预测比例。对有 test 支持的类别计算：

$$
\mathrm{F1}_c=\frac{2\mathrm{TP}_c}{2\mathrm{TP}_c+\mathrm{FP}_c+\mathrm{FN}_c},\qquad
\mathrm{MacroF1}=\frac{1}{|C_{\mathrm{test}}|}\sum_{c\in C_{\mathrm{test}}}\mathrm{F1}_c.
$$

报告将未定义 precision / recall / F1 记零。Family 评估仅包含 train 中已出现的已知 family；CAZy 当前 L2 test 排除 CBM15、CBM70 的两条序列。这与 held-out workflow 的未见家族分析是不同评估任务。

L0 以目标酶为 positive，AUROC / AUPRC 使用连续距离分数：

$$
q(x)=\frac{d_{\mathrm{negative}}(x)}{d_{\mathrm{positive}}(x)+d_{\mathrm{negative}}(x)}.
$$

其中各距离是 query 到该类别最近 train 样本的 Euclidean 距离，两者均为零时取 0.5。AUPRC 具体采用 average precision（AP），不是声明使用梯形积分的 PR-AUC；$q$ 不是校准概率。

Family 分箱仅由 train 数量决定：head >100，body 11–100，tail 1–10。分箱 Macro-F1 先在全部 known test 上计算逐类混淆统计，再对该箱有 test 支持的 family 求平均，保留跨箱 false positives；不能先删掉其他箱的预测样本再重算。空箱保留 N/A，不作零分。

### 9.3 执行与输出

```bash
bash workflows/performance.sh configs/cazy.json all
bash workflows/performance.sh configs/peptidase.json all
```

`tables` 解析并校验任务、方法、类别、分箱和样本数，生成 `tables/summary/metrics.csv`，`value` 单位为百分数 0–100。`plots` 读取该快照绘制八张 PNG，legend 保留图内；可通过 `--plots` 选择图名。当前图包括 L0 总体、L1 总体与逐类、L2 总体与 family 分箱、NCA 总体与分箱，以及三层级 Macro-F1 对照。

输入报告已经四舍五入到两位百分数，不能从画图表恢复更高精度或估计标准误。本 workflow 不计算置信区间或显著性检验；新 backbone 需要新的上游报告及显式方法映射，不能仅改图例名称。核心代码：[tables.py](../src/embedding_analysis/experiments/performance/tables.py)、[workflow.py](../src/embedding_analysis/experiments/performance/workflow.py)。

## 10. 跨路线汇总、产物与复现

### 10.1 执行顺序

先检查输入；需要 PCA 的 workflow 再生成 PCA，随后 metrics、tsne、umap 是并列分支。空间绘图依赖二维坐标，指标绘图依赖 metrics。Boundary 另需共享 sample；centroid 不经过 PCA，两个绘图分支都依赖 metrics。Held-out 的 metrics 与 local 可独立计算，local-plots 需要两者完成。Python 单步入口不会自动补跑缺失上游，shell 显式传 `all` 才按顺序执行完整流程。

Boundary、multilabel、centroid 提供独立 summary 入口。先完成选定路线的 metrics，再汇总表格，最后绘图。Held-out 在同一 metrics 步骤内完成多模型比较。例如：

```bash
.venv/bin/python workflows/centroid_summary.py tables --config configs/cazy.json \
  --routes esm2 esm2__l2-frozen-nca esm2__l1-ft-ce__l2-frozen-nca
.venv/bin/python workflows/centroid_summary.py plots --config configs/cazy.json
```

其他两个 summary 使用相应的 `<workflow>_summary.py`。跨路线汇总组合已有结果，不重新拟合 PCA 或补算缺失路线。绘图时应保留 route 清单和顺序，尤其是依赖第一条路线频数筛选的 BA 比较。

### 10.2 默认参数索引

| 项目 | 默认值 | 配置键 |
| --- | --- | --- |
| 随机种子 | 42 | `seed` |
| PCA | 100 维，逐行 L2 归一化 | `preprocessing.n_components`；归一化在共享代码中实现 |
| t-SNE | perplexity 30，250 + 500 次迭代 | `reduction.tsne` |
| UMAP | neighbors 30，min_dist 0.5 | `reduction.umap` |
| Boundary 每探测组样本数 | 至多 3145 | `experiments.boundary.target_size` |
| Boundary 距离块大小 | 512 | `experiments.boundary.chunk_size` |
| 单路线 BA 绘图最小有限样本数 | 5 | `experiments.multilabel.min_combination_size` |
| Held-out 配对主结果 M / k | 10 / 10 | `experiments.held_out.paired_parent_M` / `rejection_k` |
| Held-out calibration 分位数 | 0.95 / higher | `experiments.held_out.calibration_target` / `quantile_method` |
| Centroid 邻居数 | 1,3,5,10,15 | `experiments.centroid.ks` |
| Centroid bootstrap 次数 | 2000 | `experiments.centroid.bootstrap.n_resamples` |

共享设置见 [defaults.json](../configs/defaults.json)，系统覆盖见 [cazy.json](../configs/cazy.json) 和 [peptidase.json](../configs/peptidase.json)。Held-out 使用独立的 [cazy_held_out.json](../configs/cazy_held_out.json) 及[完整参数表](HELD_OUT.md#配置与输入)。配置字段名不是改变算法的保证；例如共享 PCA 实际固定调用 L2 Normalizer。若要换预处理或指标定义，需要检查实现并重新生成所有受影响产物。

### 10.3 输出、缓存和版本

`outputs/<system>/<workflow>/figures/` 放图，`tables/` 放指标表，按 route 运行的实验将坐标、模型相关数据、manifest、采样与日志放在 `artifacts/<route>/<step>/`。跨 route 产物放 `summary`，公共 PCA 放 `_shared/pca`。Held-out 的多模型产物组织见[输出与图集](HELD_OUT.md#输出与图集)。每次完成后更新 RESULTS 和 HTML 索引。

默认步骤在当前目标位置更新；签名一致且产物校验通过时复用缓存，成功更新后清理该步骤的旧产物。要保留另一套参数实验，使用 `--version NAME`（按 route 运行的 shell 第四参数；held-out 的第三参数），输出在 `outputs/<system>/_versions/NAME/`，上游也必须在同一版本内准备。

manifest 保存配置、代码摘要、输入 / 上游依赖和产物校验信息。PCA / sample 原始大文件指纹使用路径、大小、mtime、首尾摘要，不能称为所有输入的完整 SHA256；performance 对报告和来源记录、held-out 对原始输入做完整哈希。不要手改 CSV 后保留旧 manifest 冒充原计算结果。

复现时应保留：Git commit、合并后的配置快照、embedding 导出批次与 ID 映射、metadata、sample / reference family 清单、软件版本、逐样本指标及所有上游 manifest。只有 paper-inputs 交接包通常足够重画论文图，但不足以从原始 embedding 重跑这些实验。

## 11. 可改写为论文 Methods 的英文素材

以下段落描述当前实现，实际使用前应根据最终选用实验删减，并填入数据来源、模型和软件版本。

**Embedding preprocessing and visualization.** For overview, boundary and multilabel analyses, embeddings were normalized to unit L2 norm and projected onto 100 principal components fitted on the target training set for each representation. The fitted transformation was applied to the remaining datasets without refitting. PCA outputs were not whitened or renormalized. Boundary and multilabel quantitative analyses used this PCA space. For these workflows, t-SNE or UMAP was fitted jointly to the datasets included in each analysis. t-SNE used PCA initialization, perplexity 30, and 250 early-exaggeration iterations followed by 500 iterations without exaggeration. UMAP used 30 neighbors, a minimum distance of 0.5, and Euclidean distance. The random seed was fixed to 42. Binary training-set visualizations instead used a separate PCA fitted jointly to target and non-target training embeddings. Centroid and held-out metrics used row-L2-normalized native embeddings without PCA; held-out local visualizations used separately documented t-SNE and MDS settings.

**Boundary analysis.** For each probing group, sequence IDs shared across the configured representations were deterministically ordered using a seeded hash, and up to 3,145 sequences were selected. All target training sequences were retained. Each probing group was evaluated separately against the target training set using Euclidean silhouette scores in PCA space. Within-group distances excluded the focal sequence, and between-group distances were averaged over all target training sequences. Scores were reported only for the probing sequences and were computed using exact blockwise distance reductions.

**Multilabel alignment.** Class centroids were calculated from single-label training sequences in PCA space. For each multilabel sequence, the associated class centroids were averaged with equal weights to obtain a barycenter. The barycentric alignment score was defined as one minus the distance from the sequence to this barycenter divided by the mean distance of the associated class centroids to the barycenter. Undefined scores were retained as missing values with explicit reasons. Multilabel embeddings did not contribute to PCA fitting or class-centroid estimation.

Held-out 的方法定义单独维护于 [HELD_OUT_METHODS.md](HELD_OUT_METHODS.md)，暂不纳入 paper 选图或组稿。

**Family-centroid organization.** Every nonempty training family was represented by the mean of its row-L2-normalized native embeddings, without PCA or centroid renormalization. For each family centroid, the fraction of its k nearest other family centroids belonging to the same class was calculated using Euclidean distance, for fixed k equal to 1, 3, 5, 10, and 15. These fractions were averaged with equal weight across families. Pointwise 95% percentile intervals used 2,000 bootstrap samples of query families, with shared draws across k and the neighbor graph held fixed. Additional summaries included class silhouette in centroid space and the ratio of median between-class to within-class centroid distances.

**Test-set performance.** Test sequences were classified by exact Euclidean one-nearest-neighbor search against training embeddings, without additional normalization or PCA. Performance was evaluated using the metrics and known-family inclusion rules recorded in the upstream evaluation reports. Binary average precision used a continuous score based on distances to the nearest positive and negative training examples. Family frequency bins were defined using training counts, and macro-averaged scores included families with test support. This repository imported the rounded report values for visualization and did not recompute predictions or estimate confidence intervals.

## 12. 写入最终 Methods 前仍需补齐的信息

这些信息不能从当前分析代码完整恢复，应回查上游记录：数据集及注释版本、目标 / 非目标构建规则、同源性划分阈值、各数据角色的来源与去重方法；shuffled 的生成算法与重复数、IDR 的来源；各 backbone 的版本、层选择和 pooling；CE / NCA 的优化器、网络结构、训练超参数、冻结范围及随机重复。

样本量应引用实际参与当前比较的 checkpoint，而不是只引用原始数据总量。尤其需要区分：序列数与 family 数、train 与 test、全量与采样集合、BA 的有效分数数目、held-out 的完整训练参考与局部展示邻域，以及 calibration 与 known evaluation 的数量。可从对应 CSV、sampling 和 manifest 逐项核对。
