# Figure 2–5：逐子图绘制说明与 Caption / Methods 写作依据

核对日期：2026-11-15。依据仓库提交 `5037ad5`、当前 `paper/figures/*.json`、实际绘图代码、源 checkpoint 和 `outputs/paper/figureN/*.manifest.json`。这是当前图的实现说明与写作素材，不替代训练实验原始记录。

本文的样本量、曲线终点、性能数值和均值对应本次核查的输出快照；更换输入后需要重新核对。图中的散点位置来自已完成的 workflow，paper renderer 不重新拟合降维。手动示意图仅参与排版，不产生实验数据。

## 导航

- [1. 共用术语与空间](#1-共用术语与空间)
- [2. Figure 2：CAZy 层级分辨率](#2-figure-2cazy-层级分辨率)
- [3. Figure 3：CAZy 边界与多标签](#3-figure-3cazy-边界与多标签)
- [4. Figure 4：Peptidase](#4-figure-4peptidase)
- [5. Figure 5：直接与条件化 NCA](#5-figure-5直接与条件化-nca)
- [6. Methods：实际计算和绘图规则](#6-methods实际计算和绘图规则)
- [7. 英文 Caption 草稿](#7-英文-caption-草稿)
- [8. 修改入口、复现与待确认项](#8-修改入口复现与待确认项)
- [9. 当前数值与来源附录](#9-当前数值与来源附录)

## 1. 共用术语与空间

### 1.1 模型名称

| 图中名称 | route | 本文可确认的含义 |
| --- | --- | --- |
| ESM2 | `esm2` | 原始 ESM2 embedding 基线 |
| Level 0 / L0 | `esm2__l0-ft-ce` | Membership 二分类 CE 微调路线 |
| Level 1 / L1 | `esm2__l1-ft-ce` | CAZy class / peptidase type 分类 CE 微调路线 |
| Level 2 / L2 | `esm2__l2-ft-ce` | Family 分类 CE 微调路线 |
| Direct L2 NCA | `esm2__l2-frozen-nca` | 从原始 ESM2 表征出发的 L2 NCA 路线 |
| L1-conditioned L2 NCA | `esm2__l1-ft-ce__l2-frozen-nca` | 先 L1 CE 微调，再进行 L2 NCA 的路线 |

L0/L1/L2 的 CE 对照是各自从 ESM2 出发的路线，不应写成 ESM2 → L0 → L1 → L2 的连续训练链。后者的串联只适用于明确标注的 L1-conditioned L2 NCA。

`frozen-nca` 的名称及 performance 报告说明可确认 frozen MLP + SGD 路线，但本绘图仓库不提供完整训练实现；冻结哪些层、MLP 结构、损失、优化器参数、训练轮数和 embedding pooling 等仍需引用训练仓库。

CAZy 的 L1 使用 class；peptidase 的对应生物学表述为 catalytic type。底层字段仍叫 `class_label`。图中某些共用指标保留 `Class` 轴标签，caption 中应说明 peptidase 的 class 指 type。没有针对 peptidase clan 的独立数据分析 panel。

### 1.2 四种不能混写的空间

| 用途 | 数据与空间 | 是否在二维图上算指标 |
| --- | --- | --- |
| Binary t-SNE | 目标和 non-target train 联合 L2 normalization → PCA100 → t-SNE | 仅展示，不计算 silhouette |
| Overview / Boundary / Multilabel | 各 route 的目标 train 拟合 L2 normalization + PCA100；其他角色用同一变换 | silhouette、BA 在 PCA100 中计算 |
| Family centroid | 逐序列 L2 归一化的原生空间，无 PCA | family-centroid NAE 在原生空间计算 |
| Test performance | 报告中的原始 embedding、精确 Euclidean 1-NN，无额外 normalization / PCA | 否 |
| NAE | 外部 NAE 结果快照，版本 `nae_v2_attainable_excess`、train、$k=50$ | 本仓库只绘制导入的曲线和均值，不重新找邻居 |

不同 route 分别拟合 PCA 和二维嵌入，图之间没有共同的二维坐标系或配准。可以比较总体组织方式，不能把二维图中左右位置、旋转、簇间绝对距离当成跨模型可直接比较的量。

### 1.3 图例、编号和统计单位

- 散点通常每点一条序列；centroid NAE 的单位是 family centroid，不是序列。
- 彩色 class/type 来自 metadata；family 图仍按 class/type 着色，文字标注 family。
- workflow 产物是分析输入，paper renderer 选择并重绘；`paper/assemble.py` 再组合主图、独立 legend 与手动示意图。
- a/b/c 等 panel 字母由拼版代码添加，独立子图不包含这些字母。
- 除 Figure 5 d/j 的 bootstrap 阴影外，图中没有 CI；没有重复训练误差条或显著性检验。矩阵上的星号表示列最大值，不能写成统计显著性。

## 2. Figure 2：CAZy 层级分辨率

配置：[figure2.json](figures/figure2.json)。绘图对象为 CAZy 系统；L0–L2 使用各自 FT-CE route。

### a：分类层级与目标分辨率示意

手动输入 `outputs/paper/assets/figure2/2ab.pdf` 的左侧部分。说明 Membership → Class → Family 的标签层级及对应微调目标。属于概念示意，不是统计图；框内列举的 family 不代表全部 family。a/b 在原 PDF 中是一个整体，拼版时加两处编号。

### b：Standard / Transitional NAE 示意

同一个 `2ab.pdf` 的右侧部分，说明 standard 邻域关系与跨 class / 跨 family 的关系。候选过滤的直观含义见第 6.6 节。正式 Methods 的精确定义应由当前 NAE 原始实现确认，不能只根据示意图反推公式。

### c：Level 0 binary t-SNE

- route：`esm2__l0-ft-ce`；来源：`cazy/binary/.../tsne/coordinates.csv`。
- 92,416 条 CAZyme train 与 81,972 条 Non-CAZyme train，合计 174,388 点。
- 联合拟合 PCA100，再联合 t-SNE；不是在 target-only PCA 上添加 OOD 点。
- Non-CAZyme 灰色 `#888888`，CAZyme 红色 `#e6194b`。分别在二维坐标的逐轴中位数处标注类别名称。
- 右下角 Level 0；坐标箭头为 t-SNE-x/y，无刻度。legend 计数是此图绘制的序列数。
- Caption 应描述训练集表征的二分类组织，不应称作独立 test 分类结果或 Boundary OOD 评估。

### d：Level 1 class t-SNE

- route：`esm2__l1-ft-ce`；overview 的目标 train，共 92,416 点。
- 按六类着色并标注 class 名：GT 53,109；GH 26,936；CBM 6,738；CE 3,122；PL 1,681；AA 830。
- 使用 target train-only PCA100，再在这些 train 点上拟合 t-SNE。每类名称位于二维逐轴中位数。
- 此 panel 没有 non-target、shuffled、IDR 或 multilabel 样本。

### e：Level 2 family-annotated t-SNE

- route：`esm2__l2-ft-ce`；同一套 92,416 条目标 train。
- 仍使用六种 class 颜色，文字标注 family；不是每个 family 一种颜色。
- 在每个 class 内按 family 样本数降序，标注前 $\lceil0.15F_c\rceil$ 个 family，其中 $F_c$ 是该 class 的 family 种类数；至少一个。
- 15% 指 family 种类数，不是 15% 的序列，也不是仅绘制这些 family。所有序列仍保留。
- 当前标注 65 个 family；CBM5、PL33 分别额外水平偏移 −12、+12 pt，仅用于避让。

### f：三个层级的 test Macro-F1

- 选择 performance 的 `05_macro_f1_comparison`，每个任务只展示 ESM2 1-NN 与对应层级 FT-CE embedding 的 1-NN，共六根柱。
- 横轴 Membership / Class / Family；纵轴 Macro-F1 (%)；标题为 Test set performance。
- 数值分别为 L0 96.80 → 98.99，L1 89.42 → 98.46，L2 66.67 → 91.07。
- L0 test $n=49,830$；L1 $n=26,409$；L2 纳入 $n=26,407$，排除训练集中未知的 CBM15、CBM70 各一条。
- 不展示分类头预测、置信区间或重复训练误差条。详见第 6.5 节。

### g：Standard NAE survival，四空间

- 三个小坐标轴依次为 Membership、Class、Family。
- 每轴比较 ESM2、L0、L1、L2；$k=50$，train cohort。
- 横轴 NAE 阈值 $x$，纵轴满足 $\mathrm{NAE}\ge x$ 的蛋白比例；不是累计 $P(\mathrm{NAE}\le x)$。
- Membership / Class 每条曲线 $n=92,416$；Family $n=92,398$。
- 右侧百分比表示满分比例（$\mathrm{NAE}=1$），不是平均 NAE。

### h：Transitional NAE survival，四空间

- 左轴 Membership across class，右轴 Class across family。
- 同样比较 ESM2、L0、L1、L2，每轴每空间 $n=92,416$。
- 图意是限制邻居候选后，考察跨 class 的 membership 关系或跨 family 的 class 关系；不是将 standard 曲线作差。
- 输入已有完整阶梯曲线，paper 阶段不重新挑选邻居或重新计算 NAE。

### i：Mean NAE matrices，四空间

- `i_standard`：四行 ESM2/L0/L1/L2，三列 Membership/Class/Family。
- `i_transition`：同四行，两列 Membership across class/Class across family。
- standard 的共同蛋白集合大小为 92,398；transition 为 92,416。standard 的 Membership/Class 均值使用的集合比 g 中这两条关系的曲线更小。
- 格内数字为未加权蛋白均值，显示三位小数；黄色边框、金色星号和粗体标记该列最大值。
- 两块矩阵各有独立的色标范围，不应跨块仅靠颜色深浅比较。

## 3. Figure 3：CAZy 边界与多标签

配置：[figure3.json](figures/figure3.json)。这张图不包含 ESM2 基线，统计图比较三个 FT-CE 层级。

### a：Probing 设计示意

手动输入 `outputs/paper/assets/figure3/3a.pdf`。展示 shuffled、IDR、non-CAZyme 以及 multi-domain / multilabel probing，连接到 silhouette 与 BA。图中示意的组合是概念例子，不等于 e–g 所选择的两种组合。shuffling 的具体算法、IDR 数据库和序列筛选流程不在本绘图代码中。

### b：Level 0 Boundary UMAP

route `esm2__l0-ft-ce`。目标 train 92,416 条作为绿色 hexbin 密度背景，Non-CAZyme、CAZyme-shuffled、IDR 各 3,145 条作为散点与 KDE 轮廓，总计 101,851 条共同拟合二维 UMAP。

### c：Level 1 Boundary UMAP

route `esm2__l1-ft-ce`。输入角色、数量与 b 相同，使用该 route 自己的 train-fit PCA 和 UMAP。三种 probing 角色的 ID 与其他 route 共享，坐标不共享。

### d：Level 2 Boundary UMAP

route `esm2__l2-ft-ce`。处理流程、角色与数量同 b/c。当前 panel 的降维方法由 `source.stage=umap` 决定，不能因旧参考图的标注或配置默认值写成 t-SNE。

b–d 中的 balanced 指三个 probing 集合等量，不表示目标 train 也被降采样至 3,145，更不表示把 UMAP 坐标做了配准。虚线轮廓是样本位置 KDE 密度的第 10 百分位阈值，不能称作 90% confidence interval。完整定义见第 6.2 节。

### e：Level 0 multilabel UMAP

route `esm2__l0-ft-ce`。二维坐标在全部 train + multi 上联合拟合，总计 98,847 点（92,416 train + 6,431 multi）；绘图时突出 `CBM|GH` 和 `CBM|PL`。

### f：Level 1 multilabel UMAP

route `esm2__l1-ft-ce`；联合嵌入范围和高亮选择同 e，只改变表征 route。

### g：Level 2 multilabel UMAP

route `esm2__l2-ft-ce`；联合嵌入范围和高亮选择同 e/f。

e–g 具体显示方式：

- 单标签父类 GH 26,936、CBM 6,738、PL 1,681 使用各自 class 颜色和较低透明度。
- `CBM|GH` 5,229、`CBM|PL` 216 使用更大、更不透明的点。
- 其他类别及其他 multi 组合仍保留为浅灰背景，未从降维数据中删除。
- 顶部和右侧是每个高亮类别在 UMAP-x/y 上的独立 Gaussian KDE（Scott 带宽），不是原始 embedding 的密度，也不表示 BA 分布。
- 曲线峰值文字只帮助识别类别。多标签点靠近两个 class 的观察是二维展示，定量 BA 来自 PCA100。

### h：三层级 silhouette 箱线图

- 选三个 FT-CE route；每 route、每个 probing 角色 3,145 个分数，合计 28,305 条分数记录。不是 28,305 条不同蛋白的独立重复实验。
- 分别以一种 probing 集合与全部 target train 构成二组，计算 probing 样本自身的 silhouette；其他两种 probing 集合不参与该分数的参考距离。
- Euclidean 距离在 route 的 PCA100 空间计算，不在 UMAP 上计算。
- 箱体 Q1–Q3，中线中位数，须为 1.5 IQR 范围内最远观测，灰点为越须样本。无置信区间。
- 横轴 Level 0/1/2；颜色顺序 shuffled（蓝）、IDR（紫）、non-target（红）；虚线 $s=0$。
- y 轴固定 [−0.2, 1]；当前有 18 条分数低于 −0.2 不在视窗内，箱线统计仍使用完整样本。

### i：六种多标签组合的 BA violin

- 只选 L0、L1、L2，不含 ESM2。
- 顺序与每个 route 的有效样本数：CBM|GH 5,229；CBM|PL 216；AA|CBM 211；CBM|CE 192；GH|GT 177；CBM|GT 93。
- 这是配置显式指定的六个组合，不是在 paper 绘制时动态重新选择“前六名”。
- 绿色/蓝色/橙色分别为 L0/L1/L2。每个 violin 基于该组合、该 route 的逐样本 BA；深色短横线为中位数，非均值。
- $N$ 是每个模型该组合的样本量，不是三个模型样本数之和。三个模型数量不同才显示分隔列表。
- y 轴 [−7, 1]，完整有效值参与 violin 密度计算；当前有 183 条 route×样本分数低于 −7，绘图视窗不可见。

## 4. Figure 4：Peptidase

配置：[figure4.json](figures/figure4.json)。正确编号为 a–l；边界与多标签部分是 i/j/k/l，不能沿用早期 h/i/j/k。

### a：层级示意

手动输入 `outputs/paper/assets/figure4/4a.pdf`。显示 Membership → Catalytic type → Clan (Additional) → Family，以及对应模型目标。Clan 仅在示意图中出现，下述定量面板没有 clan 任务或 clan NAE。

### b：Level 0 binary t-SNE

route `esm2__l0-ft-ce`；157,161 条 peptidase train + 88,642 条 non-peptidase train，共 245,803 点。联合 L2 normalization、PCA100、t-SNE；红/灰对应 peptidase/non-peptidase。不是抽样 OOD probing 图。

### c：Level 1 type t-SNE

route `esm2__l1-ft-ce`；157,161 条 train，按 type 着色并标注：S 54,892；M 52,111；C 30,400；A 12,285；T 3,616；G 3,137；N 720。type 代码的正式生物学全称应与 metadata 数据来源统一，不依字母猜测。

### d：Level 2 family-annotated t-SNE

route `esm2__l2-ft-ce`；同一套 157,161 条 train，按 type 着色。在每个 type 内按 family 数量排序，标注前 15% 的 family 种类，当前共 41 个。所有序列都参与显示。

### e：Test Macro-F1

performance `05_macro_f1_comparison`，ESM2 1-NN 与对应 FT-CE route 的 1-NN 对照：L0 96.05 → 99.02，L1 95.10 → 98.24，L2 89.04 → 97.11。

L0 test $n=30,630$，L1/L2 各 $n=19,549$；L2 没有因未知 family 被排除的 test 样本，macro 平均覆盖 174 个有 test 支持的已知 family。任务名称在 caption 中使用 membership/type/family；当前性能绘图共用模板的横轴仍显示 Class。

### f：Standard NAE survival

Membership、Type、Family 三轴，对照 ESM2/L0/L1/L2。Membership/Type 每曲线 $n=157,161$；Family $n=157,151$。横轴 NAE，纵轴 inclusive survival；右端数字是满分比例。

### g：Transitional NAE survival

左 Membership across type，右 Type across family；四空间，每关系每空间 $n=157,161$。底层 relation 代码仍为 `membership_across_class`、`class_across_family`，展示时替换成 type。

### h：Mean NAE matrices

左 standard 的 Membership/Type/Family，右 transitional 的 Membership across type/Type across family；行 ESM2/L0/L1/L2。共同集合分别为 157,151 和 157,161。

负值保持原样，包含小于 −1 的值（如某些跨 type 均值）。不能把所有 NAE 值描述为限制在 [−1, 1]；该范围只是 survival 的 x 轴视窗。

### i：Level 0 Boundary UMAP

只显示 `esm2__l0-ft-ce`，target train 157,161；Non-peptidase、Peptidase-shuffled、IDR 各 3,145，共 166,596 点。处理及 90% 样本覆盖 KDE 阈值与 Figure 3 b–d 相同。

### j：Level 1 multilabel UMAP

- route `esm2__l1-ft-ce`，全部 train + multi 共 158,686 点（157,161 train + 1,525 multi）。
- 高亮组合 `C|N`（519）与 `C|M`（646）；相关单标签父类 M（52,111）、C（30,400）、N（720）也着色，其他点浅灰。
- 顶部和右侧 KDE 是 UMAP 坐标边际分布，处理同 Figure 3 e–g。
- 配置中的组合顺序是 C|N、C|M；不能将其误写成只研究一个组合或 L0。

### k：三层级 silhouette

L0/L1/L2，各 role 3,145 条分数，合计 28,305 条记录。以全部 peptidase train 为参照，独立计算三种 probing 集合的二组 silhouette。箱线定义同 Figure 3 h，y 轴 [−0.2, 1]；当前有 32 条分数低于视窗下界。

### l：六种组合的 BA violin

- 三个 FT-CE route，不含 ESM2。
- 组合顺序及每 route 的有效 $N$：C|M 646、C|N 519、C|S 158、N|S 92、M|S 56、S|T 14。
- 特别注意最后一组 S|T 的 $N=14$：这是显式选图规则，不应在 Methods 中统一声称“所有展示组合均超过 30 条”。
- 中位数短横线；y 轴 [−7, 1]。当前有 102 条 route×样本分数低于 −7，未从 violin 计算中剔除。

## 5. Figure 5：直接与条件化 NCA

配置：[figure5.json](figures/figure5.json)。上半部分 CAZy，下半部分 peptidase。

### a：训练路径示意

手动输入 `outputs/paper/assets/figure5/5a.pdf`。显示 ESM2 → Level 2 fine-tuning、ESM2 → Level 2 NCA、ESM2 → Level 1 fine-tuning → Level 2 NCA。a 是路线概念图，后续 NCA 定量 panel 对照 ESM2、Direct L2 NCA、L1-conditioned L2 NCA，并非每一项都展示三条 a 中路径的全部模型。

### b：CAZy Direct L2 NCA t-SNE

`esm2__l2-frozen-nca`，92,416 条 target train。target-only PCA100 后 t-SNE；按 class 着色、按每 class 前 15% family 种类标注（65 个）。右下角 Direct L2 NCA。

### c：CAZy L1-conditioned L2 NCA t-SNE

`esm2__l1-ft-ce__l2-frozen-nca`，同一套 train 与标注规则；单独拟合该路线的 PCA/t-SNE。右下角 L1-conditioned L2 NCA。b/c 的二维坐标不是联合嵌入。

### d：CAZy family-centroid NAE（class）

- 对照 ESM2、Direct L2 NCA、L1-conditioned L2 NCA。
- 逐序列 L2 归一化的原生空间（1280d / 256d），不做 PCA；全部 416 个 train family，92,416 条序列。
- 固定 $k=1,3,5,10,15$，Euclidean 最近邻，排除自身；0 为随机期望，1 为可达最大值，family 等权平均。
- 阴影为 50,000 次 family bootstrap 的逐点 95% 区间（seed 42），不含训练或近邻图的不确定性。
- 灰圆 ESM2、粉方块 Direct、红三角 conditioned。y 轴 0–1.02，与 j 相同。

### e：CAZy L2 test performance

performance `04_level_2_nca_A_overall`，两个指标 Accuracy、Macro-F1，每个指标三种模型，共六根柱。

ESM2：88.07 / 66.67；Direct NCA：95.20 / 84.24；conditioned NCA：96.55 / 85.41（单位 %）。三者均为 1-NN，known-family test $n=26,407$。**不含 L2-FT-CE 柱**，不要把 Figure 2 f 的 L2 数值当作本图 Direct NCA。

### f：CAZy NCA survival

左 Family（standard），右 Class across family（transitional）；每轴比较 ESM2、Direct、conditioned。前者 $n=92,398$，后者 $n=92,416$；不是两轴共享一个强制交集。端点注释简写为 Direct NCA、L1→NCA，但 legend 使用完整模型名称。

### g：CAZy NCA mean matrices

左单列 Family，右单列 Class across family；行是三种模型，分别由 `g_standard`、`g_transition` 拼接。均值来源仍沿用原导出对完整 standard 三关系 / transitional 两关系的共同集合，不因为只展示一列就重新选择样本。当前两块 $n=92,398$ / $92,416$。

### h：Peptidase Direct L2 NCA t-SNE

`esm2__l2-frozen-nca`，157,161 条 train，按 type 着色、41 个 family 标注；处理同 b，但使用 peptidase 的 metadata 与独立 PCA/t-SNE。

### i：Peptidase conditioned L2 NCA t-SNE

`esm2__l1-ft-ce__l2-frozen-nca`，157,161 条 train，处理同 h。不是 Figure 4 i 的 Boundary UMAP。

### j：Peptidase family-centroid NAE（catalytic type）

同 d 的三模型、空间、$k$、区间和 y 轴；全部 259 个 train family，157,161 条序列。

### k：Peptidase L2 test performance

已知 family test $n=19,549$。Accuracy / Macro-F1 (%)：ESM2 93.07 / 89.04；Direct 96.99 / 94.75；conditioned 97.82 / 96.00。都是 1-NN；不含 L2-FT-CE 或分类头。

### l：Peptidase NCA survival

左 Family（standard）$n=157,151$，右 Type across family（transitional）$n=157,161$；三模型。解释同 f。

### m：Peptidase NCA mean matrices

`m_standard` 的 Family 与 `m_transition` 的 Type across family 并排；三模型，样本集合定义同 g。当前 $n=157,151$ / $157,161$。

## 6. Methods：实际计算和绘图规则

### 6.1 预处理与降维

代码：[reduction.py](../src/embedding_analysis/reduction.py)、[prepared.py](../src/embedding_analysis/prepared.py)、[binary/compute.py](../src/embedding_analysis/experiments/binary/compute.py)。

先逐序列 L2 normalize，再 PCA 到 100 维。PCA 使用 sklearn `PCA(n_components=100, random_state=42)`，未启用 whitening、也没有在 PCA 后再进行一次 L2 normalization；结果保存为 float32。solver 未显式指定，应报告所用 sklearn 版本，不应声称手工选择了 full/randomized solver。

除 binary 联合 PCA 外，每个 route 的 PCA 仅拟合在目标 train。multi、unseen 与 probing 数据使用已经拟合的同一变换；multi/unseen 与 train ID 重叠会报错。

| 参数 | 当前值 |
| --- | --- |
| Random seed | 42 |
| t-SNE implementation | openTSNE |
| t-SNE input | PCA100 |
| Perplexity | 30 |
| Initialization | PCA initialization |
| Early optimization | 250 iterations，exaggeration 12，momentum 0.5 |
| Main optimization | 500 iterations，exaggeration 1，momentum 0.8 |
| t-SNE jobs | 1 |
| UMAP implementation | umap-learn |
| UMAP dimensions | 2 |
| UMAP n_neighbors | 30 |
| UMAP min_dist | 0.5 |
| UMAP metric | Euclidean |
| UMAP jobs | 1 |

其余未显式配置的参数采用运行时库默认值，不应自行补写一个未经核实的 learning rate、n_epochs 或近邻后端。paper 阶段只读已有 `coordinates.csv`，改点大小、标注与布局不会重算这些坐标。

### 6.2 Boundary 抽样、UMAP 与轮廓

代码：[sampling.py](../src/embedding_analysis/experiments/boundary/sampling.py)、[compute.py](../src/embedding_analysis/experiments/boundary/compute.py)、[plotting.py](../src/embedding_analysis/experiments/boundary/plotting.py)。

在同一 system 内，分别求所有提供相应角色的 route 的 probing ID 交集。对每个角色，按 `SHA256(seed:role:sequence_id)` 的 digest 排序，选至多 3,145 个 ID；不是每次画图临时随机抽样。角色分别为 `ood`（non-target）、`shuffled`、`idr`。实际 route 集合与源计数见各 checkpoint 的 `sampling.json`。

各 route 将全量目标 train 和三种 probing 的 PCA100 表征拼接后，**联合拟合 UMAP**。不是在 train UMAP 上用 transform 投影 probing。

背景为 `hexbin`（gridsize 120，BuGn cmap，非空格显示），为减弱背景，vmax 设置为最大格计数的 1.5 倍。各 probing 组使用点大小 10、alpha 0.55，加白色细边。

轮廓在每组 probing 的二维坐标上使用 `scipy.stats.gaussian_kde`。令 $\widehat f(x_i)$ 为样本点处估计密度，阈值是其第 10 百分位；绘制 $\widehat f(x)=q_{0.1}$ 的等密度线。约 90% 样本点处密度不低于该值。它不是 90% 积分概率区域，也不是 confidence interval；该轮廓仅用于二维展示。

### 6.3 Silhouette

代码：[boundary/metrics.py](../src/embedding_analysis/experiments/boundary/metrics.py)。对某一 probing 组 $T$ 的样本 $x_i$，参照集 $R$ 为该 route 全部 target train：

$$
a_i=\frac{1}{|T|-1}\sum_{j\in T,j\ne i}\|x_i-x_j\|_2,\qquad
b_i=\frac{1}{|R|}\sum_{j\in R}\|x_i-x_j\|_2,
$$

$$
s_i=\frac{b_i-a_i}{\max(a_i,b_i)}.
$$

分母为零时输出零；每个 probing 组单独计算，只输出 probing 的分数。使用 PCA100 Euclidean 距离，以 512 行为块精确归约，不以随机少量 pair 近似。高分表示同组 probing 距离较近、与目标 train 距离较远；不能解释成对某个 target class 的分类准确率。

### 6.4 Barycentric Alignment Score（BA / BAS）

代码：[multilabel/metrics.py](../src/embedding_analysis/experiments/multilabel/metrics.py)。在 PCA100 中，使用单标签 train 计算每个 class/type 的算术均值质心 $c_j$。对具有 $m$ 个不同类别的 multi 样本 $x$：

$$
b=\frac{1}{m}\sum_{j=1}^{m}c_j,\qquad
r=\frac{1}{m}\sum_{j=1}^{m}\|c_j-b\|_2,
$$

$$
\mathrm{BA}(x)=1-\frac{\|x-b\|_2}{r}.
$$

类质心等权，不按类别 train 数量加权。$\mathrm{BA}=1$ 表示正好位于重心，$\mathrm{BA}=0$ 表示距重心等于平均质心半径，负值表示更远；无有限下界。它不要求样本在两个质心连线上，也不是两个类的预测概率。

缺失质心、类别数不足二或半径为零会输出 NaN 和原因；paper violin 仅保留有限值。不计算 family-level BA。

violin 由 Matplotlib `violinplot` 绘制，展示中位数，不展示 extrema；KDE 采用该函数的默认带宽与评估设置，而不是上/右 UMAP marginal 的 400 点网格。每个 violin 使用完整有效分数，固定 y 轴仅裁显示。

### 6.5 Test performance

代码：[performance/tables.py](../src/embedding_analysis/experiments/performance/tables.py)、[performance/plotting.py](../src/embedding_analysis/experiments/performance/plotting.py)。

输入是仓库保存的 [CAZy no-head 报告](../data/cazy/performance/reports/cazy_no_head.md) 与 [peptidase no-head 报告](../data/peptidase/performance/reports/peptidase_no_head.md)。workflow 将百分比表解析为 `metrics.csv`；paper 选取相应六个单元格。不在画图时从 prediction CSV 重新算指标。

按原报告：train 为 reference，test 为 query；原始 embedding 上精确 Euclidean 1-NN，不额外 L2 normalize 或 PCA；等距离时按 reference ID 字典序裁决。分类头结果未纳入上述 paper 性能 panel。

$$
\mathrm{Accuracy}=\frac{\#\{i:\widehat y_i=y_i\}}{N},\qquad
\operatorname{MacroF1}=\frac{1}{C}\sum_{c=1}^{C}\mathrm{F1}_c.
$$

未定义 precision/recall/F1 按原报告置零；family 的主指标只评估 train 已知、test 有支持的 family。当前 CAZy 375 个、peptidase 174 个。柱高使用报告中已经四舍五入到两位小数的百分比，单次结果，无 error bar。

### 6.6 NAE：已验证的导出契约与不能反推的内容

代码：[nae/data.py](../src/embedding_analysis/experiments/nae/data.py)、[nae/plotting.py](../src/embedding_analysis/experiments/nae/plotting.py)。

本仓库**不包含当前 NAE 分数的计算器**，只包含导出数据及绘图代码。当前契约由 `outputs/<system>/nae/artifacts/summary/tables/provenance.json` 固定：

- `metric_version = nae_v2_attainable_excess`；导入说明称为 Neighborhood Agreement Excess。
- `k = 50`，`cohort = train`。
- `membership = both_positive`：导入说明要求正 membership query 和正 membership match。它不意味着从候选池删除所有 non-target；否则 membership 分数会失去这里的对照含义。
- 直观关系：Membership 判定目标成员关系；Class/Type 判定同 class/type；Family 判定同 family。Membership across class/type 排除同 class/type 后检查 membership；Class/Type across family 排除同 family 后检查 class/type。
- 以上过滤关系的精确候选集合、分数的 attainable-excess 分子/分母、self-neighbor 处理、有效 $k$、距离空间与 baseline 必须由**生成本次输入的原 NAE 实现**进一步核实。本地旧 NAE 代码使用过带 pseudocount 的 log-ratio，不能作为本次公式的证据。
- 不应根据图名补写旧 NAE enrichment 公式，也不能将 PCA100 的约定自动套到外部 NAE 计算上。

已导出的表允许确认：

1. Survival：每个 relation 单独取参与比较的所有 space 的有效蛋白 ID 交集。四空间与三空间分别处理。
2. Matrix：对参与比较的所有 space，进一步对该 analysis 的**完整**关系组取交集；standard 三关系，transition 两关系。Figure 5 只画一列也不改这个集合。
3. 均值为共同集合上逐蛋白、未加权的原始 NAE 均值，不截断负值，不把缺失值补零。
4. 曲线 CSV 保留所有独特分数阈值（包括小于 −1）以及 −1、1 边界，画精确阶梯 `where='pre'`：

$$
S_r(x)=\frac{1}{|I_r|}\sum_{i\in I_r}\mathbf 1[\mathrm{NAE}_{i,r}\ge x].
$$

5. 显示 x 轴 [−1,1]，y 轴 [0,1.02]、百分比刻度；视窗外观测仍计入分母和均值，不能截断后重新归一化。
6. `survival_stats.csv` 的 `full_score_fraction` 是满分比例；导入验证要求它与 x=1 的 survival 值一致。
7. 右端引线只为避免注释重叠，文本 y 位置经过避让；真实端点在 x=1 的圆点位置，不应从文字高度读概率。
8. `survival_curves.csv.gz` 是聚合曲线表，不是逐蛋白分数，不能直接用它重新筛选蛋白 ID 或画真实逐样本箱线图。

Mean matrix 使用 `viridis_r`，每块图的颜色下/上界分别为显示均值向外取整到 0.05；不跨块共用色标。每列最大值用 `np.argmax` 选出；若精确并列，仅按行顺序标记首个，不代表显著性或稳定性。

### 6.7 Family-centroid NAE

代码：[centroid/metrics.py](../src/embedding_analysis/experiments/centroid/metrics.py)。family 内类别必须一致；保留全部 train family，在逐序列 L2 归一化的原生空间计算：

$$
\mu_f=\frac{1}{n_f}\sum_{i\in f}\tilde x_i,\quad
h_f=\sum_{g\in N_k(f)}\mathbf1[c_g=c_f],\quad
\mathrm{NAE}_f=\frac{(F-1)h_f-kM_f}{(F-1)\min(k,M_f)-kM_f}.
$$

$M_f$ 为其余 family 中同 class 的个数。公式与蛋白级 NAE 相同，查询和候选换为 family 质心。$N_k(f)$ 按索引排除自身，距离并列时按 family 名字典序；质心不二次归一化。每个 family 权重相同，负值不截断。

### 6.8 视觉参数与拼版

- t-SNE 点大小 6、alpha 0.4；class 字号 20、family 8，注释白色半透明背景。family 位置为二维逐轴中位数，不是高维质心投影。
- 独立图默认 Arial、300 DPI。常规子图 PNG/PDF/SVG；NAE PNG/SVG。散点在矢量格式中通常栅格化，文字、坐标和轮廓等尽量保留矢量。
- Survival 每 relation 的画布宽 4.6 英寸，高 4.2 英寸；2/3 关系组合的画布宽分别 9.2/13.8 英寸。
- Mean NAE 的格子宽 1.65、高 1.0 英寸。across 标题分两行；单行标题与两行标题底部对齐。两块矩阵固定同样的行高、顶部空间和 colorbar 位置，不做独立 tight crop。
- 当前所有 mean matrix 在整页中显式按 0.6 倍缩放：最终格子宽 0.99、高 0.60 英寸（71.28 × 43.2 PDF pt）。这是当前大画布文件中的尺寸；论文排版整体再缩小时还会同比缩小。
- 整页尺寸 1200 × 1440 pt，配置坐标从左上角计算。其他元素通常按 box 内等比例适配，不拉伸。字母标记单独添加。
- 主图与 legend 独立保存。Figure 3 的 boundary 和 multilabel 按行共享图例；完整位置以 [布局配置](layouts/figures2-5.json) 为准。

## 7. 英文 Caption 草稿

以下是供修改的描述性草稿，不包含尚未证实的科学结论。最终稿应补上数据集来源、NAE Methods 定义和期刊要求的统计声明。

### Figure 2

**Hierarchical organization of CAZyme representations.** (a) Schematic of the membership, class and family label hierarchy and corresponding training objectives. (b) Schematic of standard and transitional neighborhood comparisons. (c–e) t-SNE visualizations of Level 0, Level 1 and Level 2 FT-CE representations, respectively. Panel c contains CAZyme and non-CAZyme training sequences; panels d and e contain CAZyme training sequences colored by class. In e, family labels identify the most abundant 15% of families within each class, while all sequences are displayed. (f) Test-set macro-F1 of 1-nearest-neighbor classification using ESM2 and the corresponding fine-tuned representations. (g,h) Inclusive NAE survival curves for standard and transitional relations, respectively, comparing ESM2 and the three FT-CE levels at k = 50. Endpoint annotations indicate the fraction of proteins with NAE = 1. (i) Mean NAE on matched valid-protein cohorts; highlighted cells denote column maxima, not statistical significance. Each heatmap has its own color scale.

### Figure 3

**CAZyme representation boundaries and multilabel organization.** (a) Schematic of the probing sets and evaluation metrics. (b–d) Joint UMAP visualizations of CAZyme training sequences and non-CAZyme, shuffled-CAZyme and IDR probing sequences in Level 0–2 representations. Training sequences are shown as hexbin density backgrounds; each probing set contains 3,145 sequences. Dashed contours mark a KDE threshold exceeded at approximately 90% of probing sample locations. (e–g) UMAP views highlighting CBM|GH and CBM|PL sequences and their constituent single-label classes, with marginal coordinate densities. Other sequences remain in the gray background. (h) Per-probing-sequence binary silhouette scores relative to all CAZyme training sequences, calculated using Euclidean distances in the 100-dimensional PCA space. Boxes show quartiles and medians; whiskers extend to observations within 1.5 IQR and points indicate outliers. (i) Class-centroid barycentric alignment scores for six selected multilabel combinations. Violin bars denote medians and N denotes the number of sequences per model. Fixed y-axis limits omit some low-valued observations from view without excluding them from the plotted distribution calculations.

### Figure 4

**Hierarchical representation analysis of peptidases.** (a) Schematic of the peptidase label hierarchy. (b–d) t-SNE visualizations of Level 0–2 FT-CE representations; b includes peptidase and non-peptidase training sequences, while c and d contain peptidase sequences colored by catalytic type. Family annotations in d follow the within-type abundance rule. (e) Test macro-F1 from 1-nearest-neighbor classification. (f,g) Standard and transitional NAE survival curves at k = 50 across ESM2 and Level 0–2 representations. (h) Corresponding mean NAE matrices with column maxima highlighted and independently scaled colorbars. (i) Level 0 Boundary UMAP with three probing sets of 3,145 sequences each. (j) Level 1 multilabel UMAP highlighting C|N and C|M with coordinate-density marginals. (k) Probing-set silhouette distributions for all three FT-CE levels. (l) Barycentric alignment score distributions for six selected multilabel combinations. Silhouette and alignment scores are computed in PCA100, not in UMAP coordinates; boxes and violins follow the conventions in Figure 3.

### Figure 5

**Comparison of direct and Level-1-conditioned Level-2 NCA representations.** (a) Schematic of the representation-training routes. (b,c) CAZyme training-set t-SNE visualizations for direct and L1-conditioned L2 NCA, colored by class and annotated by family. (d) Family-centroid NAE for class, comparing ESM2 and the two NCA representations. All 416 training families contribute equally; shading connects pointwise 95% intervals from 50,000 family resamples. (e) Known-family test accuracy and macro-F1 from 1-nearest-neighbor classification. (f) NAE survival for family agreement and class agreement across families; endpoint annotations indicate the NAE = 1 fraction. (g) Mean NAE for these relations. (h–m) Corresponding analyses for peptidases, using catalytic type in place of CAZy class. Family-centroid NAE is computed in the L2-normalized native space at k = 1, 3, 5, 10 and 15; NAE uses the imported train-cohort results at k = 50. For NAE, 0 is the chance expectation and 1 the attainable maximum. Heatmap highlights mark column maxima rather than significance, and each heatmap uses its own color scale.

### Methods 英文段落素材

**Dimensionality reduction.** Embeddings were normalized to unit L2 norm and reduced to 100 principal components separately for each representation. Except for binary training-set visualizations, PCA was fitted on target training sequences and applied to the probing and multilabel sets. For binary visualizations, PCA was fitted jointly on target and non-target training sequences. Two-dimensional t-SNE embeddings were generated with openTSNE using PCA initialization, perplexity 30, 250 early-exaggeration iterations (factor 12, momentum 0.5), and 500 subsequent iterations (factor 1, momentum 0.8). UMAP used 30 neighbors, min_dist 0.5 and Euclidean distance. The configured random seed was 42. Each representation was embedded independently; two-dimensional coordinates were used for visualization only.

**Boundary probing.** For each probing role, sequence IDs common to all configured representations providing that role were ranked deterministically by a seed- and role-specific SHA256 digest. Up to 3,145 sequences were retained per role and reused across representations. Each probing set was evaluated separately against all target training sequences using binary silhouette scores in PCA100 with Euclidean distances. Only probing-sequence scores were reported. Joint UMAP visualizations included the full target training set and the three sampled probing sets.

**Multilabel alignment.** Single-label class/type centroids were computed as arithmetic means of training representations in PCA100. For each multilabel sequence, the barycenter of its constituent class centroids and the mean distance of those centroids to the barycenter defined the reference position and radius. The barycentric alignment score was one minus the sequence-to-barycenter distance divided by this radius. Invalid scores were excluded; all finite values for the selected combinations were used to construct violin distributions, with medians indicated by horizontal bars.

**Family-centroid organization.** Families represented by at least five training sequences were retained. Family centroids were computed in PCA100, and the fraction of same-class/type neighbors was measured for k = 1, 3, 5, 7 and 9 using Euclidean nearest neighbors with the query centroid excluded. These fractions were averaged equally across retained families, without weighting by family size.

**Test-set evaluation.** Performance panels report archived exact Euclidean 1-nearest-neighbor results using training embeddings as references and test embeddings as queries. Original embeddings were used without additional normalization or PCA. Distance ties were resolved by reference-ID lexicographic order. Family-level results were restricted to test sequences belonging to training-known families. The plotting workflow read the archived percentage tables and did not recompute predictions or evaluation metrics.

**NAE visualization and aggregation.** Imported train-cohort NAE results used metric version nae_v2_attainable_excess and k = 50. Survival curves represent the inclusive fraction of proteins with NAE greater than or equal to a threshold. Valid protein IDs were intersected across the compared representations separately for each relation. Mean matrices used an additional intersection across the complete standard or transitional relation set, including for single-column displays. Scores were averaged equally across proteins without clipping or zero-filling. Heatmap highlights identify column maxima. This paragraph specifies aggregation and visualization only; the precise NAE score and candidate-set definitions must be added from the original computation implementation.

## 8. 修改入口、复现与待确认项

### 8.1 只改 Caption / Methods 时的核对表

| 易误写处 | 当前图的实际含义 |
| --- | --- |
| “所有指标在同一 embedding 空间计算” | PCA100、raw embedding 1-NN、外部 NAE 分开描述 |
| “二维图是测试集” | t-SNE/UMAP 主体是 train/probing；performance 才是 test |
| “b–d 是 t-SNE”用于 Fig.3 | 当前为 UMAP |
| “balanced 每组都是 3,145” | 只有三个 probing 组等量，target train 全量 |
| “family 图只画前 15%” | 全量点，仅限制文字标注 |
| “BA 横线是均值” | 中位数 |
| “所有组合 N > 30” | Fig.4 l 的 S|T 为 14 |
| “NAE 右端数字是均值” | 满分比例 |
| “NAE 均值是 family/class 等权平均” | 共同集合内蛋白等权平均 |
| “NAE 被限制在 [−1,1]” | 只是 survival 显示范围；负分与均值不截断 |
| “同色代表同 NAE” | 不同矩阵色标独立 |
| “星号表示 p < 0.05” | 仅列最大值 |
| “centroid NAE 按序列数加权” | family 等权 |
| “箱线图须表示最小/最大或 CI” | 1.5 IQR 约定 |
| “FT classifier performance” | 当前柱图是 embedding 1-NN，无分类头 |

### 8.2 代码与输入定位

| 需要修改的内容 | 入口 |
| --- | --- |
| panel 的 system/route/坐标来源、显示组合 | `paper/figures/figureN.json` |
| t-SNE 颜色、注释、坐标箭头 | `src/embedding_analysis/publication/panels.py`；上游 manifest 配置中的 class_colors |
| family 标注选择 | `experiments/overview/plotting.py:selected_families` |
| Boundary 背景与轮廓、箱线风格 | `experiments/boundary/plotting.py` |
| 多标签散点与 marginal KDE | `experiments/multilabel/spatial.py` |
| BA violin | `experiments/multilabel/plotting.py:draw_summary` |
| centroid NAE | `experiments/centroid/plotting.py:draw_nae_compact` |
| 性能柱图 | `experiments/performance/plotting.py` |
| NAE 标题、曲线、端点、矩阵 | `experiments/nae/plotting.py` |
| 整页位置、统一 scale、panel 字母 | `paper/layouts/figures2-5.json` 与 `paper/assemble.py` |
| 手动 a/ab 示意图 | `outputs/paper/assets/figureN/*.pdf`，更新原始绘图文件后重新导出 |

这些代码路径中 `experiments/` 的完整前缀为 `src/embedding_analysis/`。最终绘图使用源 manifest 保存的配置；只改当前 `configs/*.json` 并不一定改变已有 paper 输入的配色或算法参数，应核对输出 manifest 中的 `source_config`。

```bash
# 核对来源
.venv/bin/python paper/render.py check paper/figures/figure2.json
# 只重绘指定子图；矩阵左右是两个独立 ID
.venv/bin/python paper/render.py render paper/figures/figure2.json --panel i_standard i_transition
# 更新整页
.venv/bin/python paper/assemble.py
# 更新浏览入口
.venv/bin/python paper/render.py preview
```

每张子图的 `.manifest.json` 中：`spec` 是来源与选择，`style` 是有效样式，`source` 是输入定位与校验，`source_config` 是源配置，`drawing` 是实际绘制计数/注释/指标，`files_sha256` 校验导出图。源 artifact 的实际表格可能通过 manifest 的 `locations` 映射到 `tables/`，不应仅按路径名猜文件位置。

### 8.3 正式 Methods 尚需补齐的上游证据

1. 数据集构建：CAZy/peptidase/IDR 来源、下载版本、冗余过滤、train/test 划分、序列相似性阈值、跨集合泄漏控制。
2. 模型训练：确切 ESM2 checkpoint、tokenization/pooling、序列长度处理、CE 和 NCA 的结构与超参数、冻结策略、seed/重复次数。
3. Shuffled：是否逐条保留组成/长度、shuffle 次数与 seed；本仓库只读取导入 embedding。
4. Multilabel：组合标签对应多结构域还是其他注释规则，及多标签样本的构建和去重标准；图本身不能证明域边界或功能。
5. 当前 NAE v2：attainable-excess 的精确公式、背景/候选池、self 排除、稀有 family 无效分数规则、距离与 normalization、近邻搜索精确性。导入的聚合表和 hash 不足以重建这些步骤。
6. 软件版本：从真正生成 checkpoint 的环境记录 openTSNE、umap-learn、sklearn、numpy 等版本；不要把当前重绘环境版本自动当作最初计算版本。

对上述未随绘图输入提供的内容，本文没有填入推测值。尤其不要直接引用旧 `docs/METHODS.md` 中的全部运行/缓存描述；本文件以当前实现和实际 panel 为准。

## 9. 当前数值与来源附录

以下表格由本次读取的 config、paper manifest 和源统计表生成，用于核对 caption 数字。它们是静态快照，不会随下一次 render 自动更新。

### 9.1 全部程序生成组件与源 checkpoint

左右矩阵在配置中是独立组件，最终合并成一个 panel 字母。

#### Figure 2

| 组件 | kind | 源 checkpoint |
| --- | --- | --- |
| c | binary | `outputs/cazy/binary/artifacts/esm2__l0-ft-ce/tsne` |
| d | overview_classes | `outputs/cazy/overview/artifacts/esm2__l1-ft-ce/tsne` |
| e | overview_families | `outputs/cazy/overview/artifacts/esm2__l2-ft-ce/tsne` |
| f | performance | `outputs/cazy/performance/artifacts/summary/tables` |
| g | nae_survival | `outputs/cazy/nae/artifacts/summary/tables` |
| h | nae_survival | `outputs/cazy/nae/artifacts/summary/tables` |
| i_standard | nae_matrix | `outputs/cazy/nae/artifacts/summary/tables` |
| i_transition | nae_matrix | `outputs/cazy/nae/artifacts/summary/tables` |

#### Figure 3

| 组件 | kind | 源 checkpoint |
| --- | --- | --- |
| b | boundary_balanced | `outputs/cazy/boundary/artifacts/esm2__l0-ft-ce/umap` |
| c | boundary_balanced | `outputs/cazy/boundary/artifacts/esm2__l1-ft-ce/umap` |
| d | boundary_balanced | `outputs/cazy/boundary/artifacts/esm2__l2-ft-ce/umap` |
| e | multilabel_combos | `outputs/cazy/multilabel/artifacts/esm2__l0-ft-ce/umap` |
| f | multilabel_combos | `outputs/cazy/multilabel/artifacts/esm2__l1-ft-ce/umap` |
| g | multilabel_combos | `outputs/cazy/multilabel/artifacts/esm2__l2-ft-ce/umap` |
| h | boundary_silhouette | `outputs/cazy/boundary/artifacts/summary/tables` |
| i | multilabel_ba | `outputs/cazy/multilabel/artifacts/summary/tables` |

#### Figure 4

| 组件 | kind | 源 checkpoint |
| --- | --- | --- |
| b | binary | `outputs/peptidase/binary/artifacts/esm2__l0-ft-ce/tsne` |
| c | overview_classes | `outputs/peptidase/overview/artifacts/esm2__l1-ft-ce/tsne` |
| d | overview_families | `outputs/peptidase/overview/artifacts/esm2__l2-ft-ce/tsne` |
| e | performance | `outputs/peptidase/performance/artifacts/summary/tables` |
| i | boundary_balanced | `outputs/peptidase/boundary/artifacts/esm2__l0-ft-ce/umap` |
| j | multilabel_combos | `outputs/peptidase/multilabel/artifacts/esm2__l1-ft-ce/umap` |
| k | boundary_silhouette | `outputs/peptidase/boundary/artifacts/summary/tables` |
| l | multilabel_ba | `outputs/peptidase/multilabel/artifacts/summary/tables` |
| f | nae_survival | `outputs/peptidase/nae/artifacts/summary/tables` |
| g | nae_survival | `outputs/peptidase/nae/artifacts/summary/tables` |
| h_standard | nae_matrix | `outputs/peptidase/nae/artifacts/summary/tables` |
| h_transition | nae_matrix | `outputs/peptidase/nae/artifacts/summary/tables` |

#### Figure 5

| 组件 | kind | 源 checkpoint |
| --- | --- | --- |
| b | overview_families | `outputs/cazy/overview/artifacts/esm2__l2-frozen-nca/tsne` |
| c | overview_families | `outputs/cazy/overview/artifacts/esm2__l1-ft-ce__l2-frozen-nca/tsne` |
| d | centroid_nae | `outputs/cazy/centroid/artifacts/summary/tables` |
| e | performance | `outputs/cazy/performance/artifacts/summary/tables` |
| h | overview_families | `outputs/peptidase/overview/artifacts/esm2__l2-frozen-nca/tsne` |
| i | overview_families | `outputs/peptidase/overview/artifacts/esm2__l1-ft-ce__l2-frozen-nca/tsne` |
| j | centroid_nae | `outputs/peptidase/centroid/artifacts/summary/tables` |
| k | performance | `outputs/peptidase/performance/artifacts/summary/tables` |
| f | nae_survival | `outputs/cazy/nae/artifacts/summary/tables` |
| g_standard | nae_matrix | `outputs/cazy/nae/artifacts/summary/tables` |
| g_transition | nae_matrix | `outputs/cazy/nae/artifacts/summary/tables` |
| l | nae_survival | `outputs/peptidase/nae/artifacts/summary/tables` |
| m_standard | nae_matrix | `outputs/peptidase/nae/artifacts/summary/tables` |
| m_transition | nae_matrix | `outputs/peptidase/nae/artifacts/summary/tables` |

### 9.2 Family-centroid NAE 数值

family 等权平均，括号内为 50,000 次 family bootstrap 的 95% 区间。

#### cazy

| 模型 | k=1 | k=3 | k=5 | k=10 | k=15 |
| --- | --- | --- | --- | --- | --- |
| ESM2 | 0.667 (0.609–0.725) | 0.585 (0.538–0.631) | 0.538 (0.495–0.580) | 0.472 (0.435–0.509) | 0.426 (0.392–0.459) |
| Direct L2 NCA | 0.852 (0.812–0.891) | 0.801 (0.767–0.834) | 0.749 (0.714–0.783) | 0.653 (0.620–0.686) | 0.583 (0.551–0.613) |
| L1-conditioned L2 NCA | 0.988 (0.974–0.997) | 0.986 (0.975–0.994) | 0.981 (0.970–0.991) | 0.958 (0.945–0.969) | 0.929 (0.913–0.943) |

#### peptidase

| 模型 | k=1 | k=3 | k=5 | k=10 | k=15 |
| --- | --- | --- | --- | --- | --- |
| ESM2 | 0.385 (0.302–0.466) | 0.362 (0.307–0.418) | 0.312 (0.264–0.361) | 0.248 (0.208–0.288) | 0.214 (0.179–0.249) |
| Direct L2 NCA | 0.647 (0.574–0.719) | 0.555 (0.500–0.609) | 0.510 (0.461–0.559) | 0.408 (0.364–0.451) | 0.343 (0.307–0.381) |
| L1-conditioned L2 NCA | 0.933 (0.897–0.966) | 0.914 (0.884–0.942) | 0.899 (0.870–0.926) | 0.875 (0.849–0.899) | 0.851 (0.826–0.874) |

### 9.3 NAE survival 的当前满分比例

表内为 NAE=1 的百分比（与端点标注相同，保留一位小数），不是 mean NAE。

#### cazy / four_spaces

| analysis | 关系 | 每曲线 n | ESM2 | L0 | L1 | L2 |
| --- | --- | --- | --- | --- | --- | --- |
| standard | Membership | 92,416 | 73.0% | 93.7% | 91.4% | 90.9% |
| standard | Class | 92,416 | 57.5% | 70.1% | 99.0% | 97.3% |
| standard | Family | 92,398 | 36.2% | 46.4% | 58.8% | 97.2% |
| transition | Membership across class | 92,416 | 8.0% | 55.9% | 0.0% | 0.3% |
| transition | Class across family | 92,416 | 40.5% | 48.1% | 98.9% | 54.0% |

#### cazy / esm2_vs_nca

| analysis | 关系 | 每曲线 n | ESM2 | Direct L2 NCA | L1-conditioned L2 NCA |
| --- | --- | --- | --- | --- | --- |
| standard | Family | 92,398 | 36.2% | 85.1% | 88.4% |
| transition | Class across family | 92,416 | 40.5% | 62.1% | 98.0% |

#### peptidase / four_spaces

| analysis | 关系 | 每曲线 n | ESM2 | L0 | L1 | L2 |
| --- | --- | --- | --- | --- | --- | --- |
| standard | Membership | 157,161 | 69.1% | 97.6% | 94.6% | 96.3% |
| standard | Type | 157,161 | 49.2% | 88.5% | 97.7% | 97.8% |
| standard | Family | 157,151 | 38.1% | 75.2% | 77.0% | 96.1% |
| transition | Membership across type | 157,161 | 13.3% | 88.6% | 0.0% | 0.1% |
| transition | Type across family | 157,161 | 4.1% | 25.7% | 81.0% | 5.7% |

#### peptidase / esm2_vs_nca

| analysis | 关系 | 每曲线 n | ESM2 | Direct L2 NCA | L1-conditioned L2 NCA |
| --- | --- | --- | --- | --- | --- |
| standard | Family | 157,151 | 38.1% | 91.0% | 92.3% |
| transition | Type across family | 157,161 | 4.1% | 9.4% | 48.6% |

### 9.4 NAE mean matrices 的当前值

未加权蛋白均值，三位小数。n 是该 analysis 的完整关系组共同集合大小。

#### cazy / four_spaces

| analysis | 关系 | n_common | ESM2 | L0 | L1 | L2 |
| --- | --- | --- | --- | --- | --- | --- |
| standard | Membership | 92,398 | 0.922 | 0.982 | 0.976 | 0.973 |
| standard | Class | 92,398 | 0.829 | 0.869 | 0.995 | 0.990 |
| standard | Family | 92,398 | 0.657 | 0.739 | 0.830 | 0.992 |
| transition | Membership across class | 92,416 | 0.338 | 0.966 | -0.638 | -0.454 |
| transition | Class across family | 92,416 | 0.665 | 0.669 | 0.995 | 0.772 |

#### cazy / esm2_vs_nca

| analysis | 关系 | n_common | ESM2 | Direct L2 NCA | L1-conditioned L2 NCA |
| --- | --- | --- | --- | --- | --- |
| standard | Family | 92,398 | 0.657 | 0.961 | 0.973 |
| transition | Class across family | 92,416 | 0.665 | 0.832 | 0.997 |

#### peptidase / four_spaces

| analysis | 关系 | n_common | ESM2 | L0 | L1 | L2 |
| --- | --- | --- | --- | --- | --- | --- |
| standard | Membership | 157,151 | 0.883 | 0.984 | 0.966 | 0.972 |
| standard | Type | 157,151 | 0.794 | 0.949 | 0.994 | 0.993 |
| standard | Family | 157,151 | 0.737 | 0.912 | 0.921 | 0.992 |
| transition | Membership across type | 157,161 | 0.442 | 0.979 | -1.149 | -1.101 |
| transition | Type across family | 157,161 | 0.229 | 0.447 | 0.985 | 0.504 |

#### peptidase / esm2_vs_nca

| analysis | 关系 | n_common | ESM2 | Direct L2 NCA | L1-conditioned L2 NCA |
| --- | --- | --- | --- | --- | --- |
| standard | Family | 157,151 | 0.737 | 0.977 | 0.982 |
| transition | Type across family | 157,161 | 0.229 | 0.522 | 0.929 |

### 9.5 当前 family 文字标注清单

以下清单不代表筛选掉其他 family 的序列。
**Figure 2 e（65 个；对应系统的 Figure 5 两个 t-SNE panel 使用相同清单）**

AA1, AA3, AA9, CBM13, CBM14, CBM2, CBM21, CBM32, CBM47, CBM48, CBM5, CBM50, CBM57, CBM6, CE20, CE4, CE9, GH1, GH10, GH106, GH13, GH16, GH18, GH19, GH2, GH20, GH23, GH24, GH25, GH28, GH29, GH3, GH31, GH32, GH33, GH36, GH38, GH39, GH43, GH5, GH73, GH78, GT1, GT11, GT14, GT2, GT25, GT26, GT28, GT30, GT31, GT32, GT4, GT41, GT5, GT51, GT8, GT83, GT9, PL1, PL12, PL33, PL38, PL8, PL9。

**Figure 4 d（41 个；对应系统的 Figure 5 两个 t-SNE panel 使用相同清单）**

A01, A11, A24, C01, C02, C10, C12, C13, C14, C19, C25, C26, C40, C44, C48, C60, C82, C85, G05, M01, M10, M12, M13, M14, M16, M20, M23, M24, M28, M48, N06, N10, S01, S08, S09, S11, S12, S26, S33, S54, T01。
