# 第一阶段计算约定

## 输入与预处理

每条 route 在 train 上独立拟合 L2 Normalizer + PCA(100)，然后转换 multi/unseen/OOD。PCA 实验的距离在明确记录的 PCA 空间计算；held-out 使用归一化原生空间，见下文；不使用二维图坐标计算指标。缺少 ID、重复 ID、元数据不匹配、train 与 unseen/multi 重叠都会报错。

## Boundary

每个系统内，分别对 non-target、shuffled、IDR 取各可用 route 的 ID 交集，再按 seed + role + ID 的 SHA256 排序选至多 3145 条。train 全量。固定 manifest 同时用于 silhouette 和 t-SNE，跨 route 共享。小于目标数时记录 actual/common_count/source_counts。

每个 target 单独对 train 计算二组 Euclidean silhouette，仅输出 target 的分数。逐块精确计算，不构造全量两两矩阵。balanced 图的 KDE 线沿用旧版 90% 样本覆盖定义：取样本密度值的第 10 百分位作为阈值；三类分面使用 80% 样本覆盖，即第 20 百分位阈值。此定义不声称包围相应比例的积分概率质量。

## Class BA

单标签 train 的每个 class 质心为 $c_i$。对 multi 的 $k$ 个不同 class，定义：

$$
b=\frac{1}{k}\sum_i c_i,\qquad r=\frac{1}{k}\sum_i\|c_i-b\|,\qquad BA(x)=1-\frac{\|x-b\|}{r}.
$$

缺质心、只有一个 class 或半径为零时输出 NaN 及原因。不实现 family-level BA。

## Held-out family

原 unseen workflow 已由独立的 held-out family evaluation 替代。完整 train 生成 known-family 均值质心并提供蛋白 kNN reference；held-out 在 float32 L2 归一化后的原生 embedding 空间计算 parent support 和 rejection。校准来自独立 test 的确定性划分，不从 train 扣除。保留配对 bootstrap、k/M sensitivity 和独立局部 sklearn t-SNE/MDS。完整统计定义见 [HELD_OUT_METHODS.md](HELD_OUT_METHODS.md)。

## Family centroid centroid

保留至少 5 条序列的 train family，计算质心。报告质心的 class silhouette、类间/类内距离中位数之比，以及 k=1,3,5,7,9 的同 class 邻居比例。排除自身按索引判断，避免重合质心时误删邻居。

## 降维、缓存与历史差异

PCA 实验共用 openTSNE（PCA initialization，250/500 iterations）和 umap-learn。旧 scanpy UMAP 不迁移。新的固定 ID 抽样、严格元数据校验和哈希 family 抽样可能使结果不同于旧脚本；不承诺重现所有旧图坐标。

每个独立步骤使用显式输入、输出目录。签名记录配置、代码摘要和上游 manifest；PCA / sample 另记录原始输入路径、大小、mtime 和首尾摘要（不是全文件校验和）。相同签名可复用完成产物；参数或输入变化时显式重跑对应步骤，成功后更新本步骤产物；需要并存时使用 --version。held-out 对原始输入使用完整 SHA256，保留其距离和逐 family 坐标缓存。指标、二维降维和两类绘图分别运行，任何步骤都不自动补跑上游。

## Binary train overview

对目标 train 和 non-target train 的全量 embedding 先逐行 L2 归一化，在二者联合数据上拟合 PCA100，再联合 t-SNE/UMAP。此训练集展示流程沿用原 run_binary 的口径，和其他实验的目标 train-only PCA 分离，不计算 Boundary 指标。两组 ID 不允许重叠。
