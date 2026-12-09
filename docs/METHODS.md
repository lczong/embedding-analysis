# 第一阶段计算约定

## 输入与预处理

overview、boundary 和 multilabel 在每条 route 的 train 上独立拟合 L2 Normalizer + PCA(100)，再转换同路线的其他输入角色。centroid 和 held-out 使用逐序列 L2 归一化的原生 embedding，不做 PCA。各实验的空间指标使用对应的高维特征，不使用二维图坐标。缺少 ID、重复 ID、元数据不匹配、train 与 unseen/multi 重叠都会报错。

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

原 unseen workflow 已由独立的 held-out family evaluation 替代。完整 train 生成 known-family 均值质心并提供蛋白 kNN reference；held-out 在 float32 L2 归一化后的原生 embedding 空间计算 family-centroid NAE 和 rejection。校准来自独立 test 的确定性划分，不从 train 扣除。保留配对 bootstrap、k/M sensitivity 和独立局部 sklearn t-SNE/MDS。完整统计定义见 [HELD_OUT_METHODS.md](HELD_OUT_METHODS.md)。

## Family centroid

对原始 train embedding 逐序列 L2 归一化，对全部非空 family 求均值质心；不做 PCA，质心不二次归一化。报告质心的 class silhouette、类间/类内距离中位数之比，以及 k=1,3,5,10,15 的同 class 邻居比例。采用 Euclidean 距离、固定 k，不按 class 大小截断；每个 family 等权平均。零向量归一化后仍为零向量。排除自身按索引判断，避免重合质心时误删邻居。

## 降维、缓存与历史差异

PCA 实验共用 openTSNE（PCA initialization，250/500 iterations）和 umap-learn。旧 scanpy UMAP 不迁移。新的固定 ID 抽样、严格元数据校验和哈希 family 抽样可能使结果不同于旧脚本；不承诺重现所有旧图坐标。

每个独立步骤使用显式输入、输出目录。签名记录配置、代码摘要和上游 manifest；PCA / sample 另记录原始输入路径、大小、mtime 和首尾摘要（不是全文件校验和）。相同签名可复用完成产物；参数或输入变化时显式重跑对应步骤，成功后更新本步骤产物；需要并存时使用 --version。held-out 对原始输入使用完整 SHA256，保留其距离和逐 family 坐标缓存。指标、二维降维和两类绘图分别运行，任何步骤都不自动补跑上游。

## Binary train overview

对目标 train 和 non-target train 的全量 embedding 先逐行 L2 归一化，在二者联合数据上拟合 PCA100，再联合 t-SNE/UMAP。此训练集展示流程沿用原 run_binary 的口径，和其他实验的目标 train-only PCA 分离，不计算 Boundary 指标。两组 ID 不允许重叠。

## Centroid 逐点 bootstrap 区间

对每个 k 的逐 family NAE，按 family 有放回抽取与原 family 数相同的查询样本，
计算等权均值。默认重复 50,000 次，随机种子来自 `seed`（默认 42），
取均值分布的 2.5% 和 97.5% 分位数作为逐点 95% percentile bootstrap 区间。
同一路线的所有 k 共用重采样索引，不按 class 分层。

这里固定 embedding、family 质心和近邻图，仅重采样查询 family 的既有分数。
因此区间描述观测 family 分数的重采样变动，不包含模型训练、序列采样、质心估计或
重建近邻图的不确定性。family 之间可能因共享邻居而相关，不能将该区间当作这些
依赖下已经校准的总体覆盖保证，也不是整个曲线的同时置信带。
不能依据不同路线的区间是否重叠直接判断差异显著性。
