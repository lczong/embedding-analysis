# Centroid 实验记录（2026-11-19）

## 最终选择

正式 workflow 收敛为：原始 train embedding → 逐序列 L2 归一化 → 全部非空 family 的均值质心 → 固定 k 的 Euclidean 近邻。质心不二次归一化，不做 PCA，不按 class family 数截断 k。查询和参照均为 train family 质心，按索引排除自身；不是 unseen → train。默认展示 k=1、3、5、10、15。

## 实验来源与范围

起始提交：`5037ad5e57b6fe007fb4d8e2c630dee62ccfca28`。实验运行于此提交上的未提交 centroid 改动。
原始 worktree：`/Users/lczong/Projects/01PER/OOD2/embedding_analysis`。复制的 6 份 train embedding 校验 SHA-256 一致；两套 metadata 与来源一致。PCA 对照复用来源 worktree 中经产物校验的 train-fit PCA100。原始 worktree 未修改。
共 22 组：2 系统 × 2 NCA 路线 × 5 设置，加两个原始 ESM2 基线。NCA 输入 256d，ESM2 输入 1280d。所有组计算 k=1、3、5、7、9、10、15、20、30、50。未归一化组未执行。

| 代号 | 本地版本 | 预处理 | family 门槛 | k |
| --- | --- | --- | --- | --- |
| A | centroid-pca-k50 | L2 → PCA100 | ≥5 | 固定 |
| B | centroid-l2-k50 | L2 原维度 | ≥5 | 固定 |
| C | centroid-l2-cap | L2 原维度 | ≥5 | min(k,N−1) |
| D | centroid-l2-all | L2 原维度 | 全部 | min(k,N−1) |
| E | centroid-l2-all-fixed | L2 原维度 | 全部 | 固定 |

N 是筛选后该 class 的 train family 数。C/D 对单 family class 记 NaN 并在总体平均中排除。固定 k 组按所有 family 等权平均；不足 k 个总候选时报错。所有路线的 class silhouette 与距离统计在各自质心空间计算。

## 结果解读

k=15 时，PCA 与 L2 256d 的 purity 差异均小于 0.7 个百分点。CAZy 的设置差异较小；Peptidase L1-conditioned 的 class 上限影响更明显。上限改变了实际邻域大小，分数增加不能解释为 embedding 改进。纳入小 family 同时改变查询与参照集合。最终选择 E，以统一固定邻域定义并保留全部 family。

## 完整 purity（百分数）

| 系统 | 路线 | 设置 | family 数 | 1 | 3 | 5 | 7 | 9 | 10 | 15 | 20 | 30 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cazy | L1-conditioned NCA | A | 359 | 99.4429 | 99.1643 | 99.1086 | 98.2889 | 97.1526 | 96.5181 | 93.9090 | 91.3231 | 86.5552 | 78.7799 |
| cazy | L1-conditioned NCA | B | 359 | 99.4429 | 99.2572 | 99.1086 | 98.2491 | 97.1526 | 96.5181 | 93.7790 | 91.4067 | 86.8988 | 79.0808 |
| cazy | L1-conditioned NCA | C | 359 | 99.4429 | 99.2572 | 99.1086 | 98.2491 | 97.1526 | 96.5181 | 93.9461 | 92.6741 | 89.4150 | 84.7369 |
| cazy | L1-conditioned NCA | D | 416 | 99.0385 | 98.8782 | 98.4615 | 97.8365 | 97.1421 | 96.4904 | 93.9583 | 92.6112 | 89.7827 | 84.7354 |
| cazy | L1-conditioned NCA | E | 416 | 99.0385 | 98.8782 | 98.4615 | 97.8365 | 97.1421 | 96.4904 | 93.9583 | 91.6827 | 87.6683 | 80.7692 |
| cazy | Direct NCA | A | 359 | 88.8579 | 85.0511 | 82.3955 | 79.1484 | 75.8898 | 74.4290 | 69.2293 | 64.9861 | 58.6815 | 51.8663 |
| cazy | Direct NCA | B | 359 | 88.5794 | 84.8654 | 81.4485 | 78.7505 | 75.8589 | 74.3733 | 68.9879 | 64.5682 | 58.5608 | 51.5097 |
| cazy | Direct NCA | C | 359 | 88.5794 | 84.8654 | 81.4485 | 78.7505 | 75.8589 | 74.3733 | 69.0569 | 64.9715 | 59.4469 | 53.7118 |
| cazy | Direct NCA | D | 416 | 88.4615 | 85.1763 | 81.3942 | 78.8118 | 75.9615 | 74.3269 | 69.1026 | 65.1132 | 59.5403 | 53.2666 |
| cazy | Direct NCA | E | 416 | 88.4615 | 85.1763 | 81.3942 | 78.8118 | 75.9615 | 74.3269 | 69.1026 | 64.8077 | 58.7260 | 51.7356 |
| cazy | ESM2 | E | 416 | 75.4808 | 69.0705 | 65.6250 | 63.0495 | 61.2981 | 60.4327 | 56.8429 | 54.1707 | 50.3606 | 45.1394 |
| peptidase | L1-conditioned NCA | A | 222 | 96.8468 | 95.3453 | 93.1532 | 91.4414 | 90.3403 | 89.4595 | 86.4565 | 82.5225 | 75.9610 | 64.1532 |
| peptidase | L1-conditioned NCA | B | 222 | 97.7477 | 95.1952 | 93.4234 | 91.5058 | 90.4905 | 89.7748 | 86.6667 | 82.7477 | 76.1261 | 64.3063 |
| peptidase | L1-conditioned NCA | C | 222 | 97.7477 | 95.1952 | 94.1066 | 92.6266 | 92.0474 | 91.5519 | 89.3704 | 86.8930 | 81.9230 | 72.2854 |
| peptidase | L1-conditioned NCA | D | 259 | 94.5946 | 93.1789 | 91.8919 | 90.7446 | 89.7640 | 89.5839 | 87.2415 | 85.1888 | 81.0768 | 72.6907 |
| peptidase | L1-conditioned NCA | E | 259 | 94.5946 | 93.1789 | 91.8919 | 90.4026 | 89.1463 | 88.7259 | 85.6113 | 82.2394 | 76.5122 | 66.6100 |
| peptidase | Direct NCA | A | 222 | 74.3243 | 66.2162 | 60.9009 | 58.0438 | 54.8048 | 53.6937 | 48.9790 | 45.3378 | 41.0961 | 36.5405 |
| peptidase | Direct NCA | B | 222 | 75.2252 | 65.3153 | 61.1712 | 57.7220 | 54.4545 | 54.0991 | 48.3784 | 45.4054 | 41.0811 | 36.4775 |
| peptidase | Direct NCA | C | 222 | 75.2252 | 65.3153 | 61.4339 | 58.0491 | 54.9103 | 54.6450 | 49.1731 | 46.5755 | 42.3713 | 38.0910 |
| peptidase | Direct NCA | D | 259 | 72.9730 | 65.6371 | 62.1622 | 58.3563 | 54.9121 | 54.5860 | 49.9271 | 47.2694 | 43.3634 | 38.8949 |
| peptidase | Direct NCA | E | 259 | 72.9730 | 65.6371 | 62.1622 | 58.3012 | 54.8692 | 54.4788 | 49.6268 | 46.6023 | 42.4453 | 37.7297 |
| peptidase | ESM2 | E | 259 | 53.6680 | 51.6088 | 47.8764 | 44.2912 | 43.3719 | 43.0502 | 40.5405 | 38.2239 | 36.3964 | 33.7761 |

## 其他指标

| 系统 | 路线 | 设置 | class silhouette | 类内距离中位数 | 类间距离中位数 | 类间/类内 |
| --- | --- | --- | --- | --- | --- | --- |
| cazy | L1-conditioned NCA | A | 0.089712307 | 1.0824198 | 1.2090643 | 1.1170012 |
| cazy | L1-conditioned NCA | B | 0.090994366 | 1.1015454 | 1.2293106 | 1.1159873 |
| cazy | L1-conditioned NCA | C | 0.090994366 | 1.1015454 | 1.2293106 | 1.1159873 |
| cazy | L1-conditioned NCA | D | 0.087309271 | 1.1124389 | 1.2400662 | 1.1147275 |
| cazy | L1-conditioned NCA | E | 0.087309271 | 1.1124389 | 1.2400662 | 1.1147275 |
| cazy | Direct NCA | A | 0.019455554 | 1.0713183 | 1.1169156 | 1.0425619 |
| cazy | Direct NCA | B | 0.01945851 | 1.0940946 | 1.1396242 | 1.0416139 |
| cazy | Direct NCA | C | 0.01945851 | 1.0940946 | 1.1396242 | 1.0416139 |
| cazy | Direct NCA | D | 0.022803508 | 1.1049154 | 1.1531691 | 1.0436718 |
| cazy | Direct NCA | E | 0.022803508 | 1.1049154 | 1.1531691 | 1.0436718 |
| cazy | ESM2 | E | -0.024297489 | 0.098478907 | 0.11041591 | 1.1212138 |
| peptidase | L1-conditioned NCA | A | 0.064518556 | 1.1100349 | 1.234108 | 1.1117741 |
| peptidase | L1-conditioned NCA | B | 0.066349693 | 1.1255625 | 1.2498609 | 1.1104323 |
| peptidase | L1-conditioned NCA | C | 0.066349693 | 1.1255625 | 1.2498609 | 1.1104323 |
| peptidase | L1-conditioned NCA | D | 0.063575283 | 1.1402399 | 1.2593003 | 1.1044169 |
| peptidase | L1-conditioned NCA | E | 0.063575283 | 1.1402399 | 1.2593003 | 1.1044169 |
| peptidase | Direct NCA | A | -0.013070991 | 1.1109089 | 1.13796 | 1.0243504 |
| peptidase | Direct NCA | B | -0.013618625 | 1.1285838 | 1.1554247 | 1.0237828 |
| peptidase | Direct NCA | C | -0.013618625 | 1.1285838 | 1.1554247 | 1.0237828 |
| peptidase | Direct NCA | D | -0.0064067836 | 1.1445837 | 1.1688899 | 1.0212359 |
| peptidase | Direct NCA | E | -0.0064067836 | 1.1445837 | 1.1688899 | 1.0212359 |
| peptidase | ESM2 | E | -0.050945494 | 0.12892354 | 0.13631332 | 1.0573191 |

## 产物与校验

本记录包含数值快照，随 Git 保存；以下 outputs 路径仅在保留本地实验产物时可访问，克隆代码不会自动获得图片和 embedding。
- `outputs/centroid-tests.html`：最初 20 组索引。
- `outputs/centroid-comparison/index.html`：NCA 五版本对比。
- `outputs/centroid-selected-k/`：最终三路线图（含 ESM2），PNG/PDF/SVG，k=1、3、5、10、15。
- 每组 `artifacts/<route>/metrics/purity_by_family.csv` 记录逐 family 的实际 k。
- 两系统最终 E 版本三条路线的 family 集合已核对一致：CAZy 416，Peptidase 259。

以下记录各原始指标表的完整哈希。旧对照代码已从正式 workflow 移除；这些表和本文件保留历史结果，不应使用新代码覆盖旧对照版本。

- `outputs/cazy/_versions/centroid-pca-k50/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `de25e039c1548377d27612dfc6c8fc84ef6a1ba2f23d0984266e4df0f38e0aa7`
- `outputs/cazy/_versions/centroid-l2-k50/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `01aa17dfc1d010931a298c7ce0c127e92ec2895afdc13a45816dd2c9bd47fae4`
- `outputs/cazy/_versions/centroid-l2-cap/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `2c7ea73d282414c79540cc845babe8ed49ef78f971581978d01977ba35c76ff1`
- `outputs/cazy/_versions/centroid-l2-all/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `81ab9aa435dfc03a94e4503d572a33fe32b12f4ea02e48b319d66eec6c3c6667`
- `outputs/cazy/_versions/centroid-l2-all-fixed/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `31a6086bd59da1d315b851b88b5a4ef650b83ebaf9efbdbe89ccaddeaaddf4dc`
- `outputs/cazy/_versions/centroid-pca-k50/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `c37fbdee203740dde74892d9e1ea92cf431c1805bfcbde81f2b4705cff011987`
- `outputs/cazy/_versions/centroid-l2-k50/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `f40572b6bd8775a9e164f2527b73fa5329511b4e02c0d2a0d698e0b730758258`
- `outputs/cazy/_versions/centroid-l2-cap/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `e1cd9d11b732831ab33fc1150aeb52251f69ecac940997f9c6c46b51e6378f67`
- `outputs/cazy/_versions/centroid-l2-all/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `34911cace69d0a10b270a1f7008767d1b22ead57d6a2e9e1d1d7f0ac05568fd1`
- `outputs/cazy/_versions/centroid-l2-all-fixed/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `aa969a08d894d37c3d3d9f774bc71859e99a134e87f5efe68ba9eb3ff332c2be`
- `outputs/cazy/_versions/centroid-l2-all-fixed/centroid/tables/esm2/metrics.csv` — SHA-256 `5a6afefd9df74171d7e8755fcc84f15e7d07d0d9bb60650540bcbf17ac9882a5`
- `outputs/peptidase/_versions/centroid-pca-k50/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `44da9e69d8d641a0343e4047e9082bcbd6b78a0c5eece8aa9d195a20badf2777`
- `outputs/peptidase/_versions/centroid-l2-k50/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `e764c631a560ed01468b82037399271cc0e9f7fe410a14db24e3c078191b5bb9`
- `outputs/peptidase/_versions/centroid-l2-cap/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `b2e55e801e1daeb312b93667655a3618d471b164df34a933b8d61be00805e51e`
- `outputs/peptidase/_versions/centroid-l2-all/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `58a00156c8824bb5892f7a156985e7a2c1221deab77d52d19088e862868f7cf4`
- `outputs/peptidase/_versions/centroid-l2-all-fixed/centroid/tables/esm2__l1-ft-ce__l2-frozen-nca/metrics.csv` — SHA-256 `4056c995d946a33ad10bf495afdb876b97a5f272d62237a1a03175d20cb27d68`
- `outputs/peptidase/_versions/centroid-pca-k50/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `c65d72e6d5442b500e3c87f06ace254b9219b830f19ebded9458146f05d7dfac`
- `outputs/peptidase/_versions/centroid-l2-k50/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `76f8462758b6729fae1eda8d0c0c6fefbf1877d6e81c8e5636a1369a6d5fac3c`
- `outputs/peptidase/_versions/centroid-l2-cap/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `e44f5d4cff70652e689e13a9208c323175d3568c4bf048b8e0b9c4cacfd1adc6`
- `outputs/peptidase/_versions/centroid-l2-all/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `0d6e98d1a2c4574fd7a34f504b99b2b677cde772c9a2ac2eef347df37ea4d837`
- `outputs/peptidase/_versions/centroid-l2-all-fixed/centroid/tables/esm2__l2-frozen-nca/metrics.csv` — SHA-256 `74c480dc951c971a7858f372ac7176ae81873ac2a1ee7e40ce68747741ddb083`
- `outputs/peptidase/_versions/centroid-l2-all-fixed/centroid/tables/esm2/metrics.csv` — SHA-256 `c8b947b66c6e8fd42191a55c661befaed38b84f6e1064723ab681803ddc2f52a`
