# Methods

## Input spaces and roles

All proteins are L2-normalized in their native embedding spaces, using float32 arrays. ESM2 has 1,280 dimensions; Direct NCA and L1-conditioned NCA each have 256. No dimensionality reduction is applied to metric calculations; the local t-SNE/MDS figures are separate visualizations. Models and training references are fixed throughout the evaluation.

Train proteins supply known-family centroids and the protein kNN reference pool. Held-out families are absent from train. Only test proteins whose family occurs in train are eligible for known calibration/evaluation. Within each eligible family, sort IDs by the SHA256 digest of `42`, a literal tab character, and the sequence ID. Assign the first floor(n/2) proteins to calibration and the rest to known evaluation; singleton families therefore enter evaluation only. Align all arrays by sequence ID and sort each role lexically by ID. Trained embeddings and the independence of the supplied test set are inputs to this evaluation; the workflow does not retrain models or establish training provenance.

## Family-centroid NAE

For known family $g$, form the float64 arithmetic mean of its normalized training proteins:

$$
\mu_g=\frac{1}{n_g}\sum_{i\in g}\tilde z_i.
$$

Centroids are not normalized again. Each held-out protein queries all known-family centroids by Euclidean distance. Ties follow lexical known-family order. If $g_j(x)$ is the family of the jth nearest centroid and $c$ denotes the parent class, define

$$
h_M(x)=\sum_{j=1}^{M}\mathbf 1\{c(g_j(x))=c(x)\},\qquad
\mathrm{NAE}_M(x)=\frac{N h_M(x)-M N_c}{N\min(M,N_c)-M N_c},
$$

where $N$ is the number of known families and $N_c$ the number in the query's parent class. 0 is the chance expectation and 1 the attainable maximum; negative scores are not clipped. The raw proportion $p_M=h_M/M$ (formerly the main metric, parent support) uses the same neighbors and is kept in `tables/supplement/`.

Average within each held-out family and then equally across the $F=21$ held-out families:

$$
S_{f,M}=\frac{1}{n_f}\sum_{x\in f}\mathrm{NAE}_M(x),\qquad S_M=\frac{1}{F}\sum_f S_{f,M}.
$$

Queries remain individual proteins. No held-out centroid, parent prefilter, or neighbor removal is used. The calculation grid is $M=1,3,5,10,15,20,50$. The main curve displays $M=1,3,5,10,15$; sensitivity panels display $M=1,3,5,10,20,50$. $M$ must be below the number of known families, where NAE is undefined. $M>N_c$ is allowed: NAE can still reach 1, whereas raw support is capped at $\min(1,N_c/M)$.

For 95% pointwise intervals, draw 21 family indices with replacement 50,000 times using NumPy's default RNG, seed 42, from lexical held-out-family order. Use the same draws across models and neighborhood sizes. Report the 2.5th and 97.5th percentiles of resampled macro means. Paired differences are formed before averaging. These are pointwise intervals, not simultaneous bands. Comparisons between native spaces do not isolate dimensionality from training effects.

## Rejection score and calibration

For every rejection-enabled model (now ESM2 raw and both NCA routes), use exact `faiss.IndexFlatL2` search with float32 normalized embeddings, the full training reference (92,416 CAZy or 157,161 Peptidase proteins), and Euclidean distances obtained by square-rooting nonnegative squared distances. The rejection score is the distance to the kth training protein, with $k=10$:

$$
s_k(x)=\|\tilde z_x-\tilde z_{(k)}\|_2.
$$

It is a protein-neighbor score. Per-model threshold $\tau$ is the global protein-weighted 95% quantile of the 13,105 calibration scores, using `numpy.quantile(method="higher")`. Scores equal to the threshold are accepted; scores strictly larger are rejected. Scores are saved to CSV and reloaded before downstream calculations, so the reported thresholds and decisions share the same persisted precision.

On the independent known evaluation set of size $N_K$, known acceptance is protein-weighted:

$$
A(\tau)=\frac{1}{N_K}\sum_{i=1}^{N_K}\mathbf 1\{s_k(x_i)\leq\tau\}.
$$

Held-out rejection averages family-specific rejection rates equally:

$$
R(\tau)=\frac{1}{F}\sum_f\frac{1}{n_f}\sum_{x\in f}\mathbf 1\{s_k(x)>\tau\}.
$$

The calibration target is 95%; observed independent evaluation acceptance need not equal 95%, and need not be identical across models. No threshold is selected from held-out or evaluation outcomes. ESM2 raw is also evaluated using its independent, unshuffled test embeddings; each model receives its own calibration threshold.

## Neighbourhood Isolation Excess (NIE)

NIE places the same score $s_k$ on the scale of the $n$ calibration proteins $c_i$, with ties counted one half:

$$
U_k(x)=\frac{1}{n}\sum_i\left[\mathbf 1\{s_k(c_i)<s_k(x)\}+\tfrac12\mathbf 1\{s_k(c_i)=s_k(x)\}\right],\qquad
\mathrm{NIE}_k(x)=2U_k(x)-1\in[-1,1].
$$

0 is the median known protein and 1 is farther than every calibration protein. Each model and $k$ uses its own calibration distances. Held-out values are averaged within family, then equally across families; $(\overline{\mathrm{NIE}}+1)/2$ equals the family-weighted AUROC of held-out against **calibration** proteins, which the package checks with scikit-learn to $10^{-12}$. The AUROC of the acceptance–rejection curve uses **known-evaluation** proteins instead, so the two differ slightly. $U_{10}>0.95$ ($\mathrm{NIE}_{10}>0.90$) reproduces the calibrated rejection decision; `n_rank_threshold_mismatches` in `nie_summary.csv` counts any exceptions caused by ties. Intervals come from the bootstrap below: mid-ranks are recomputed against each resampled calibration set and averaged over the same held-out family sample.

## Acceptance–rejection curves

Scan the union of known-evaluation scores, held-out scores, the calibrated threshold, and both infinite endpoints. Compute empirical $A(\tau)$ and $R(\tau)$ at each threshold and connect these observed points without smoothing. Mark the calibrated point using its actual evaluation coordinates. The dashed vertical line at 95% is only an evaluation-acceptance reference.

The full area $\int_0^1 R(A)\,dA$ equals weighted ROC-AUC with held-out proteins as positives, equal known-protein weights, and held-out weights $1/n_f$. The package verifies this independently with scikit-learn. The 90–100% plot is a zoom of the same curve and displays the full-range AUROC, not a partial area.

## Calibration-inclusive rejection intervals

Use 2,000 paired resamples with a fresh NumPy default RNG seeded at 42. Calibration families are ordered lexically; IDs within them follow the sorted role table. For each replicate:

1. Resample calibration protein IDs with replacement within each calibration family, retaining each family's sample count. Share the sampled IDs across models.
2. Recompute each model's global protein-weighted 95% threshold with the same `higher` convention.
3. Compute the rejection rate of every held-out family at the new threshold.
4. Sample 21 held-out families with replacement in lexical family order, using the same family sample for all models; average their rejection rates.

Report percentile 95% intervals for each model and for the paired difference. Points are original estimates, not bootstrap means. Calibration and held-out resampling use the stated order each replicate, making RNG consumption reproducible. No additional within-held-out-family protein sampling occurs. These intervals condition on trained models, training references, and calibration-family identities and counts; they do not account for retraining or sequence-cluster dependence.

## Paired family effects

For each held-out family, calculate L1-conditioned minus Direct centroid NAE at $M=10$, and the rejection difference at each model's calibration-only 95% threshold. Counts, family identities and parents must match across metrics. The top row is the arithmetic family-macro mean difference with its paired CI. The NAE CI uses the parent bootstrap; the rejection CI uses the calibration-inclusive bootstrap. Rejection differences are plotted in percentage points and stored as fractions; NAE differences are plotted as stored.

Families are grouped GH, GT, CBM, PL, CE, AA, then sorted within group by rejection difference, with the numeric family suffix breaking ties. Green/red/gray encode positive/negative/zero point estimates and do not indicate family-specific significance.
# v1.1：统一完整 train reference

2026-11-23 扩展：局部 t-SNE/MDS、k sensitivity、M sensitivity 和配对具体值图已纳入同一包。
三种用途都使用完整 92,416 条 train；校准使用独立 test 划分。局部图不再继承旧 82,372 条 reference 划分。

Parent 计算网格为 $M=1,3,5,10,15,20,50$，原三模型曲线仍显示 $1,3,5,10,15$，
敏感性图显示 $1,3,5,10,20,50$。大 $M$ 允许超过同 class 的 known-family 数量 $N_c$，
NAE 按可达最大值归一；原始比例的上限为 $\min(1,N_c/M)$。Rejection 网格为 $k=1,3,5,10,20,50$，
各模型各 k 独立校准，主配对图和局部接受/拒绝标记仍使用 $k=10$。

局部图按 held-out cohort 到各 known-family 代表蛋白的平均欧氏距离取最近 10 个家族。
代表为完整 train 家族内距算术均值最近的真实蛋白；不是质心 NAE 使用的均值向量。
选中家族的全部 train 和全部 held-out 蛋白参与独立拟合。共用轴范围是显示设置，
不改变原始坐标，也不意味着独立 t-SNE 的二维距离可直接跨模型解释。

## Peptidase extension

The same protocol applies to catalytic type/family labels: 259 known families, 10 held-out families (1,994 proteins), and 19,549 independent test proteins split into 9,722 calibration and 9,827 known evaluation proteins. Replace CAZy cohort sizes above with these counts. All three models receive rejection and local analyses. Paired contrasts remain L1-conditioned minus Direct NCA; adding raw does not redefine that contrast. Local figures have one panel per rejection-enabled model, with a common display range within each held-out family.
