# T017 · Discovery metrics benchmark

GPFS internal review. The experiment branch starts at dev c903b9a. All writes go to the T017 pilot and its handoff archive. No inference or NAE scoring. The production code, config and output trees remain unchanged.

## Reproduction

Run from ea-discovery-metrics-benchmark. The sibling embedding-analysis checkout supplies .venv, the registered formal input paths, normalized data and read-only T009a/T015 caches. The parent of CAZy-Project supplies envs/leiden. The sibling rumen-discovery and caagent-workflow-v1 supply T010 and T013 inputs. Each Slurm array has six elements in CASES order. Run the stages in order, checking successful exit before proceeding. Rerunning replaces the pilot files. The summary and package commands run once.

```sh
set -eu
out=../embedding-analysis/outputs/_versions/pilot_t017_discovery_metrics_benchmark
mkdir -p "$out/logs"
job=workflows/discovery-metrics-benchmark.slurm
sbatch --wait "$job" prepare
sbatch --wait --cpus-per-task=6 "$job" graphs
sbatch --wait --cpus-per-task=4 "$job" stress
sbatch --wait --cpus-per-task=4 "$job" mixed
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=../embedding-analysis/.venv/bin/python
"$py" -m unittest discover -s tests -v > "$out/logs/tests.log" 2>&1
"$py" -m unittest discover -s paper/tests -v > "$out/logs/paper.log" 2>&1
"$py" workflows/discovery-metrics-benchmark.py summary 0
"$py" workflows/discovery-metrics-benchmark.py package 0
```

## Reading the bundle

Start with figures/ and tables/. Each system and model directory holds the underlying tables and source hashes. Query rows are zero-based in queries.csv.gz. labels.npz stores row IDs and assignments. manifest.json covers the archive payload. Intermediate cache/ arrays stay on GPFS.

* **Numerics**. Native row-L2 float32 vectors (ESM2 1280, Direct and L1c 256), exact FlatL2 Euclidean kNN, float64 summaries. T015 calibration uses verified full kNN arrays, mean of ten distances, higher 95th percentile and equal-family R95 and mean NIE. C3 uses all members of each reference family, including singletons, and C4 uses unreprojected means. Pair quantiles use ordered off-diagonal entries. I_relative uses the median of training family means over families of size at least two.
* **Ranking**. Scores increase with priority. E_ext > 1 passes. Failures keep E_ext. Successful gated scores encode ordering as 1 + 1/(1 − I), successful rank scores as 1 + the mean of two within-gate percentile ranks. Numeric changes for these encodings depend on the scale and gate crossing. Ranks use average ties within axes and minimum competition ranks in D. AP is non-interpolated average precision. Top K uses stable order at ties. Undefined AP and AUROC are blank. FPR uses the highest inclusive threshold giving at least 90% recall, which can include failures of the original gate.
* **A**. Each core contains the lowest mean-10 point and min(25, floor(n/2)) other neighbors. Each negative probe is clustered independently. Graphs use self at column zero, exact neighbors, UMAP connectivities, upper triangle, weighted RB Leiden to convergence, seed 42. Only A filters n < 10.
* **B**. The same shuffled pool feeds the two routes. No source labels enter graph construction, ranking or the parent vote. b_eval uses ≥70% single-family purity and ≥50% original family coverage. b_eval_held_share also allows ≥70% aggregate held-out share with dominant family coverage ≥50%. Hungarian matching uses all clustered Old and New targets together. Non-targets stay in the graph and Jaccard union but have no family truth. Unclustered targets count as misses for unconditional ACC, with retained-only ACC and coverage alongside. ARI/NMI on rejected New rows use the same subset across routes. Jaccard includes families with zero recovery.
* **Hierarchy**. Each cluster centroid votes over the ten closest training-family centroids, breaking parent ties by smaller mean distance then name. The three separate criteria use accepted correct 1-NN, rejected correct parent and rejected with failed cluster gate or high pair distance. The latter two decisions can overlap. In b_thresholds, criteria_acc counts correct criteria by true role, criteria_macro_f1 uses overlapping predictions. Exclusive acc and macro_f1 prioritize full rejection, then require the right family or parent for other states. State-only results ignore label correctness. Pair cutoffs use training family quantiles .50 (primary), .75 and .95. These are diagnostic choices.
* **C**. Mask the complete training family for external kNN, C3 and C4. Use n ≥ 15 training plus all held-out families. Use nested samples without replacement per repeat and compare with that repeat's 120. Compute ranks within the resampled panel. Noise adds round(n p/(1−p)) non-targets per family at final fraction p. Recompute panel ranks with fixed A negatives. Positive loss means deterioration. Drift is sample minus baseline. Raw draws, IQRs, Spearman coefficients and unadjusted p values are included.
* **D**. d_core matches each legacy group by maximum member Jaccard, including all original members in the denominator. t010 partitions use the frozen kth-distance pool. mean partitions use U > .95 under mean-10 calibration. Ranks belong to matched clusters and a small overlap weakens interpretation. T013 selections are case checks, not exhaustive labels. No structural or biochemical confirmation follows from a high rank.
