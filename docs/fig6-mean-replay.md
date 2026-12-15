# Fig. 6 mean-distance replay

Set `experiments.held_out.distance_aggregation` to `mean` for a fresh analysis.
The default `kth` retains the original scoring rule. Both use exact Euclidean
neighbours. The cache key includes the aggregation rule. Each k uses its own
known-calibration distribution.

For the GPFS review, use the following commands from this worktree with the
embedding-analysis environment active. They read the published statistics and
T009a full kNN caches. They replace only the T015 version directories' products
and the T015 review archive. No inference, local layouts or centroid scores are
computed. Use new version names before adapting this to another review.

```bash
set -e
export PYTHONPATH="$PWD/src"
base="$(realpath ../embedding-analysis/outputs)"
for system in cazy peptidase
do
    python -m embedding_analysis.experiments.held_out.mean_replay "$base/$system"
    python -m embedding_analysis.experiments.held_out.mean_figures "$base/$system" main
    python -m embedding_analysis.experiments.held_out.mean_figures "$base/$system" support
done
python -m embedding_analysis.experiments.held_out.mean_review "$base"
```

The review command checks T009a estimates, paired intervals, threshold counts,
figure hashes and exact survival integrals. For an inclusive survival function
use the right endpoint on each interval. The top axis shows calibration rank.
The acceptance–rejection panel uses measured independent evaluation acceptance,
so its markers can fall slightly to either side of 95%. Empty size bins have
zero counts and undefined rates. A successful audit applies to these inputs
only. With finite calibration samples or ties, check the threshold equivalence
again before interpreting the point at +0.90 as R95.
