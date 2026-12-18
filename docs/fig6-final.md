# Fig. 6 and S6 rendering

Run in the T022 worktree alongside the original `embedding-analysis` and `NAE` repositories.
The new renderer reads the archived T015 mean-distance tables, T017 family maps and thresholds,
both official local coordinate caches, the T006 k=50 publication triplets and the two plotting configs.
It uses the repository Python environment, including pypdf, Pillow and a discoverable Arial font.

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/mpl" MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
../embedding-analysis/.venv/bin/python -m embedding_analysis.experiments.fig6_final
```

Each run validates upstream hashes, checks the anchors, runs unittest discovery with synthetic fixtures,
and writes a fresh directory under `.cache/t022-*`. Supply `--since 'YYYY-MM-DD HH:MM:SS UTC'`
to extend the file modification audit to the beginning of a session.
Inspect the contact sheet and individual panels, including the crowded A32 group.
The manifest includes the exact data inputs, file and point hashes, test results, geometry,
endpoints, output hashes, environment and timings. For local plots the hash compares
the sorted sequence IDs and both float coordinates with the actual scatter offsets.

Use the following command once for a reviewed build, replacing STAGE with the printed path.

```bash
../embedding-analysis/.venv/bin/python -m embedding_analysis.experiments.fig6_final --release STAGE
```

Release rechecks the source data and artifact hashes. It refuses existing delivery paths, copies
the reviewed files to `outputs/_versions/t022_fig6_final_render` and verifies the ZIP, its members
and SHA256 sidecar under `outputs/handoff`. Subsequent builds can still be reviewed in the cache.

## Reading the panels

- Family-centroid bands use the precomputed equal-family means and bootstrap intervals at M = 1, 3, 5, 10, 15.
- Isolation uses left-continuous steps. Held-out curves weight families equally. Dotted curves weight
  known evaluation proteins equally and can nearly coincide with the dashed chance reference.
  AUROC uses the independent calibration distribution. Markers sit on the actual 95% curve vertices.
- Only known evaluation and held-out families enter the distance maps. The pale region requires
  both x > 1 and y < x. Label offsets leave all positions unchanged.
- Local panels share square limits within each row. Each model has its own projection.
  The color transition is strict at x > 1. Counts report the complete query set despite overplotting.
  ESM2 has no paired shift row, so its header uses the frozen per-family rejection table.
- Arrows start at Direct and end at L1-conditioned. The R95 colors follow the previous 5 percentage
  point tolerance. The continuous x panel uses 0.05 in threshold units as a display convention.
  These tolerances do not define statistical significance.
