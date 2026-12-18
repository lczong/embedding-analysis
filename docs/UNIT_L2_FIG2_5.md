# Fig. 2–5 原生行 L2 欧氏生产与复核

入口为 `workflows/unit_l2.py`。生产版直接调用 `performance.nearest`、`boundary.frozen`、`multilabel.control` 与共享的 `probe_space.fit_space`。原有依赖已归档报告和 PCA 的工作流继续可用。算例以 GPFS 平级仓库为根目录，依赖锁定的 T016 输入清单、P2 采样与 P3 数据，使用 `embedding-analysis/.venv` 和 Arial。没有训练、模型推理、二维降维或 NAE 计算步骤。

## 从独立 worktree 重现

以下命令在新版本目录运行。默认生产版本名为 `t018_unit_l2_fig2_5`。已有版本请改用未占用的 `T018_VERSION`。先提交计算，再等两个数组的十个作业全部完成。重新生成的 ZIP 以版本名区分，已有文件会拒绝覆盖。

```bash
set -eu
export T018_VERSION=t018_repeat_01
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
out="../embedding-analysis/outputs/_versions/$T018_VERSION"
py=../embedding-analysis/.venv/bin/python
mkdir "$out"
mkdir "$out/logs"
date -u --iso-8601=ns > "$out/logs/start"
sbatch --array=0-1 --output="$out/logs/%A_%a.log" workflows/unit_l2.slurm
sbatch --array=2-9 --cpus-per-task=16 --output="$out/logs/%A_%a.log" workflows/unit_l2.slurm
```

每个作业默认双口径。单项计算可使用 `python workflows/unit_l2.py cazy performance --mode unit_l2`。performance 可选 `raw`，探针可选 `pca100`。单项计算独立指定新版本，完整交接使用默认的双口径。输入路径按 provenance 和 P2/P3 清单解析，校验物理路径与 SHA256。P2 每个角色按采样清单取 3,145 个 ID，Peptidase OOD 固定为 `probes/non-peptidase-test_protein.embeddings.csv`。

```bash
export PYTHONPATH=src
"$py" -m unittest discover -s tests -v > "$out/logs/tests_tests.log" 2>&1
"$py" -m unittest discover -s paper/tests -v > "$out/logs/paper_tests.log" 2>&1
"$py" workflows/unit_l2_tables.py
"$py" workflows/unit_l2_render.py
"$py" workflows/unit_l2_diff.py
"$py" workflows/unit_l2_release.py --since "$(cat "$out/logs/start")" --check-only
# 逐图审阅后，在代码已提交的干净 worktree 封包
"$py" workflows/unit_l2_release.py --since "$(cat "$out/logs/start")"
```

## 表与图的读法

- 1-NN 的列值是百分数，锚点以 0–1 比例验证。按 reference ID 字典序打破平票。L0 的连续值为最近负类距离占正负最近距离之和的比例，双零取 0.5。按 train 家族量分箱，保留来自箱外的假阳性。空箱记 N/A。根目录报告保留两位小数，模式目录保留完整精度。
- 探针按原生 float32 行 L2 归一化。Silhouette 按 512 行分块，仅报告目标组。BAS 使用单类 train 算术均值质心，不做二次归一化。单类对照表以 `unit_l2_` 和 `pca100_` 并列，平票计半，先等权平均两类 test，再等权平均六个主图组合。
- 对照图的左侧由旧报告或 GPFS P2/P3 原始表复绘。两侧共用 `configs/unit_l2_panels.json` 的范围，保留全部尾部。新图与独立图例用论文的 `render_panel` 入口，样式和选样来自原始 figure JSON。禁止在这里调用会刷新正式预览的命令。
- 差异表的 `old` 和 `delta` 使用全精度 raw 或 PCA100。`old_panel` 与 `panel_delta` 对应图上采用的旧报告值或 PCA100 值。1-NN 的变化单位为百分点。探针标题比较组中位数。额外含均值、全部双类胜率和两类 test 中位数。空白 panel 是随附对照，包含 ESM2 探针和分箱。`route_rank` 只比较微调层级或同一任务的 1-NN 方法，`all_route_rank` 还含探针 ESM2，`group_rank` 比较同一路线下的组。降序并列取最小名次，`*_changed_peers` 包括打破或形成平票的对象。`sign_flip` 标记跨零，`cross_half` 标记胜率跨 0.5。
- `manifest.json` 汇集测试、环境、输入哈希、运行时间、T016 误差、绘图范围与正式路径检查。ZIP 含表、图、独立图例、并排对比和清单，不打包原始 embedding。
