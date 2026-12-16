"""Draw review panels and pack the small result tables for offline verification."""
import hashlib
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from t016_summary import A, B, C, D, OUT, SYSTEMS, MAIN, ROUTES

COLORS = ['#ba5424', '#067972']
FIG = OUT/'figures'


def panels(title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained', sharex=True)
    fig.suptitle(title, fontsize=15, weight='bold')
    for ax, name in zip(axes, ['CAZy', 'Peptidase']):
        ax.set_title(name, loc='left', weight='bold', color='#1d3542')
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='x', color='#dae2e5', linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    return fig, axes


def save(fig, axes, stem):
    for ax in axes:
        ax.legend(loc='upper center', bbox_to_anchor=(.5,-.17), ncol=2, frameon=False)
    fig.savefig(FIG/(stem+'.png'), dpi=175)
    plt.close(fig)


def plot():
    FIG.mkdir(exist_ok=True)
    fig, axes = panels('Test 1-NN  |  Change after row normalization')
    for s, ax in zip(SYSTEMS, axes):
        data = pd.read_csv(A/'raw_vs_l2_1nn_summary.csv').query('system == @s')
        y = np.arange(len(data))
        ax.axvline(0, color='#30475a', lw=.8)
        for i, metric in enumerate(['accuracy','macro_f1']):
            v = data['delta_pp_'+metric]
            ax.barh(y+i*.34, v, height=.31, color=COLORS[i], label=['Accuracy','Macro-F1'][i])
        ax.set_yticks(y+.17, [f'{level}   {m}' for level, m in zip(
            data.level, ['ESM2','FT','ESM2','FT','ESM2','FT','Direct','L1c'])])
        ax.invert_yaxis()
        ax.set_xlabel('Normalized − raw (percentage points)')
    save(fig, axes, 'part_a_1nn_delta_bar')
    for boundary in [True, False]:
        file = B/'boundary_silhouette_comparison.csv' if boundary else C/'bas_single_class_test_control.csv'
        title = ('Boundary probes  |  Median silhouette' if boundary else
                 'L1 BAS  |  Probability that a dual-class score exceeds a single-class score')
        fig, axes = panels(title)
        for s, ax in zip(SYSTEMS, axes):
            data = pd.read_csv(file).query('system == @s')
            if boundary:
                data = data.pivot(index=['route','group'],columns='mode',values='median')
                data = data.loc[[(r,g) for r in ROUTES[1:] for g in ['ood','shuffled','idr']]]
                names = [f'L{j}   {label}' for j in range(3) for label in ['OOD','Shuffled','IDR']]
                ax.set_xlabel('Silhouette')
            else:
                data = data[data.route == ROUTES[2]].pivot(
                    index='group',columns='mode',values='auc_multi_above_single').loc[MAIN[s]]
                names = MAIN[s]
                ax.axvline(.5, linestyle=':', color='#1d3542')
                ax.set_xlim(.32,1.02)
                ax.set_xlabel('Probability, equal weight per single class')
            y = np.arange(len(data))
            ax.hlines(y, data.pca, data.native, color='#97a6b0', lw=2)
            ax.scatter(data.pca,y,color=COLORS[0],label='PCA100', marker='s', zorder=3)
            ax.scatter(data.native,y,color=COLORS[1],label='Native L2', zorder=3)
            ax.set_yticks(y,names)
            ax.invert_yaxis()
        save(fig, axes, 'part_b_silhouette_pca100_vs_native' if boundary else 'part_c_bas_pca100_vs_native')
    fig, axes = panels('Family centroids  |  Paired NAE difference and 95% bootstrap interval')
    for s, ax in zip(SYSTEMS, axes):
        data = pd.concat([pd.read_csv(D/f'centroid_norm_sensitivity_fig{n}.csv').assign(fig=n)
                          for n in [5,6]]).query("system == @s and model == 'L1c-Direct'")
        y = np.arange(len(data))
        ax.axvline(0, color='#30475a', lw=.8)
        for i, mode in enumerate(['raw','unit']):
            x = data[mode+'_mean']
            ax.errorbar(x, y+i*.31, xerr=[x-data[mode+'_ci_lo'], data[mode+'_ci_hi']-x],
                        fmt='so'[i], markersize=4, capsize=2, lw=1.3, color=COLORS[i],
                        label=['Arithmetic mean','Unit centroid'][i])
        ax.set_yticks(y+.155, [f'Fig. {n}   {k:2d}' for n,k in zip(data.fig,data.k)])
        ax.invert_yaxis()
        ax.set_xlabel('L1c − Direct')
    save(fig, axes, 'part_d_centroid_norm_sensitivity')


def pack():
    dest = OUT/'T016_review.zip'
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file() and f.suffix in {'.csv','.gz','.png','.json','.log'}:
                z.write(f, f.relative_to(OUT))
        z.write(Path(__file__).with_name('t016_check_paper.py'), 't016_check_paper.py')
    with zipfile.ZipFile(dest) as z:
        if z.testzip():
            raise ValueError('Invalid review archive')
    dest.with_suffix('.zip.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')


if __name__ == '__main__':
    plot()
    pack()
