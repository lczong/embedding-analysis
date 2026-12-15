"""Shared paired absolute-value panels for baseline and sensitivity figures."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .config import load_style
from .plot_common import configure_font, paired_family_order, save_figure
from .results import Results
from .validation import write_json

# title, axis label, lowest tick, tick step, tick scale, value format
METRICS = {
    'rejection': ('Held-out rejection: k = {}', 'Rejection rate (%)', 0., .2, 100, '{:.1%}'),
    'nie': ('Mean NIE: k = {}', 'Mean NIE', 0., .2, 1, '{:+.2f}'),
    'centroid_nae': ('Family-centroid NAE: M = {}', 'Family-centroid NAE', -1., .5, 1, '{:+.2f}'),
}

LABELS = {'rejection': 'rejection', 'nie': 'mean NIE', 'centroid_nae': 'family-centroid NAE'}


def axis_floor(metric, *tables):
    """Lowest tick: the metric default, or lower when an unclipped value falls below it."""
    _, _, low, step, _, _ = METRICS[metric]
    smallest = min(table[[f'direct_{metric}', f'conditioned_{metric}']].min().min() for table in tables)
    return min(low, np.floor(smallest/step + 1e-9)*step)


def panel(ax, data, k, *, style, fontsize=10, metric='rejection', low=None):
    title, xlabel, _, step, scale, fmt = METRICS[metric]
    low = axis_floor(metric, data) if low is None else low
    blue, red = style['absolute_colors']['baseline'], style['absolute_colors']['conditioned']
    y = np.arange(len(data))
    direct, conditioned = data[f'direct_{metric}'].to_numpy(), data[f'conditioned_{metric}'].to_numpy()
    for row in y:
        if row % 2 == 0:
            ax.axhspan(row-.5, row+.5, color='#F6F7F9', zorder=0)
    boundaries = np.flatnonzero(data.cazy_class.to_numpy()[1:] != data.cazy_class.to_numpy()[:-1]) + .5
    for boundary in boundaries:
        ax.axhline(boundary, color='#CFD3D8', lw=.9, zorder=1)
    ax.hlines(y, np.minimum(direct, conditioned), np.maximum(direct, conditioned), color='#B5BBC2', lw=2.1, zorder=2)
    ax.scatter(direct, y, s=68, facecolors='white', edgecolors=blue, linewidths=1.7, zorder=3)
    ax.scatter(conditioned, y, s=29, marker='D', c=red, edgecolors='white', linewidths=.35, zorder=4)
    span = 1 - low
    for row, a, b in zip(y, direct, conditioned):
        ax.text(1+.14*span, row, fmt.format(a), color=blue, ha='center', va='center', fontsize=fontsize)
        ax.text(1+.40*span, row, fmt.format(b), color=red, ha='center', va='center', fontsize=fontsize)
    for pos, label, color in [(1+.14*span, 'Direct', blue), (1+.40*span, 'From L1', red)]:
        ax.text(pos, -1.05, label, ha='center', va='center', color=color, weight='bold', fontsize=fontsize)
    ax.axvline(1+.055*span, color='#D9DDE2', lw=.8)
    if low < 0:
        ax.axvline(0, color='#999999', ls='--', lw=.9, zorder=1)
    ticks = np.arange(round(span/step)+1)*step + low
    ax.set_xticks(ticks, [f'{round(t*scale, 6):g}' for t in ticks])
    ax.set_xlim(low-.035*span, 1+.54*span)
    ax.set_ylim(len(data)-.4, -1.6)
    ax.set_yticks(y, [f'{r.cazy_family}  (n={r.n})' for r in data.itertuples()])
    for tick, cls in zip(ax.get_yticklabels(), data.cazy_class):
        tick.set_color(style['class_colors'][cls])
        tick.set_fontsize(fontsize)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.set_title(title.format(k), loc='left', fontsize=14, weight='bold', pad=17)
    ax.set_xlabel(xlabel, loc='left', labelpad=10)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_bounds(low, 1)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#E5E7EB', lw=.6)


def plot_absolute(output, style_path, *, destination=None):
    output = Path(output)
    destination = Path(destination or output)
    style = load_style(style_path)
    results = Results(output, 'statistics')
    config = results.audit('analysis_config.json')
    def read(name):
        return results.csv(f'tables/{name}')
    paired = paired_family_order(read('paired_family_effects.csv'), style['class_order'])
    blue, red = style['absolute_colors']['baseline'], style['absolute_colors']['conditioned']
    configure_font(style['font'])
    models = [config['comparison'][key] for key in ['baseline','conditioned']]
    plt.rcParams.update({'font.family':style['font'],'font.size':10})
    exports = []
    def finish(fig, relative, title, note):
        fig.suptitle(title,fontsize=18,weight='bold',y=.975)
        handles = [Line2D([],[],marker='o',markerfacecolor='white',markeredgecolor=blue,
                         markeredgewidth=1.7,linestyle='',markersize=8,label=style['models'][models[0]]['label']),
                   Line2D([],[],marker='D',color=red,linestyle='',markersize=6,label=style['models'][models[1]]['label'])]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.947),ncol=2,frameon=False)
        fig.text(.5,.025,note,ha='center',fontsize=9,color='#555555')
        fig.text(.5,.009,'Same family order throughout; full training reference; lines connect the two model values.',ha='center',fontsize=9,color='#555555')
        exports.append(save_figure(fig, destination, f'figures/{relative}', style['dpi'],
                                   formats=('pdf', 'svg') if config.get('distance_aggregation') == 'mean' else ()))
    for metric, name, right_note in [
            ('rejection','paired_absolute_values.png',f"Rejection: k={config['rejection_k']}, {config['calibration_target']:.0%} calibration."),
            ('nie','paired_absolute_values_nie.png',f"NIE: k={config['rejection_k']}, 0 = median known calibration protein, 1 = farther than all of them.")]:
        fig,axes = plt.subplots(1,2,figsize=(15,11))
        panel(axes[0],paired,config['paired_parent_M'],style=style,metric='centroid_nae')
        panel(axes[1],paired,config['rejection_k'],style=style,metric=metric)
        fig.subplots_adjust(left=.105,right=.985,top=.865,bottom=.09,wspace=.34)
        finish(fig,name,f'Held-out families: family-centroid NAE and {LABELS[metric]} values',
               f"NAE: M={config['paired_parent_M']}, all known families as candidates, 0 = chance. {right_note}")
    for kind, sizes, table, metric, symbol in [
        ('k_sensitivity',config['rejection_ks'],read('k_sensitivity_per_family.csv'),'rejection','k'),
        ('k_sensitivity_nie',config['rejection_ks'],read('k_sensitivity_per_family.csv'),'nie','k'),
        ('m_sensitivity',config['sensitivity_M'],read('m_sensitivity_per_family.csv'),'centroid_nae','M')]:
        panels = {}
        for size in sizes:
            data = paired[['cazy_class','cazy_family','n']].copy()
            for model,prefix in zip(models,['direct','conditioned']):
                sub = table[(table.model==model)&(table[symbol]==size)].set_index('cazy_family').loc[data.cazy_family]
                np.testing.assert_array_equal(sub.n.to_numpy(),data.n.to_numpy())
                data[f'{prefix}_{metric}'] = sub['nae' if metric == 'centroid_nae' else metric].to_numpy()
            panels[size] = data
        note = {'rejection': f"Each k and model independently calibrated to {config['calibration_target']:.0%} known acceptance.",
                'nie': 'Each k and model ranked against its own known calibration distances; 0 = median known protein.',
                'centroid_nae': f"0 = chance, 1 = the maximum attainable for the {style['parent_label'].lower()} at this M; scores are not clipped."}[metric]
        low = axis_floor(metric, *panels.values())  # one axis for every size
        for size,data in panels.items():
            fig,ax = plt.subplots(figsize=(9,11))
            panel(ax,data,size,style=style,metric=metric,low=low)
            fig.subplots_adjust(left=.21,right=.98,top=.865,bottom=.09)
            finish(fig,f'{kind}/{symbol}{size:02d}_per_family.png',f'Held-out families: {LABELS[metric]} values',note)
        width = max(9, 7.2 * len(sizes))
        fig,axes = plt.subplots(1,len(sizes),figsize=(width,11),squeeze=False)
        axes = axes.ravel()
        for ax,size in zip(axes,sizes):
            panel(ax,panels[size],size,style=style,fontsize=9,metric=metric,low=low)
        fig.subplots_adjust(left=max(.039, 1.68 / width),right=.995,top=.865,bottom=.09,wspace=.38)
        finish(fig,f'{kind}/all_{symbol}_per_family.png',f'{LABELS[metric][0].upper()+LABELS[metric][1:]} across neighborhood sizes',note)
    write_json(destination/'artifacts/audit/absolute_figure_manifest.json',dict(outputs=exports,input_sha256=results.read_inputs))
