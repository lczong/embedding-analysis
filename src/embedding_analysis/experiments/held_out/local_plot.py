"""Paired local maps with matched axes and native-space rejection decisions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
from matplotlib.ticker import MaxNLocator
from threadpoolctl import threadpool_limits
from .local_style import family_label_colors, add_family_labels, add_contour, LABEL_COLOR_NOTE
from .rejection import primary_scores
from .results import Results, validate_local_provenance
from .config import load_style
from .plot_common import configure_font, save_figure
from .validation import require, write_json


def plot_local(output, style_path, *, destination=None):
    output = Path(output)
    destination = Path(destination or output)
    style = load_style(style_path)
    results = Results(output, 'statistics', 'local')
    config, local_config = validate_local_provenance(results)
    path = results.path
    points = pd.read_csv(path('tables/rejection_operating_points.csv')).set_index('model')
    expected = pd.read_csv(path('tables/rejection_per_family.csv')).set_index(['model','cazy_family'])
    models = [m for m, spec in config['models'].items() if spec['rejection']]
    scores = {m: primary_scores(pd.read_csv(path(f'artifacts/scores/{m}/knn_held_out.csv.gz')), config['rejection_k'])
              for m in models}
    families = sorted(expected.index.get_level_values('cazy_family').unique())
    configure_font(style['font'])
    exports, decisions = [], []
    for method in ['tsne','mds']:
        method_label = 't-SNE' if method=='tsne' else 'MDS'
        for case in families:
            panels, helds, diagnostics = {}, {}, {}
            for model in models:
                nodes = pd.read_csv(path(f'artifacts/local/{method}/{case}.{model}.coordinates.csv'))
                require(nodes.loc[nodes.node_role.eq('known_reference'), 'cazy_family'].nunique()
                        == local_config['family_count'], 'Local family count differs from saved configuration')
                panels[model] = nodes
                diagnostics[model] = json.loads(path(f'artifacts/local/{method}/{case}.{model}.diagnostics.json').read_text())
                held = nodes[nodes.node_role.eq('heldout')].merge(scores[model][['sequence_id','score']],on='sequence_id',validate='one_to_one')
                require(len(held)==nodes.node_role.eq('heldout').sum(),'Missing held-out decisions')
                held['threshold'] = float(points.loc[model,'threshold'])
                held['rejected'] = held.score > held.threshold
                np.testing.assert_allclose(held.rejected.mean(),expected.loc[(model,case),'rejection'],atol=1e-12)
                helds[model] = held
                decisions.append(held.assign(model=model,method=method,heldout_family=case))
            all_nodes = pd.concat(panels.values(),ignore_index=True)
            classes = all_nodes.set_index('cazy_family').cazy_class.to_dict()
            known = sorted(set(classes)-{case})
            same = [f for f in known if classes[f]==classes[case]]
            base = np.array(to_rgb(style['class_colors'][classes[case]]))
            colors = {f:'#C9C9C9' for f in known}
            colors.update({f:to_hex(base*(1-w)+w) for f,w in zip(same,np.linspace(.15,.62,len(same)))})
            label_colors = family_label_colors(classes,case,style['class_label_colors'])
            fig,axes = plt.subplots(1,len(models),figsize=(8*len(models),8))
            for ax,model in zip(axes,models):
                nodes,held = panels[model],helds[model]
                refs = nodes[nodes.node_role.eq('known_reference')]
                for family,group in refs.groupby('cazy_family',sort=True):
                    ax.scatter(group.x,group.y,s=8,alpha=.42,color=colors[family],linewidths=0,label=f'{family} (n={len(group)})')
                    if method=='tsne':
                        with threadpool_limits(limits=config['threads']):
                            add_contour(ax,group[['x','y']].to_numpy(),colors[family])
                for rejected,face,edge,lw,label in [(False,'white','black',.8,'Accepted'),(True,'black','white',.35,'Rejected')]:
                    group=held[held.rejected.eq(rejected)]
                    ax.scatter(group.x,group.y,marker='*',s=55,facecolors=face,edgecolors=edge,linewidths=lw,
                               zorder=6 if rejected else 5,label=f'{label} held-out (n={len(group)})')
                ax.set_title(f"{style['models'][model]['label']}\n{refs.cazy_family.nunique()} known families | {len(refs):,} reference + {len(held)} held-out\n"
                             f'Held-out rejected: {int(held.rejected.sum())}/{len(held)} ({held.rejected.mean():.1%})',fontsize=11)
                if method=='mds':
                    d=diagnostics[model]
                    ax.text(.02,.98,f"Stress-1: {d['stress1']:.3f}\nHeld-out-involving: {d['heldout_involving_stress1']:.3f}",
                            transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.8))
                ax.set(xlabel=f'{method_label} 1',ylabel=f'{method_label} 2')
                ax.spines[['top','right']].set_visible(False)
                legend=ax.legend(loc='upper center',bbox_to_anchor=(.5,-.10),ncol=3,fontsize=8,frameon=False,markerscale=1.4)
                for text in legend.get_texts():
                    token=text.get_text().split()[0]
                    text.set_color(label_colors.get(token,label_colors[case]))
                    if token in ['Accepted','Rejected']:
                        text.set_weight('bold')
            bounds=np.array([ax.dataLim.extents for ax in axes])
            lower=bounds[:,:2].min(axis=0)
            upper=bounds[:,2:].max(axis=0)
            pad=np.maximum(upper-lower,1)*.06
            for ax in axes:
                ax.set_xlim(lower[0]-pad[0],upper[0]+pad[0])
                ax.set_ylim(lower[1]-pad[1],upper[1]+pad[1])
                ax.set_aspect('equal',adjustable='box')
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            fig.suptitle(f'{case}: full-train-reference local {method_label} with held-out rejection',fontsize=16)
            fig.text(.5,.925,f"Native-space kNN (k={config['rejection_k']}); {config['calibration_target']:.0%} known calibration acceptance per model.",ha='center',fontsize=10)
            fig.text(.5,.073,f'Matched axes within this family; independent {method_label} fits, no Procrustes alignment.',ha='center',fontsize=9)
            fig.text(.5,.047,LABEL_COLOR_NOTE,ha='center',fontsize=9)
            fig.text(.5,.02,'Filled stars: rejected; open stars: accepted. Full train defines both neighborhoods and rejection; selected families are shown.',ha='center',fontsize=9)
            fig.subplots_adjust(top=.84,bottom=.25,wspace=.23)
            fig.canvas.draw()
            for ax,model in zip(axes,models):
                add_family_labels(ax,panels[model],'x','y',case,label_colors=label_colors)
            fig.canvas.draw()
            for other in axes[1:]:
                np.testing.assert_allclose(axes[0].get_xlim(),other.get_xlim())
                np.testing.assert_allclose(axes[0].get_ylim(),other.get_ylim())
                np.testing.assert_allclose(axes[0].get_xticks(),other.get_xticks())
                np.testing.assert_allclose(axes[0].get_yticks(),other.get_yticks())
                np.testing.assert_allclose(axes[0].get_window_extent().size,other.get_window_extent().size)
            exports.append(save_figure(fig, destination, f'figures/local_{method}_shared_scale/{case}.png',
                style['dpi'], xlim=[float(lower[0]-pad[0]),float(upper[0]+pad[0])],
                ylim=[float(lower[1]-pad[1]),float(upper[1]+pad[1])]))
            print(f'Plotted {method}: {case}',flush=True)
    (destination/'artifacts/local').mkdir(parents=True, exist_ok=True)
    pd.concat(decisions,ignore_index=True).to_csv(destination/'artifacts/local/heldout_plot_decisions.csv',index=False)
    write_json(destination/'artifacts/audit/local_figure_manifest.json',dict(outputs=exports,input_sha256=results.read_inputs,matched_axes=True,rejection_matches_statistics=True))
