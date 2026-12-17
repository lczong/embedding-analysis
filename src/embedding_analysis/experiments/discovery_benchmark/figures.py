"""Static review panels, with separate sensitivity plots for each space."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .prepare import CASES, MODELS, ROOT
from .metrics import METRICS, RAW
from .rumen import CORE

OUT = ROOT/"figures"
NAMES = dict(zip(MODELS,["L1c","Direct","ESM2"]))
SYSTEM = {"cazy":"CAZy","peptidase":"Peptidase"}
COLORS = ["#196e9c","#269c9a","#e7802d","#674a9d","#ad4156","#cd9f38","#546771",
          "#1b3964","#891a4f","#02795f","#bb4d18","#6873bd","#b56395"]


def save(fig, name):
    for fmt in ["png","pdf"]:
        fig.savefig(OUT/(name+"."+fmt),dpi=200,bbox_inches="tight")
    plt.close(fig)


def heat(ax, data, title, palette="YlGnBu", lo=0, font=8):
    values = data.to_numpy(float)
    cmap = mpl.colormaps[palette].with_extremes(bad="#eeeeee")
    ax.imshow(values,cmap=cmap,vmin=lo,vmax=1,aspect="auto")
    ax.set_xticks(range(len(data.columns)), data.columns,rotation=40,ha="right")
    ax.set_yticks(range(len(data)),data.index)
    ax.set_title(title,loc="left",pad=10)
    for (i,j),v in np.ndenumerate(values):
        text = "–" if np.isnan(v) else f"{v:.2f}".replace("0.",".")
        rgb = cmap((v-lo)/(1-lo))
        ax.text(j,i,text,ha="center",va="center",fontsize=font,
                color="white" if np.mean(rgb[:3])<.55 else "#142a38")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def arena_a(data):
    df = data["a_eval"]
    fig,axes = plt.subplots(2,3,figsize=(15,11),layout="constrained")
    for ax,(key,title) in zip(axes.flat,[
        ("auprc","Average precision ↑"),("fpr_core","FPR  ·  known cores ↓"),
        ("fpr_known_evaluation","FPR  ·  known families ↓"),("fpr_non_target","FPR  ·  non-target ↓"),
        ("fpr_disprot","FPR  ·  DisProt ↓"),("fpr_shuffled","FPR  ·  shuffled ↓")]):
        mat = df.pivot(index="metric",columns=["system","model"],values=key)
        mat = mat.loc[METRICS,sorted(CASES,key=lambda c:(c[0],MODELS.index(c[1])))]
        mat.columns = [SYSTEM[s]+" "+NAMES[m] for s,m in mat.columns]
        heat(ax,mat,title,"YlGnBu" if key=="auprc" else "OrRd")
    fig.suptitle("A    Clean clusters     /     False-positive rates at ≥90% held-out recall",fontsize=16)
    save(fig,"arena_a_auprc_and_fpr_heatmap")


def arena_b(data):
    keys = ["system","model","grid","route"]
    ap = data["b_eval"].pivot(index=keys,columns="metric",values="auprc")[METRICS]
    routes = data["b_routes"].set_index(keys)
    values = routes[["acc_all","acc_old","acc_new","jaccard","known","partial","full","acc","macro_f1"]].copy()
    values.columns = ["All","Old","New","Jaccard","Accept","Partial","Full reject","Accuracy","Macro F1"]
    order = [(s,m,g,r) for s,m in CASES for g in ["k10_r2","k15_r1"] for r in ["isolated","full"]]
    fig,axs = plt.subplots(1,2,figsize=(18,10),width_ratios=[13,9],layout="constrained")
    for i,(ax,mat,title) in enumerate(zip(axs,[ap,values],[
            "Average precision  ·  single-family purity ≥70% and coverage ≥50%",
            "Hungarian ACC, best Jaccard and exclusive three-state results"])):
        mat = mat.loc[order]
        mat.index = [f"{SYSTEM[s]} {NAMES[m]}   {g}   {'gate' if r=='isolated' else 'pool'}" if not i
                     else ("gate" if r=="isolated" else "pool") for s,m,g,r in order]
        heat(ax,mat,title)
        for j in range(4,24,4):
            ax.axhline(j-.5,c="white",lw=2)
    fig.suptitle("B    Gate first vs full pool     /     Dashes indicate no positive clusters",fontsize=16)
    save(fig,"arena_b_mixed_pool_comparison")


def arena_c(data, model):
    fig,axs = plt.subplots(2,3,figsize=(17,9))
    for axes,sys in zip(axs,SYSTEM):
        def subset(key):
            f = data[key]
            return f[(f.system==sys)&(f.model==model)]
        drift = subset("c_drift").query("subset=='pooled'")
        noise = subset("c_noise").groupby(["metric","fraction"]).auprc.median().reset_index()
        matrix = subset("c_correlations").query("subset=='all'").set_index("metric")
        for m,c in zip(METRICS,COLORS):
            a = drift[drift.metric==m].sort_values("n")
            b = noise[noise.metric==m].sort_values("fraction")
            style = dict(c=c,label=m,marker="o",ms=3,ls="--" if m.endswith("rank") else "-")
            axes[0].plot(np.arange(4),a["median"],**style)
            axes[1].plot(b.fraction*100,b.auprc,**style)
        axes[0].set(xticks=range(4),xticklabels=[15,30,60,120],xlabel="Sample size",
                    ylabel=SYSTEM[sys]+"   /   median score − paired baseline")
        axes[1].set(xticks=[0,5,10,20],xlabel="Non-target fraction (%)",ylabel="Median AP",ylim=(0,1))
        for ax,title in zip(axes[:2],["Drift from n = 120  ·  native score units","Contamination  ·  20 repeats"]):
            ax.set_title(title,loc="left")
            ax.grid(alpha=.2)
        heat(axes[2],matrix.loc[RAW,RAW],"Spearman ρ  ·  all A clusters","RdBu_r",-1,font=7)
    fig.subplots_adjust(top=.89,bottom=.19,wspace=.34,hspace=.44)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",ncol=7,frameon=False)
    fig.suptitle("C    Size, contamination and dependence     /     "+NAMES[model],fontsize=16)
    save(fig,"arena_c_size_bias_and_noise_robustness"+("" if model==MODELS[0] else "_"+model))


def arena_d():
    a = pd.read_csv(ROOT/"cazy/l1_conditioned_nca/a_clusters.csv")
    d = pd.read_csv(ROOT/"rumen/d_clusters.csv").query("partition=='legacy'").set_index("cluster")
    fig,axes = plt.subplots(1,2,figsize=(15,6))
    for ax,y,title,label in zip(axes,["I_knn","I_pair"],["S1    Neighbour distance","S2    All pairs"],
                                 ["Internal mean-10 median / τ95","Mean pair distance"]):
        ax.axvline(1,ls="--",color="#7b8d94",lw=1)
        for f,name,c,mark in [(a[a.kind=="non_target"],"Non-target (83)","#acb8c0","x"),
                              (d,"Rumen (149)","#248884","o"),
                              (a[a.positive],"Held-out (21)","#3b4c98","^")]:
            ax.scatter(f.E_ext,-f[y],c=c,marker=mark,s=26,label=name,alpha=.8,linewidth=.9)
        for k,xy in zip(CORE,[(7,-8),(9,4),(9,-8),(-30,-8),(-22,13),(-24,11),(-24,-14),
                                (-28,8),(-25,-12),(-30,-10)]):
            row = d.loc[k]
            point = (row.E_ext,-row[y])
            ax.scatter(*point,c="#d95529",s=45,edgecolors="white",linewidth=.7,zorder=4)
            ax.annotate(k,point,xytext=xy,textcoords="offset points",color="#8b3218",fontsize=9,
                        bbox=dict(fc="white",ec="none",alpha=.9,pad=.45),
                        arrowprops=dict(arrowstyle="-",lw=.6,color="#b56338"),zorder=5)
        ax.set(xlabel="External mean-10 median / τ95",ylabel=label)
        ax.set_title(title,loc="left")
        ax.grid(alpha=.14)
        ax.margins(.1)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.subplots_adjust(bottom=.18,top=.85,wspace=.2)
    fig.suptitle("D    Rumen and CAZy L1c references     /     Greater isolation to the right, tighter clusters below",fontsize=15)
    save(fig,"arena_d_rumen_s1_s2_landscape")


def draw(data):
    OUT.mkdir(exist_ok=True)
    mpl.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","axes.titlecolor":"#16384b","font.size":9})
    arena_a(data)
    arena_b(data)
    for model in MODELS:
        arena_c(data,model)
    arena_d()
