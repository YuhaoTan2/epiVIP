"""Regenerate the IFN-adjusted supplementary spatial contrasts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from figures.common.style import set_pub_style


def render(inputs, output):
    set_pub_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8})
    est = pd.read_table(inputs / "spatial_ifn_abundance_effects.tsv")
    fourdata = pd.read_table(inputs / "spatial_ifn_binding_effects.tsv")

    def save(fig, name):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(output / f"{name}.{ext}", dpi=300, transparent=True)
        plt.close(fig)

    def row(s, o):
        return est.loc[est.scheme.eq(s) & est.outcome.eq(o)].iloc[0]
    def fmt(p):return '—' if pd.isna(p) else f'{p:.3g}'
    def forest(name,outcomes,labels,height):
        fig=plt.figure(figsize=(7.4,height));grid=fig.add_gridspec(1,4,width_ratios=[1,.25,1,.25],left=.25,right=.98,top=.77 if height<2 else .85,bottom=.40 if height<2 else .23,wspace=.12)
        for j,s in enumerate(['abundance_hd','abundance_ld']):
            ax=fig.add_subplot(grid[0,2*j]);pa=fig.add_subplot(grid[0,2*j+1]);pa.axis('off')
            for y,o in enumerate(outcomes):
                r=row(s,o)
                if pd.notna(r.CI_low):ax.errorbar(r.effect,y,xerr=[[r.effect-r.CI_low],[r.CI_high-r.effect]],fmt='o',ms=3.5,lw=.8,color='#2166ac')
                else:ax.plot(r.effect,y,'o',ms=3.5,color='#2166ac')
                pa.text(.99,y,fmt(r.p_BH),ha='right',va='center',fontsize=8)
            n=len(outcomes);ax.set_ylim(n-.5,-.5);pa.set_ylim(n-.5,-.5);ax.set_yticks(range(n),labels if j==0 else ['']*n);ax.set_title(s[-2:].upper(),pad=1);pa.text(.99,-.80,'FDR p',ha='right',fontsize=8);ax.axvline(0,c='.6',ls='--',lw=.6);ax.spines[['top','right']].set_visible(False);ax.xaxis.set_major_locator(plt.MaxNLocator(3));ax.set_xlabel('Binomial coefficient, β' if n==1 else 'Median-regression coefficient, β',labelpad=1);ax.tick_params(pad=1.5,length=2)
        save(fig,name)
    forest('supplementary-figure-7c',['CD8_fraction'],['CD8 T-cell fraction'],1.15)
    forest('supplementary-figure-7d',['published_module_Oliveira_2021_'+m for m in ['CD8_Mem','Em','Activated','Progen_Ex','Prolif','Terminal_Ex']],['Memory','Effector-memory','Activated','Progenitor-exhausted','Proliferating','Terminal-exhausted'],2.65)
    fig=plt.figure(figsize=(7.4,1.8));grid=fig.add_gridspec(1,4,width_ratios=[1,.25,1,.25],left=.32,right=.98,top=.74,bottom=.34,wspace=.14)
    comparisons=['HA_Weak_vs_LA_Weak','LA_Strong_vs_LA_Weak'];labels=['High vs low abundance\nWeak-binder regions','Strong vs weak binder\nLow-abundance regions']
    for j,(module,title) in enumerate([('Progen_Ex','Progenitor-exhausted'),('Terminal_Ex','Terminal-exhausted')]):
        ax=fig.add_subplot(grid[0,2*j]);pa=fig.add_subplot(grid[0,2*j+1]);pa.axis('off')
        for y,comparison in enumerate(comparisons):
            r=fourdata[fourdata.module.eq(module)&fourdata.comparison.eq(comparison)].iloc[0];ax.errorbar(r.effect,y,xerr=[[r.effect-r.CI_low],[r.CI_high-r.effect]],fmt='o',ms=3.5,lw=.8,color='#2166ac');pa.text(.99,y,fmt(r.p_BH),ha='right',va='center',fontsize=8)
        ax.set_ylim(1.65,-.65);pa.set_ylim(1.65,-.65);ax.set_yticks([0,1],labels if j==0 else ['','']);ax.set_title(title,pad=1);pa.text(.99,-1.05,'FDR p',ha='right',fontsize=8);ax.axvline(0,c='.6',ls='--',lw=.6);ax.spines[['top','right']].set_visible(False);ax.set_xlabel('Median-regression coefficient, β',labelpad=1);ax.xaxis.set_major_locator(plt.MaxNLocator(3));ax.tick_params(pad=1.5,length=2)
    save(fig,'supplementary-figure-7e')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
