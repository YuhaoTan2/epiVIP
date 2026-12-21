"""Plot the supplementary benchmark panels from computed statistics."""

import argparse
import csv
import json
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from figures.common.style import set_pub_style


def heatmaps(inputs, output):
    methods = json.loads((Path(__file__).parent / "benchmark_method_order.json").read_text())["methods"]
    mids = [entry["id"] for entry in methods]
    mlabels = [entry["label"] for entry in methods]
    with (inputs / "benchmark_strata.tsv").open() as table:
        rows = list(csv.DictReader(table, delimiter="\t"))
    lookup={(r['family'],r['group'],r['Method']):r for r in rows}
    hla=sorted({r['group'] for r in rows if r['family']=='hla' and r['display']=='True'});assert len(hla)==12
    specs=[('tissue',['Lung','Ovary','Neuroblastoma']),('hla',hla),('acquisition',['DDA-LFQ','DDA-plex','DIA-LFQ']),('quartile',['Q1','Q2','Q3','Q4'])]
    rendered={};numeric=[]
    for family,groups in specs:
     bottom=.82 if family=='quartile' else .03;rh=.23;top=.035;height=rh*len(groups)+bottom+top
     fig=plt.figure(figsize=(7.4,height));ax=fig.add_axes([1.88/7.4,bottom/height,5.05/7.4,rh*len(groups)/height])
     vals=np.array([[float(lookup[family,g,m]['mean']) for m in mids] for g in groups]);assert np.isfinite(vals).all() and abs(vals).max()<=.45
     mesh=ax.imshow(vals,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-.45,vcenter=0,vmax=.45),aspect='auto')
     for i,g in enumerate(groups):
      for j,m in enumerate(mids):
       v=vals[i,j];s=f'{0 if abs(v)<.005 else v:.2f}';ax.text(j,i,s,ha='center',va='center',fontsize=7,color='white' if abs(v)>.32 else '#172733');numeric.append(dict(family=family,group=g,method=m,mean=float(v),label=s))
     counts=[lookup[family,g,'epiVIP'] for g in groups]
     count_field = "N_profiles" if family in ("acquisition", "quartile") else "N_biological_samples"
     ax.set_yticks(range(len(groups)),[f"{g}\nN={r[count_field]}; {int(r['pMHCs']):,} pMHCs" for g,r in zip(groups,counts)],fontsize=7)
     if family=='quartile':ax.set_xticks(range(8),[x.replace('HLAthena MSiCE','HLAthena\nMSiCE').replace('MHCflurry presentation','MHCflurry\npresentation').replace('NetMHCpan ','NetMHCpan\n').replace('BigMHC EL','BigMHC\nEL') for x in mlabels],rotation=42,ha='right',fontsize=7)
     else:ax.set_xticks([])
     ax.tick_params(length=0,pad=3)
     for sp in ax.spines.values():sp.set_visible(False)
     cax=fig.add_axes([7.05/7.4,bottom/height,.10/7.4,rh*len(groups)/height]);cb=fig.colorbar(mesh,cax=cax,ticks=[-.45,0,.45]);cb.ax.tick_params(labelsize=6,length=2,pad=1)
     stem=output/f'paper_SuppFig2_{family}'
     for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),transparent=True,dpi=300)
     plt.close(fig);rendered[family]=stem


def pooled_loco(inputs, output):
    summary = pd.read_table(inputs / "loco_summary.tsv")
    data = pd.read_table(inputs / "loco_values.tsv")
    order=summary.cohort.tolist();meta=summary.set_index('cohort')
    fig,ax=plt.subplots(figsize=(7.3,3.2))
    color='#727CA3'
    for i,c in enumerate(order):
        vals=data.loc[data.cohort==c,'value'].dropna().to_numpy()
        ax.boxplot(vals,positions=[i],widths=.5,manage_ticks=False,showfliers=False,patch_artist=True,boxprops=dict(facecolor=color,edgecolor=color,alpha=.5),medianprops=dict(color='#222222',lw=.7),whiskerprops=dict(color=color,lw=.6),capprops=dict(color=color,lw=.6))
        ax.scatter(i+np.linspace(-.075,.075,len(vals)),vals,s=4,color=color,alpha=.7,linewidths=0,zorder=3)
    minimum=float(data.value.min());maximum=float(data.value.max())
    limits=[min(-.05,minimum-.05),max(.05,maximum+.05)]
    ax.set_ylim(*limits);ax.set_xlim(-.7,len(order)-.3)
    ax.axhline(0,color='#888888',lw=.5,ls='--');ax.spines[['top','right']].set_visible(False)
    ax.set_ylabel('Spearman correlation')
    labels=['\n'.join(line for raw in str(meta.loc[c,'cohort_label']).split('\n') for line in textwrap.wrap(raw,19))+f'\nN={int(meta.loc[c,"N_sample_conditions"])}' for c in order]
    ax.set_xticks(range(len(order)),labels,rotation=45,ha='right',fontsize=7)
    fig.subplots_adjust(left=.10,right=.99,top=.97,bottom=.36)
    for ext in ['png','pdf','svg']:fig.savefig(output/f'pooled_loco_spearman.{ext}',transparent=True,dpi=300)
    plt.close(fig)


def motif_overlap(inputs, output):
    d = pd.read_table(inputs / "motif_overlap_values.tsv")
    assert len(d)==44 and int(d.pMHC.sum())==22569
    fig=plt.figure(figsize=(7.2,2.9));axes=[fig.add_axes([.08+i*.31,.24,.27,.59]) for i in range(3)]
    colors=['#F1957E','#6A91B8'];allvalues=np.r_[d.base_Spearman,d.Spearman];ylim=[min(0,float(allvalues.min())-.035),float(allvalues.max())+.04]
    checks=[]
    for ax,scope,title in zip(axes,['test','independent_test1','independent_test2'],['Test-1 (Cross-sample)','Test-2 (Cross-cohort)','Test-3 (Cross-technology)']):
     f=d[d.Test_set==scope].sort_values('plot_order');v=[f.base_Spearman.to_numpy(),f.Spearman.to_numpy()];n=len(f);jitter=np.linspace(-.07,.07,n)
     for j in range(n):ax.plot([jitter[j],1+jitter[j]],[v[0][j],v[1][j]],color='#AAAAAA',alpha=.45,lw=.4,zorder=1)
     for i,vals in enumerate(v):
      assert np.isfinite(vals).all()
      ax.boxplot(vals,positions=[i],widths=.50,showfliers=False,manage_ticks=False,patch_artist=True,boxprops=dict(facecolor=colors[i],edgecolor=colors[i],alpha=.45),medianprops=dict(color='#222222',lw=.7),whiskerprops=dict(color=colors[i],lw=.6),capprops=dict(color=colors[i],lw=.6))
      ax.scatter(i+jitter,vals,s=9,c=colors[i],alpha=.8,linewidths=0,zorder=3)
     ax.set_title(f'{title}\n{n} samples',fontsize=7.4,pad=5)
     ax.set_xticks([0,1],[f'Original\n{int(f.base_unseen_pMHC.sum()):,} pMHCs',f'Unseen peptide motifs\n{int(f.pMHC.sum()):,} pMHCs'],fontsize=7.5);ax.set_xlim(-.5,1.5);ax.set_ylim(*ylim);ax.tick_params(labelsize=7)
     ax.spines[['top','right']].set_visible(False)
     checks.append(dict(test=scope,samples=n,retained_pMHC=int(f.pMHC.sum()),original_pMHC=int(f.base_unseen_pMHC.sum()),original_mean=float(f.base_Spearman.mean()),control_mean=float(f.Spearman.mean())))
    axes[0].set_ylabel('Spearman correlation',fontsize=8)
    for ax in axes[1:]:ax.tick_params(labelleft=False)
    asset=output/'benchmark_common_motif'
    fig.canvas.draw();renderer=fig.canvas.get_renderer();figbox=fig.get_window_extent();text_checked=0
    for ax in axes:
     for t in [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]:
      if t.get_visible() and t.get_text():
       box=t.get_window_extent(renderer);assert box.x0>=figbox.x0-.5 and box.x1<=figbox.x1+.5 and box.y0>=figbox.y0-.5 and box.y1<=figbox.y1+.5,(t.get_text(),box);text_checked+=1
    for ext in ['png','pdf','svg']:fig.savefig(str(asset)+'.'+ext,dpi=300,transparent=True)
    plt.close(fig)


def ablation(inputs, output):
    d = pd.read_table(inputs / "ablation_values.tsv")
    rank = pd.read_table(inputs / "ablation_order.tsv")
    t_tests = pd.read_table(inputs / "ablation_pvalues.tsv").set_index("model")
    order = rank.model.tolist()
    labels={'full':'Full model','without_HLA_identity':'− HLA','without_regulatory_expression':'− Regulatory genes','without_source_expression':'− Source expression','without_peptide_identity':'− Peptide sequence'}
    short={'full':'Full','without_HLA_identity':'− HLA','without_regulatory_expression':'− Regulatory','without_source_expression':'− Source','without_peptide_identity':'− Peptide'}
    colors=dict(zip(order,['#F1957E','#6A91B8','#73A996','#C6A15B','#916C9B']))
    fig=plt.figure(figsize=(5.7,3.9))
    ax=fig.add_axes([.13,.27,.83,.62])
    lo=float(d.value.min());hi=float(d.value.max());step=.065
    base=hi+.05;ylim=[lo-.04,base+4*step+.04]
    checks=[]
    for i,model in enumerate(order):
        frame=d[d.model==model];v=frame.value.to_numpy();n=len(v)
        assert n==45 and np.isfinite(v).all()
        expected=float(rank[rank.model==model].iloc[0]['mean']);assert abs(v.mean()-expected)<1e-12
        ax.boxplot(v,positions=[i],widths=.58,showfliers=False,manage_ticks=False,patch_artist=True,boxprops=dict(facecolor=colors[model],edgecolor=colors[model],alpha=.45),medianprops=dict(color='#222222',lw=.7),whiskerprops=dict(color=colors[model],lw=.6),capprops=dict(color=colors[model],lw=.6))
        ax.scatter(i+np.linspace(-.09,.09,n),v,color=colors[model],s=7,alpha=.7,linewidths=0,zorder=3)
        checks.append(dict(test='pooled',model=model,samples=n,pMHC=int(frame.pMHC_measurements.sum()),mean=float(v.mean())))
    for j,model in enumerate(order[1:],1):
        y=base+(j-1)*step
        p=float(t_tests.loc[model].paired_t_p)
        label='p = '+(f'{p:.1e}' if p<.001 else f'{p:.3f}')
        ax.plot([0,0,j,j],[y-.012,y,y,y-.012],color='#444444',lw=.6)
        ax.text(j/2,y+.006,label,ha='center',va='bottom',fontsize=7)
    ax.set_title('Combined Tests 1–3\n45 samples, 31,196 pMHC measurements',fontsize=8,pad=7)
    ax.set_ylim(*ylim);ax.set_xlim(-.6,4.6)
    ax.set_xticks(range(5),[labels[m] for m in order],rotation=30,ha='right',fontsize=7)
    ax.set_ylabel('Spearman correlation',fontsize=8)
    ax.spines[['top','right']].set_visible(False)
    ax.axhline(0,color='#999999',lw=.5,ls='--');ax.tick_params(labelsize=7)
    out=output/'benchmark_ablation'
    for ext in ['png','svg','pdf']:fig.savefig(str(out)+'.'+ext,dpi=300,transparent=True)
    plt.close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--panel", choices=("strata", "controls"), action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_pub_style()
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
    if not args.panel or "strata" in args.panel:
        heatmaps(args.inputs, args.out)
    if not args.panel or "controls" in args.panel:
        pooled_loco(args.inputs, args.out)
        motif_overlap(args.inputs, args.out)
        ablation(args.inputs, args.out)
