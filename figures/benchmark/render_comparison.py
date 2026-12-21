"""Plot Figure 3c–d and Supplementary Figure 1i from benchmark metrics."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from figures.common.style import set_pub_style

HERE = Path(__file__).resolve().parent

METHODS=['epiVIP','expression','NetMHCpan_EL_inverse_rank','NetMHCpan_BA_negative_rank','BigMHC_EL','MHCflurry2_presentation_with_flanks_occurrence_mean','HLAthena_MSiCE_negative_percentile','Linear_corrected']
LABELS=['epiVIP','Expression','NetMHCpan EL','NetMHCpan BA','BigMHC EL','MHCflurry presentation','HLAthena MSiCE','Linear']
SHORT=['epiVIP','Expression','NetMHCpan\nEL','NetMHCpan\nBA','BigMHC\nEL','MHCflurry','HLAthena\nMSiCE','Linear']
COLORS=['#F1957E','#727CA3','#00A59D','#37657A','#A482B5','#B9953B','#7E9147','#9ED9E7']
TESTS=['test','independent_test1','independent_test2']
TITLES=['Test-1 (Cross-sample)\n(17 samples, 4 cell lines)','Test-2 (Cross-cohort)\n(18 samples)','Test-3 (Cross-technology)\n(6 cell lines)']
def boxes(ax,values,position,width,color):
    result=ax.boxplot(values,positions=[position],widths=width,patch_artist=True,manage_ticks=False,showfliers=False,
                     boxprops={'facecolor':color,'edgecolor':color,'alpha':.60},
                     medianprops={'color':'#222222','linewidth':.7},
                     whiskerprops={'color':color,'linewidth':.6},capprops={'color':color,'linewidth':.6})
    offsets=np.linspace(-width*.28,width*.28,len(values))
    ax.scatter(position+offsets,values,s=3.5,color=color,alpha=.72,linewidths=0,zorder=3)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--only-spearman',action='store_true',help='Refresh only the Spearman assets.')
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--verification',type=Path,required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ASSETS = args.out
    OUT = args.out / 'plotted-data'
    OUT.mkdir(parents=True, exist_ok=True)
    set_pub_style()
    plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42})
    gate=json.loads(args.verification.read_text())
    assert gate.get('passed') is True,'Benchmark input validation must pass before rendering'
    data=pd.read_table(args.metrics,float_precision='round_trip')
    counts=json.loads((HERE/'render_counts.json').read_text())
    test_counts=[counts[t] for t in TESTS]
    original_methods=METHODS[:7]+['Linear_all_lengths']
    colors=dict(zip(original_methods,COLORS))
    labels=dict(zip(original_methods,LABELS))
    short=dict(zip(original_methods,SHORT))
    order_source=HERE/'benchmark_method_order.json'
    shared_order=json.loads(order_source.read_text())
    methods=[m['id'] for m in shared_order['methods']]
    assert len(set(methods))==8
    data=data[(data.universe=='strict_unseen_all8_common')&data.Method.isin(methods)].copy()
    assert set(data.Method)==set(methods)
    rank=data[data.Metric=='Spearman'].groupby('Method').value.agg(['mean','count']).sort_values('mean',ascending=False)
    assert rank['count'].eq(45).all() and rank.index.tolist()==methods
    assert data.groupby(['Test_set','Dataset_name','Sample_name','Metric','Diff_min'],dropna=False).n.nunique().max()==1
    rank.to_csv(OUT/'global_method_spearman_order.tsv',sep='\t')
    outputs=[];summaries=[];axis_checks=[]
    for metric,slug,ylabel in [('Spearman','spearman','Spearman correlation'),('C_index','cindex','C-index'),('pairwise_AUC','auc','AUROC')]:
        if args.only_spearman and metric!='Spearman':continue
        rows=data[data.Metric==metric].copy()
        if metric!='Spearman':rows=rows[rows.Diff_min.isin([.5,2])]
        rows['Method_label']=rows.Method.map(labels)
        rows['Method']=pd.Categorical(rows.Method,categories=methods,ordered=True)
        rows=rows.sort_values(['Test_set','Method','Dataset_name','Sample_name','Diff_min'])
        assert len(rows)==360*(1 if metric=='Spearman' else 2)
        rows.to_csv(OUT/f'{slug}_plotted.tsv',sep='\t',index=False)
        fig,axes=plt.subplots(1,3,figsize=(7.3,2.75),sharey=True)
        fig.subplots_adjust(left=.075,right=.992,top=.84,bottom=.32 if metric=='Spearman' else .30,wspace=.15)
        for ax,test,title in zip(axes,TESTS,TITLES):
            subset=rows[rows.Test_set==test]
            count=test_counts[TESTS.index(test)]
            lines=title.split('\n')
            ax.set_title(lines[0]+'\n'+lines[1].strip('()')+f'; {count:,} pMHCs')
            ax.spines[['top','right']].set_visible(False)
            ax.axhline(0 if metric=='Spearman' else .5,color='#888888',lw=.5,ls='--',zorder=0)
            for mi,method in enumerate(methods):
                for gi,gap in enumerate([None] if metric=='Spearman' else [.5,2]):
                    group=subset[subset.Method==method]
                    if gap is not None:group=group[group.Diff_min==gap]
                    group=group.sort_values(['Dataset_name','Sample_name'])
                    values=group.value.dropna().to_numpy()
                    assert len(values)==[21,18,6][TESTS.index(test)]
                    assert int(group.n.sum())==test_counts[TESTS.index(test)]
                    position=mi if metric=='Spearman' else gi+(mi-3.5)*.105
                    boxes(ax,values,position,.65 if metric=='Spearman' else .085,colors[method])
                    summaries.append(dict(panel=slug,Test_set=test,Method=method,Diff_min=gap,count=len(values),mean=float(values.mean()),median=float(np.median(values))))
            if metric=='Spearman':
                ax.set_xticks(range(8),[short[m] for m in methods],rotation=45,ha='right',rotation_mode='anchor')
                # Shared range spans every point in all three test sets, with ≥0.037 margin.
                ax.set_xlim(-.65,7.65);ax.set_ylim(-.40,.65)
                vals=subset.value.dropna().to_numpy()
                assert vals.min()>-.40 and vals.max()<.65
                axis_checks.append(dict(Test_set=test,N_finite=len(vals),minimum=float(vals.min()),maximum=float(vals.max()),ylim=[-.40,.65],omitted_finite_points=0))
            else:
                ax.set_xticks([0,1],['≥0.5','≥2']);ax.set_xlim(-.5,1.5);ax.set_ylim(.05,1.02)
                ax.set_xlabel('Normalized abundance difference')
        axes[0].set_ylabel(ylabel)
        if metric!='Spearman':
            # Matplotlib fills legend columns first; arrange rows left-to-right by global rank.
            legend_methods=[methods[i] for i in [0,4,1,5,2,6,3,7]]
            fig.legend(handles=[Patch(facecolor=colors[m],edgecolor=colors[m],label=labels[m]) for m in legend_methods],loc='lower center',bbox_to_anchor=(.52,.055),ncol=4,columnspacing=1.5,handlelength=1.2)
        for ext in ['png','svg','pdf']:
            path=ASSETS/f'benchmark_alllength_{slug}.{ext}'
            fig.savefig(path,transparent=True,dpi=300)
            outputs.append(str(path))
        plt.close(fig)
    if not args.only_spearman:pd.DataFrame(summaries).to_csv(OUT/'plotted_summary.tsv',sep='\t',index=False)
    (OUT/'spearman_axis_manifest.json').write_text(json.dumps(dict(source=str(args.metrics.resolve()),panels=axis_checks,margin_rule='Shared limits −0.40 to 0.65; all 360 finite displayed values retained; minimum margin 0.03715.',outlier_clipping=False),indent=2)+'\n')
    (OUT/('spearman_render_manifest.json' if args.only_spearman else 'render_manifest.json')).write_text(json.dumps({'metrics':str(args.metrics.resolve()),'verification':str(args.verification.resolve()),'linear_method':'Linear_all_lengths','source_passed':gate['passed'],'style':'set_pub_style()','method_order_source':str(order_source),'methods':methods,'method_colors':colors,'test_pMHC_measurements':test_counts,'total_pMHC_measurements':sum(test_counts),'outputs':outputs,'metric_recomputation':False,'random_sampling':False},indent=2)+'\n')
    print(json.dumps({'outputs':outputs},indent=2))

if __name__=='__main__':main()
