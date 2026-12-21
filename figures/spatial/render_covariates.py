"""Render the Supplementary Figure 9 all-covariate Cox forests."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.common.style import set_pub_style


def pformat(p):
    return "<0.0001" if p < .0001 else f"{p:.4f}"


def render(inputs, output):
    set_pub_style()
    data = pd.read_table(inputs / "icb_covariate_forest.tsv")
    for kind in ['binary','continuous']:
     for co in ['Liu','SU2C','Riaz']:
        frame=data[data.kind.eq(kind)&data.cohort.eq(co)]
        sequence=[];y=0.
        for model,group in frame.groupby('model',sort=False):
            sequence.append(('heading',y,group.display_model.iloc[0]));y+=1
            order={term: i for i, term in enumerate(group.term)}
            group=group.iloc[np.argsort(group.term.map(order).to_numpy(),kind='stable')]
            for _,r in group.iterrows():sequence.append(('estimate',y,r));y+=1
            y+=.30
        units=y-.30;height=.78+units*.135
        fig=plt.figure(figsize=(3.65,height))
        # Fixed 7pt publication text: layout changes, never image downscaling.
        fs=plt.rcParams['axes.labelsize'];top=.50;bottom=.30
        axbottom=bottom/height;axheight=(height-top-bottom)/height
        la=fig.add_axes([.005,axbottom,.25,axheight]);ax=fig.add_axes([.260,axbottom,.290,axheight]);ta=fig.add_axes([.575,axbottom,.420,axheight])
        for a in [la,ax,ta]:a.set_ylim(units-.5,-.5)
        for a in [la,ta]:a.axis('off');a.set_xlim(0,1)
        la.set_zorder(3);la.patch.set_visible(False)
        fig.text(.5,1-.13/height,co+': '+kind+' LD-T10CA',ha='center',va='center',fontsize=plt.rcParams['axes.titlesize'])
        fig.text(.012,1-.36/height,'Covariate',fontsize=fs,fontweight='bold')
        fig.text(.585,1-.36/height,'HR (95% CI)',fontsize=fs,fontweight='bold')
        fig.text(.985,1-.36/height,'Cox p',fontsize=fs,fontweight='bold',ha='right')
        for category,yy,r in sequence:
            if category=='heading':
                la.text(.015,yy,r,fontsize=fs,fontweight='bold',va='center',clip_on=False,bbox=dict(facecolor='white',edgecolor='none',pad=.3))
                continue
            primary=r.display_term=='LD-T10CA';color='#108686' if primary else '#b16a39'
            la.text(.015,yy,r.display_term,fontsize=fs,va='center')
            ax.errorbar(r.HR,yy,xerr=[[r.HR-r.lower95],[r.upper95-r.HR]],fmt='o',ms=2.8,lw=.65,capsize=1.5,color=color)
            interval=f'{r.HR:.3f} ({r.lower95:.3f}–{r.upper95:.3f})'
            ta.text(.015,yy,interval,fontsize=fs,va='center')
            ta.text(.99,yy,pformat(r.p),ha='right',va='center',fontsize=fs)
        lo=min(float(frame.lower95.min())/1.14,.7);hi=max(float(frame.upper95.max())*1.14,1.3)
        ax.set_xscale('log');ax.set_xlim(lo,hi);ax.axvline(1,color='.6',lw=.6,ls='--')
        ticks=[v for v in [.1,1,10] if lo<=v<=hi]
        if len(ticks)<3:ticks=[v for v in ([.3,1,3] if lo>.1 else [.1,1,3]) if lo<=v<=hi]
        ax.set_xticks(ticks,[str(t) for t in ticks]);ax.minorticks_off();ax.set_yticks([]);ax.spines[['top','left','right']].set_visible(False);ax.tick_params(axis='x',labelsize=fs,pad=1.5,length=2);ax.set_xlabel('HR',fontsize=fs,labelpad=1)
        stem=co+'_'+kind+'_forest'
        for ext in ['png','pdf','svg']:fig.savefig(output/(stem+'.'+ext),dpi=300,transparent=True,bbox_inches=None)
        plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
