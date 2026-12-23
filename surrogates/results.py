"""Build tables, figure PDFs, and an aggregated CSV from the recorded scores."""
from pathlib import Path
import csv,math
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
names=['ReLU','KAN','Polynomial','Rational','Spline','XGBoost','Swish']
colors=['#006C96','#A33D77','#472076','#CE6500','#128261','#565C68','#BC3437']
shapes=['o','s','D','^','v','P','X']
style=['-','--','-','-.','-','--',':']
ink='#182F43';grid='#D8E1E7'
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':7.5,
 'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#8299A9',
 'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
 'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
 'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2,'ytick.major.size':2,
 'legend.frameon':False,'axes.labelpad':2.6,'xtick.major.pad':2.5,'ytick.major.pad':2.5})
rows=list(csv.DictReader((ROOT/'data/runs.csv').open()))
ks=[2**i for i in range(1,13)]
assert len(rows)==840
results={}
construction={int(t['K']):t for t in csv.DictReader((ROOT/'data/teacher_checks.csv').open())}
assert sorted(construction)==ks
for k in ks:
    for model in names:
        d=[s for s in rows if int(s['K'])==k and s['model']==model]
        assert sorted(int(s['seed']) for s in d)==list(range(10))
        e={'K':k,'P(K)':int(d[0]['P']),'model':model,'scalars':int(d[0]['scalars']),'runs':len(d),
           'passed_all':sum(int(s['pass_grid']) for s in d)}
        assert all(int(s['scalars'])==e['scalars'] for s in d)
        for metric in ('miss_pct','rmse','mae','max_abs','mean_log10_1p_rel','max_rel','mean_rel','train_rmse'):
            # Scale before the sample variance to avoid overflow.
            a=np.array([np.longdouble(s[metric]) for s in d])
            assert np.all(np.isfinite(a))
            m=max(a)
            e[metric+'_mean']=np.mean(a/m)*m if m else 0.
            e[metric+'_sd']=np.std(a/m,ddof=1)*m if m else 0.
        results[k,model]=e
    t=construction[k]
    assert int(t['miss'])==int(t['mismatched_roundings'])==0
    assert int(t['transformer_params'])==e['P(K)']
    comp={'K':k,'P(K)':e['P(K)'],'model':'Transformer','scalars':e['P(K)'],
          'runs':1,'passed_all':1,'miss_pct_mean':0.0}
    for metric in ('rmse','mae','max_abs','mean_log10_1p_rel','max_rel','mean_rel'):
        comp[metric+'_mean']=np.longdouble(t[metric])
    results[k,'Transformer']=comp
with (OUT/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(e)); w.writeheader();w.writerows(results.values())
def pair(k,m,metric='miss_pct'):
    r=results[k,m];return r[metric+'_mean'],r.get(metric+'_sd',None)
def cell(k,m,metric):
    mu,sd=pair(k,m,metric)
    if metric=='miss_pct':
        if m=='Transformer':return r'$\mathbf{0}$'
        if mu==sd==0:return r'$0$'
        return rf'${mu:.2f}\!\pm\!{sd:.2f}$'
    j=math.floor(math.log10(mu))
    if m=='Transformer': return '$'+rf'{mu/10**j:.2f}\!\times\!10^{{{j}}}$'
    return rf'$({mu/10**j:.2f}\!\pm\!{sd/10**j:.2f})10^{{{j}}}$'
def table(metric):
    back=r'\\'
    head=r'\textbf{Relative Error} (\% of test points above the $5\%$ tolerance)' if metric=='miss_pct' else r'\textbf{Root Mean Squared Error}'
    lines=[r'\begingroup',r'\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}',
        r'\renewcommand{\arraystretch}{1.16}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}cc|cccccccc@{}}',r'\toprule',
        r'\multicolumn{2}{@{}c|}{\textbf{Size}} & \multicolumn{8}{c@{}}{'+head+r'} '+back,r'\midrule',
        r'$K$ & $P(K)$ & '+' & '.join(r'\textbf{'+m+'}' for m in names)+
        r' & \begin{tabular}[c]{@{}c@{}}\textbf{Transformer}\\[-2pt](Theorem~\ref{thm:parallel_decompilation})\end{tabular} '+back,r'\midrule']
    for k in ks:
        if k==512:lines.append(r'\midrule')
        lines.append(str(k)+' & '+str(results[k,'Transformer']['P(K)'])+' & '+' & '.join(cell(k,m,metric) for m in names+['Transformer'])+' '+back)
    lines+=[r'\bottomrule',r'\end{tabular*}',r'\endgroup']
    if metric=='miss_pct':
        with (OUT/'table.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['K','P(K)']+[m+' (%)' for m in names]+['Transformer (%)'])
            for k in ks:
                w.writerow([k,results[k,'Transformer']['P(K)']]+['%.2f ± %.2f'%pair(k,m) for m in names]+['0'])
    (OUT/(metric+'.tex')).write_text('\n'.join(lines)+'\n')
def save(fig,path):
    fig.savefig(OUT/(path+'.pdf'),metadata={'CreationDate':None,'Title':path.replace('_',' ')})
    fig.savefig(OUT/(path+'.png'),dpi=230)
    plt.close(fig)
def small():
    fig,ax=plt.subplots(figsize=(3.28,2.05))
    fig.subplots_adjust(left=.145,right=.975,top=.73,bottom=.183)
    ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.55)
    return fig,ax
def cost():
    fig,ax=small()
    L=np.arange(9,14);budget=L*(84*L-29);cost=1+L*(2**(L-2)+6)
    ax.plot(L,budget/1000,'o-',lw=1.5,color=colors[0],ms=4,label='Transformer')
    ax.plot(L,cost/1000,'s-',lw=1.5,color='#B24D05',ms=3.6,label=r'Explicit $\mathbb{G}$-circuit')
    ax.set(xticks=L,xlim=(8.82,13.18),ylim=(0,30),yticks=range(0,31,5),
           xlabel=r'Blocks $L$  ($H=L$)',ylabel='Cost (thousands)')
    ax.axvline(12,color='#8196A6',ls=':',lw=.9,zorder=0)
    ax.annotate('Lower Transformer cost\nfrom $L=12$',(12,cost[3]/1000),xytext=(8.99,22.5),ha='left',
       va='center',color=colors[0],fontsize=7.6,arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=-.14',lw=.8,color=colors[0],shrinkB=4))
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.02),columnspacing=1.25,handlelength=1.6,handletextpad=.35,fontsize=7.45)
    fig.text(.56,.923,'Cost of the two constructions',ha='center',weight='bold',fontsize=9.1)
    save(fig,'Construction_Costs')
def failures():
    fig,ax=small()
    fig.subplots_adjust(bottom=.205)
    js=np.arange(1,13)
    for name,col,m,ls in zip(names,colors,shapes,style):
        means,sd=np.array([pair(k,name) for k in ks]).T
        ax.fill_between(js,means-sd,means+sd,color=col,alpha=.16,lw=0)
        ax.plot(js,means,color=col,lw=1.1,ls=ls,label=name,marker=m,ms=3.1,mec='white',mew=.26)
    ax.plot(js,[results[k,'Transformer']['miss_pct_mean'] for k in ks],color=ink,ls=(0,(4,2)),lw=1.12,
            label='Transformer',marker='o',ms=4.1,mfc='none',mec=ink,mew=.65,zorder=5)
    ax.set(xticks=js,xticklabels=['$2^{%d}$'%j for j in js],xlim=(.6,12.55),ylim=(-4,104),yticks=range(0,101,20),
        xlabel=r'Exponent $K=2^j$',ylabel='Miss rate (%)')
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.45,1.012),columnspacing=.82,
              handlelength=1.22,handletextpad=.27,borderaxespad=.15,fontsize=6.75,labelspacing=.5)
    fig.text(.52,.936,'Test points above 5% relative error',ha='center',weight='bold',fontsize=8.65)
    save(fig,'Surrogate_Errors')
def pointwise():
    d=np.genfromtxt(ROOT/'data/pointwise_128.csv',names=True,delimiter=',')
    assert len(d)==4097 and np.all(d['tolerance']>0)
    x=d['p']
    fig,ax=plt.subplots(figsize=(3.28,2.18))
    fig.subplots_adjust(left=.177,right=.965,top=.755,bottom=.18)
    ax.set_yscale('log')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid,lw=.55)
    ax.fill_between(x,d['polynomial_min_abs'],d['polynomial_max_abs'],color=colors[2],lw=0,alpha=.16)
    ax.plot(x,d['polynomial_mean_abs'],color=colors[2],lw=.48,label='Polynomial',zorder=4)
    ax.plot(x,d['transformer_abs'],color=colors[0],lw=1.38,label='Transformer',zorder=5)
    ax.plot(x,d['tolerance'],color='#B24D05',lw=1.25,ls='--',label=r'$F_{128}(p)/20$',zorder=6)
    ax.set(xlim=(-.002,.502),ylim=(1.e-46,1.),yticks=[1,1.e-10,1.e-20,1.e-30,1.e-40],
           xticks=np.arange(5)/8,xticklabels=['0','1/8','1/4','3/8','1/2'],
           xlabel=r'Input $p$',ylabel='Absolute error')
    ax.set_yticklabels([r'$10^{%d}$'%i for i in (0,-10,-20,-30,-40)])
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.455,1.008),columnspacing=.96,
              handlelength=1.45,handletextpad=.3,borderaxespad=.17,fontsize=7.)
    fig.text(.53,.926,r'The relative error test at $K=128$',ha='center',weight='bold',fontsize=8.9)
    save(fig,'Pointwise_128')
def rmse():
    fig,axs=plt.subplots(2,4,figsize=(7.25,3.4))
    fig.subplots_adjust(left=.065,right=.975,bottom=.135,top=.844,hspace=.73,wspace=.48)
    js=np.arange(1,13)
    for name,col,m,ax in zip(names+['Transformer'],colors+[ink],shapes+['o'],axs.flat):
        means,sd=np.array([(mu,0. if s is None else s) for mu,s in (pair(k,name,'rmse') for k in ks)]).T
        power=int(np.floor(np.log10((means+sd).max())))
        means/=10.**power;sd/=10.**power
        ax.axhline(0,lw=.5,color='#7d96a6')
        ax.grid(axis='y',color=grid,lw=.4)
        ax.fill_between(js,means-sd,means+sd,color=col,alpha=.2,lw=0)
        ax.plot(js,means,marker=m,color=col,ms=2.7,lw=1.1)
        ax.set(xticks=[1,4,8,12],xlim=(.65,12.35))
        ax.set_ylim(bottom=min(-.025*(means+sd).max(),1.12*(means-sd).min()))
        ax.set_title(name,loc='left',color=col,weight='bold',fontsize=8.6,pad=4)
        ax.set_title(r'$\times 10^{%d}$'%power,loc='right',fontsize=7.3,pad=4)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    fig.text(.5,.955,'Test RMSE against '+r'$F_K(p)=(1-p)^K$',ha='center',fontsize=10,weight='bold')
    fig.text(.5,.02,r'$j=\log_2 K$',ha='center',fontsize=8)
    save(fig,'Surrogate_RMSE')
if __name__=='__main__':
    table('miss_pct');table('rmse');cost();failures();pointwise();rmse()
