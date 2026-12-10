"""Recreate Figure 2 from saved TCGA CV summary and original CPTAC predictions."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def internal_summary(root, override=None):
    path=locate(root,['BENCHMARK_FINAL_RESULTS/TCGA_internal_benchmark.csv','TCGA_internal_benchmark.csv'],override,required=False)
    if path is not None:
        d=pd.read_csv(path).set_index('Algorithm').loc[list(MODELS)]
        print('Internal CV input:',path)
        return d, str(path), 'CSV precision'
    nb=locate(root,['algorithm_compare.ipynb','algorithm_compare(1).ipynb'])
    # Read the publication table from the archived five-model run.
    candidates=[]
    for cell in json.loads(nb.read_text(encoding='utf-8'))['cells']:
        for o in cell.get('outputs',[]):
            text=''.join(o.get('text',[]))
            for block in text.split('TCGA INTERNAL BENCHMARK -- PUBLICATION TABLE')[1:]:
                rows=[]
                for line in block.splitlines():
                    m=re.match(r'^\s*(LASSO|ElasticNet|CoxPH|RSF|GBM)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+',line)
                    if m: rows.append((m[1],float(m[2]),float(m[3])))
                    if len(rows)==5: break
                if len(rows)==5 and len(set(x[0] for x in rows))==5:
                    d=pd.DataFrame(rows,columns=['Algorithm','Mean_Cindex','SD']).set_index('Algorithm').loc[list(MODELS)]
                    if np.allclose(d.Mean_Cindex,[.7485,.7491,.7470,.8560,.8499],atol=.000051,rtol=0): candidates.append(d)
    if not candidates: raise ValueError('No matching archived CV summary found. Supply --internal with the original CSV.')
    if any(not candidates[0].equals(d) for d in candidates[1:]): raise ValueError('Multiple differing saved CV tables; supply --internal.')
    print('Internal CV input:',nb,'(saved output, six-decimal precision; no refitting)')
    return candidates[0],str(nb),'Notebook printed precision'


def main():
    p=parser(__doc__);p.add_argument('--predictions',type=Path);p.add_argument('--internal',type=Path);a=p.parse_args();out=output(a)
    d=predictions(a.root,a.predictions)
    internal,source,precision=internal_summary(a.root,a.internal)
    point,boot=harrell_bootstrap(d,paired=False);lo,hi=np.quantile(boot,[.025,.975],axis=0)
    tab=pd.DataFrame({'Algorithm':list(MODELS),'TCGA_CV_Cindex':internal.Mean_Cindex.to_numpy(),'TCGA_SD':internal.SD.to_numpy(),'CPTAC_Cindex':point,'CI_lower':lo,'CI_upper':hi,'valid_bootstraps':len(boot)})
    tab['internal_source']=source; tab['internal_precision']=precision
    tab['Generalization_Gap']=tab.TCGA_CV_Cindex-tab.CPTAC_Cindex
    tab=tab.sort_values('TCGA_CV_Cindex',ascending=False).reset_index(drop=True)
    tab.to_csv(out/'Figure2_values.csv',index=False); print(tab.to_string(index=False))
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained'); y=np.arange(len(tab))
    for k,r in tab.iterrows():
        ax.plot([r.TCGA_CV_Cindex,r.CPTAC_Cindex],[k,k],color='0.65',lw=2,zorder=1)
    ax.scatter(tab.TCGA_CV_Cindex,y,color='#224C75',marker='o',s=32,label='TCGA conditional CV',zorder=3)
    ax.errorbar(tab.CPTAC_Cindex,y,xerr=[tab.CPTAC_Cindex-tab.CI_lower,tab.CI_upper-tab.CPTAC_Cindex],fmt='s',color='#B54C39',capsize=3,markersize=5,label='CPTAC external (95% CI)',zorder=4)
    ax.axvline(.5,color='.5',ls='--',lw=.8);ax.set_yticks(y,[LABELS[x] for x in tab.Algorithm]);ax.invert_yaxis();ax.set_xlabel("Harrell's C-index");ax.set_xlim(min(.32,lo.min()-.02),max(.94,hi.max()+.07));ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    for k,r in tab.iterrows():ax.text(.98,k,f'{r.Generalization_Gap:.4f}',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=9)
    ax.text(.98,1.02,'Gap',transform=ax.transAxes,ha='right',fontsize=9)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False,fontsize=9)
    for ext in ['png','pdf']:fig.savefig(out/f'Figure2_generalization_gap.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig);print('Saved figure and exact plotting data:',out)
if __name__=='__main__':main()
