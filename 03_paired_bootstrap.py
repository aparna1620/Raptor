"""Paired external C-index differences; no refitting; exploratory unadjusted CIs."""
from common import *
from itertools import combinations

def main():
    p=parser(__doc__);p.add_argument('--predictions',type=Path);a=p.parse_args();out=output(a)
    d=predictions(a.root,a.predictions);point,boot=harrell_bootstrap(d,paired=True)
    names=[LABELS[k] for k in MODELS];rows=[]
    for i,j in combinations(range(len(names)),2):
        diff=boot[:,i]-boot[:,j];lo,hi=np.quantile(diff,[.025,.975]);rows.append((names[i],names[j],point[i]-point[j],lo,hi,len(boot),bool(lo>0 or hi<0)))
    result=pd.DataFrame(rows,columns=['model_A','model_B','C_A_minus_C_B','CI_lower','CI_upper','valid_resamples','unadjusted_CI_excludes_zero'])
    pd.DataFrame({'model':names,'external_Cindex':point}).to_csv(out/'paired_point_estimates.csv',index=False)
    result.to_csv(out/'paired_bootstrap_results.csv',index=False);print(dict(zip(names,point)));print(result.to_string(index=False));print('Unadjusted exploratory percentile intervals, not a proof of general superiority.')
if __name__=='__main__':main()
