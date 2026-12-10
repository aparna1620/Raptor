"""Fully nested LASSO-Cox sensitivity analysis, using the unfiltered log2(TPM+1) matrix.
Outer 5 event-stratified folds; inner 3 event-stratified folds; original 25 alpha grid.
All expression/MAD filtering, Cox screening and scaling repeated inside each training split.
This is a NEW sensitivity analysis, not the fixed-panel five-learner benchmark.
"""
from common import *
import warnings
from scipy.stats import median_abs_deviation
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning, ConvergenceError
try:
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored
    from sksurv.util import Surv
except ModuleNotFoundError as exc:
    if exc.name != 'sksurv': raise
    raise SystemExit('scikit-survival is missing. In this same terminal run: python -m pip install scikit-survival') from None
from joblib import Parallel, delayed

ALPHAS=np.logspace(-1,2,25)

def screen_one(x,t,e):
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always',ConvergenceWarning)
            f=CoxPHFitter().fit(pd.DataFrame({'x':x,'time':t,'event':e}),duration_col='time',event_col='event',formula='x')
        if any(issubclass(w.category,ConvergenceWarning) for w in ws):return np.nan,'convergence_warning'
        p=float(f.summary.loc['x','p'])
        return (p,'ok') if np.isfinite(p) else (np.nan,'nonfinite')
    except (ConvergenceError,ValueError,ArithmeticError,np.linalg.LinAlgError):
        return np.nan,'fit_error'

def prepare(X,y,train,test,genes,n_jobs,tag):
    a=X[train];b=X[test]; t=y['time'][train];e=y['event'][train]
    # Apply the original prevalence rule within the training split.
    keep=np.flatnonzero((a>.5).sum(axis=0)>=int(.5*len(train)))
    if not len(keep):raise RuntimeError(tag+': no features after prevalence filter')
    mad=median_abs_deviation(a[:,keep],axis=0,scale='normal'); cutoff=float(np.median(mad)); prev=len(keep); keep=keep[mad>=cutoff]
    # Constant training features cannot be fitted by Cox regression.
    keep=keep[np.std(a[:,keep],axis=0)>0]
    res=Parallel(n_jobs=n_jobs,verbose=0)(delayed(screen_one)(a[:,j],t,e) for j in keep)
    pvals=np.array([r[0] for r in res]);selected=keep[np.isfinite(pvals)&(pvals<.05)]
    audit={'split':tag,'n_train':len(train),'events_train':int(e.sum()),'n_test':len(test),'raw_features':X.shape[1],'prevalence_features':prev,'mad_cutoff':cutoff,'mad_nonconstant_features':len(keep),'screen_failures':int((~np.isfinite(pvals)).sum()),'screened_p_lt_0_05':len(selected)}
    print(audit,flush=True)
    # A training fold with no screened genes defines a constant score, not a dropped fold.
    if not len(selected):return np.empty((len(train),0)),np.empty((len(test),0)),genes[selected],audit
    scaler=StandardScaler();return scaler.fit_transform(a[:,selected]),scaler.transform(b[:,selected]),genes[selected],audit

def fit_score(a,b,ytr,alpha):
    if a.shape[1]==0:return np.zeros(len(b)),np.array([])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='all coefficients are zero.*')
        model=CoxnetSurvivalAnalysis(l1_ratio=1.,alphas=[float(alpha)],max_iter=100000)
        model.fit(a,ytr)
    return model.predict(b),model.coef_[:,0]

def cindex(y,p):return concordance_index_censored(y['event'],y['time'],p)[0]

def main():
    p=parser(__doc__);p.add_argument('--expression',type=Path);p.add_argument('--survival',type=Path);p.add_argument('--jobs',type=int,default=2);a=p.parse_args();out=output(a)
    xp=locate(a.root,['results/patient cohort/X_lncrna.csv','results/results_v2/X_lncrna.csv','results_v2/X_lncrna.csv','X_lncrna.csv'],a.expression)
    yp=locate(a.root,['results/patient cohort/y_survival_clinical.csv','results/results_v2/y_survival_clinical.csv','results_v2/y_survival_clinical.csv','y_survival_clinical.csv'],a.survival)
    print('Expression input:',xp,'\nSurvival input:',yp,flush=True)
    Xdf=pd.read_csv(xp,index_col=0);Y=pd.read_csv(yp,index_col=0)
    Xdf.index=Xdf.index.astype(str).str.strip().str[:12];Y.index=Y.index.astype(str).str.strip().str[:12]
    if not Xdf.index.is_unique or not Y.index.is_unique or not Xdf.columns.is_unique:raise ValueError('Duplicate IDs/features; resolve input before analysis.')
    if Xdf.shape[1]!=16889:raise ValueError(f'Expected original 16,889-feature matrix; got {Xdf.shape[1]}. Do NOT use the 4,537-feature filtered TSV.')
    common=Xdf.index.intersection(Y.index);Y=Y.loc[common,['OS','OS.time']].apply(pd.to_numeric,errors='raise');Xdf=Xdf.loc[common]
    if Y.isna().any().any() or not Y.OS.isin([0,1]).all() or (Y['OS.time']<=0).any():raise ValueError('Invalid survival input')
    X=Xdf.to_numpy(dtype=float);genes=Xdf.columns.to_numpy();y=Surv.from_arrays(Y.OS.astype(bool),Y['OS.time'])
    if not np.isfinite(X).all() or (X<0).any():raise ValueError('Expected finite nonnegative precomputed log2(TPM+1) values; no additional log transform applied')
    if len(y)!=531 or y['event'].sum()!=175:raise ValueError(f'Expected original 531 development patients / 175 deaths; got {len(y)} / {y["event"].sum()}')
    print('INPUT:',xp,yp,'shape:',X.shape,'events:',y['event'].sum(),flush=True)
    outer=StratifiedKFold(n_splits=5,shuffle=True,random_state=42);audits=[];tuning=[];folds=[];oof=[];coeffs=[]
    for k,(tr,te) in enumerate(outer.split(X,y['event']),1):
        print(f'OUTER FOLD {k}/5',flush=True)
        inner=StratifiedKFold(n_splits=3,shuffle=True,random_state=42+k)
        scores=np.full((3,len(ALPHAS)),np.nan)
        for j,(it,iv) in enumerate(inner.split(X[tr],y['event'][tr])):
            itr,iva=tr[it],tr[iv]
            aa,bb,gg,audit=prepare(X,y,itr,iva,genes,a.jobs,f'outer{k}_inner{j+1}');audits.append(audit)
            for m,alpha in enumerate(ALPHAS):
                try:
                    pred,_=fit_score(aa,bb,y[itr],alpha);scores[j,m]=cindex(y[iva],pred)
                except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    print('Fit failure:',k,j+1,alpha,type(exc).__name__,flush=True)
                tuning.append({'outer_fold':k,'inner_fold':j+1,'alpha':alpha,'validation_Cindex':scores[j,m]})
        # Only select a penalty successfully evaluated in all inner folds.
        eligible=np.isfinite(scores).all(axis=0)
        if not eligible.any():raise RuntimeError(f'No eligible penalty in outer fold {k}')
        means=np.full(len(ALPHAS),-np.inf);means[eligible]=scores[:,eligible].mean(axis=0)
        best=float(ALPHAS[np.argmax(means)]) # ascending grid: smallest alpha if exact tie
        aa,bb,gg,audit=prepare(X,y,tr,te,genes,a.jobs,f'outer{k}_refit');audits.append(audit)
        pred,coef=fit_score(aa,bb,y[tr],best);c=cindex(y[te],pred)
        folds.append({'outer_fold':k,'n_train':len(tr),'n_test':len(te),'test_events':int(y['event'][te].sum()),'alpha':best,'inner_mean_Cindex':means.max(),'selected_features':int(np.count_nonzero(coef)),'outer_Cindex':c})
        oof.extend({'patient':Xdf.index[i],'outer_fold':k,'risk_score':float(r),'OS_time':float(y['time'][i]),'OS_event':int(y['event'][i])} for i,r in zip(te,pred))
        coeffs.extend({'outer_fold':k,'gene_id':g,'coefficient_standardized':float(v)} for g,v in zip(gg,coef) if v!=0)
        for name,rows in [('nested_folds',folds),('nested_filter_audit',audits),('nested_inner_tuning',tuning),('nested_oof_predictions',oof),('nested_selected_coefficients',coeffs)]:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
        print('OUTER RESULT:',folds[-1],flush=True)
    f=pd.DataFrame(folds);assert len(oof)==len(y) and len({r['patient'] for r in oof})==len(y)
    summary=pd.DataFrame([{'outer_folds':len(f),'mean_Cindex':f.outer_Cindex.mean(),'SD_Cindex':f.outer_Cindex.std(ddof=1),'n_development':len(y),'events':int(y['event'].sum())}]);summary.to_csv(out/'nested_summary.csv',index=False)
    print(summary.to_string(index=False));print('Report as separate five-fold nested LASSO-Cox sensitivity analysis. Do not pool risk scores from independently fitted folds for a single C-index.')
if __name__=='__main__':main()
