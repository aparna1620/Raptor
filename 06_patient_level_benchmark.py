"""Audit repeated IDs and rerun the ORIGINAL fixed-panel five-model experiment on unique patients.
No original files are modified. New outputs go to TCBB_PATIENT_LEVEL_RECHECK.
Run with --audit-only first. The original panel is still selected on overlapping TCGA data.
"""
from pathlib import Path
import argparse, json, sys, subprocess, re
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path.home() / 'Downloads' / 'objective1'
NAMES = ['LASSO','ElasticNet','CoxPH','RSF','GBM']
LABELS = dict(zip(NAMES,['LASSO-Cox','Elastic net','CoxPH','RSF','GBM']))
SEED=42

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path)
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--cptac-age-unit',choices=['days','years'])
    for name in ['expression','survival','signature','boot','cptac-expression','cptac-survival','cptac-clinical']:
        p.add_argument('--'+name,type=Path)
    return p.parse_args()

def path(root,override,rel,optional=False):
    if override is not None:
        candidates=[override] if override.is_absolute() else [Path.cwd()/override, root/override]
    else:
        candidates=[root/rel,root/Path(rel).name]
    for p in candidates:
        if p.is_file():return p.resolve()
    if optional and override is None:return None
    raise FileNotFoundError('Input not found: '+str(candidates)+'; use explicit command-line path')

def ids(s,tcga=False):
    if s.isna().any():raise ValueError('Missing patient identifier')
    v=s.astype(str).str.strip().str.upper()
    if (v=='').any():raise ValueError('Empty patient identifier')
    return v.str[:12] if tcga else v

def unique(d,label):
    if not d.patient.is_unique:raise ValueError(label+' contains duplicate patient IDs; resolve source, not arbitrary row removal')

def outcomes(d,label):
    d=d.copy();d[['OS','OS.time']]=d[['OS','OS.time']].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(d[['OS','OS.time']]).all().all() or not d.OS.isin([0,1]).all() or (d['OS.time']<=0).any():raise ValueError(label+' invalid survival outcomes')
    return d

def load(a):
    p=a.root
    xp=path(p,a.expression,'results/patient cohort/tcga_lncrna_filtered.tsv')
    yp=path(p,a.survival,'results/patient cohort/y_survival_clinical.csv')
    sp=path(p,a.signature,'results/23-lncRNA signature constructed/FINAL_23_LNCRNA_SIGNATURE.csv')
    ep=path(p,a.cptac_expression,'results/CPTAC independent validation/cptac_rna_log2.tsv')
    op=path(p,a.cptac_survival,'results/CPTAC independent validation/CPTAC_final_validation_dataframe.csv')
    bp=path(p,a.boot,'boot.csv',optional=True)
    print('INPUTS:',xp,yp,sp,ep,op,bp,sep='\n',flush=True)
    sig=pd.read_csv(sp);genes=sig['gene_id'].astype(str).str.replace(r'\..*$','',regex=True).tolist()
    if len(genes)!=23 or len(set(genes))!=23:raise ValueError('Expected original 23 genes')
    header=pd.read_csv(xp,sep='\t',nrows=0).columns; idx=header[0]
    x=pd.read_csv(xp,sep='\t',usecols=[idx,*genes]).rename(columns={idx:'patient'}); x.patient=ids(x.patient,True);unique(x,'TCGA expression')
    y=pd.read_csv(yp);y.patient=ids(y.patient,True);unique(y,'TCGA clinical'); y=outcomes(y,'TCGA')
    tc=x.merge(y,on='patient',how='inner',validate='one_to_one')
    if len(tc)!=531 or tc.OS.sum()!=175:raise ValueError(f'Expected 531 unique TCGA patients and 175 events; got {len(tc)} / {tc.OS.sum()}')
    z=pd.read_csv(ep,sep='\t',index_col=0);z.index=z.index.astype(str).str.replace(r'\..*$','',regex=True)
    if any((z.index==g).sum()!=1 for g in genes):raise ValueError('CPTAC locked gene missing or ambiguous')
    z=z.loc[genes].T.reset_index().rename(columns={'index':'patient'});z.patient=ids(z.patient);unique(z,'CPTAC expression')
    o=pd.read_csv(op).rename(columns={'OS_days':'OS.time','OS_event':'OS'});o.patient=ids(o.patient);unique(o,'CPTAC survival');o=outcomes(o,'CPTAC')
    cp=z.merge(o[['patient','OS','OS.time']],on='patient',how='inner',validate='one_to_one')
    if len(cp)!=93 or cp.OS.sum()!=20:raise ValueError(f'Expected 93 unique CPTAC patients and 20 events; got {len(cp)} / {cp.OS.sum()}')
    for d in [tc,cp]:
        if not np.isfinite(d[genes].to_numpy(float)).all():raise ValueError('Nonfinite locked expression')
    return tc,cp,genes,x,bp

def audit(tc,cp,x,bp,out):
    tc[['patient','OS','OS.time']].to_csv(out/'TCGA_unique_membership.csv',index=False)
    cp[['patient','OS','OS.time']].to_csv(out/'CPTAC_unique_membership.csv',index=False)
    print('NEW TCGA:',len(tc),'unique IDs; events:',int(tc.OS.sum()))
    print('CPTAC:',len(cp),'unique IDs; events:',int(cp.OS.sum()))
    if bp is None:print('boot.csv unavailable: cannot audit old input');return
    b=pd.read_csv(bp);ev='OS_x' if 'OS_x' in b else 'OS';tm='OS.time_x' if 'OS.time_x' in b else 'OS.time'
    # Replicate original benchmark join: expression IDs truncated; survival IDs unmodified.
    old=x.merge(b[['patient',ev,tm]].rename(columns={ev:'OS',tm:'OS.time'}).assign(patient=b.patient.astype(str)),on='patient',how='inner').dropna()
    old=outcomes(old,'Old benchmark rows'); old[['patient','OS','OS.time']].to_csv(out/'old_benchmark_membership.csv',index=False)
    cnt=old.patient.value_counts().rename('occurrences').rename_axis('patient').reset_index();cnt.to_csv(out/'old_patient_multiplicity.csv',index=False)
    matched=old[['patient','OS','OS.time']].merge(tc[['patient','OS','OS.time']],on='patient',suffixes=('_old','_source'),how='left',validate='many_to_one')
    mismatches=matched[(matched.OS_old!=matched.OS_source)|(matched['OS.time_old']!=matched['OS.time_source'])];mismatches.to_csv(out/'old_outcome_discrepancies.csv',index=False)
    rows=[]
    for k,(tr,te) in enumerate(RepeatedKFold(n_splits=5,n_repeats=10,random_state=SEED).split(old),1):
        train=set(old.patient.iloc[tr]);test=old.patient.iloc[te];overlap=set(test)&train
        rows.append({'fold':k,'train_rows':len(tr),'test_rows':len(te),'shared_patient_ids':len(overlap),'test_rows_also_in_train':int(test.isin(train).sum()),'fraction_test_rows_also_in_train':float(test.isin(train).mean())})
    r=pd.DataFrame(rows);r.to_csv(out/'old_fold_patient_overlap.csv',index=False)
    summary={'old_rows':len(old),'old_unique_patients':int(old.patient.nunique()),'old_event_rows':int(old.OS.sum()),'patients_repeated':int((cnt.occurrences>1).sum()),'outcome_discrepancy_rows':len(mismatches),'folds_with_overlap':int((r.shared_patient_ids>0).sum()),'total_folds':len(r),'mean_fraction_test_rows_also_in_train':float(r.fraction_test_rows_also_in_train.mean()),'note':'Audit of CURRENT boot.csv; historical file identity not independently established.'}
    (out/'old_benchmark_audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

def cindex(t,e,r):
    t=np.asarray(t);e=np.asarray(e,dtype=bool);r=np.asarray(r)
    valid=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    i,j=np.where(valid)
    if not len(i):raise ValueError('No comparable pairs')
    return float(((r[i]>r[j])+.5*(r[i]==r[j])).mean())

def boot_metrics(cp,pred,out):
    t=cp['OS.time'].to_numpy();e=cp.OS.to_numpy(bool);r=np.column_stack([pred[n] for n in NAMES]);n=len(cp)
    i,j=np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])))
    s=(r[i]>r[j]).astype(float)+.5*(r[i]==r[j]); point=s.mean(axis=0)
    def calc(counts,old_rule=False):
        w=counts[:,i]*counts[:,j];den=w.sum(axis=1);ok=den>0
        if old_rule:ok &= counts@e.astype(int)>=2
        return w[ok]@s/den[ok,None]
    rng=np.random.default_rng(SEED);b=calc(np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(2000)]),True)
    rng=np.random.default_rng(SEED);paired=calc(rng.multinomial(n,np.full(n,1/n),size=2000))
    lo,hi=np.quantile(b,[.025,.975],axis=0)
    rows=[]
    for a,c in combinations(range(5),2):
        l,h=np.quantile(paired[:,a]-paired[:,c],[.025,.975]);rows.append({'model_A':LABELS[NAMES[a]],'model_B':LABELS[NAMES[c]],'C_A_minus_C_B':point[a]-point[c],'CI_lower':l,'CI_upper':h,'valid_resamples':len(paired),'unadjusted_CI_excludes_zero':bool(l>0 or h<0)})
    pd.DataFrame(rows).to_csv(out/'paired_bootstrap_results.csv',index=False)
    return pd.DataFrame({'Algorithm':NAMES,'CPTAC_Cindex':point,'CI_lower':lo,'CI_upper':hi,'valid_bootstraps':len(b)})

def benchmark(tc,cp,genes,a,out):
    from sksurv.linear_model import CoxnetSurvivalAnalysis,CoxPHSurvivalAnalysis
    from sksurv.ensemble import RandomSurvivalForest,GradientBoostingSurvivalAnalysis
    from sksurv.util import Surv
    def model(n):
        if n=='LASSO':return CoxnetSurvivalAnalysis(l1_ratio=1.,alpha_min_ratio=.01,max_iter=100000)
        if n=='ElasticNet':return CoxnetSurvivalAnalysis(l1_ratio=.5,alpha_min_ratio=.01,max_iter=100000)
        if n=='CoxPH':return CoxPHSurvivalAnalysis()
        if n=='RSF':return RandomSurvivalForest(n_estimators=500,min_samples_leaf=5,random_state=SEED,n_jobs=a.jobs)
        return GradientBoostingSurvivalAnalysis(n_estimators=300,learning_rate=.05,random_state=SEED)
    X=tc[genes];Z=cp[genes];y=Surv.from_arrays(tc.OS.astype(bool),tc['OS.time'])
    def fit(n,tr,te,Y):
        m=model(n)
        if n in ('LASSO','ElasticNet'):
            sc=StandardScaler();tr=sc.fit_transform(tr);te=sc.transform(te)
        m.fit(tr,Y);return m.predict(te)
    folds=list(RepeatedKFold(n_splits=5,n_repeats=10,random_state=SEED).split(X));rows=[];pred={}
    for n in NAMES:
        for k,(tr,te) in enumerate(folds,1):
            assert not set(tc.patient.iloc[tr])&set(tc.patient.iloc[te])
            r=fit(n,X.iloc[tr],X.iloc[te],y[tr]);v=cindex(tc['OS.time'].iloc[te],tc.OS.iloc[te],r)
            rows.append({'Algorithm':n,'Fold':k,'Cindex':v});print(n,k,v,flush=True)
        pred[n]=fit(n,X,Z,y);print('EXTERNAL',n,cindex(cp['OS.time'],cp.OS,pred[n]),flush=True)
        pd.DataFrame(rows).to_csv(out/'TCGA_fold_level_cindex.csv',index=False)
    f=pd.DataFrame(rows);summary=f.groupby('Algorithm',sort=False).Cindex.agg(Mean_Cindex='mean',SD='std',Median='median',Minimum='min',Maximum='max',N_folds='count').reset_index()
    summary.to_csv(out/'TCGA_internal_benchmark.csv',index=False)
    score=cp[['patient','OS.time','OS']].rename(columns={'OS.time':'OS_days','OS':'OS_event'}).copy()
    for n in NAMES:score[n.lower()+'_score']=pred[n]
    score.to_csv(out/'CPTAC_patient_level_predictions.csv',index=False)
    tab=summary.merge(boot_metrics(cp,pred,out),on='Algorithm',validate='one_to_one');tab['Generalization_Gap']=tab.Mean_Cindex-tab.CPTAC_Cindex;tab.to_csv(out/'Figure2_values.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tab=tab.sort_values('Mean_Cindex',ascending=False).reset_index(drop=True);fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained');yy=np.arange(len(tab))
    for k,r in tab.iterrows():ax.plot([r.Mean_Cindex,r.CPTAC_Cindex],[k,k],color='.65',lw=2,zorder=1)
    ax.scatter(tab.Mean_Cindex,yy,marker='o',label='TCGA conditional CV',zorder=3)
    # Draw intervals directly (does not assume point estimate inside percentile interval).
    ax.hlines(yy,tab.CI_lower,tab.CI_upper,color='#B54C39');ax.scatter(tab.CPTAC_Cindex,yy,marker='s',color='#B54C39',label='CPTAC external (95% CI)',zorder=4)
    ax.set_yticks(yy,[LABELS[n] for n in tab.Algorithm]);ax.invert_yaxis();ax.axvline(.5,ls='--',color='.5');ax.set_xlabel("Harrell's C-index");ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False);ax.grid(axis='x',alpha=.2)
    for ext in ['png','pdf']:fig.savefig(out/f'Figure2_generalization_gap.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig);print(tab.to_string(index=False))

def stage_group(v):
    s=str(v).strip().upper(); m=re.search(r'\b(?:STAGE\s*)?(IV|III|II|I|[1-4])(?:[ABC])?\b',s)
    if not m:return None
    return 'I/II' if m.group(1) in ('I','II','1','2') else 'III/IV'

def reverse_km_median(time, event):
    # Reverse KM: censoring is the event; deaths are censored.
    t=np.asarray(time,float); e=np.asarray(event,int); survival=1.0
    for v in np.unique(t):
        risk=np.count_nonzero(t>=v)
        deaths=np.count_nonzero((t==v)&(e==0))
        survival*=1-deaths/risk
        if survival<=0.5:return float(v)
    return float('inf')

def clinical_unique(df, out, name):
    # Merge only non-conflicting patient attributes; conflicting fields stay missing.
    df=df.copy(); df=df[df.patient.notna() & df.patient.ne('')]
    for col in ['age','sex','stage']:
        df[col]=df[col].replace(r'^\s*$',np.nan,regex=True)
    df['age']=pd.to_numeric(df.age,errors='coerce')
    for col in ['sex','stage']:
        df[col]=df[col].map(lambda v: str(v).strip().lower() if pd.notna(v) else np.nan)
    conflicts=[]; records=[]
    for patient,g in df.groupby('patient',sort=False):
        row={'patient':patient}
        for col in ['age','sex','stage']:
            vals=g[col].dropna().unique()
            row[col]=vals[0] if len(vals)==1 else np.nan
            if len(vals)>1:conflicts.append({'patient':patient,'field':col,'values':' | '.join(map(str,vals))})
        records.append(row)
    pd.DataFrame(conflicts,columns=['patient','field','values']).to_csv(out/f'{name}_clinical_conflicts.csv',index=False)
    print(name,'clinical rows:',len(df),'unique patients:',len(records),'conflicting fields:',len(conflicts))
    return pd.DataFrame(records,columns=['patient','age','sex','stage'])

def clinical_summary(tc,cp,a,out):
    if a.cptac_age_unit is None:
        print('Clinical metadata comparison skipped: provide --cptac-age-unit after confirming units.');return
    src=path(a.root,a.cptac_clinical,'PAN-CANCER DATASET/PDC_study_clinical_05042026_180553.tsv')
    meta=pd.read_csv(src,sep='\t'); known=set(cp.patient)
    cols=[c for c in ['Case Submitter ID','Case ID'] if c in meta]
    if not cols:raise ValueError('No recognized CPTAC clinical patient ID column')
    idcol=max(cols,key=lambda c:len(known&set(meta[c].dropna().astype(str).str.strip().str.upper())))
    meta['patient']=meta[idcol].astype('string').str.strip().str.upper();meta=meta[meta.patient.isin(known)].copy()
    if meta.empty:raise ValueError('No exact CPTAC clinical patient matches; verify source ID mapping')
    stage=next((c for c in ['AJCC Pathologic Stage','Tumor Stage','AJCC Clinical Stage'] if c in meta),None)
    if stage is None:raise ValueError('No recognized CPTAC stage column')
    meta=meta[['patient','Age at Diagnosis','Sex',stage]];meta.columns=['patient','age','sex','stage']
    meta=clinical_unique(meta,out,'CPTAC');meta['age']/=365.25 if a.cptac_age_unit=='days' else 1
    if meta.age.notna().any() and not 18<=meta.age.median()<=110:raise ValueError('Implausible CPTAC median age; check age units')
    cp=cp.merge(meta,on='patient',how='left',validate='one_to_one')
    rows=[]
    for name,d in [('TCGA',tc),('CPTAC',cp)]:
        n=len(d);age=pd.to_numeric(d.age,errors='coerce');stage=d.stage.map(stage_group);sex=d.sex.astype(str).str.strip().str.lower().replace({'1':'male','1.0':'male','0':'female','0.0':'female'})
        rows.append({'cohort':name,'n':n,'events':int(d.OS.sum()),'event_percent':100*d.OS.mean(),'censored_percent':100*(1-d.OS.mean()),'median_recorded_OS_days':d['OS.time'].median(),'reverse_KM_followup_days':reverse_km_median(d['OS.time'],d.OS),'age_known':age.notna().sum(),'age_median':age.median(),'age_Q1':age.quantile(.25),'age_Q3':age.quantile(.75),'stage_known':stage.notna().sum(),'stage_I_II_n':(stage=='I/II').sum(),'stage_III_IV_n':(stage=='III/IV').sum(),'male_n':(sex=='male').sum(),'female_n':(sex=='female').sum()})
    df=pd.DataFrame(rows);df.to_csv(out/'cohort_comparison.csv',index=False);print(df.T.to_string());print('CPTAC metadata:',src,'ID column:',idcol,'age unit:',a.cptac_age_unit)

def main():
    a=arguments();out=a.out or a.root/'TCBB_PATIENT_LEVEL_RECHECK';out.mkdir(parents=True,exist_ok=True)
    tc,cp,g,x,b=load(a);audit(tc,cp,x,b,out)
    # The descriptive cohort uses all survival-eligible cases; missing clinical values are retained.
    # CPTAC metadata units and mappings require explicit confirmation.
    cols=['patient','OS','OS.time','age','sex','stage'];tc[cols].to_csv(out/'TCGA_unique_clinical.csv',index=False)
    rows=[]
    for name,d in [('TCGA',tc),('CPTAC',cp)]:
        rows.append({'cohort':name,'n':len(d),'events':int(d.OS.sum()),'event_percent':100*d.OS.mean(),'censored_percent':100*(1-d.OS.mean()),'median_recorded_OS_days':d['OS.time'].median()})
    pd.DataFrame(rows).to_csv(out/'unique_cohort_survival_summary.csv',index=False)
    clinical_summary(tc,cp,a,out)
    if a.audit_only:print('Audit only; no model fitting. Outputs:',out);return
    with (out/'benchmark_software_versions.txt').open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
    benchmark(tc,cp,g,a,out);print('Completed patient-level benchmark:',out)
if __name__=='__main__':main()
