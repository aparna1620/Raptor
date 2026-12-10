"""Descriptive clinical and censoring comparison of the exact benchmark cohorts."""
from common import *
import re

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

def main():
    p=parser(__doc__);p.add_argument('--predictions',type=Path);p.add_argument('--boot',type=Path);p.add_argument('--expression',type=Path);p.add_argument('--signature',type=Path);p.add_argument('--tcga-clinical',type=Path);p.add_argument('--cptac-clinical',type=Path);p.add_argument('--cptac-age-unit',choices=['days','years'],required=True);a=p.parse_args();out=output(a)
    ext=predictions(a.root,a.predictions)
    bp=locate(a.root,['boot.csv'],a.boot)
    xp=locate(a.root,['results/patient cohort/tcga_lncrna_filtered.tsv','results/results_v2/tcga_lncrna_filtered.tsv','tcga_lncrna_filtered.tsv'],a.expression)
    sp=locate(a.root,['results/23-lncRNA signature constructed/FINAL_23_LNCRNA_SIGNATURE.csv','FINAL_23_LNCRNA_SIGNATURE.csv'],a.signature)
    yp=locate(a.root,['results/patient cohort/y_survival_clinical.csv','results/results_v2/y_survival_clinical.csv','results_v2/y_survival_clinical.csv','y_survival_clinical.csv'],a.tcga_clinical)
    print('TCGA input:',bp,xp,sp,yp,sep='\n')
    # Reproduce algorithm_compare.ipynb load_tcga exactly: truncate expression
    # barcodes only, retain first expression row, join original survival IDs.
    sig=pd.read_csv(sp); gene_col=next((c for c in sig if 'ensg' in c.lower() or 'gene' in c.lower()),sig.columns[0]); genes=sig[gene_col].astype(str).str.replace(r'\..*$','',regex=True).tolist()
    if len(genes)!=23 or len(set(genes))!=23:raise ValueError('Expected original 23-gene panel')
    header=pd.read_csv(xp,sep='\t',nrows=0).columns; idcol=header[0]
    if not set(genes)<=set(header):raise ValueError('Original expression matrix missing locked genes')
    expr=pd.read_csv(xp,sep='\t',usecols=[idcol,*genes]).rename(columns={idcol:'patient'})
    expr['patient']=expr.patient.astype(str).str[:12]
    expr=expr.drop_duplicates('patient')
    boot=pd.read_csv(bp)
    event='OS_x' if 'OS_x' in boot else 'OS'; time='OS.time_x' if 'OS.time_x' in boot else 'OS.time'
    surv=boot[['patient',event,time]].rename(columns={event:'event',time:'time'})
    # Do not truncate survival IDs: the original notebook did not do so.
    surv['patient']=surv.patient.astype(str)
    surv[surv.patient.duplicated(keep=False)].to_csv(out/'TCGA_boot_duplicate_ids.csv',index=False)
    tc=expr.merge(surv,on='patient',how='inner').dropna()[['patient','event','time']].copy()
    tc[['event','time']]=tc[['event','time']].apply(pd.to_numeric,errors='raise')
    tc.to_csv(out/'TCGA_benchmark_membership_audit.csv',index=False)
    dup=tc[tc.patient.duplicated(keep=False)];dup.to_csv(out/'TCGA_matched_duplicate_ids.csv',index=False)
    print('Original TCGA merge:',len(tc),'rows;',tc.patient.nunique(),'unique IDs;',tc.event.sum(),'events')
    if len(tc)!=528 or tc.event.sum()!=174 or not tc.patient.is_unique:
        raise ValueError('Original benchmark merge does not contain 528 unique patients / 174 events. Inspect the saved TCGA audit CSVs; do not silently drop or replace patients.')
    if not np.isfinite(tc[['event','time']].to_numpy()).all() or not tc.event.isin([0,1]).all() or (tc.time<=0).any():raise ValueError('Invalid TCGA survival outcomes')
    clin=pd.read_csv(yp)
    if 'patient' not in clin:clin=clin.rename(columns={clin.columns[0]:'patient'})
    clin=clin[['patient','age','sex','stage']].copy();clin['patient']=clin.patient.astype('string').str.strip().str.upper().str[:12]
    clin=clin[clin.patient.isin(tc.patient)]
    tc=tc.merge(clinical_unique(clin,out,'TCGA'),on='patient',how='left',validate='one_to_one')
    cp=pd.read_csv(locate(a.root,['PAN-CANCER DATASET/PDC_study_clinical_05042026_180553.tsv'],a.cptac_clinical),sep='\t'); ids=set(ext.patient); choices=[c for c in ['Case Submitter ID','Case ID'] if c in cp]
    if not choices:raise ValueError('CPTAC ID columns not found')
    idcol=max(choices,key=lambda c:len(ids&set(cp[c].astype(str).str.strip().str.upper())))
    cp['patient']=cp[idcol].astype(str).str.strip().str.upper();cp=cp[cp.patient.isin(ids)].copy()
    if cp.empty:raise ValueError('No exact CPTAC ID matches. Verify ID crosswalk, do not guess.')
    sc=next((c for c in ['AJCC Pathologic Stage','Tumor Stage','AJCC Clinical Stage'] if c in cp),None)
    if sc is None:raise ValueError('Stage column unavailable')
    cp=cp[['patient','Age at Diagnosis','Sex',sc]].drop_duplicates();cp.columns=['patient','age','sex','stage']
    cp=clinical_unique(cp,out,'CPTAC')
    print('CPTAC clinical ID column:',idcol,'; matched patients:',len(cp),'of',len(ext),' (exact ID match)')
    cp['age']=pd.to_numeric(cp.age,errors='coerce')/(365.25 if a.cptac_age_unit=='days' else 1)
    if cp.age.notna().any() and not 18 <= cp.age.median() <= 110: raise ValueError('CPTAC median age is implausible for an adult cohort; verify --cptac-age-unit against source metadata.')
    cp=ext[['patient','OS_days','OS_event']].rename(columns={'OS_days':'time','OS_event':'event'}).merge(cp,on='patient',how='left',validate='one_to_one')
    rows=[]
    for name,d in [('TCGA',tc),('CPTAC',cp)]:
        n=len(d);age=pd.to_numeric(d.age,errors='coerce'); stage=d.stage.map(stage_group);sex=d.sex.astype(str).str.strip().str.lower().replace({'1':'male','1.0':'male','0':'female','0.0':'female'})
        rows.append({'cohort':name,'n':n,'events':int(d.event.sum()),'event_percent':100*d.event.mean(),'censored_percent':100*(1-d.event.mean()),'median_recorded_OS_days':d.time.median(),'reverse_KM_followup_days':reverse_km_median(d.time,d.event),'age_known':age.notna().sum(),'age_median':age.median(),'age_Q1':age.quantile(.25),'age_Q3':age.quantile(.75),'stage_known':stage.notna().sum(),'stage_I_II_n':(stage=='I/II').sum(),'stage_I_II_percent_all':100*(stage=='I/II').sum()/n,'stage_III_IV_n':(stage=='III/IV').sum(),'male_n':(sex=='male').sum(),'female_n':(sex=='female').sum()})
    for name,d in [('TCGA',tc),('CPTAC',cp)]:
        print(name,'known age:',d.age.notna().sum(),'known sex:',d.sex.notna().sum(),'known stage:',d.stage.map(stage_group).notna().sum())
    res=pd.DataFrame(rows);res.to_csv(out/'cohort_comparison.csv',index=False);print(res.T.to_string());print('Verify age units, stage source and missingness before reporting. Recorded OS median is not reverse-KM follow-up.')
if __name__=='__main__':main()
