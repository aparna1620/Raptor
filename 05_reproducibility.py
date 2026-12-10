"""Recover original scaler and verify saved TCGA predictions; document local environment and input hashes."""
from common import *
from sklearn.preprocessing import StandardScaler
from importlib.metadata import version,PackageNotFoundError
import hashlib,json,platform,sys,subprocess

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=parser(__doc__);p.add_argument('--expression',type=Path);p.add_argument('--coefficients',type=Path);p.add_argument('--original-scores',type=Path);p.add_argument('--predictions',type=Path);a=p.parse_args();out=output(a)
    xp=locate(a.root,['results/patient cohort/tcga_lncrna_filtered.tsv','results/results_v2/tcga_lncrna_filtered.tsv','results_v2/tcga_lncrna_filtered.tsv','tcga_lncrna_filtered.tsv'],a.expression)
    cp=locate(a.root,['results/23-lncRNA signature constructed/lasso_selected_genes.tsv','results/results_v2/lasso_selected_genes.tsv','results_v2/lasso_selected_genes.tsv','lasso_selected_genes.tsv'],a.coefficients)
    rp=locate(a.root,['results/23-lncRNA signature constructed/lasso_risk_scores.tsv','results/results_v2/lasso_risk_scores.tsv','results_v2/lasso_risk_scores.tsv','lasso_risk_scores.tsv'],a.original_scores)
    c=pd.read_csv(cp,sep='\t');genes=c.gene_id.astype(str).tolist();beta=c.coefficient.to_numpy(float)
    if len(genes)!=23 or len(set(genes))!=23:raise ValueError('Expected 23 original full-precision coefficients')
    X=pd.read_csv(xp,sep='\t',index_col=0);X.index=X.index.astype(str).str[:12]
    r=pd.read_csv(rp,sep='\t').set_index('sample_id');r.index=r.index.astype(str).str[:12]
    if len(r)!=531 or not r.index.is_unique or not X.index.is_unique or not set(r.index)<=set(X.index):raise ValueError('Original 531 patients not uniquely aligned')
    X=X.loc[r.index,genes];sc=StandardScaler().fit(X);recalc=sc.transform(X)@beta;err=float(np.max(np.abs(recalc-r.risk_score.to_numpy())))
    if err>1e-10:raise ValueError(f'Scaler recovery FAILED: max error {err:.6g}; do not claim verified')
    s=pd.DataFrame({'gene_id':genes,'coefficient_standardized':beta,'tcga_mean':sc.mean_,'tcga_sd_population':sc.scale_,'coefficient_unstandardized_equivalent':beta/sc.scale_});s.to_csv(out/'S4_verified_scaler.csv',index=False)
    print('Original score max absolute error:',err,'constant on unstandardized scale:',-np.dot(beta/sc.scale_,sc.mean_))
    # Record the current environment, not the historical training environment.
    versions={}
    for pkg in ['numpy','pandas','scipy','scikit-learn','scikit-survival','lifelines','matplotlib','joblib','statsmodels','gseapy','ipykernel']:
        try:versions[pkg]=version(pkg)
        except PackageNotFoundError:versions[pkg]='not installed'
    env={'python':sys.version,'platform':platform.platform(),'packages':versions,'note':'Current execution environment, not evidence of original historical versions'}
    (out/'software_versions.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    with (out/'pip_freeze_current.txt').open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
    candidates={'TCGA filtered expression':xp,'original fitted coefficients':cp,'original fitted scores':rp}
    optional={'TCGA unfiltered expression':['results/patient cohort/X_lncrna.csv','results/results_v2/X_lncrna.csv','results_v2/X_lncrna.csv','X_lncrna.csv'],'TCGA survival':['results/patient cohort/y_survival_clinical.csv','results/results_v2/y_survival_clinical.csv','results_v2/y_survival_clinical.csv','y_survival_clinical.csv'],'TCGA benchmark survival':['boot.csv'],'CPTAC expression':['results/CPTAC independent validation/cptac_rna_log2.tsv','cptac_rna_log2.tsv'],'GENCODE annotation':['gencode.v36.annotation.gtf','full_gencode_annotation.csv'],'comparator annotation':['full_gencode_annotation.csv','../benchmark_results/full_gencode_annotation.csv'],'comparator TCGA clinical':['processed/y_clinical_survival.csv'],'CPTAC metadata':['ccRCC_metadata.txt'],'CPTAC survival':['ccRCC_survival.txt'],'CPTAC resolved cohort':['CPTAC_resolved_cohort.csv'],'TCGA counts':['TCGA-KIRC.star_counts.tsv'],'TCGA raw clinical':['TCGA-KIRC.clinical.tsv'],'TCGA raw survival':['TCGA-KIRC.survival.tsv'],'CPTAC PDC clinical':['PAN-CANCER DATASET/PDC_study_clinical_05042026_180553.tsv'],'comparator definitions':['../benchmark_results/my_signature.json','my_signature.json'],'final signature':['results/23-lncRNA signature constructed/FINAL_23_LNCRNA_SIGNATURE.csv','FINAL_23_LNCRNA_SIGNATURE.csv'],'nine-score benchmark':['../benchmark_results/Benchmark_Final.csv','Benchmark_Final.csv'],'signature notebook':['signatures.ipynb'],'primary benchmark notebook':['algorithm_compare.ipynb'],'development notebook':['number.ipynb']}
    for role,opts in optional.items():candidates[role]=locate(a.root,opts,required=False)
    candidates['CPTAC five-learner predictions']=prediction_file(a.root,a.predictions,required=False)
    print('Scaler inputs:',xp,cp,rp)
    manifest=[]
    for role,path in candidates.items():
        if path is None:manifest.append({'role':role,'file':'NOT FOUND','bytes':None,'sha256':None});continue
        print('Hashing:',path.name,flush=True);manifest.append({'role':role,'file':str(path),'bytes':path.stat().st_size,'sha256':sha256(path)})
    pd.DataFrame(manifest).to_csv(out/'input_manifest.csv',index=False)
    c.to_csv(out/'S1_original_coefficients.csv',index=False)
    bp=candidates['nine-score benchmark']
    if bp is not None:
        benchmark=pd.read_csv(bp)
        if len(benchmark)==18 and {'Signature','Dataset'}<=set(benchmark.columns) and benchmark.Signature.nunique()==9:
            benchmark.to_csv(out/'S2_archived_benchmark.csv',index=False)
        else:print('WARNING: benchmark is not the expected 18-row, nine-signature result. No S2 exported.')
    (out/'scaler_verification.json').write_text(json.dumps({'n_patients':len(r),'n_features':len(genes),'max_absolute_error':err,'additive_constant':float(-np.dot(beta/sc.scale_,sc.mean_))},indent=2))
    print('Saved scaler, versions and manifest. Original historical versions, data release/accession, permissions, repository deposition and declarations must be confirmed manually.')
if __name__=='__main__':main()
