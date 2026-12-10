"""Read-only audit of local input identity, input scales, cohort membership and software.
Run: python 07_final_provenance_audit.py --root C:\\path\\to\\objective1
Does not refit any model or overwrite research inputs. Results contain local paths;
review before sharing. Scale diagnostics are not a substitute for provider metadata.
"""
from pathlib import Path
import argparse, hashlib, json, sys, subprocess, platform
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd

NAMES = {
 'tcga_counts':['TCGA-KIRC.star_counts.tsv'],
 'tcga_clinical':['TCGA-KIRC.clinical.tsv'], 'tcga_survival':['TCGA-KIRC.survival.tsv'],
 'gencode':['gencode.v36.annotation.gtf'], 'unfiltered':['X_lncrna.csv'],
 'filtered':['tcga_lncrna_filtered.tsv'], 'clinical':['y_survival_clinical.csv'],
 'coefficients':['lasso_selected_genes.tsv'], 'original_scores':['lasso_risk_scores.tsv'],
 'archived_scores':['final_risk_scores.csv'], 'signature':['FINAL_23_LNCRNA_SIGNATURE.csv'],
 'cptac_source':['CCRCC_RNAseq.txt','CCRCC_RNAseq_gene_RSEM_coding_UQ_1500_log2_Tumor.txt'],
 'cptac_processed':['cptac_rna_log2.tsv'], 'cptac_metadata':['ccRCC_metadata.txt'],
 'cptac_survival':['ccRCC_survival.txt'], 'cptac_resolved':['CPTAC_resolved_cohort.csv'],
 'cptac_benchmark_survival':['CPTAC_final_validation_dataframe.csv'],
 'cptac_pdc_clinical':['PDC_study_clinical_05042026_180553.tsv'],
 'comparator_annotation':['full_gencode_annotation.csv'], 'comparator_clinical':['y_clinical_survival.csv'],
 'comparator_definitions':['my_signature.json'], 'comparator_benchmark':['Benchmark_Final.csv'],
 'boot_history':['boot.csv'], 'new_predictions':['CPTAC_patient_level_predictions.csv'],
 'nested_folds':['nested_folds.csv'], 'nested_filter_audit':['nested_filter_audit.csv'],
 'nested_inner_tuning':['nested_inner_tuning.csv'], 'nested_oof':['nested_oof_predictions.csv'],
 'nested_coefficients':['nested_selected_coefficients.csv'], 'local_hash_manifest':['input_manifest.csv'],
 'development_notebook':['number.ipynb'], 'comparator_notebook':['signatures.ipynb'],
 'clinical_notebook':['CLINICAL_MOLECULAR_FUSION.ipynb'], 'earlier_benchmark_notebook':['algorithm_compare.ipynb'],
}
PREFERRED={
 'unfiltered':'results/patient cohort/X_lncrna.csv','filtered':'results/patient cohort/tcga_lncrna_filtered.tsv',
 'clinical':'results/patient cohort/y_survival_clinical.csv','comparator_clinical':'processed/y_clinical_survival.csv',
 'cptac_source':'CCRCC_RNAseq.txt','cptac_processed':'results/CPTAC independent validation/cptac_rna_log2.tsv',
 'archived_scores':'results/Survival stratification in TCGA/final_risk_scores.csv',
 'signature':'results/23-lncRNA signature constructed/FINAL_23_LNCRNA_SIGNATURE.csv',
 'coefficients':'results/results_v2/lasso_selected_genes.tsv','original_scores':'code/lasso_risk_scores.tsv',
 'cptac_benchmark_survival':'results/CPTAC independent validation/CPTAC_final_validation_dataframe.csv',
 'new_predictions':'TCBB_PATIENT_LEVEL_RECHECK/CPTAC_patient_level_predictions.csv',
}

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

def run():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=Path.home()/'Downloads'/'objective1');a.add_argument('--out',type=Path);args=a.parse_args();root=args.root.resolve();out=args.out or root/'TCBB_FINAL_REPRO_AUDIT';out.mkdir(parents=True,exist_ok=True)
 if not root.is_dir():raise FileNotFoundError(root)
 index={}
 for p in root.rglob('*'):
  if p.is_file() and not any(q.lower() in {'.venv','venv','.git','__pycache__','tcbb_final_repro_audit','.venv_raptor_verify'} for q in p.relative_to(root).parts[:-1]):index.setdefault(p.name.lower(),[]).append(p)
 records=[];selected={};cache={}
 for role,names in NAMES.items():
  paths=sorted({p for name in names for p in index.get(name.lower(),[])})
  if not paths:records.append({'role':role,'status':'MISSING','relative_path':''});continue
  for p in paths:
   if p not in cache:cache[p]=digest(p)
  pref=root/PREFERRED[role] if role in PREFERRED else None
  if pref in paths:chosen=pref;status='NOTEBOOK_PATH'
  elif len({cache[p] for p in paths})==1:chosen=paths[0];status='SINGLE_OR_IDENTICAL'
  else:chosen=None;status='AMBIGUOUS_DIFFERENT_FILES'
  if chosen is not None:selected[role]=chosen
  for p in paths:records.append({'role':role,'status':status if p==chosen or chosen is None else 'OTHER_CANDIDATE','relative_path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':cache[p],'selected':p==chosen})
 pd.DataFrame(records).to_csv(out/'local_input_manifest.csv',index=False)
 report={'source_scale_warning':'Provider documentation must be matched to exact original download. Neither a filename nor these numeric diagnostics prove source scale.','scale_diagnostics':{},'membership':{},'environment':{'python':sys.version,'platform':platform.platform(),'packages':{}}}
 for pkg in ['numpy','pandas','scipy','scikit-learn','scikit-survival','lifelines','matplotlib','joblib']:
  try:report['environment']['packages'][pkg]=version(pkg)
  except PackageNotFoundError:report['environment']['packages'][pkg]='not installed'
 for role in ['tcga_counts','cptac_source','cptac_processed']:
  if role not in selected:continue
  x=pd.read_csv(selected[role],sep='\t',index_col=0,nrows=500).apply(pd.to_numeric,errors='coerce').to_numpy();z=x[np.isfinite(x)]
  if len(z)==0:report['scale_diagnostics'][role]={'error':'no numeric cells'};continue
  nonzero=z[z>0];small=nonzero[nonzero<25];inv=np.exp2(small)-1
  report['scale_diagnostics'][role]={'sampled_finite_values':len(z),'minimum':float(z.min()),'maximum':float(z.max()),'positive_values':len(nonzero),'integer_fraction_positive':float(np.mean(abs(nonzero-np.rint(nonzero))<1e-6)) if len(nonzero) else None,'fraction_positive_below_25_near_integer_after_inverse_log2':float(np.mean(np.isclose(inv,np.rint(inv),rtol=1e-5,atol=1e-5))) if len(inv) else None}
 if {'cptac_source','cptac_processed'}<=selected.keys():
  src=pd.read_csv(selected['cptac_source'],sep='\t',index_col=0);proc=pd.read_csv(selected['cptac_processed'],sep='\t',index_col=0)
  g=src.index.intersection(proc.index);c=src.columns.intersection(proc.columns)
  if len(g) and len(c) and src.index.is_unique and proc.index.is_unique:
   v=src.loc[g,c].to_numpy(float);w=proc.loc[g,c].to_numpy(float);ok=np.isfinite(v)&np.isfinite(w)&(v>-1)
   report['cptac_source_processed_comparison']={'source_shape':src.shape,'processed_shape':proc.shape,'matching_genes':len(g),'matching_samples':len(c),'finite_pairs':int(ok.sum()),'max_error_log2_source_plus_one':float(np.max(abs(np.log2(v[ok]+1)-w[ok]))) if ok.any() else None,'max_error_identity':float(np.max(abs(v[ok]-w[ok]))) if ok.any() else None}
  else:report['cptac_source_processed_comparison']={'error':'no unambiguous exact matching gene IDs and sample columns'}
 def membership(d):
  return {'rows':len(d),'unique_ids':int(d.index.nunique()),'duplicate_rows':int(d.index.duplicated().sum()),'events':int(pd.to_numeric(d.OS,errors='raise').sum()) if 'OS' in d else None}
 if {'unfiltered','comparator_clinical'}<=selected.keys():
  x=pd.read_csv(selected['unfiltered'],usecols=[0],index_col=0);y=pd.read_csv(selected['comparator_clinical'],index_col=0)
  common=x.index.intersection(y.index);x=x.loc[common];y=y.loc[common];remove=['TCGA-B4-5838','TCGA-BP-4798','TCGA-MM-A563'];x=x.drop(index=remove,errors='ignore');y=y.drop(index=remove,errors='ignore')
  report['membership']['comparator_TCGA_after_notebook_exclusions']={'expression':membership(x),'survival':membership(y),'same_order':x.index.equals(y.index)}
 if {'cptac_metadata','cptac_survival','cptac_resolved','cptac_processed'}<=selected.keys():
  c=pd.read_csv(selected['cptac_processed'],sep='\t',nrows=0,index_col=0).columns;meta=pd.read_csv(selected['cptac_metadata'],sep='\t',index_col=0);surv=pd.read_csv(selected['cptac_survival'],sep=r'\t+',engine='python',index_col=0);res=pd.read_csv(selected['cptac_resolved']);ids=[i for i in res.patient.astype(str) if i in c and i in meta.index and i in surv.index];v=surv.loc[ids];v.columns=v.columns.str.strip();report['membership']['comparator_CPTAC']={'requested_ids':len(ids),'unique_requested_ids':len(set(ids)),'survival_rows':len(v),'survival_unique_ids':int(v.index.nunique()),'events':int(pd.to_numeric(v.OS_event,errors='raise').sum()) if 'OS_event' in v else None,'metadata_rows':len(meta.loc[ids])}
 if {'archived_scores','clinical'}<=selected.keys():
  r=pd.read_csv(selected['archived_scores']);y=pd.read_csv(selected['clinical']);r.patient=r.patient.astype(str).str[:12];y.patient=y.patient.astype(str).str[:12];v=r.merge(y,on='patient').dropna(subset=['OS.time','OS','age','sex','stage']);report['membership']['clinical_fusion_complete_cases']=membership(v.set_index('patient'))
 check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True);report['environment']['pip_check_returncode']=check.returncode;(out/'pip_check.txt').write_text(check.stdout+check.stderr,encoding='utf-8')
 with (out/'pip_freeze.txt').open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=False)
 (out/'audit_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));print('Audit files:',out)
if __name__=='__main__':run()
