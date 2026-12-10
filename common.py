from pathlib import Path
import argparse
import hashlib
import json
import re
from functools import lru_cache
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = next((p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if p.name.lower() == 'objective1'), Path.home() / 'Downloads' / 'objective1')
MODELS = {'LASSO':'lasso_score','ElasticNet':'elasticnet_score','CoxPH':'coxph_score','RSF':'rsf_score','GBM':'gbm_score'}
LABELS = {'LASSO':'LASSO-Cox','ElasticNet':'Elastic net','CoxPH':'CoxPH','RSF':'RSF','GBM':'GBM'}
def parser(desc):
    p=argparse.ArgumentParser(description=desc)
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--out',type=Path,default=None)
    return p

def output(args):
    p=args.out or args.root/'TCBB_REVIEW_CHECKS'; p.mkdir(parents=True,exist_ok=True); return p

@lru_cache(maxsize=4)
def file_index(root):
    index = {}
    for p in Path(root).rglob('*'):
        if p.is_file() and not any(x.lower() in {'.venv','venv','__pycache__','.git','tcbb_review_checks'} for x in p.relative_to(root).parts[:-1]):
            index.setdefault(p.name.lower(), []).append(p)
    return index


def candidate_paths(root, rel):
    root = Path(root).resolve()
    seen = set()
    for r in rel:
        for p in (root/r, SCRIPT_DIR/Path(r).name):
            if p.is_file() and p.resolve() not in seen:
                seen.add(p.resolve()); yield p.resolve()
    index = file_index(root)
    for r in rel:
        for p in sorted(index.get(Path(r).name.lower(), [])):
            if p.resolve() not in seen:
                seen.add(p.resolve()); yield p.resolve()


def explicit_path(root, override):
    path = Path(override).expanduser()
    choices = [path] if path.is_absolute() else [Path.cwd()/path, Path(root)/path, SCRIPT_DIR/path]
    for p in choices:
        if p.is_file(): return p.resolve()
    raise FileNotFoundError('Explicit input not found: '+str(override))


def locate(root, rel, override=None, required=True):
    if override is not None: return explicit_path(root, override)
    # Prefer the original notebook's named paths, then an existing local copy.
    for r in rel:
        p = Path(root)/r
        if p.is_file(): return p.resolve()
    for r in rel:
        p = SCRIPT_DIR/Path(r).name
        if p.is_file(): return p.resolve()
    matches = list(candidate_paths(root, rel))
    if len(matches)==1: return matches[0]
    if len(matches)>1:
        # Compare hashes before resolving files with identical names.
        hashes = set()
        for p in matches:
            with p.open('rb') as f:
                h=hashlib.sha256()
                for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
            hashes.add(h.hexdigest())
        if len(hashes)==1: return matches[0]
        msg='Multiple different candidate files. Supply the appropriate explicit input option:\n'+'\n'.join(map(str,matches))
        if required: raise ValueError(msg)
        print('WARNING:',msg); return None
    if required: raise FileNotFoundError('Input not found under '+str(root)+'. Expected one of: '+', '.join(rel))
    return None

PREDICTION_PATHS = [
    'BENCHMARK_FINAL_RESULTS/CPTAC_all_signature_risk_scores_FINAL.csv',
    'CPTAC_all_signature_risk_scores_FINAL.csv',
    'CPTAC_five_algorithm_predictions.csv',
]

def validate_predictions(p):
    cols=['patient','OS_days','OS_event',*MODELS.values()]
    d=pd.read_csv(p)
    if not set(cols)<=set(d.columns): raise ValueError('Not a five-algorithm prediction file')
    d=d[cols].copy()
    if d.patient.isna().any(): raise ValueError('Missing patient identifiers')
    d['patient']=d.patient.astype(str).str.strip().str.upper()
    for c in cols[1:]: d[c]=pd.to_numeric(d[c],errors='raise')
    if not d.patient.is_unique or (d.patient=='').any() or not np.isfinite(d[cols[1:]].to_numpy()).all() or not d.OS_event.isin([0,1]).all() or (d.OS_days<=0).any(): raise ValueError('Invalid/duplicate prediction records')
    if len(d)!=93 or d.OS_event.sum()!=20: raise ValueError(f'Expected 93 patients / 20 events, got {len(d)} / {d.OS_event.sum()}')
    # Check the archived five-model point estimates, not just the column names.
    expected=np.array([.7263,.7263,.7240,.6521,.5086])
    observed=pair_arrays(d)[2].mean(axis=0)
    if not np.allclose(observed,expected,atol=.000051,rtol=0):
        raise ValueError(f'Five-model concordance does not match archived results: {observed}')
    return d


def prediction_file(root, override=None, required=True):
    if override is not None:
        p=explicit_path(root,override); validate_predictions(p); return p
    good=[]; rejected=[]
    for p in candidate_paths(root,PREDICTION_PATHS):
        try: d=validate_predictions(p)
        except (ValueError,TypeError,KeyError,pd.errors.ParserError) as exc:
            rejected.append(f'{p}: {exc}'); continue
        good.append((p,d))
    if good:
        base=good[0][1].sort_values('patient').reset_index(drop=True)
        if any(not base.equals(d.sort_values('patient').reset_index(drop=True)) for _,d in good[1:]):
            msg='Multiple distinct valid five-algorithm files: '+', '.join(str(p) for p,_ in good)+'. Use --predictions with the original path.'
            if required: raise ValueError(msg)
            print('WARNING:',msg); return None
        return good[0][0]
    msg='No matching original five-algorithm file found. Expected BENCHMARK_FINAL_RESULTS/CPTAC_all_signature_risk_scores_FINAL.csv with 93 patients, 20 events and five score columns.\n'+'\n'.join(rejected)
    if required: raise FileNotFoundError(msg)
    print('WARNING:',msg); return None


def predictions(root, override=None):
    p=prediction_file(root,override); d=validate_predictions(p)
    print('Prediction input:',p); return d

def pair_arrays(d):
    t=d.OS_days.to_numpy(); e=d.OS_event.to_numpy().astype(bool); r=d[list(MODELS.values())].to_numpy()
    valid=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    i,j=np.where(valid)
    if not len(i): raise ValueError('No comparable pairs')
    s=(r[i]>r[j]).astype(float)+.5*(r[i]==r[j])
    return i,j,s

def harrell_bootstrap(d, *, paired=True, n_boot=2000, seed=42):
    i,j,s=pair_arrays(d); rng=np.random.default_rng(seed); n=len(d)
    # paired=True exactly matches previous review's multinomial patient bootstrap.
    # paired=False reconstructs the original notebook's integer-draw bootstrap.
    if paired:
        counts=rng.multinomial(n,np.ones(n)/n,size=n_boot)
    else:
        counts=np.array([np.bincount(rng.integers(0,n,size=n),minlength=n) for _ in range(n_boot)])
    w=counts[:,i]*counts[:,j]; den=w.sum(axis=1); ok=den>0
    if not paired: ok &= counts @ d.OS_event.to_numpy() >= 2
    return s.mean(axis=0), w[ok]@s/den[ok,None]
