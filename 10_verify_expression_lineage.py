"""Local, read-only RAPTOR-lnc expression provenance audit. No model fitting.
Writes only a new JSON report; never overwrites research inputs.
"""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def unversion(s):
    return str(s).split('.')[0]


def parse_gtf(path):
    # Reconstruct the saved notebook's exon-length sums, and separately
    # calculate union-exon lengths for diagnosis, not model fitting.
    info = {}
    headers = []
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#'):
                if len(headers) < 12:
                    headers.append(line.strip())
                continue
            cols = line.rstrip('\n').split('\t')
            if len(cols) != 9 or cols[2] not in ('gene', 'exon'):
                continue
            a = dict(re.findall(r'(\w+)\s+"([^"]*)"', cols[8]))
            gid = unversion(a.get('gene_id', ''))
            if not gid:
                continue
            if cols[2] == 'gene':
                info[gid] = {'biotype': a.get('gene_type', ''), 'sum': 0, 'intervals': []}
            elif gid in info:
                start, end = int(cols[3]), int(cols[4])
                info[gid]['sum'] += end - start + 1
                info[gid]['intervals'].append((cols[0], cols[6], start, end))
    rows = []
    for gid, v in info.items():
        merged = 0
        last_key = None
        last_start = last_end = 0
        for chrom, strand, start, end in sorted(v['intervals']):
            key = (chrom, strand)
            if key != last_key or start > last_end + 1:
                if last_key is not None:
                    merged += last_end - last_start + 1
                last_key, last_start, last_end = key, start, end
            else:
                last_end = max(last_end, end)
        if last_key is not None:
            merged += last_end - last_start + 1
        rows.append((gid, v['biotype'], v['sum'], merged))
    return pd.DataFrame(rows, columns=['gene', 'biotype', 'exon_sum', 'exon_union']).set_index('gene'), headers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()
    base = args.base
    counts_path = base / 'TCGA-KIRC.star_counts.tsv'
    gtf_path = base / 'gencode.v36.annotation.gtf'
    x_path = base / 'results' / 'patient cohort' / 'X_lncrna.csv'
    for path in (counts_path, gtf_path, x_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    print('Reading existing lncRNA matrix...', flush=True)
    x = pd.read_csv(x_path, index_col=0)
    x.index = x.index.astype(str)
    if x.index.has_duplicates or x.columns.has_duplicates:
        raise ValueError('Existing lncRNA matrix has duplicate patient or feature identifiers.')
    print('Parsing original GTF and checking exon overlap...', flush=True)
    ann, headers = parse_gtf(gtf_path)
    print('Loading primary-tumor count columns for the saved patients...', flush=True)
    columns = pd.read_csv(counts_path, sep='\t', nrows=0).columns.tolist()
    ids = set(x.index)
    selected = [c for c in columns[1:] if re.search(r'-01[A-Z]$', c) and c[:12] in ids]
    if not selected or set(c[:12] for c in selected) != ids:
        raise ValueError('Could not match every saved patient to primary tumor count columns.')
    counts = pd.read_csv(counts_path, sep='\t', usecols=[columns[0]]+selected, index_col=0)
    counts.columns = counts.columns.str[:12]
    counts = counts.T.groupby(level=0).mean().T
    counts.index = counts.index.map(unversion)
    counts = counts[~counts.index.duplicated()]
    counts = counts.loc[:, x.index]
    ann = ann.reindex(counts.index)
    lengths = ann.exon_sum.replace(0, np.nan)
    imputed = int(lengths.isna().sum())
    lengths = lengths.fillna(lengths.median())
    if not np.isfinite(lengths.to_numpy()).all() or (lengths <= 0).any():
        raise ValueError('Invalid legacy gene lengths.')
    print('Reconstructing legacy input exactly as in number.ipynb...', flush=True)
    rpk = counts.div(lengths/1000, axis=0)
    totals = rpk.sum(axis=0)
    if (totals <= 0).any():
        raise ValueError('Nonpositive legacy normalization denominator.')
    lnc = ann.index[ann.biotype.eq('lncRNA')]
    overlap = x.columns.intersection(lnc)
    if not len(overlap):
        raise ValueError('No matching lncRNA features.')
    legacy = np.log2(rpk.loc[overlap].div(totals, axis=1)*1e6+1).T
    del counts, rpk
    diff = legacy.to_numpy() - x.loc[:, overlap].to_numpy()
    good = np.isfinite(diff)
    valid = ann.exon_union.gt(0) & ann.exon_sum.notna()
    lnc_valid = valid & ann.biotype.eq('lncRNA')
    report = {
        'purpose': 'Legacy expression lineage and exon-length audit only; no scientific result replacements.',
        'input_sha256': {path.name: sha256(path) for path in (counts_path, gtf_path, x_path)},
        'gtf_headers': headers,
        'saved_patients': len(x),
        'saved_features': len(x.columns),
        'matched_primary_tumor_columns': len(selected),
        'reconstructed_lncRNA_features': len(lnc),
        'matching_features': len(overlap),
        'all_saved_features_match': len(overlap)==len(x.columns),
        'legacy_finite_comparisons': int(good.sum()),
        'legacy_nonfinite_comparisons': int((~good).sum()),
        'legacy_max_abs_difference': float(np.max(np.abs(diff[good]))) if good.any() else None,
        'legacy_mean_abs_difference': float(np.mean(np.abs(diff[good]))) if good.any() else None,
        'legacy_all_finite_and_close_at_1e-8': bool(good.all() and np.allclose(legacy.to_numpy(), x.loc[:, overlap].to_numpy(), atol=1e-8, rtol=0)),
        'legacy_lengths_imputed': imputed,
        'genes_with_valid_exon_union': int(valid.sum()),
        'genes_with_exon_sum_greater_than_union': int((valid & ann.exon_sum.gt(ann.exon_union)).sum()),
        'lncRNAs_with_valid_exon_union': int(lnc_valid.sum()),
        'lncRNAs_with_exon_sum_greater_than_union': int((lnc_valid & ann.exon_sum.gt(ann.exon_union)).sum()),
    }
    out = base / 'TCBB_EXPRESSION_LINEAGE_AUDIT'
    out.mkdir(exist_ok=True)
    dest = out / 'expression_lineage_report.json'
    i = 1
    while dest.exists():
        dest = out / f'expression_lineage_report_{i}.json'
        i += 1
    with dest.open('x', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print('Saved:', dest)

if __name__ == '__main__':
    main()
