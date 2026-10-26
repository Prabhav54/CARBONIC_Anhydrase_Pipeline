import sys, json, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
RDLogger.DisableLog('rdApp.*')
src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
mols = {}
for s in d.clean_smiles.unique():
    m = Chem.MolFromSmiles(s)
    if m is not None: mols[s] = m
d = d[d.clean_smiles.isin(mols)].reset_index(drop=True)
uniq = list(mols)
fp_cache = {s: gen.GetFingerprintAsNumPy(mols[s]).astype(np.uint8) for s in uniq}
bv = {s: gen.GetFingerprint(mols[s]) for s in uniq}
scaf = {}
for s in uniq:
    try: scaf[s] = MurckoScaffold.MurckoScaffoldSmiles(mol=mols[s])
    except Exception: scaf[s] = s
X = np.stack([fp_cache[s] for s in d.clean_smiles])
y = d.pAffinity.values
isos = sorted(d.target_name.unique())
oh = pd.get_dummies(d.target_name)[isos].values.astype(np.uint8)
desc_cols = ['Protein_Hydrophobicity','Protein_Weight','Protein_Isoelectric','Protein_Aromaticity']
D = d[desc_cols].values.astype(float)
D = (D - D.mean(0)) / D.std(0)
feats = {'fp_only': X, 'fp+onehot': np.hstack([X, oh]), 'fp+4desc': np.hstack([X, D])}
mol_id = pd.factorize(d.clean_smiles)[0]
sc_id = pd.factorize(d.clean_smiles.map(scaf))[0]
n_iso_per_mol = d.groupby('clean_smiles').target_name.transform('nunique').values
R = {'n_rows': len(d), 'n_unique_mols': int(mol_id.max()+1), 'n_scaffolds': int(sc_id.max()+1),
     'mols_with_2plus_isoforms': int((d.groupby('clean_smiles').target_name.nunique() >= 2).sum()),
     'rows_in_multi_isoform_mols': int((n_iso_per_mol >= 2).sum())}
# cross-isoform agreement for shared molecules
pv = d.pivot_table(index='clean_smiles', columns='target_name', values='pAffinity')
pairs = {}
for a, b in [('CA I','CA II'),('CA II','CA IX'),('CA II','CA XII'),('CA IX','CA XII'),('CA I','CA IX'),('CA II','CA IV')]:
    if a in pv and b in pv:
        s = pv[[a, b]].dropna()
        if len(s) > 10: pairs[f'{a}|{b}'] = dict(n=int(len(s)), pearson=float(np.corrcoef(s[a], s[b])[0,1]), mean_diff=float((s[b]-s[a]).mean()), sd_diff=float((s[b]-s[a]).std()))
R['shared_pairs'] = pairs
print(json.dumps(R, indent=1), flush=True)
def fit(F, tr, te, seed):
    rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=2).fit(F[tr], y[tr])
    return rf.predict(F[te])
def per_iso(te, p):
    o = {}
    for t in isos:
        mk = d.target_name.values[te] == t
        o[t] = dict(n=int(mk.sum()), r2=float(r2_score(y[te][mk], p[mk])) if mk.sum() >= 3 else None)
    return o
res = []
# --- A: molecule-grouped, three feature sets, three seeds
for seed in [42, 1, 2]:
    tr, te = next(GroupShuffleSplit(1, test_size=.2, random_state=seed).split(X, y, mol_id))
    multi = n_iso_per_mol[te] >= 2
    preds = {}
    for name, F in feats.items():
        p = fit(F, tr, te, seed); preds[name] = p
        row = dict(split='molecule', seed=seed, feat=name, n_test=len(te), r2=float(r2_score(y[te], p)), mae=float(mean_absolute_error(y[te], p)),
                   r2_multi_isoform_subset=float(r2_score(y[te][multi], p[multi])) if multi.sum() > 30 else None, n_multi=int(multi.sum()))
        if name == 'fp+4desc': row['per_isoform'] = per_iso(te, p)
        res.append(row); print(seed, 'molecule', name, round(row['r2'], 4), 'multi', row['r2_multi_isoform_subset'], flush=True)
    if seed == 42:
        # novelty tiers for the v4 feature set
        p = preds['fp+4desc']; trs = list(set(d.clean_smiles.values[tr])); tr_bv = [bv[s] for s in trs]
        mx = np.array([max(DataStructs.BulkTanimotoSimilarity(bv[s], tr_bv)) for s in d.clean_smiles.values[te]])
        bins = [0, .4, .55, .7, .85, 1.01]; tiers = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mk = (mx >= lo) & (mx < hi)
            if mk.sum() > 20: tiers.append(dict(lo=lo, hi=min(hi, 1.0), n=int(mk.sum()), r2=float(r2_score(y[te][mk], p[mk])), mae=float(mean_absolute_error(y[te][mk], p[mk]))))
        R['novelty_tiers_seed42'] = tiers; print('tiers', tiers, flush=True)
        R['median_max_tanimoto_test_to_train'] = float(np.median(mx))
        # measured vs predicted selectivity for test molecules measured on both isoforms
        tdf = d.iloc[te].copy(); tdf['p_v4'] = preds['fp+4desc']; tdf['p_fp'] = preds['fp_only']
        sel = {}
        for a, b in [('CA II','CA IX'),('CA II','CA XII'),('CA I','CA II'),('CA IX','CA XII')]:
            A = tdf[tdf.target_name == a].set_index('clean_smiles'); B = tdf[tdf.target_name == b].set_index('clean_smiles')
            idx = A.index.intersection(B.index)
            if len(idx) >= 15:
                dm = (B.loc[idx, 'pAffinity'] - A.loc[idx, 'pAffinity']).values
                dp = (B.loc[idx, 'p_v4'] - A.loc[idx, 'p_v4']).values
                sel[f'{b}-{a}'] = dict(n=int(len(idx)), measured_sd=float(dm.std()), spearman_pred_vs_measured=float(spearmanr(dm, dp)[0]),
                                       pred_delta_sd=float(dp.std()), frac_sign_agree=float(np.mean(np.sign(dm) == np.sign(dp))))
        R['selectivity_test_molecules'] = sel; print('sel', sel, flush=True)
# --- B: scaffold split, v4 features and fp-only, three seeds
for seed in [42, 1, 2]:
    tr, te = next(GroupShuffleSplit(1, test_size=.2, random_state=seed).split(X, y, sc_id))
    for name in ['fp+4desc', 'fp_only']:
        p = fit(feats[name], tr, te, seed)
        row = dict(split='scaffold', seed=seed, feat=name, n_test=len(te), r2=float(r2_score(y[te], p)), mae=float(mean_absolute_error(y[te], p)))
        if name == 'fp+4desc': row['per_isoform'] = per_iso(te, p)
        res.append(row); print(seed, 'scaffold', name, round(row['r2'], 4), flush=True)
R['runs'] = res
json.dump(R, open(out, 'w'), indent=1)
print('DONE', flush=True)
