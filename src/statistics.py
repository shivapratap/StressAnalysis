"""Exact tests and permutation analysis adapted from corrected revision_statistics.py.
The original calculations, contrast order, RNG streams and chunking are preserved.
"""
import os, sys, json, math, hashlib, platform
from pathlib import Path
from fractions import Fraction
import numpy as np, pandas as pd

def run(input_dir, output_dir):
    OUT = str(Path(output_dir).resolve())
    R2 = R3 = str(Path(input_dir).resolve()/'evaluations')
    TOL = 1e-12; ALPHA = 0.05
    CLASSES = {'E1': [1, 2, 4, 6], 'E2': [2, 4, 6]}
    WINS = ['30s', '1min', '2min', '3min', '4min', '5min']

    def sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
        return h.hexdigest()

    man_path = str(Path(__file__).resolve().parents[1] / 'configs/revised_analysis.yaml')
    man = json.load(open(man_path))
    assert man['reference_contract_sha256'] == 'd788844bc9ecaae21eda3bbb3183bf801d80e4b5766b3b4ca62e96658dd1e694'
    ST = man['statistics']; assert ST['zero_tolerance_absolute'] == TOL
    CON = ST['contrasts']; FAM = {k: v['n'] for k, v in ST['families'].items()}

    def cell_dir(cid):
        return (R3 if cid.split('__')[0] in ('restricted', 'hr_spo2_exclusion', 'focused_modality') else R2) + '/' + cid

    _cache = {}; _hash = {}
    def cell(cid):
        if cid in _cache: return _cache[cid]
        d = cell_dir(cid); e = cid.split('__')[1]; cl = CLASSES[e]
        pth = d + '/predictions.csv'; _hash[cid] = sha(pth)
        P = pd.read_csv(pth)
        assert sorted(P.subject.unique()) == list(range(1, 21)), cid
        assert len(P) == 20 * len(cl) and not P.duplicated(['subject','true_code']).any()
        assert set(P.true_code) == set(cl) and set(P.predicted_code).issubset(cl)
        P = P.sort_values(['subject', 'original_row']).reset_index(drop=True)
        f = []; er = []
        for s, g in P.groupby('subject', sort=True):
            sc = []
            for c in cl:
                tp = ((g.true_code == c) & (g.predicted_code == c)).sum()
                fp = ((g.true_code != c) & (g.predicted_code == c)).sum()
                fn = ((g.true_code == c) & (g.predicted_code != c)).sum()
                den = 2 * tp + fp + fn
                sc.append(0.0 if den == 0 else 2 * tp / den)
            f.append(np.mean(sc)); er.append(int((g.true_code != g.predicted_code).sum()))
        keys = P[['subject', 'original_row', 'true_code']].to_numpy()
        _cache[cid] = dict(f=np.array(f), e=np.array(er), keys=keys)
        return _cache[cid]

    BOOT = np.random.default_rng(0).integers(0, 20, size=(1000, 20))

    def sign_p(npos, nneg):
        n = npos + nneg
        if n == 0: return 1.0
        k = min(npos, nneg)
        tail = sum(math.comb(n, i) for i in range(k + 1))
        return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))

    def flip_p(d):
        nz = np.abs(d[np.abs(d) > TOL])
        obs = abs(d.sum()) / 20.0
        sums = np.zeros(1)
        for x in nz: sums = np.concatenate([sums + x, sums - x])
        return float((np.abs(sums) / 20.0 >= obs - TOL).sum() / len(sums)), len(sums)

    def holm(p):
        p = np.asarray(p, float); m = len(p); order = np.argsort(p, kind='mergesort')
        adj = np.empty(m); run = 0.0
        for r, i in enumerate(order):
            run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
        return adj

    # ---------------- contrasts
    rows = []
    for k, c in enumerate(CON):
        a, b = cell(c['A']), cell(c['B'])
        assert (a['keys'] == b['keys']).all(), ('key mismatch', c)       # identical subject/row/true-code pairing
        d = a['f'] - b['f']; assert len(d) == 20
        pos, neg = int((d > TOL).sum()), int((d < -TOL).sum()); zero = 20 - pos - neg
        lo, hi = np.percentile(d[BOOT].mean(1), [2.5, 97.5])
        pf, nfl = flip_p(d)
        e = c['A'].split('__')[1]; w = [x for x in c['A'].split('__') + c['B'].split('__') if x in WINS]
        rows.append(dict(contrast_id=k + 1, family=c['family'], experiment=e, window_A=c['A'].split('__')[2], window_B=c['B'].split('__')[2],
            A=c['A'], B=c['B'], mean_diff_f1=d.mean(), median_diff_f1=float(np.median(d)), ci_low=lo, ci_high=hi,
            positive=pos, negative=neg, tied=zero, n_nonzero=pos + neg, mean_A=a['f'].mean(), mean_B=b['f'].mean(),
            errors_A=int(a['e'].sum()), errors_B=int(b['e'].sum()), mean_diff_errors=float((a['e'] - b['e']).mean()),
            p_sign_exact=sign_p(pos, neg), p_signflip_exact=pf, signflip_assignments=nfl))
    R = pd.DataFrame(rows)
    assert R.groupby('family').size().to_dict() == FAM, R.groupby('family').size().to_dict()
    R['p_sign_holm'] = np.nan; R['p_signflip_holm'] = np.nan
    for fam, g in R.groupby('family'):
        R.loc[g.index, 'p_sign_holm'] = holm(g.p_sign_exact.values)
        R.loc[g.index, 'p_signflip_holm'] = holm(g.p_signflip_exact.values)
    R['sign_holm_le_0.05'] = R.p_sign_holm <= ALPHA; R['signflip_holm_le_0.05'] = R.p_signflip_holm <= ALPHA
    R['family_size'] = R.family.map(FAM)
    R['both_tests_agree_at_0.05'] = R['sign_holm_le_0.05'] == R['signflip_holm_le_0.05']

    # ---------------- omnibus O1 (exploratory)
    def avg_rank(v):
        return pd.Series(np.round(v, 10)).rank(method='average').to_numpy()
    om = []
    for e in ['E1', 'E2']:
        for g in ['Full', 'No-ACC', 'ACC-only']:
            for m in ['logreg', 'rf', 'svm', 'xgb']:
                X = np.array([cell(f'main__{e}__{w}__{g}__{m}')['f'] for w in WINS]).T      # 20 x 6
                n, k = X.shape
                Rk = np.array([avg_rank(r) for r in X])                                       # 20 x 6 average ranks
                ties = 0.0
                for r in X:
                    _, cnt = np.unique(np.round(r, 10), return_counts=True); ties += ((cnt ** 3) - cnt).sum()
                C = 1 - ties / (n * k * (k * k - 1))
                S2 = lambda cs: float(((2 * cs) ** 2).sum())     # exact: ranks are multiples of 0.5
                def T(s2):
                    sumsq = s2 / 4.0
                    return (12.0 / (n * k * (k + 1)) * sumsq - 3 * n * (k + 1)) / C
                if C <= 1e-15:
                    om.append(dict(experiment=e, feature_group=g, model=m, statistic=0.0, p_perm=1.0, all_tied=True, permutations=99999)); continue
                obs2 = S2(Rk.sum(0)); Tobs = T(obs2)
                rng = np.random.default_rng(42); cnt = 0; done = 0
                while done < 99999:
                    b = min(3333, 99999 - done)
                    P = rng.permuted(np.broadcast_to(Rk, (b, n, k)).copy(), axis=2)
                    cs = P.sum(1)                          # b x k, exact multiples of 0.5
                    s2 = ((2 * cs) ** 2).sum(1)
                    cnt += int((s2 >= obs2 - 1e-9).sum()); done += b
                om.append(dict(experiment=e, feature_group=g, model=m, statistic=Tobs, p_perm=(1 + cnt) / 100000, all_tied=False,
                               permutations=99999, count_ge=cnt, mean_F1_by_window=';'.join(f'{x:.4f}' for x in X.mean(0)), tie_correction_C=C))
    O = pd.DataFrame(om); assert len(O) == 24
    O['p_perm_holm_O1'] = holm(O.p_perm.values); O['holm_le_0.05'] = O.p_perm_holm_O1 <= ALPHA

    os.makedirs(OUT, exist_ok=True)
    R.to_csv(OUT + '/contrast_results.csv', index=False)
    O.to_csv(OUT + '/omnibus_O1_results.csv', index=False)
    json.dump(dict(cells_used=len(_hash), predictions_sha256=_hash, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                   platform=platform.platform(), machine=platform.machine(), manifest_sha256=sha(man_path),
                   freeze_sha256=man['reference_contract_sha256'], family_sizes=FAM, n_contrasts=len(R), bootstrap_seed=0, omnibus_seed=42,
                   omnibus_chunking='99999 permutations = 30 chunks x 3333; rng.permuted(rank array, axis=2) on one default_rng(42) stream per cell'),
              open(OUT + '/run_provenance.json', 'w'), indent=1, sort_keys=True)
    print(len(R), 'contrasts', R.groupby('family').size().to_dict(), 'cells', len(_hash))
    print(R.groupby('family')[['sign_holm_le_0.05', 'signflip_holm_le_0.05']].sum())
    print(O[['experiment', 'feature_group', 'model', 'statistic', 'p_perm', 'p_perm_holm_O1']].to_string())
