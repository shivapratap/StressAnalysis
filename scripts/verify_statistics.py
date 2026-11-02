#!/usr/bin/env python3
"""Independent verification of revision_statistics.py output. Different code paths:
 - F1 taken from the pipeline's saved subject_scores.csv (not recomputed from predictions)
 - prediction-key pairing checked by outer-join on (subject, original_row, true_code)
 - contrast inventory regenerated from the frozen family RULES and compared with the manifest list
 - sign test: float binomial pmf sum; sign-flip: meet-in-the-middle + searchsorted; Holm: step-down loop
 - omnibus: own ranker, own Friedman formula, one-shot permutations with different chunking
Usage: sh scripts/python.sh scripts/verify_statistics.py <input_run> <statistics_dir> <verification_json_out>
"""
import sys, os, json, math, itertools
import numpy as np, pandas as pd
from pathlib import Path
INPUT, OUT, VJ = sys.argv[1:4]
R2 = R3 = str(Path(INPUT).resolve()/'evaluations')
TOL = 1e-12
man = json.load(open(str(Path(__file__).resolve().parents[1]/'configs/revised_analysis.yaml')))
R = pd.read_csv(OUT + '/contrast_results.csv'); O = pd.read_csv(OUT + '/omnibus_O1_results.csv')
checks = {}
def rec(name, ok, detail=''): checks[name] = dict(pass_=bool(ok), detail=str(detail)); print(('PASS ' if ok else 'FAIL '), name, detail)

# ---- 1. contract inventory from rules
M = ['logreg', 'rf', 'svm', 'xgb']; G = ['Full', 'No-ACC', 'ACC-only']; E = ['E1', 'E2']; W = ['30s', '1min', '2min', '3min', '4min', '5min']
mid = lambda e, w, g, m: f'main__{e}__{w}__{g}__{m}'
gen = []
for e in E:
    for w in W:
        for m in M:
            for g in ['No-ACC', 'ACC-only']:
                fam = 'P1' if (m == 'rf' and w == '1min') else 'S1'
                gen.append((fam, mid(e, w, 'Full', m), mid(e, w, g, m)))
    for g in G:
        for m in M:
            for w in W:
                if w == '1min': continue
                fam = 'D1' if (g == 'Full' and m == 'rf') else 'D2'
                gen.append((fam, mid(e, '1min', g, m), mid(e, w, g, m)))
    for g in G:
        for a, b in itertools.combinations(M, 2): gen.append(('C1', mid(e, '1min', g, a), mid(e, '1min', g, b)))
    for w in W:
        gen.append(('R1', mid(e, w, 'Full', 'rf'), f'acc_simple__{e}__{w}__ACC-simple__rf'))
        for g in G: gen.append(('R2', mid(e, w, g, 'rf'), f'restricted__{e}__{w}__restricted_{g}__rf'))
        gen.append(('R3', mid(e, w, 'Full', 'rf'), f'hr_spo2_exclusion__{e}__{w}__No-HR-SpO2__rf'))
    for s in ['HR', 'EDA', 'SpO2', 'ST']:
        gen.append(('R3', mid(e, '1min', 'Full', 'rf'), f'focused_modality__{e}__1min__No-{s}__rf'))
        gen.append(('R3', f'focused_modality__{e}__1min__{s}-only__rf', f'reference__{e}__1min__Full__dummy'))
man_set = {(c['family'], c['A'], c['B']) for c in man['statistics']['contrasts']}
rec('inventory_328_unique', len(man['statistics']['contrasts']) == 328 and len(man_set) == 328)
fam_counts = pd.Series([g[0] for g in gen]).value_counts().to_dict()
rec('rule_generated_family_sizes_equal_frozen', fam_counts == {k: v['n'] for k, v in man['statistics']['families'].items()}, fam_counts)
exact = set(gen) == man_set
if not exact:
    unordered = {(f, frozenset((a, b))) for f, a, b in gen} == {(f, frozenset((a, b))) for f, a, b in man_set}
    rec('rule_generated_contrasts_equal_manifest_exact_orientation', False, f'orientation-insensitive match={unordered}')
else: rec('rule_generated_contrasts_equal_manifest_exact_orientation', True)
res_set = set(zip(R.family, R.A, R.B)); rec('results_contrasts_equal_manifest', res_set == man_set and len(R) == 328)
rec('contrast_ids_unique_complete', sorted(R.contrast_id) == list(range(1, 329)))

# ---- 2. exact pairing via independent join + F1 from saved subject_scores
def cdir(cid): return (R3 if cid.split('__')[0] in ('restricted', 'hr_spo2_exclusion', 'focused_modality') else R2) + '/' + cid
fc = {}; kc = {}
def f1s(cid):
    if cid not in fc:
        S = pd.read_csv(cdir(cid) + '/subject_scores.csv', float_precision='round_trip').sort_values('subject')
        assert list(S.subject) == list(range(1, 21)); fc[cid] = S.f1.to_numpy()
    return fc[cid]
def keys(cid):
    if cid not in kc:
        P = pd.read_csv(cdir(cid) + '/predictions.csv'); kc[cid] = P[['subject', 'original_row', 'true_code']].sort_values(['subject', 'original_row']).reset_index(drop=True)
    return kc[cid]
bad_pair = []; 
for c in man['statistics']['contrasts']:
    ka, kb = keys(c['A']), keys(c['B'])
    j = ka.merge(kb, on=['subject', 'original_row'], how='outer', indicator=True, suffixes=('_a', '_b'))
    if not ((j._merge == 'both').all() and (j.true_code_a == j.true_code_b).all() and ka.subject.nunique() == 20 and (ka.groupby('subject').size() == ka.groupby('subject').size().iloc[0]).all()):
        bad_pair.append((c['A'], c['B']))
rec('pairing_all_328_identical_keys_and_true_codes_20_participants', not bad_pair, bad_pair[:3])

# ---- 3. recompute each row independently
def binom_p(npos, nneg):
    n = npos + nneg
    if n == 0: return 1.0
    k = min(npos, nneg); return min(1.0, 2 * sum(math.comb(n, i) / 2.0 ** n for i in range(k + 1)))
def flip_mitm(d):
    nz = np.abs(d[np.abs(d) > TOL]); obs = abs(d.sum()) / 20.0; h = len(nz) // 2
    def sums(v):
        s = np.zeros(1)
        for x in v: s = np.concatenate([s + x, s - x])
        return s
    s1, s2 = sums(nz[:h]), np.sort(sums(nz[h:])); thr = (obs - TOL) * 20.0
    # count pairs with |s1+s2| >= thr  ==  s2 >= thr - s1  or  s2 <= -thr - s1
    hi = len(s2) - np.searchsorted(s2, thr - s1, side='left'); lo = np.searchsorted(s2, -thr - s1, side='right')
    if thr <= 0: return 1.0     # every assignment qualifies (observed |mean| is 0 within tolerance); the two tails would overlap
    return float((hi + lo).sum() / (len(s1) * len(s2)))
def holm_loop(p):
    m = len(p); idx = sorted(range(m), key=lambda i: (p[i], i)); adj = [0.0] * m; prev = 0.0
    for rank, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - rank) * p[i])); adj[i] = prev
    return adj
boot = np.random.default_rng(0).integers(0, 20, size=(1000, 20))
mx = dict(f1=0, mean=0, ci=0, ps=0, pf=0, hs=0, hf=0); cnt_bad = 0; ok_counts = True
V = R.copy()
for i, r in V.iterrows():
    d = f1s(r.A) - f1s(r.B)
    pos, neg = int((d > TOL).sum()), int((d < -TOL).sum())
    if (pos, neg, 20 - pos - neg) != (r.positive, r.negative, r.tied) or pos + neg != r.n_nonzero or r.positive + r.negative + r.tied != 20: ok_counts = False
    mx['mean'] = max(mx['mean'], abs(d.mean() - r.mean_diff_f1))
    lo, hi = np.percentile(d[boot].mean(axis=1), [2.5, 97.5]); mx['ci'] = max(mx['ci'], abs(lo - r.ci_low), abs(hi - r.ci_high))
    mx['ps'] = max(mx['ps'], abs(binom_p(pos, neg) - r.p_sign_exact)); mx['pf'] = max(mx['pf'], abs(flip_mitm(d) - r.p_signflip_exact))
rec('counts_pos_neg_tied_match_all_328', ok_counts)
rec('mean_diff_from_saved_subject_scores_vs_ledger_reconstruction_max_abs<=1e-12', mx['mean'] <= 1e-12, mx['mean'])
rec('bootstrap_ci_max_abs<=1e-12', mx['ci'] <= 1e-12, mx['ci'])
rec('sign_test_p_max_abs<=1e-12', mx['ps'] <= 1e-12, mx['ps'])
rec('signflip_p_max_abs<=1e-12 (meet-in-the-middle vs enumeration)', mx['pf'] <= 1e-12, mx['pf'])
hdev = 0; flag_ok = True
for fam, g in V.groupby('family'):
    for col, adjc, flagc in [('p_sign_exact', 'p_sign_holm', 'sign_holm_le_0.05'), ('p_signflip_exact', 'p_signflip_holm', 'signflip_holm_le_0.05')]:
        a = holm_loop(list(g[col])); hdev = max(hdev, max(abs(np.array(a) - g[adjc].values)))
        flag_ok &= bool(((np.array(a) <= 0.05) == g[flagc].values).all())
    rec(f'family_{fam}_size_{len(g)}_equals_frozen', len(g) == man['statistics']['families'][fam]['n'])
rec('holm_adjusted_p_max_abs<=1e-12_and_flags', hdev <= 1e-12 and flag_ok, hdev)
rec('adjusted_p_ge_raw_and_le_1', bool(((V.p_sign_holm >= V.p_sign_exact - 1e-15) & (V.p_sign_holm <= 1) & (V.p_signflip_holm >= V.p_signflip_exact - 1e-15) & (V.p_signflip_holm <= 1)).all()))

# ---- 4. omnibus independent
def myrank(v):
    v = np.round(v, 10); o = np.argsort(v, kind='stable'); r = np.empty(len(v)); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]: j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r
omx = 0; pdiff = 0; allm = True
for _, r in O.iterrows():
    X = np.array([f1s(f'main__{r.experiment}__{w}__{r.feature_group}__{r.model}') for w in W]).T; n, k = X.shape
    Rk = np.array([myrank(x) for x in X]); Rj = Rk.sum(0)
    tie = sum((c ** 3 - c) for x in X for c in np.unique(np.round(x, 10), return_counts=True)[1])
    C = 1 - tie / (n * k * (k * k - 1))
    if C <= 1e-15:
        allm &= (r.statistic == 0 and r.p_perm == 1.0); continue
    Q = (12 * ((Rj - n * (k + 1) / 2) ** 2).sum() / (n * k * (k + 1))) / C           # equivalent central form
    omx = max(omx, abs(Q - r.statistic))
    rng = np.random.default_rng(42); c = 0; done = 0; obs = (Rj ** 2).sum()
    while done < 99999:
        b = min(999, 99999 - done); P = rng.permuted(np.broadcast_to(Rk, (b, n, k)).copy(), axis=2)
        c += int(((P.sum(1) ** 2).sum(1) >= obs - 1e-9).sum()); done += b
    pdiff = max(pdiff, abs((1 + c) / 100000 - r.p_perm))
rec('omnibus_24_cells', len(O) == 24)
rec('omnibus_statistic_independent_formula_max_abs<=1e-9', omx <= 1e-9, omx)
rec('omnibus_permutation_p_identical_with_different_chunking', pdiff == 0 and allm, pdiff)
oh = holm_loop(list(O.p_perm)); rec('omnibus_holm_O1', max(abs(np.array(oh) - O.p_perm_holm_O1.values)) <= 1e-12)
json.dump(checks, open(VJ, 'w'), indent=1)
print('ALL PASS' if all(c['pass_'] for c in checks.values()) else 'FAILURES PRESENT', sum(c['pass_'] for c in checks.values()), '/', len(checks))

if not all(c['pass_'] for c in checks.values()): sys.exit(1)
