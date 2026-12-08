"""Precision / recall / F1 of each graph against the rule-derived silver reference.

Automatic evaluation. The reference is rule-derived (not expert gold) and the triple-to-fact
matching is done by two hosted models. Primary figures use CONSENSUS matching: a candidate
counts only if both matchers chose the same reference fact, and URL facts additionally pass a
deterministic URL check. Scoring rules follow human_validation/tools/score_validation.py:
exact duplicate triples are removed per graph and each reference fact earns at most one TP.
"""
import collections, csv, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAPPING = json.loads((HERE / 'triple_index.json').read_text())
REF = json.loads((HERE / 'reference_silver.json').read_text())
FACTS = {f['id']: f for f in REF['facts']}
MATCHERS = {'gpt-4o': 'matches/matches_gpt_4o.jsonl', 'gemini-3.1-pro-preview': 'matches/matches_gemini_3_1_pro.jsonl'}
TRIPLES = {r['id']: r for r in MAPPING['records']}


def load(rel):
    return {r['id']: r['gold_id'] for r in map(json.loads, filter(str.strip, (HERE / rel).read_text().splitlines()))}


def url_ok(cand, gold_url):
    """Deterministic guard for has_url matches: the candidate must carry the same URL."""
    text = (cand['subject'] + ' ' + cand['object']).lower().replace(' ', '')
    g = gold_url.lower()
    m = re.search(r'mevzuatno=(\d+)', g)
    if m:
        return m.group(1) in re.findall(r'mevzuatno=(\d+)', text)
    key = re.sub(r'^https?://(www\.)?', '', g).rstrip('/').replace('=', 'i')
    return key in text.replace('=', 'i')


def guard(tid, gid):
    if gid == 'NONE':
        return 'NONE'
    f = FACTS[gid]
    if f['predicate'] == 'has_url' and not url_ok(TRIPLES[tid], f['object']):
        return 'NONE'
    return gid


def prf(ids, match):
    uniq = list(dict.fromkeys(ids))
    hits = [match[i] for i in uniq if match.get(i, 'NONE') != 'NONE']
    tp = len(set(hits)); n = len(uniq); ng = len(FACTS)
    p = tp / n if n else 0.0; r = tp / ng; f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {'unique_triples': n, 'matched_triples': len(hits), 'TP': tp, 'FP': n - tp, 'FN': ng - tp,
            'redundant_matches': len(hits) - tp, 'precision': p, 'recall': r, 'F1': f1,
            'matched_gold_ids': sorted(set(hits))}


def main():
    raw = {k: load(v) for k, v in MATCHERS.items()}
    ids = [r['id'] for r in MAPPING['records']]
    assert all(set(v) == set(ids) for v in raw.values()), 'matcher output incomplete'
    guarded = {k: {i: guard(i, v[i]) for i in ids} for k, v in raw.items()}
    a, b = guarded.values()
    variants = {'consensus': {i: a[i] if a[i] == b[i] else 'NONE' for i in ids}, **guarded}
    na, nb = (sum(v[i] != 'NONE' for i in ids) for v in (a, b))
    same = sum(a[i] == b[i] for i in ids)
    ca, cb = collections.Counter(x != 'NONE' for x in a.values()), collections.Counter(x != 'NONE' for x in b.values())
    exp = sum(ca[k] * cb[k] for k in (True, False)) / len(ids) ** 2
    obs_bin = sum((a[i] != 'NONE') == (b[i] != 'NONE') for i in ids) / len(ids)
    out = {'status': 'automatic_silver_reference_scoring_NOT_human_validation',
           'source_sha256': MAPPING['source_sha256'], 'reference_facts': len(FACTS),
           'reference_by_relation': dict(collections.Counter(f['predicate'] for f in FACTS.values())),
           'pool_size': len(ids),
           'url_guard_rejections': {k: sum(raw[k][i] != 'NONE' and guarded[k][i] == 'NONE' for i in ids) for k in raw},
           'matcher_agreement': {'identical_decision': same / len(ids), 'matched_by': dict(zip(raw, (na, nb))),
                                 'matched_by_both_same_fact': sum(a[i] == b[i] != 'NONE' for i in ids),
                                 'match_vs_none_agreement': obs_bin,
                                 'match_vs_none_cohens_kappa': (obs_bin - exp) / (1 - exp) if exp < 1 else None},
           'interpretation': 'Rule-derived reference from one short input; matching by two hosted models that are also '
                             'benchmarked extractors. Consensus matching is conservative. Not expert-validated accuracy.',
           'graphs': []}
    for g in MAPPING['graphs']:
        if not g['source_verified']:
            continue  # historical graphs: input correspondence unverified, so they are not scored
        row = {'file': g['file'], 'model': g['metadata'].get('model'), 'source_verified': g['source_verified'],
               'raw_triples': len(g['ids'])}
        for name, m in variants.items():
            row[name] = prf(g['ids'], m)
        cons = set(row['consensus']['matched_gold_ids'])
        row['consensus_recall_by_relation'] = {
            rel: f"{sum(FACTS[x]['predicate'] == rel for x in cons)}/{n}" for rel, n in out['reference_by_relation'].items()}
        out['graphs'].append(row)
    (HERE / 'silver_prf_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2))
    with (HERE / 'silver_prf_table.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['graph', 'extractor', 'source_verified', 'unique_triples', 'TP', 'FP', 'FN', 'precision', 'recall', 'F1',
                    'precision_gpt4o_matcher', 'recall_gpt4o_matcher', 'F1_gpt4o_matcher',
                    'precision_gemini_matcher', 'recall_gemini_matcher', 'F1_gemini_matcher'])
        for r in out['graphs']:
            c = r['consensus']
            w.writerow([r['file'], r['model'], r['source_verified'], c['unique_triples'], c['TP'], c['FP'], c['FN']] +
                       [f"{c[k]:.3f}" for k in ('precision', 'recall', 'F1')] +
                       [f"{r[m][k]:.3f}" for m in MATCHERS for k in ('precision', 'recall', 'F1')])
    with (HERE / 'matches/candidate_matches.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['id', 'subject', 'predicate', 'object', 'gpt4o_gold_id', 'gemini_gold_id', 'consensus_gold_id',
                    'reference_subject', 'reference_relation', 'reference_object'])
        for i in ids:
            t = TRIPLES[i]; c = variants['consensus'][i]; rf = FACTS.get(c, {})
            w.writerow([i, t['subject'], t['predicate'], t['object'], a[i], b[i], c,
                        rf.get('subject', ''), rf.get('predicate', ''), rf.get('object', '')])
    print(json.dumps({k: out[k] for k in ('url_guard_rejections', 'matcher_agreement')}, indent=1))
    print(f"{'graph':36}{'n':>4}{'TP':>4}{'P':>7}{'R':>7}{'F1':>7}   F1(4o) F1(gem)")
    for r in out['graphs']:
        c = r['consensus']
        print(f"{r['file'][:35]:36}{c['unique_triples']:4}{c['TP']:4}{c['precision']:7.3f}{c['recall']:7.3f}{c['F1']:7.3f}"
              f"   {r['gpt-4o']['F1']:.3f}  {r['gemini-3.1-pro-preview']['F1']:.3f}")


if __name__ == '__main__':
    main()
