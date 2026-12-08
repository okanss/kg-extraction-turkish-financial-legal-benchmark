"""Two additional automatic breakdowns for the six additional executions (post hoc):

(a) triple P/R/F1 restricted to source-extracted triples (pipeline-inferred edges removed);
(b) endpoint (entity) precision/recall by deterministic string normalisation - no model involved.

Not human validation. The reference is the rule-derived silver reference.
"""
import csv, json, re, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPHS = HERE.parents[1] / 'knowledge_graphs'
REF = json.loads((HERE / 'reference_silver.json').read_text())
MATCH = {(r['subject'], r['predicate'], r['object']): r['consensus_gold_id']
         for r in csv.DictReader((HERE / 'matches/candidate_matches.csv').open(encoding='utf-8-sig'))}
ORDER = ['qwen7', 'qwen14', 'llama3', 'llama8', 'gpt4o', 'gemini']
NG = len(REF['facts'])


def norm(s):
    """E1 URL -> host + MevzuatNo (or host + path); E2 names -> Turkish-aware lower case, OCR '=' and '(' read as i,
    diacritics folded, everything except letters and digits removed. Equality after normalisation is a match."""
    s = s.strip()
    if re.match(r'https?://', s, re.I):
        u = re.sub(r'\s+', '', s.lower())
        host = re.sub(r'^https?://(www\.)?', '', u).split('/')[0]
        m = re.search(r'mevzuatno=(\d+)', u)
        if m:
            return f'url:{host}:{m.group(1)}'
        return 'url:' + re.sub(r'^https?://(www\.)?', '', u).rstrip('/').replace('=', 'i')
    s = s.replace('İ', 'i').replace('I', 'ı').lower().replace('=', 'i').replace('(', 'i').replace('ı', 'i')
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]', '', s)


def prf(tp_p, n, tp_r, ng):
    p = tp_p / n if n else 0.0
    r = tp_r / ng
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ref_entities = {}
    for f in REF['facts']:
        for e in (f['subject'], f['object']):
            ref_entities.setdefault(norm(e), e)
    out = {'status': 'automatic_post_hoc_breakdowns_NOT_human_validation', 'reference_facts': NG,
           'reference_endpoints': len(ref_entities),
           'endpoint_matching': 'deterministic normalised string equality; translated or paraphrased names do not match',
           'graphs': []}
    for g in ORDER:
        ts = json.loads((GRAPHS / f'additional_{g}.json').read_text())['triples']
        keys = lambda inferred: list(dict.fromkeys((t['subject'], t['predicate'], t['object'])
                                                   for t in ts if bool(t.get('inferred')) == inferred))
        ext, inf = keys(False), keys(True)
        assert all(k in MATCH for k in ext + inf)
        tp = len({MATCH[k] for k in ext if MATCH[k] != 'NONE'})
        p, r, f1 = prf(tp, len(ext), tp, NG)
        ends = list(dict.fromkeys(e for t in ts for e in (t['subject'], t['object'])))
        hit_graph = [e for e in ends if norm(e) in ref_entities]
        hit_ref = {norm(e) for e in hit_graph}
        ep, er, ef = prf(len(hit_graph), len(ends), len(hit_ref), len(ref_entities))
        out['graphs'].append({'file': f'additional_{g}.json', 'extracted_triples': len(ext), 'inferred_triples': len(inf),
                              'extracted_only': {'TP': tp, 'precision': p, 'recall': r, 'F1': f1},
                              'inferred_only_TP': len({MATCH[k] for k in inf if MATCH[k] != 'NONE'}),
                              'endpoints': {'graph_endpoints': len(ends), 'graph_endpoints_matched': len(hit_graph),
                                            'reference_endpoints_matched': len(hit_ref), 'precision': ep, 'recall': er, 'F1': ef}})
        e = out['graphs'][-1]['endpoints']
        print(f"{g:7} extracted n={len(ext):3} TP={tp:2} P={p:.3f} R={r:.3f} F1={f1:.3f} | inferred n={len(inf):3} | "
              f"endpoints {e['graph_endpoints_matched']}/{e['graph_endpoints']} ref {e['reference_endpoints_matched']}/{len(ref_entities)} "
              f"P={ep:.3f} R={er:.3f} F1={ef:.3f}")
    (HERE / 'silver_prf_extras.json').write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
