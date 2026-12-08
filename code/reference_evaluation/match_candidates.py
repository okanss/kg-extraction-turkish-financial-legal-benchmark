"""Map each pooled candidate triple to at most one fact of the rule-derived silver reference.

Automatic matching by a hosted model (OpenAI or Gemini); 10 triples per request. The matcher
sees the reference facts, not the extractor names. Not a human judgment.
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import api_helpers as A

MAPPING = json.loads((HERE / 'triple_index.json').read_text())
REF = json.loads((HERE / 'reference_silver.json').read_text())
GIDS = [f['id'] for f in REF['facts']]

SYSTEM = """You match knowledge-graph triples extracted by a system against a fixed REFERENCE list of facts.
The reference was derived from a short OCR-damaged Turkish list of financial legislation (a title, three sections, nine laws, the documents listed under each law, document types, article references and the URL printed under each item).

For each candidate triple decide whether it states the SAME fact as exactly one reference fact. Return that fact's id, or NONE.

Matching policy:
1. Entities. Subject and object must denote the same two entities as the reference fact. Case, Turkish/ASCII spelling, OCR damage ("=" or "(" for "i"), an English translation, or a faithful short form are accepted if the entity is still unambiguous. A fragment that could denote several entities ("yönetmelik", "tebliğ", "kanun", "mevzuat", "masak"), a generic or invented entity ("Law", "Documents", "Turkey"), or a name merged from several items is NOT the same entity.
2. Direction. The inverse phrasing of the same fact is accepted (e.g. "X is listed under Y" for "Y lists X"; "URL is the link of X" for "X has_url URL").
3. Relation.
   - has_url: the candidate must pair that exact item with that exact URL (compare the MevzuatNo digits / the path). Predicates such as "has url", "available at", "links to", "accessible at", "source" are accepted. The same item with a different URL is NONE.
   - has_type: the candidate must state the document type (Kanun/Law, Yönetmelik/Regulation, Tebliğ/Communiqué) of that item.
   - lists / contains: the candidate must state that the item is listed under / contained in / part of / included in that law, section or title. A generic association ("related to", "associated with", "linked to", "references") between exactly these two entities is also accepted as the listing fact.
   - refers_to_article: the candidate must connect that item with that article number.
   - A legal-force claim ("regulates", "governs", "is based on", "mandates", "implements", "issued under", "enforces") is NOT a listing fact: return NONE.
4. Transitive or skipped-level relations (title to a document, section to a document that is listed under a law, law to a URL of one of its documents, two laws, two documents) are not in the reference: return NONE.
5. If no single reference fact fits, or you are unsure, return NONE. Never pick the nearest fact just to give an answer.

Return JSON: {"matches": [{"index": n, "reason": "<at most 20 words>", "gold_id": "G0xx" or "NONE"}]} with one entry per candidate.

REFERENCE FACTS (id | subject | relation | object):
"""

ITEM = {'type': 'object', 'properties': {'index': {'type': 'integer'}, 'reason': {'type': 'string'},
                                         'gold_id': {'type': 'string', 'enum': GIDS + ['NONE']}},
        'required': ['index', 'reason', 'gold_id']}


def call_openai(model, key, system, user):
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['matches'],
              'properties': {'matches': {'type': 'array', 'items': {**ITEM, 'additionalProperties': False}}}}
    d = A.post('https://api.openai.com/v1/chat/completions', {'Authorization': 'Bearer ' + key},
               {'model': model, 'temperature': 0, 'seed': 20261208, 'max_tokens': 4000,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'matches', 'strict': True, 'schema': schema}}})
    u = d.get('usage', {})
    return d['choices'][0]['message']['content'], u.get('prompt_tokens', 0), u.get('completion_tokens', 0), d.get('model')


def call_gemini(model, key, system, user):
    d = A.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', {'x-goog-api-key': key},
               {'systemInstruction': {'parts': [{'text': system}]}, 'contents': [{'role': 'user', 'parts': [{'text': user}]}],
                'generationConfig': {'temperature': 0, 'seed': 20261208, 'maxOutputTokens': 16000,
                                     'responseMimeType': 'application/json',
                                     'responseSchema': {'type': 'object', 'required': ['matches'],
                                                        'properties': {'matches': {'type': 'array', 'items': ITEM}}},
                                     'thinkingConfig': {'thinkingLevel': 'low'}}})
    u = d.get('usageMetadata', {})
    text = ''.join(p.get('text', '') for p in d['candidates'][0]['content']['parts'] if not p.get('thought'))
    return text, u.get('promptTokenCount', 0), u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0), d.get('modelVersion')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--provider', required=True, choices=['openai', 'gemini'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--batch', type=int, default=10)
    ap.add_argument('--budget-usd', type=float, default=6.0)
    a = ap.parse_args()
    key = A.credentials()[a.provider]
    system = SYSTEM + '\n'.join(f"{f['id']} | {f['subject']} | {f['predicate']} | {f['object']}" for f in REF['facts'])
    done = {json.loads(l)['id'] for l in a.out.read_text().splitlines() if l.strip()} if a.out.exists() else set()
    records = MAPPING['records'][:a.limit] if a.limit else MAPPING['records']
    todo = [r for r in records if r['id'] not in done]
    up = a.out.with_suffix('.usage.json')
    usage = json.loads(up.read_text()) if up.exists() else {'input_tokens': 0, 'output_tokens': 0, 'requests': 0}
    pin, pout = A.PRICE[a.provider]
    fn = call_openai if a.provider == 'openai' else call_gemini
    t0 = time.time()
    with a.out.open('a') as f:
        for s in range(0, len(todo), a.batch):
            chunk = todo[s:s + a.batch]
            if (usage['input_tokens'] * pin + usage['output_tokens'] * pout) / 1e6 > a.budget_usd:
                print('BUDGET guard reached; stopping', file=sys.stderr, flush=True)
                break
            user = '\n\n'.join(f"Candidate {i}\nSubject: {r['subject']}\nPredicate: {r['predicate']}\nObject: {r['object']}"
                               for i, r in enumerate(chunk, 1)) + '\n\nMatch each candidate to one reference fact or NONE.'
            got = err = None
            for attempt in range(3):
                try:
                    text, ti, to, served = fn(a.model, key, system, user)
                    usage['input_tokens'] += ti; usage['output_tokens'] += to; usage['requests'] += 1
                    js = {j['index']: j for j in json.loads(text)['matches']}
                    assert set(js) == set(range(1, len(chunk) + 1)) and all(j['gold_id'] in GIDS + ['NONE'] for j in js.values())
                    got = js
                    break
                except Exception as e:
                    err = repr(e)[:300]
                    time.sleep(5 * (attempt + 1))
            usage['estimated_usd'] = round((usage['input_tokens'] * pin + usage['output_tokens'] * pout) / 1e6, 4)
            up.write_text(json.dumps(usage, indent=2))
            if got is None:
                print('FAILED batch', [r['id'] for r in chunk], err, file=sys.stderr, flush=True)
                continue
            for i, r in enumerate(chunk, 1):
                f.write(json.dumps({'id': r['id'], 'matcher': a.model, 'served_model': served,
                                    'gold_id': got[i]['gold_id'], 'reason': got[i]['reason']}, ensure_ascii=False) + '\n')
            f.flush()
            print(f"{s + len(chunk)}/{len(todo)} {time.time() - t0:.0f}s ${usage['estimated_usd']}", flush=True)


if __name__ == '__main__':
    main()
