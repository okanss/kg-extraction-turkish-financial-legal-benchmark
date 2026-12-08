"""Derive a rule-based ("silver") reference graph from the exact benchmark input.

Deterministic, standard library only, no model involved. The rules encode the list layout of
the source (title > sections > laws > listed documents > URL). The result is NOT an
expert-built gold standard: the rules and the fact scope were written by the research team.
"""
import hashlib, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parents[2] / 'source/benchmark_input.txt'
OUT = Path(__file__).resolve().parent / 'reference_silver.json'

TYPE_WORDS = [('kanun', 'Kanun'), ('yönetmeli', 'Yönetmelik'), ('tebliğ', 'Tebliğ')]


def fix_ocr(s):
    """Rule N1: in names, '=' and '(' are OCR substitutes for the letter i."""
    return re.sub(r'\s+', ' ', s.replace('=', 'i').replace('(', 'i')).strip()


def lower_tr(s):
    return s.replace('İ', 'i').replace('I', 'ı').lower()


def main():
    raw = SOURCE.read_bytes()
    lines = raw.decode('utf-8').split('\n')
    facts, entities = [], {}

    def ent(name, kind, line, raw_text=None):
        entities.setdefault(name, {'name': name, 'kind': kind, 'line': line, 'raw': raw_text or name})
        return name

    def add(rel, s, o, ls, rule):
        facts.append({'id': f'G{len(facts) + 1:03d}', 'subject': s, 'predicate': rel, 'object': o,
                      'lines': sorted(set(ls)), 'rule': rule})

    # Pass 1: classify lines. A URL starts with http and absorbs following fragment lines
    # (lines without spaces that are not headings), because the OCR wrapped long URLs.
    items, i = [], 0
    while i < len(lines):
        t = lines[i].strip()
        n = i + 1
        if not t:
            i += 1
            continue
        if t.startswith('http'):
            url, ls = t, [n]
            while i + 1 < len(lines) and lines[i + 1].strip() and ' ' not in lines[i + 1].strip() \
                    and re.fullmatch(r'[=A-Za-z0-9&?.]{1,12}', lines[i + 1].strip()):
                i += 1
                url += lines[i].strip()
                ls.append(i + 1)
            items.append(('url', url, ls))
        elif re.match(r'^(I{1,3}|IV|V)- ', t):
            items.append(('section', t, [n]))
        elif re.match(r'^.\. \d+ sayılı Kanun$', t):
            items.append(('law', t, [n]))
        elif fix_ocr(t) in ('Yönetmelik', 'Tebliğ'):
            items.append(('subheading', fix_ocr(t), [n]))
        elif n == 1:
            items.append(('title', t, [n]))
        else:
            items.append(('doc', t, [n]))
        i += 1

    title = section = law = sub = last = None
    law_no = None
    for kind, text, ls in items:
        if kind == 'title':
            title = ent(fix_ocr(text), 'title', ls[0], text)
        elif kind == 'section':
            section = ent(fix_ocr(text), 'section', ls[0], text)
            add('contains', title, section, [1] + ls, 'R1 title contains each section heading')
            law = sub = None
            last = None
        elif kind == 'law':
            law_no = re.search(r'(\d+) sayılı', text).group(1)
            law = ent(f'{law_no} sayılı Kanun', 'law', ls[0], text)
            sub = None
            last = ('law', law, ls)
            add('contains', section, law, [entities[section]['line']] + ls, 'R2 section lists each law printed under it')
            add('has_type', law, 'Kanun', ls, 'R3 type word in the name')
        elif kind == 'subheading':
            sub = (text, ls[0])
        elif kind == 'doc':
            name = fix_ocr(text)
            name = re.sub(r'\s+\.pdf$', '.pdf', name)
            doc = ent(name, 'document', ls[0], text)
            parent = law or section
            add('lists', parent, doc, [entities[parent]['line']] + ls,
                'R4 a law (or, outside a law block, a section) lists each document printed under it')
            typ = None
            for key, label in TYPE_WORDS[1:]:
                if key in lower_tr(name):
                    typ = label
            if sub and not typ:
                typ = sub[0]
            if typ:
                add('has_type', doc, typ, ls + ([sub[1]] if sub else []),
                    'R5 type word in the name, else the type sub-heading the document is printed under')
            m = re.search(r'madde (\d+)', lower_tr(name))
            if m:
                add('refers_to_article', doc, f'madde {m.group(1)}', ls, 'R6 explicit article reference in the item')
            last = ('doc', doc, ls)
        elif kind == 'url':
            if last is None:
                continue
            owner_kind, owner, ols = last
            m = re.search(r'MevzuatNo=(\d+)', text)
            # R7: a URL belongs to the item printed directly above it, except that a URL whose
            # MevzuatNo equals the number of the enclosing law belongs to that law.
            if m and law and m.group(1) == law_no and owner_kind == 'doc':
                owner, ols = law, [entities[law]['line']]
            ent(text, 'url', ls[0])
            add('has_url', owner, text, ols + ls, 'R7 URL printed directly under the item (law-number URLs belong to the law)')
    out = {'schema': 'kg-silver-reference-v1', 'status': 'rule_derived_silver_reference_NOT_expert_gold',
           'source_sha256': hashlib.sha256(raw).hexdigest(),
           'scope': 'List headings, laws, listed documents, document types, explicit article references and '
                    'document-URL pairings stated by the layout of the source. No legal-force, transitive or '
                    'outside-knowledge facts.',
           'normalisation': "Names: '=' and '(' read as 'i' (OCR), whitespace collapsed. URLs: wrapped lines joined, otherwise verbatim.",
           'entities': list(entities.values()), 'facts': facts}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    import collections
    print(len(facts), 'facts', dict(collections.Counter(f['predicate'] for f in facts)))
    for f in facts:
        print(f['id'], '|', f['subject'][:45], '|', f['predicate'], '|', f['object'][-60:], f['lines'])


if __name__ == '__main__':
    main()
