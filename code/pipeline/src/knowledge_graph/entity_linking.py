"""
Entity linking to DBpedia using cosine similarity over TF-IDF n-gram vectors.
"""
from typing import Dict, List, Optional, Tuple, Set
import time
import requests
from urllib.parse import quote
import logging

try:
    # Prefer lightweight dependency to avoid heavy model downloads
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception as e:
    TfidfVectorizer = None  # type: ignore
    cosine_similarity = None  # type: ignore
    logging.warning("scikit-learn not available; DBpedia cosine similarity will be disabled until installed.")


DBPEDIA_SPARQL_ENDPOINT = "https://dbpedia.org/sparql"
DBPEDIA_LOOKUP_ENDPOINT = "https://lookup.dbpedia.org/api/search"
DBPEDIA_SPOTLIGHT_ENDPOINT = "https://api.dbpedia-spotlight.org/en/candidates"
HEADERS = {"Accept": "application/sparql-results+json"}
LOOKUP_HEADERS = {"Accept": "application/json", "User-Agent": "ai-knowledge-graph/1.0"}
SPOTLIGHT_HEADERS = {"Accept": "application/json", "User-Agent": "ai-knowledge-graph/1.0"}


def _sparql_search_labels(query: str, limit: int = 20, timeout: int = 15, retries: int = 3) -> List[Tuple[str, str]]:
    """
    Query DBpedia for resources whose English rdfs:label contains the query (case-insensitive).

    Returns a list of (uri, label).
    """
    # Use LCASE + CONTAINS for a simple candidate retrieval
    sparql = f"""
    SELECT DISTINCT ?resource ?label WHERE {{
      ?resource rdfs:label ?label .
      FILTER (lang(?label) = 'en')
      FILTER (CONTAINS(LCASE(?label), LCASE('{query.replace("'", "\\'")}')))
    }}
    LIMIT {limit}
    """
    params = {
        "query": sparql,
        "format": "application/sparql-results+json",
    }
    attempt = 0
    while attempt < retries:
        try:
            resp = requests.get(DBPEDIA_SPARQL_ENDPOINT, params=params, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            results: List[Tuple[str, str]] = []
            for b in data.get("results", {}).get("bindings", []):
                uri = b.get("resource", {}).get("value")
                label = b.get("label", {}).get("value")
                if uri and label:
                    results.append((uri, label))
            return results
        except Exception as e:
            attempt += 1
            if attempt >= retries:
                logging.warning(f"DBpedia SPARQL query failed for '{query}' after {retries} attempts: {e}")
                break
            # exponential backoff: 1s, 2s, 4s ...
            sleep_s = 2 ** (attempt - 1)
            logging.debug(f"SPARQL attempt {attempt} failed for '{query}', retrying in {sleep_s}s: {e}")
            time.sleep(sleep_s)
    return []


def _spotlight_search_labels(query: str, limit: int = 20, timeout: int = 10, retries: int = 3) -> List[Tuple[str, str]]:
    """
    Use DBpedia Spotlight candidates endpoint to fetch candidate entities for a short phrase.
    Returns a list of (uri, label).
    """
    # Spotlight works better with a small confidence for short queries
    params = {"text": query, "confidence": "0.2", "support": "0"}
    attempt = 0
    while attempt < retries:
        try:
            resp = requests.get(DBPEDIA_SPOTLIGHT_ENDPOINT, params=params, headers=SPOTLIGHT_HEADERS, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            results: List[Tuple[str, str]] = []
            # Response structure can be {"annotation": {"surfaceForm": [...]}}
            ann = data.get("annotation") or data
            surface_list = ann.get("surfaceForm") if isinstance(ann, dict) else None
            # Normalize to list
            if isinstance(surface_list, dict):
                surface_list = [surface_list]
            if not isinstance(surface_list, list):
                surface_list = []
            for sf in surface_list:
                # Each surfaceForm may contain a list of resources
                resources = sf.get("resource") if isinstance(sf, dict) else None
                if isinstance(resources, dict):
                    resources = [resources]
                if not isinstance(resources, list):
                    continue
                for r in resources:
                    uri = r.get("@uri") or r.get("uri")
                    label = r.get("@label") or r.get("label") or sf.get("@name")
                    if uri and label:
                        results.append((uri, label))
            # Deduplicate while preserving order
            seen = set()
            dedup: List[Tuple[str, str]] = []
            for u, l in results:
                if (u, l) not in seen:
                    dedup.append((u, l))
                    seen.add((u, l))
            return dedup[:limit]
        except Exception as e:
            attempt += 1
            if attempt >= retries:
                logging.warning(f"DBpedia Spotlight query failed for '{query}' after {retries} attempts: {e}")
                break
            sleep_s = 2 ** (attempt - 1)
            logging.debug(f"Spotlight attempt {attempt} failed for '{query}', retrying in {sleep_s}s: {e}")
            time.sleep(sleep_s)
    return []


def _lookup_search_labels(query: str, limit: int = 20, timeout: int = 10) -> List[Tuple[str, str]]:
    """
    Fallback to DBpedia Lookup API for candidates.
    Returns a list of (uri, label).
    """
    try:
        params = {"query": query, "maxResults": str(limit)}
        resp = requests.get(DBPEDIA_LOOKUP_ENDPOINT, params=params, headers=LOOKUP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        results: List[Tuple[str, str]] = []
        for item in data.get("docs", []) or data.get("results", []) or []:
            # The response format may include 'resource'/'label' or 'uri'/'label'
            uri = item.get("resource") or item.get("uri")
            label = item.get("label") or item.get("title")
            if isinstance(label, list):
                label = label[0] if label else None
            if isinstance(uri, list):
                uri = uri[0] if uri else None
            if uri and label:
                results.append((uri, label))
        return results
    except Exception as e:
        logging.warning(f"DBpedia Lookup query failed for '{query}': {e}")
        return []


def _candidates_for_entity(name: str, max_candidates: int) -> List[Tuple[str, str]]:
    """
    Prefer DBpedia Spotlight; if empty, try SPARQL with retries; then fall back to Lookup API.
    If still empty, try up to 5 "similar" query variants (tokens/morphology) then move on.
    """
    def gather(query: str) -> List[Tuple[str, str]]:
        # 1) Spotlight
        c = _spotlight_search_labels(query, limit=max_candidates)
        if c:
            return c
        # 2) SPARQL
        c = _sparql_search_labels(query, limit=max_candidates)
        if c:
            return c
        # 3) Lookup
        return _lookup_search_labels(query, limit=max_candidates)

    # 1) Original
    cands = gather(name)
    if cands:
        return cands

    # 2) Generate up to 5 query variants
    variants: List[str] = _similar_query_variants(name)
    tried = 0
    for v in variants:
        cands = gather(v)
        tried += 1
        if cands:
            logging.info(f"DBpedia linking: used similar query variant '{v}' for '{name}'")
            return cands
        if tried >= 5:
            break
    return []


def _similar_query_variants(name: str) -> List[str]:
    """
    Produce alternative queries from the entity surface form:
    - tokenize by non-alphanumerics
    - prefer longer tokens first
    - add simple suffix-stripped forms (ing, ed, es, s, tion, ment, ness, ity, ies->y)
    Returns a de-duplicated list.
    """
    import re
    base = name.strip()
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", base) if t]
    tokens = list(dict.fromkeys(tokens))  # preserve order, dedupe
    # Prefer longer tokens
    tokens_sorted = sorted(tokens, key=len, reverse=True)

    def morphs(t: str) -> List[str]:
        outs = []
        low = t.lower()
        # Common endings
        rules = [
            ("ies", lambda s: s[:-3] + "y" if len(s) > 3 else s),
            ("ing", lambda s: s[:-3] if len(s) > 4 else s),
            ("ed", lambda s: s[:-2] if len(s) > 3 else s),
            ("es", lambda s: s[:-2] if len(s) > 3 else s),
            ("s", lambda s: s[:-1] if len(s) > 3 else s),
            ("tion", lambda s: s[:-4] + "t" if len(s) > 5 else s),
            ("ment", lambda s: s[:-4] if len(s) > 5 else s),
            ("ness", lambda s: s[:-4] if len(s) > 5 else s),
            ("ity", lambda s: s[:-3] + "e" if len(s) > 4 else s),
        ]
        for suf, fn in rules:
            if low.endswith(suf):
                outs.append(fn(low))
        return [o for o in outs if o and o != low]

    variants: List[str] = []
    # Add normalized full phrase variants
    variants.append(base.lower())
    variants.append(base.replace("-", " ").lower())
    # Add token-only queries (longest first)
    variants.extend([tok for tok in tokens_sorted])
    # Add morphological variants for top tokens
    for tok in tokens_sorted[:3]:
        variants.extend(morphs(tok))

    # Deduplicate, drop original
    seen = set()
    out: List[str] = []
    for v in variants:
        if v and v != base and v not in seen:
            out.append(v)
            seen.add(v)
    return out


def _best_match_by_cosine(name: str, candidates: List[Tuple[str, str]]) -> Optional[Tuple[str, str, float]]:
    """
    Pick the best (uri, label) candidate by cosine similarity against the entity name.
    Uses TF-IDF over character n-grams for robust string similarity.
    Returns (uri, label, score) or None if sklearn unavailable or no candidates.
    """
    if not candidates or TfidfVectorizer is None or cosine_similarity is None:
        return None

    labels = [label for _, label in candidates]
    # Character n-gram vectorization is strong for short entity names
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    mat = vectorizer.fit_transform([name] + labels)
    sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
    if sims.size == 0:
        return None
    best_idx = int(sims.argmax())
    best_score = float(sims[best_idx])
    best_uri, best_label = candidates[best_idx]
    return best_uri, best_label, best_score


def link_entities_to_dbpedia(entities: Set[str], threshold: float = 0.5, max_candidates: int = 20) -> Dict[str, Dict[str, object]]:
    """
    Link a set of entity surface forms to DBpedia URIs.

    Returns a mapping: entity -> { 'uri': str, 'label': str, 'score': float }
    Only includes entries with score >= threshold.
    """
    links: Dict[str, Dict[str, object]] = {}
    for name in sorted(entities):
        # Basic sanitation
        q = name.strip()
        if not q:
            continue
        candidates = _candidates_for_entity(q, max_candidates)
        match = _best_match_by_cosine(q, candidates)
        if match is None:
            continue
        uri, label, score = match
        if score >= threshold:
            links[name] = {"uri": uri, "label": label, "score": score}
    return links


def annotate_triples_with_links(triples: List[dict], links: Dict[str, Dict[str, object]]) -> List[dict]:
    """
    Add DBpedia annotations to triples where linked.
    - Backwards-compatible fields: subject_uri, object_uri (URIs only)
    - Rich fields: subject_dbpedia, object_dbpedia (dicts with uri, label, score)
    Returns a new list with shallow-copied items including annotations.
    """
    annotated: List[dict] = []
    for t in triples:
        t2 = dict(t)
        subj = t.get("subject")
        obj = t.get("object")
        if isinstance(subj, str) and subj in links:
            subj_info = links[subj]
            # Backward compatible URI field
            t2["subject_uri"] = subj_info.get("uri")
            # Rich info block
            t2["subject_dbpedia"] = {
                "uri": subj_info.get("uri"),
                "label": subj_info.get("label"),
                "score": subj_info.get("score"),
            }
        if isinstance(obj, str) and obj in links:
            obj_info = links[obj]
            # Backward compatible URI field
            t2["object_uri"] = obj_info.get("uri")
            # Rich info block
            t2["object_dbpedia"] = {
                "uri": obj_info.get("uri"),
                "label": obj_info.get("label"),
                "score": obj_info.get("score"),
            }
        annotated.append(t2)
    return annotated
