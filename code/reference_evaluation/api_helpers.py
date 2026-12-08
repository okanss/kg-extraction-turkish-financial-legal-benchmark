"""Provider helpers for match_candidates.py. Credentials come from environment variables."""
import json, os, urllib.error, urllib.request

PRICE = {'openai': (2.5, 10.0), 'gemini': (2.0, 12.0)}  # USD per million input / output tokens


def credentials():
    return {'openai': os.environ.get('OPENAI_API_KEY'),
            'gemini': os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')}


def post(url, headers, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json', **headers})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]!r}')
