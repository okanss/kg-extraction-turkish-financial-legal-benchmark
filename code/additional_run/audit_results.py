from pathlib import Path
import json,hashlib,sys
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'pipeline'))
from src.knowledge_graph.semantic_validation import normalize_predicate
report=[]
for p in sorted((ROOT/'private_results').glob('*/result.json')):
 r=json.loads(p.read_text())
 if r['status']!='completed':
  report.append({'run':p.parent.name,'status':r['status'],'graph_audited':False});continue
 g=json.loads((p.parent/'knowledge_graph.json').read_text());ts=g['triples'];m=r['metrics']
 n=len(ts);es={t[k] for t in ts for k in ['subject','object'] if t.get(k)}
 preds=Counter(normalize_predicate(t.get('predicate','unknown')) for t in ts)
 assert n==m['total_triples'] and len(es)==m['unique_entities'] and len(preds)==m['unique_relationships']
 assert round(len(preds)/n,3)==m['predicate_diversity']
 assoc=round(sum(preds[x] for x in ['related to','associated with','connected to','linked to'])/n,3)
 assert assoc==m['associative_ratio']
 assert round(sum(m['score_breakdown'].values())*100,2)==m['quality_score']
 calls=json.loads((p.parent/'calls.json').read_text());assert all(c['status']==200 for c in calls)
 report.append({'run':p.parent.name,'status':r['status'],'graph_audited':True,'triples':n,'entities':len(es),'predicate_labels':len(preds),'quality_score':m['quality_score'],'graph_sha256':hashlib.sha256((p.parent/'knowledge_graph.json').read_bytes()).hexdigest()})
(ROOT/'result_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
