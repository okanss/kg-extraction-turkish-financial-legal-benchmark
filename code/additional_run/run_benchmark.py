"""Isolated additional run. Original repositories are read-only credential sources."""
from pathlib import Path
import os, sys, json, time, hashlib, platform, subprocess, argparse, random, copy
from datetime import datetime, timezone
import tomllib

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get('KG_CREDENTIALS_DIR', ROOT))  # folder holding .env / config.toml
sys.path.insert(0, str(ROOT.parent/'pipeline'))
os.chdir(ROOT)
os.environ['PYTHONDONTWRITEBYTECODE']='1'

def credentials():
    env={}
    for line in (PROJECT/'.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k,v=line.split('=',1);env[k.strip()]=v.strip().strip('"').strip("'")
    cfg=tomllib.loads((PROJECT/'config.toml').read_text()).get('llm',{})
    return {'openai':env.get('OPENAI_API_KEY') or os.environ.get('OPENAI_API_KEY') or cfg.get('api_key'),
            'gemini':env.get('GOOGLE_API_KEY') or env.get('GEMINI_API_KEY') or os.environ.get('GEMINI_API_KEY') or cfg.get('gemini_key')}

MODELS={
 'qwen7':('qwen2.5:7b','local',0.8,8192),
 'qwen14':('qwen2.5:14b','local',0.8,8192),
 'llama3':('hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M','local',0.8,8192),
 'llama8':('hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M','local',0.8,8192),
 'gpt4o':('gpt-4o','openai',0.5,8000),
 'gemini':('gemini-3.1-pro-preview','gemini',0.5,8000),
}

def preflight(local_only=False):
    import requests
    out={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),'python':sys.version.split()[0]}
    for label,cmd in [('cpu',['sysctl','-n','machdep.cpu.brand_string']),('memory_bytes',['sysctl','-n','hw.memsize'])]:
        p=subprocess.run(cmd,capture_output=True,text=True);out[label]=p.stdout.strip()
    for route in ['tags','version']:
        try:out['ollama_'+route]=requests.get('http://127.0.0.1:11434/api/'+route,timeout=10).json()
        except Exception as e:out['ollama_'+route]={'error_type':type(e).__name__}
    if local_only:
        (ROOT/'local_preflight.json').write_text(json.dumps(out,indent=2))
        print(json.dumps({k:v for k,v in out.items() if k!='ollama_tags'},indent=2))
        return
    keys=credentials()
    for provider,url,headers in [
      ('openai','https://api.openai.com/v1/models',{'Authorization':'Bearer '+(keys['openai'] or '')}),
      ('gemini','https://generativelanguage.googleapis.com/v1beta/models',{'x-goog-api-key':keys['gemini'] or ''})]:
        try:
            r=requests.get(url,headers=headers,timeout=20);obj=r.json()
            out[provider]={'status':r.status_code,'models':[m.get('id',m.get('name')) for m in obj.get('data',obj.get('models',[]))]}
            if r.status_code!=200:out[provider]['error_code']=obj.get('error',{}).get('code')
        except Exception as e:out[provider]={'error_type':type(e).__name__}
    (ROOT/'preflight.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k not in ['ollama_tags','openai','gemini']},indent=2))
    for key in ['openai','gemini']:
        x=out.get(key,{});print(key,'status',x.get('status',x.get('error_type')),'target available',any(MODELS['gpt4o' if key=='openai' else 'gemini'][0]==m.removeprefix('models/') for m in x.get('models',[])))

def run(label):
    import requests
    from src.knowledge_graph.main import process_text_in_chunks
    from src.knowledge_graph.text_utils import chunk_text
    from compare_models_kg import analyze_kg_quality, score_model
    name,provider,temp,limit=MODELS[label]
    outdir=ROOT/'private_results'/label;outdir.mkdir(parents=True,exist_ok=True)
    if (outdir/'result.json').exists():raise SystemExit('Result already exists; refusing to overwrite an additional run.')
    calls=[];post=requests.post
    reserved_usd=0.0
    def instrumented(url,*args,**kwargs):
        nonlocal reserved_usd
        if provider!='local':
            from urllib.parse import urlparse
            expected_host='api.openai.com' if provider=='openai' else 'generativelanguage.googleapis.com'
            if urlparse(url).hostname!=expected_host:raise RuntimeError('Provider endpoint mismatch')
            payload=kwargs.get('json',{})
            # UTF-8 byte count plus overhead deliberately overestimates text tokens.
            input_bound=len(json.dumps(payload,ensure_ascii=False).encode())+2048
            if input_bound>190000:raise RuntimeError('Input exceeds budget guard context bound')
            output_bound=payload.get('max_tokens',payload.get('generationConfig',{}).get('maxOutputTokens',8000))
            ir,orr=(2.5,10) if provider=='openai' else (2,12)
            reservation=(input_bound*ir+output_bound*orr)/1000000
            if reserved_usd+reservation>1.0:
                calls.append({'status':'budget_blocked','duration_s':0})
                (outdir/'calls.json').write_text(json.dumps(calls,indent=2))
                raise RuntimeError('Per-model one-dollar budget guard reached')
            reserved_usd+=reservation
            (outdir/'budget.json').write_text(json.dumps({'limit_usd':1.0,'conservative_reserved_usd':reserved_usd,'pricing_input_per_million':ir,'pricing_output_per_million':orr},indent=2))
        kwargs.setdefault('timeout',600)
        t=time.perf_counter()
        try:
            r=post(url,*args,**kwargs)
            try:body=r.json()
            except Exception:body={}
            record={'status':r.status_code,'duration_s':round(time.perf_counter()-t,3),
                    'response_model':body.get('model',body.get('modelVersion')),
                    'usage':body.get('usage',body.get('usageMetadata'))}
            calls.append(record)
            (outdir/'calls.json').write_text(json.dumps(calls,indent=2))
            return r
        except Exception as e:
            calls.append({'status':'exception','error_type':type(e).__name__,'duration_s':round(time.perf_counter()-t,3)})
            (outdir/'calls.json').write_text(json.dumps(calls,indent=2));raise
    requests.post=instrumented
    key='ollama' if provider=='local' else credentials().get(provider)
    cfg={'llm':{'model':name,'api_key':key,'base_url':'http://127.0.0.1:11434/v1/chat/completions' if provider=='local' else 'https://api.openai.com/v1/chat/completions','temperature':temp,'max_tokens':limit},
         'chunking':{'chunk_size':100,'overlap':20},'standardization':{'enabled':True,'use_llm_for_entities':True},
         'inference':{'enabled':True,'use_llm_for_inference':True,'apply_transitive':True},'dbpedia':{'enabled':False},
         'cache':{'dir':str(ROOT/'private_cache'/label)},'visualization':{'edge_smooth':False}}
    public_cfg=copy.deepcopy(cfg);public_cfg['llm'].pop('api_key');(outdir/'settings.json').write_text(json.dumps(public_cfg,indent=2))
    text=(ROOT.parents[1]/'source'/'benchmark_input.txt').read_text()
    random.seed(0)
    result={'label':label,'model':name,'started_at_utc':datetime.now(timezone.utc).isoformat(),'input_sha1':hashlib.sha1(text.encode()).hexdigest(),
            'chunk_word_counts':[len(x.split()) for x in chunk_text(text,100,20)],'status':'running'}
    (outdir/'status.json').write_text(json.dumps(result,indent=2))
    t=time.perf_counter()
    try:
        triples=process_text_in_chunks(cfg,text,debug=False)
        elapsed=time.perf_counter()-t
        if not triples:raise ValueError('No triples produced')
        metrics=analyze_kg_quality(triples,name);sc=score_model(metrics)
        metrics.update({'quality_score':sc['total_score'],'score_breakdown':sc['components'],'processing_time_seconds':round(elapsed,3)})
        result.update({'status':'completed_with_call_errors' if any(c['status']!=200 for c in calls)else 'completed','metrics':metrics,'llm_calls':len(calls)})
        (outdir/'knowledge_graph.json').write_text(json.dumps({'triples':triples,'metadata':{'model':name,'run':'additional_2026_12_07','input_sha1':result['input_sha1']}},indent=2,ensure_ascii=False))
    except Exception as e:
        result.update({'status':'failed','error_type':type(e).__name__,'elapsed_seconds':round(time.perf_counter()-t,3)})
    result['finished_at_utc']=datetime.now(timezone.utc).isoformat()
    (outdir/'result.json').write_text(json.dumps(result,indent=2));(outdir/'status.json').write_text(json.dumps(result,indent=2))
    print('RESULT',json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--local-only',action='store_true');p.add_argument('--model',choices=MODELS);args=p.parse_args()
    if args.preflight:preflight(args.local_only)
    else:run(args.model)
