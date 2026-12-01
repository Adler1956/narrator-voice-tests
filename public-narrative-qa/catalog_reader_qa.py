"""Read current public catalogue, admit ONE named zero-priced text model, then run same frozen blind QA."""
import json, urllib.request, urllib.error, sys
import public_reader_qa as q
PRIORITY=('z-ai/','minimax/','deepseek/','moonshotai/','qwen/','google/','openai/','mistralai/','meta-llama/','nvidia/')
EXCLUDED={'google/gemma-4-26b-a4b-it:free'}
def is_free(row):
    if not isinstance(row,dict):return False
    ident=row.get('id')
    if not isinstance(ident,str) or not ident.endswith(':free') or ident in EXCLUDED or not ident.startswith(PRIORITY):return False
    if any(x in ident.lower() for x in ('embed','audio','image','speech','tts','rerank')):return False
    ctx=row.get('context_length',row.get('context_window'))
    if not isinstance(ctx,(int,float)) or ctx<8192:return False
    price=row.get('pricing')
    if not isinstance(price,dict):return False
    try:
        if float(price['prompt'])!=0 or float(price['completion'])!=0:return False
    except (KeyError,ValueError,TypeError):return False
    output=row.get('architecture',{}).get('output_modalities',[]) if isinstance(row.get('architecture'),dict) else []
    return not output or 'text' in output
def select(rows):
    free=[r for r in rows if is_free(r)]
    free.sort(key=lambda r:(next(i for i,x in enumerate(PRIORITY) if r['id'].startswith(x)), -r.get('context_length',r.get('context_window')),r['id']))
    return free[0]['id'] if free else None
def main():
    req=urllib.request.Request('https://ai-gateway.kilo.ai/api/v1/models',headers={'User-Agent':'PublicNarrativeQABenchmark/1.0'})
    try:
        with urllib.request.build_opener(q.NoRedirect()).open(req,timeout=30) as r:
            raw=r.read(5_000_001)
        if len(raw)>5_000_000:raise ValueError('catalogue too large')
        rows=json.loads(raw)['data']
        if not isinstance(rows,list):raise ValueError('unexpected catalog format')
    except (OSError,ValueError,KeyError,TypeError) as e:
        q.emit({'provider':'kilo','kind':'catalog_error','error':type(e).__name__,'detail':str(e)[:200]});return 2
    tagged=[{'id':r.get('id'),'context_length':r.get('context_length'),'pricing':r.get('pricing')} for r in rows if isinstance(r,dict) and isinstance(r.get('id'),str) and r['id'].endswith(':free')]
    model=select(rows)
    q.emit({'provider':'kilo','kind':'catalog','total':len(rows),'free_tagged':tagged,'selected':model})
    if model is None:return 3
    # Anonymous free, pinned explicit ID selected before any generation.
    url,_,spacing=q.PROVIDERS['kilo'];q.PROVIDERS['kilo']=(url,model,spacing)
    sys.argv=[sys.argv[0],'kilo']
    return q.main()
if __name__=='__main__':sys.exit(main())
