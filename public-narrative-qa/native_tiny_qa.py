"""Actual pinned CPU inference of a 350M edge model, on the CI runner only."""
import os,sys,time,subprocess,json,urllib.request,urllib.error,resource
from pathlib import Path
import public_reader_qa as q
ALIAS='LFM2.5-350M-QAD-Q4_0'
URL='http://127.0.0.1:8088'
ANCHOR={'type':'object','properties':{'role':{'type':'string','enum':sorted(q.ROLES)},'anchor':{'type':'string'},'occurrence':{'type':'integer','minimum':0}},'required':['role','anchor','occurrence'],'additionalProperties':False}
SIDE={'type':'object','properties':{'status':{'type':'string','enum':sorted(q.STATUSES)},'relation':{'type':'string'},'anchors':{'type':'array','items':ANCHOR,'minItems':1,'maxItems':4}},'required':['status','relation','anchors'],'additionalProperties':False}
SCHEMA={'type':'object','properties':{'A':SIDE,'B':SIDE,'comparison':{'type':'string','enum':['A','B','SAME','UNCLEAR']},'contrast':{'type':'string'}},'required':['A','B','comparison','contrast'],'additionalProperties':False}
def api(path,payload=None,timeout=60):
    req=urllib.request.Request(URL+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(q.NoRedirect(),urllib.request.ProxyHandler({})).open(req,timeout=timeout) as r:return json.load(r)
def model_call(prompt,schema=True):
    payload={'model':ALIAS,'messages':[{'role':'user','content':prompt}],'temperature':0,'top_k':1,'max_tokens':768 if schema else 64,'stream':False,'seed':1117}
    if schema:payload['response_format']={'type':'json_schema','schema':SCHEMA}
    t=time.monotonic()
    try:
        r=api('/v1/chat/completions',payload)
        c=r['choices'][0]
        return {'model':r.get('model'),'identity_ok':r.get('model')==ALIAS,'finish':c.get('finish_reason'),'content':c['message'].get('content'),'usage':r.get('usage'),'timings':r.get('timings'),'seconds':round(time.monotonic()-t,3)}
    except (OSError,ValueError,KeyError,TypeError) as e:return {'error':type(e).__name__,'detail':str(e)[:240]}
def main():
    bin_dir=Path(sys.argv[1]).resolve()
    model=Path(sys.argv[2]).resolve()
    server=bin_dir/'llama-server';app=bin_dir/'llama'
    if server.is_file():cmd=[str(server)]
    elif app.is_file():cmd=[str(app),'serve']
    else:raise SystemExit('PINNED SERVER BINARY NOT PRESENT')
    cmd+=['-m',str(model),'--alias',ALIAS,'--host','127.0.0.1','--port','8088','-c','4096','-np','1','-t','2','-tb','2','-b','256','-ub','128','-ngl','0','--no-context-shift']
    env={**os.environ,'LD_LIBRARY_PATH':str(bin_dir)+':'+os.environ.get('LD_LIBRARY_PATH','')}
    log=Path('native-server.log')
    with log.open('w') as f:
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
        try:
            start=time.monotonic()
            while time.monotonic()-start<45:
                if proc.poll() is not None:raise RuntimeError('SERVER_EXIT')
                try:
                    if api('/health',timeout=2).get('status')=='ok':break
                except (OSError,ValueError):pass
                time.sleep(0.5)
            else:raise RuntimeError('SERVER_START_TIMEOUT')
            models=api('/v1/models');q.emit({'provider':'native','kind':'inventory','ids':[x.get('id') for x in models.get('data',[])]})
            smoke=model_call('Reply with READY only.',False);q.emit({'provider':'native','kind':'smoke',**smoke})
            if smoke.get('identity_ok') is not True or smoke.get('error'):return 2
            cases=json.loads((q.ROOT/'cases.json').read_text());instruction=(q.ROOT/'protocol_public.md').read_text()
            n=0;deadline=time.monotonic()+420
            for direction in ['forward','reverse']:
                for o in cases:
                    if time.monotonic()>deadline:q.emit({'provider':'native','kind':'time_bound','completed':n});return 0
                    case=dict(o)
                    if direction=='reverse':case['A'],case['B']=case['B'],case['A']
                    prompt=instruction+'\n\nTARGET: '+case['target']+'\n\nEXCERPT A:\n'+case['A']+'\n\nEXCERPT B:\n'+case['B']
                    r=model_call(prompt)
                    rec={'provider':'native','id':case['id'],'direction':direction,**r}
                    try:
                        status=Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                        rec['memory']=[l for l in status if l.startswith(('VmRSS:','VmHWM:'))]
                    except OSError:pass
                    if r.get('error') or r.get('identity_ok') is not True:q.emit(rec);return 3
                    try:
                        obj=q.decode(r.get('content'));good,issues=q.validate(obj,case)
                        rec.update({'parsed':obj,'evidence_format_ok':good,'issues':issues})
                    except (ValueError,TypeError,AttributeError) as e:rec.update({'evidence_format_ok':False,'issues':[type(e).__name__]})
                    q.emit(rec);n+=1
            q.emit({'provider':'native','kind':'completed','requests':n})
            return 0
        except Exception as e:
            q.emit({'provider':'native','kind':'runtime_failure','error':type(e).__name__,'detail':str(e)[:200]})
            return 4
        finally:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            q.emit({'provider':'native','kind':'peak_memory','child_max_rss_KiB':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss})
            print('\n'.join(log.read_text(errors='replace').splitlines()[-20:]))
if __name__=='__main__':sys.exit(main())
