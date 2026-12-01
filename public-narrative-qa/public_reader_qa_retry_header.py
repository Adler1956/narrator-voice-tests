"""Bounded public-domain development QA. Never submits user-supplied text."""
from pathlib import Path
import argparse, json, re, time, urllib.request, urllib.error, hashlib, sys
ROOT=Path(__file__).resolve().parent
PROVIDERS={
 'kilo':('https://ai-gateway.kilo.ai/api/v1/chat/completions','google/gemma-4-26b-a4b-it:free',0),
 'ovh':('https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions','Olala-v1.0-mini-7A1B',33),
}
STATUSES={'REALIZED','PRESENT_ONLY','NOT_SHOWN','AMBIGUOUS'}
ROLES={'setup','effect','action','feedback','candidate','counterexample','other'}
def validate_provider(provider,model):
    if provider not in PROVIDERS or model!=PROVIDERS[provider][1]:
        raise ValueError('NOT_PINNED_FREE_MODEL')
def identity_matches(provider,actual):
    if not isinstance(actual,str) or provider not in PROVIDERS:return False
    expected=PROVIDERS[provider][1]
    allowed={expected.casefold()}
    if provider=='kilo':allowed.add(expected.removesuffix(':free').casefold())
    return actual.casefold() in allowed
def decode(text):
    s=text.strip()
    match=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',s,re.S|re.I)
    if match:s=match.group(1)
    return json.loads(s)
def validate(obj,case):
    issues=[]
    if not isinstance(obj,dict) or set(obj)!={'A','B','comparison','contrast'}:return False,['envelope']
    if obj['comparison'] not in ['A','B','SAME','UNCLEAR']:issues.append('choice')
    if not isinstance(obj['contrast'],str) or not obj['contrast'].strip():issues.append('contrast')
    for side in ('A','B'):
        row=obj[side]
        if not isinstance(row,dict) or set(row)!={'status','relation','anchors'}:
            issues.append(side+':envelope');continue
        if row['status'] not in STATUSES:issues.append(side+':status')
        if not isinstance(row['relation'],str) or not row['relation'].strip():issues.append(side+':relation')
        if not isinstance(row['anchors'],list) or not 1<=len(row['anchors'])<=6:issues.append(side+':anchors');continue
        spans=[];roles=set()
        for a in row['anchors']:
            if not isinstance(a,dict) or set(a)!={'role','anchor','occurrence'} or a['role'] not in ROLES or not isinstance(a['anchor'],str) or not 2<=len(a['anchor'].split())<=12 or type(a['occurrence']) is not int or a['occurrence']<0:
                issues.append(side+':anchor shape');continue
            matches=[m.span() for m in re.finditer(re.escape(a['anchor']),case[side])]
            if a['occurrence']>=len(matches):issues.append(side+':anchor not found');continue
            l,r=matches[a['occurrence']]
            if any(l<y and x<r for x,y in spans):issues.append(side+':anchor overlap')
            spans.append((l,r));roles.add(a['role'])
        if row['status']=='REALIZED':
            if not {'setup','effect'}<=roles:issues.append(side+':realized missing setup/effect')
            if case.get('target')=='action and returned evidence' and not {'action','feedback'}<=roles:issues.append(side+':realized feedback roles')
    return not issues,issues
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def request(provider, prompt, max_tokens):
    url,model,_=PROVIDERS[provider];validate_provider(provider,model)
    payload={'model':model,'messages':[{'role':'user','content':prompt}],'temperature':0,'max_tokens':max_tokens,'stream':False}
    if provider=='ovh':payload['reasoning_effort']='low'
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','User-Agent':'PublicNarrativeQABenchmark/1.0'},method='POST')
    started=time.monotonic()
    try:
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=55) as ans:
            raw=ans.read(2_000_001)
            if len(raw)>2_000_000:raise ValueError('response too large')
        obj=json.loads(raw)
        if 'error' in obj:return {'error':'provider response error','detail':str(obj['error'])[:250]}
        ch=obj['choices'][0]
        return {'model':obj.get('model'),'identity_ok':identity_matches(provider,obj.get('model')),'finish':ch.get('finish_reason'),'content':ch.get('message',{}).get('content'),'usage':obj.get('usage'),'seconds':round(time.monotonic()-started,3)}
    except urllib.error.HTTPError as e:
        return {'error':'HTTP','http_status':e.code,'retry_after':e.headers.get('Retry-After'),'detail':e.read(300).decode('utf8','replace')}
    except (OSError,ValueError,KeyError,IndexError,TypeError) as e:return {'error':type(e).__name__,'detail':str(e)[:240]}
def emit(obj): print('QA_RECEIPT '+json.dumps(obj,ensure_ascii=True,separators=(',',':')),flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('provider',choices=sorted(PROVIDERS))
    p=parser.parse_args().provider
    _,model,spacing=PROVIDERS[p]
    cases=json.loads((ROOT/'cases.json').read_text())
    assert len(cases)==9 and all(set(c)=={'id','target','A','B'} and len(c['A'])+len(c['B'])<=8500 for c in cases)
    instruction=(ROOT/'protocol_public.md').read_text()
    emit({'provider':p,'kind':'start','model_requested':model,'cases_sha256':hashlib.sha256((ROOT/'cases.json').read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ROOT/'protocol_public.md').read_bytes()).hexdigest()})
    smoke=request(p,'Reply with the word READY only.',256);emit({'provider':p,'kind':'smoke',**smoke})
    if smoke.get('error') or smoke.get('identity_ok') is not True or smoke.get('finish')!='stop' or not isinstance(smoke.get('content'),str) or smoke['content'].strip().rstrip('.').upper()!='READY':return 2
    # Cap a qualified service at 18 public requests, using fixed chronological order.
    # OVH's published 2 RPM limit: a 33s pause before each call.
    rotations=['forward','reverse'] if p=='kilo' else ['forward']
    for direction in rotations:
        for original in cases:
            if spacing:time.sleep(spacing)
            case={**original}
            if direction=='reverse':case['A'],case['B']=case['B'],case['A']
            prompt=instruction+'\n\nTARGET: '+case['target']+'\n\nEXCERPT A:\n'+case['A']+'\n\nEXCERPT B:\n'+case['B']
            r=request(p,prompt,1700)
            record={'provider':p,'id':case['id'],'direction':direction,**r}
            if r.get('error') or r.get('identity_ok') is not True:
                emit(record);return 3
            try:
                output=decode(r['content'])
                ok,issues=validate(output,case)
                record.update({'parsed':output,'evidence_format_ok':ok,'issues':issues})
            except (ValueError,TypeError,AttributeError) as e:record.update({'evidence_format_ok':False,'issues':[type(e).__name__]})
            emit(record)
    emit({'provider':p,'kind':'completed','requests':len(cases)*len(rotations)})
    return 0
if __name__=='__main__':sys.exit(main())
