"""Same nine public fixtures, source IDs instead of copied quote text.
Named zero-cost model established by the earlier actual run.
"""
from pathlib import Path
import json,sys,re,hashlib,time
import public_reader_qa as q
MODEL='nvidia/nemotron-3-ultra-550b-a55b:free'
DEFINITION={
 'causal interaction':'one element or action materially alters another, not merely co-occurrence',
 'meaningful state change':'material before/after change of knowledge, intent, relation, view, emotion or situation',
 'counterpressure':'actual constraint or opposition to a particular intent or impression',
 'action and returned evidence':'interpretation -> action -> resulting evidence returned -> response',
 'transformed recurrence':'earlier material returns with changed significance or function',
 'earned inference':'specific realization earned from source evidence, not merely asserted',
 'unnecessary restatement':'independently inferable meaning repeated without added function; more redundancy is not better writing'}
def numbered(text,side):
    ends=[m.end() for m in re.finditer(r'(?:[.!?]["”’]?(?=\s|$)|\n\n)',text)]
    ends=sorted(set(ends+[len(text)]));start=0;rows=[]
    for end in ends:
        if end>start:
            piece=text[start:end]
            if piece.strip():rows.append({'id':f'{side}{len(rows)+1:03d}','start':start,'end':end,'text':piece})
            elif rows:rows[-1]['end']=end;rows[-1]['text']+=piece
            start=end
    assert ''.join(r['text'] for r in rows)==text
    return rows
def task(case):
    rows={s:numbered(case[s],s) for s in ('A','B')}
    desc='Compare only '+case['target']+': '+DEFINITION[case['target']]+'. Which version gives stronger evidence of this relation? SAME if preserved, UNCLEAR if uncertain. Not general merit. Preserve nuance. Give at most 12 words for the specific relation on each side and contrast. Use provided source IDs, do not copy text. Choose 2–4 distinct source IDs per side, assigning setup/effect roles, and action/feedback roles if checking a complete loop. JSON only: {"comparison":"A|B|SAME|UNCLEAR","A":{"relation":"...","anchors":[{"role":"setup|effect|action|feedback|candidate|other","id":"A001"}]},"B":{"relation":"...","anchors":[{"role":"setup|effect|action|feedback|candidate|other","id":"B001"}]},"contrast":"specific changed relation or why same"}.'
    prompt=desc+'\n'+'\n'.join(s+'\n'+'\n'.join('['+r['id']+'] '+r['text'] for r in rows[s]) for s in 'AB')
    return prompt,rows
def validate(obj,rows):
    errs=[]
    if not isinstance(obj,dict) or set(obj)!={'comparison','A','B','contrast'}:return False,['envelope']
    if obj['comparison'] not in {'A','B','SAME','UNCLEAR'}:errs.append('comparison')
    if not isinstance(obj['contrast'],str) or not obj['contrast'].strip():errs.append('contrast')
    for s in 'AB':
        r=obj[s];ids={x['id'] for x in rows[s]}
        if not isinstance(r,dict) or set(r)!={'relation','anchors'} or not isinstance(r['relation'],str) or not r['relation'].strip() or not isinstance(r['anchors'],list) or not 2<=len(r['anchors'])<=4:errs.append(s+':shape');continue
        seen=set()
        for a in r['anchors']:
            if not isinstance(a,dict) or set(a)!={'role','id'} or a.get('role') not in {'setup','effect','action','feedback','candidate','other'} or a.get('id') not in ids or a.get('id') in seen:errs.append(s+':anchor')
            elif a['id']:seen.add(a['id'])
    return not errs,errs
def main():
    q.PROVIDERS['kilo']=('https://ai-gateway.kilo.ai/api/v1/chat/completions',MODEL,0)
    cases=json.loads((q.ROOT/'cases.json').read_text())
    q.emit({'provider':'kilo','kind':'numbered_start','model_requested':MODEL,'count':len(cases),'max_tokens':2400,'source_anchor_partition':'sentence-like exact source intervals'})
    for c in cases:
        prompt,rows=task(c)
        r=q.request('kilo',prompt,2400)
        rec={'provider':'kilo','kind':'numbered_case','id':c['id'],'direction':'forward',**r}
        if r.get('error') or r.get('identity_ok') is not True:q.emit(rec);return 3
        try:
            obj=q.decode(r['content']);ok,issues=validate(obj,rows)
            rec.update({'parsed':obj,'evidence_format_ok':ok,'issues':issues})
        except (ValueError,TypeError,AttributeError,KeyError) as e:rec.update({'evidence_format_ok':False,'issues':[type(e).__name__]})
        q.emit(rec)
    q.emit({'provider':'kilo','kind':'numbered_completed','requests':len(cases)})
    return 0
if __name__=='__main__':sys.exit(main())
