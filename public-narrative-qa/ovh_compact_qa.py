"""Last bounded OVH test: compact generation after upstream timeout.
Same first three paired public fixtures, shorter response. No retries.
This is a feasibility screen, not equivalent to full output admission.
"""
import json,sys,time
import public_reader_qa as q
TARGETS={
 'counterpressure':'actual opposition or constraint on a specific intention, not generic difficulty',
 'action and returned evidence':'interpretation -> action -> returned evidence -> response or changed interpretation',
 'meaningful state change':'a materially consequential before-to-after change in a person, relationship, intention, knowledge or situation'
}
def main():
    cases=json.loads((q.ROOT/'cases.json').read_text())[:3]
    q.emit({'provider':'ovh','kind':'compact_start','count':len(cases),'max_tokens':384,'spacing_seconds':65,'no_retry':True})
    for i,c in enumerate(cases):
        if i:time.sleep(65)
        prompt="Read A and B. Compare only the specified literary relation: "+TARGETS[c['target']]+". Which passage more clearly establishes that relation? A, B, SAME or UNCLEAR. Do not judge quality. Return JSON only with keys comparison, A_quote, B_quote, contrast (each quote exactly 2-12 contiguous words from its side; contrast one short sentence).\nA:\n"+c['A']+"\nB:\n"+c['B']
        r=q.request('ovh',prompt,384)
        rec={'provider':'ovh','kind':'compact_case','id':c['id'],'direction':'forward',**r}
        if r.get('error') or r.get('identity_ok') is not True:
            q.emit(rec);return 3
        try:
            obj=q.decode(r['content']);rec['parsed']=obj
            rec['evidence_format_ok']=(set(obj)=={'comparison','A_quote','B_quote','contrast'} and obj['comparison'] in {'A','B','SAME','UNCLEAR'} and isinstance(obj['contrast'],str) and all(isinstance(obj[s+'_quote'],str) and 2<=len(obj[s+'_quote'].split())<=12 and obj[s+'_quote'] in c[s] for s in ['A','B']))
        except (ValueError,TypeError,AttributeError,KeyError):rec['evidence_format_ok']=False
        q.emit(rec)
    q.emit({'provider':'ovh','kind':'compact_completed','requests':len(cases)})
    return 0
if __name__=='__main__':sys.exit(main())
