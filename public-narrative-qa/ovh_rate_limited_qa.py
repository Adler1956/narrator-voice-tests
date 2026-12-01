"""Second bounded anonymous OVH trial, after documented cooldown.
No additional smoke call. One public test request per 65 s.
One retry of 429 only after a full 65 s cooldown; then stop.
"""
import json,sys,time,datetime,email.utils
import public_reader_qa_retry_header as q
def main():
    cases=json.loads((q.ROOT/'cases.json').read_text())
    protocol=(q.ROOT/'protocol_public.md').read_text()
    q.emit({'provider':'ovh','kind':'rate_limited_start','spacing_seconds':65,'max_requests':10,'model_requested':q.PROVIDERS['ovh'][1]})
    retry_used=False
    for i,case in enumerate(cases):
        if i:time.sleep(65)
        prompt=protocol+'\n\nTARGET: '+case['target']+'\n\nEXCERPT A:\n'+case['A']+'\n\nEXCERPT B:\n'+case['B']
        r=q.request('ovh',prompt,1700)
        if r.get('http_status')==429 and not retry_used:
            retry_used=True
            delay=65
            val=r.get('retry_after')
            if val:
                try:
                    delay=max(delay,int(val)) if val.isdigit() else max(delay,1+int((email.utils.parsedate_to_datetime(val)-datetime.datetime.now(datetime.timezone.utc)).total_seconds()))
                except (ValueError,TypeError,OverflowError):
                    q.emit({'provider':'ovh','id':case['id'],'direction':'forward',**r});return 3
            if delay>120:
                q.emit({'provider':'ovh','id':case['id'],'direction':'forward',**r});return 3
            q.emit({'provider':'ovh','kind':'cooldown','id':case['id'],'seconds':delay,**r})
            time.sleep(delay)
            r=q.request('ovh',prompt,1700)
        record={'provider':'ovh','id':case['id'],'direction':'forward',**r}
        if r.get('error') or r.get('identity_ok') is not True:
            q.emit(record);return 3
        try:
            output=q.decode(r['content']);ok,issues=q.validate(output,case)
            record.update({'parsed':output,'evidence_format_ok':ok,'issues':issues})
        except (ValueError,TypeError,AttributeError) as e:record.update({'evidence_format_ok':False,'issues':[type(e).__name__]})
        q.emit(record)
    q.emit({'provider':'ovh','kind':'completed','requests':len(cases),'rate_retry_used':retry_used})
    return 0
if __name__=='__main__':sys.exit(main())
