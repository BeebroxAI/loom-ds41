import sys,os,contextlib,concurrent.futures as cf,subprocess as sp,threading,shlex,json,time,urllib.request,fcntl,hashlib
from pathlib import Path
sys.path.append(os.environ['LOOM_SKILL_DIR']+'/scripts')
import ds41_tp2 as v
host=['cylon_halo4_ai@192.168.88.240','strix3-client']; model='dsv41-1214-loom';url=os.environ.get('URL','http://192.168.88.240:18089');folder=Path.cwd()
lock=open('bench.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def get(route):return urllib.request.urlopen(url+route,timeout=6).read()
def counts():
 x={k:float(s) for k,s in (line.split() for line in get('/metrics').decode().splitlines() if line.startswith(('tensorfold:prompt_tokens_total ','tensorfold:generation_tokens_total ','tensorfold:requests_running ','tensorfold:requests_waiting ')))};return [x['tensorfold:'+k] for k in ('prompt_tokens_total','generation_tokens_total','requests_running','requests_waiting')]
def jobs(a):
 if a in ('X','Q','N','R'):
  for sub in ('D','DX'):
   for cat,r,c,_,n in v.cases(sub):
    if cat in v.PROMPTS:yield cat,r,c,a in ('Q','R'),n
 elif a=='P':
  for n in [2048,8192]*2:yield 'pf'+str(n),1,1,True,1
 elif a=='F':
  for c in (1,2):
   for d in (False,True):
    for r in (-1,0):yield 'coding',r,c,d,24 if r<0 else 48
  for d in (False,True):yield 'pf2048',0,1,d,1
 else:yield from v.cases(a)
with contextlib.ExitStack() as st:
 probes=[st.enter_context(sp.Popen(['ssh','-T','-o','BatchMode=yes',h,shlex.join(['python3','-u','-c',v.PROBE])],stdin=sp.PIPE,stdout=sp.PIPE,text=True)) for h in host]; pool=st.enter_context(cf.ThreadPoolExecutor(2))
 for arm in sys.argv[1:]:
  h=json.loads(get('/health'));assert (h['model'],h['status'],h['warming'],h['max_batch_size'],h['context_length'],h['memory']['cache'])==(model,'ok',False,2,524270,0),h
  (folder/(arm+'-health.json')).write_text(json.dumps(h));
  with open(arm+'.jsonl','x') as out:
   for cat,rep,c,draft,n in jobs(arm):
    prompts=v.texts(cat,rep,c); gate=threading.Barrier(c);c0=counts();assert not any(c0[2:]),c0
    before=v.snapshot(probes);ts=time.time(); tasks=[pool.submit(v.stream,url,gate,model,p,draft,n) for p in prompts];ans=[t.result() for t in tasks];end=time.time();time.sleep(.12);after=v.snapshot(probes);c1=counts()
    delta=[{k:b[0][k]-x for k,x in a[0].items()} for a,b in zip(before,after)]
    rec=dict(label=arm,cat=cat,rep=rep,c=c,draft=draft,limit=n,prompt_hash=v.hashes(prompts),req=ans,delta=delta,samples=[a[2] for a in after],epoch=[ts,end],counters=[c0,c1]);print(json.dumps(rec),file=out,flush=True)
    for r in ans:v.check_reply(r,cat,rep,draft,n)
    assert all(min(d.values())>=0 for d in delta);assert min(r['end'] for r in ans)>max(r['first'] for r in ans)
    assert [c1[0]-c0[0],c1[1]-c0[1]]==[sum(r['pt'] for r in ans),n*c] and not any(c1[2:]),(c0,c1)
    print(arm,cat,rep,c,draft,n,round(end-ts,2),flush=True)
  print('FINISHED',arm,flush=True)
