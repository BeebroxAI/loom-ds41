import sys, os, time, threading, json, concurrent.futures as cf, urllib.request
sys.path.insert(0, os.environ['LOOM_SKILL_DIR']+'/scripts')
import ds41_tp2 as v
pairs=[
 ['Describe how a harbor changes as a fog bank lifts. Use sensory details and write at least two hundred words.', 'Describe the bustle at a train station just before dawn in two hundred words. Avoid lists.'],
 ['Explain why a mountain can have a wet side and a dry side. Write a two hundred word essay in plain language.', 'How do old libraries preserve paper? Explain the tradeoffs in two hundred words, without lists.'],
 ['Write a three hundred word letter from a gardener to a new neighbor explaining the changing seasons.', 'Write a three hundred word letter from a sailor describing a difficult decision at sea.']]
url=os.environ['URL']; model='dsv41-1214-loom'
with cf.ThreadPoolExecutor(2) as pool,open(sys.argv[1]+'.jsonl','x') as out:
 for rep in [0,1,2,2,1,0]:
  p=pairs[rep];gate=threading.Barrier(2); draft=sys.argv[1]!='holdX'
  h=json.load(urllib.request.urlopen(url+'/health'));assert h['model']==model and not any(h['live'][k] for k in ('waiting','connections'))
  fut=[pool.submit(v.stream,url,gate,model,t,draft,80) for t in p];rs=[f.result() for f in fut]
  for r in rs:
   t=r['tensorfold'];assert r['finish']=='length' and len(t['token_ids'])==r['n']==80 and t['sampling']=='greedy' and not t['enable_thinking'] and t['drafts']==draft and not r['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)
  assert min(r['end'] for r in rs)>max(r['first'] for r in rs)
  print(json.dumps(dict(label=sys.argv[1],cat='prose',rep=rep,c=2,draft=draft,limit=80,prompt_hash=v.hashes(p),req=rs)),file=out,flush=True);time.sleep(.12)
