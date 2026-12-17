import json,itertools
from pathlib import Path
import numpy as np
from exp import pairwise_lr as P

def err_for(u,m,a):
 parts=[]
 for j,c in enumerate(u['candidates']): parts.append(c[a if j==m else u['baseline'][j]]['text'])
 return P.edits(u['ref'],P.clean_words(' '.join(parts)))
def chosen_index(c,method,model=None,mu=None,sd=None,th=3,kind='interaction'):
 return P.choose(c,model,mu,sd,th,kind) if method=='lr' else min(range(len(c)),key=lambda i: (c[i]['read'] if method=='read' else c[i]['read']+P.GRID[0]*c[i]['lmc']-P.GRID[1]*c[i]['lmx']-P.GRID[2]*c[i]['votes']-2*P.repeat_count(c[i]),c[i]['read']))
def main():
 run=Path('exp/results/table2-aligned'); data=Path(P.DEFAULT_DATA_ROOT); dev=[];test=[];pairs=[];by={}
 for ds in P.DEV:
  u,p=P.load_data(run,data,ds);dev+=u;pairs+=p;by[ds]=u
 for ds in P.TEST:
  u,p=P.load_data(run,data,ds);test+=u;by[ds]=u;pairs+=[]
 P.tune_grid(dev); modelb,mub,sdb=P.fit_model(pairs,1,3,'base')
 # interaction needs dev pairs
 _,devpairs=[],[]
 dp=[]
 for ds in P.DEV: _,p=P.load_data(run,data,ds);dp+=p
 model,mus,sds=P.fit_model(dp,.1,3,'interaction')
 print('CONFIG',json.dumps({'grid':P.GRID,'lr_base':{'C':1,'threshold':3},'lr_interaction':{'C':.1,'threshold':3}}))
 for ds in P.DEV+P.TEST:
  u=by[ds]; vals={}
  for method,kw in [('read',{}),('pxc',{}),('grid',{}),('lr_base',dict(model=modelb,mu=mub,sd=sdb,threshold=3,kind='base')),('lr_interaction',dict(model=model,mu=mus,sd=sds,threshold=3,kind='interaction'))]:
   mm='lr' if method.startswith('lr') else method; vals[method]=P.score(u,mm,**kw)[0]
  print('WER',ds,json.dumps(vals))
 # pairwise buckets on test
 tp=[]
 for ds in P.TEST: _,p=P.load_data(run,data,ds);tp+=p
 buckets=[(0,3),(3,6),(6,10),(10,20),(20,1e9)]; out={}
 for lo,hi in buckets:
  q=[p for p in tp if lo<=abs(p['x'][0])<hi]; row={'n':len(q)}
  for name in ['read','grid','lr']:
   ok=0
   for p in q:
    x=p['x']; y=p['y'];
    if name=='read': pred=int(x[0]<0)
    elif name=='grid': pred=int(x[0]+P.GRID[0]*x[1]-P.GRID[1]*x[2]-P.GRID[2]*x[3]-2*(0)<0)
    else:
     z=(P.add_features(x,p['disfl'],3,'interaction')-mus)/sds; pred=int(model.decision_function([z])[0]>0)
    ok+=pred==y
   row[name]=round(ok/len(q),4) if q else None
  out[f'{lo}-{hi}']=row
 print('PAIR_BUCKETS',json.dumps(out))
 # support categories for segment choices
 cats={m:{str(k):0 for k in range(5)} for m in ['grid','lr']}; wrong={'grid':0,'lr':0}; writing={'grid':0,'lr':0}
 for u in test:
  for m,c in enumerate(u['candidates']):
   if len(c)<2:continue
   errs=[err_for(u,m,a) for a in range(len(c))]; best=min(errs); winners=[i for i,e in enumerate(errs) if e==best]
   if len(winners)!=1:continue
   oracle=winners[0]
   sig=[min(range(len(c)),key=lambda i:c[i]['read'])==oracle,
        min(range(len(c)),key=lambda i:c[i]['lmc'])==oracle,
        min(range(len(c)),key=lambda i:c[i]['lmx'])==oracle,
        max(c[i]['votes'] for i in range(len(c)))==c[oracle]['votes']]
   n=sum(sig)
   for method in ['grid','lr']:
    ch=chosen_index(c,method,model,mus,sds,3,'interaction') if method=='lr' else chosen_index(c,'grid')
    if ch!=oracle:
     wrong[method]+=1; cats[method][str(n)]+=1
     if ''.join(c[ch]['norm'].split('.')).replace(' ','')==''.join(c[oracle]['norm'].split('.')).replace(' ',''): writing[method]+=1
 print('SUPPORT_CATEGORIES',json.dumps({'wrong_segments':wrong,'by_signal_count':cats,'writing_equiv_wrong':writing}))
 print('COEF_BASE',json.dumps(modelb.coef_[0].tolist()))
 print('COEF_INTERACTION',json.dumps(model.coef_[0].tolist()))
if __name__=='__main__':main()
