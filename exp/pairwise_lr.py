"""Segment pairwise logistic scorer for Table 2."""
import argparse, json, itertools
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from eval.wer import words, edits
from exp.reflect_table2 import rows_at, _load_refs, _select_base_system, _read_seg_text
from exp.reflect_table1 import DEFAULT_DATA_ROOT

DEV=('LS-dev-clean','LS-dev-other','TEDLIUM3-dev')
TEST=('LS-clean','LS-other','TEDLIUM3-test')
SYSTEMS=('large-v3','medium','nemo','omni')
STOP=set('a an and are as at be been but by can could did do does for from had has have he her here him his how i if in into is it its me my no not of on or our she so than that the their them then there these they this to was we were what when where which who will with would you your'.split())
FILLERS={'you know','i mean','uh','um','so','like','well','and','but','that is','okay','oh'}

def clean_words(text): return tuple(w for w in words(text,'en') if w!='.')
def group_key(ds,uid):
 if ds.startswith('TEDLIUM3'): return uid.rsplit('-',1)[0]
 return uid.split('-')[0]  # LibriSpeech speaker

def disfl_pair(a,b):
 ta=a['tokens']; tb=b['tokens']; p=0
 while p<min(len(ta),len(tb)) and ta[p]==tb[p]: p+=1
 sa,sb=len(ta),len(tb); q=0
 while q<sa-p and q<sb-p and ta[sa-1-q]==tb[sb-1-q]: q+=1
 aa=ta[p:sa-q if q else sa]; bb=tb[p:sb-q if q else sb]
 span=list(aa)+list(bb)
 if any(span[i]==span[i+1] for i in range(len(span)-1)): return True
 phrase=' '.join(span)
 return any(f in phrase for f in FILLERS)

def repeat_count(t):
 x=t['tokens']; return sum(x[i]==x[i-1] for i in range(1,len(x)))

def load_data(run,data,ds):
 seg=rows_at(run,ds,'segments'); lmc=rows_at(run,ds,'lm_context'); lmx=rows_at(run,ds,'lm_nocontext')
 refs=_load_refs(run,Path('exp/results/predictions-selected'),data,ds); base=_select_base_system(seg)
 utter=[]; pair_rows=[]
 for uid,row in seg.items():
  ref=clean_words(refs[uid]); lmcr=lmc[uid]['seg_scores']; lmxr=lmx[uid]['seg_scores']; candidates=[]
  for m,s in enumerate(row['segments']):
   k=str(m); c=[]
   if k not in lmcr:
    # all normalized candidates agree, keep READ candidate only
    idx=base; c=[{'text':s['texts'][idx],'norm':' '.join(clean_words(s['texts'][idx])),'read':s['reads'][idx],'lmc':0.,'lmx':0.,'votes':4,'words':len(clean_words(s['texts'][idx])),'tok':1,'lmc_seg':0.,'lmx_seg':0.,'tokens':clean_words(s['texts'][idx])}]
   else:
    seen={}
    for i,norm in enumerate([ ' '.join(clean_words(t)) for t in s['texts'] ]):
     if norm in seen: seen[norm]['votes']+=1; seen[norm]['read']=min(seen[norm]['read'],s['reads'][i]); continue
     a={'text':s['texts'][i],'norm':norm,'read':float(s['reads'][i]),'lmc':float(lmcr[k]['nll_from_seg'][i]),'lmx':float(lmxr[k]['nll_from_seg'][i]),'votes':1,'words':len(clean_words(s['texts'][i])),'tok':int(lmcr[k]['len_seg'][i]),'lmc_seg':float(lmcr[k]['nll_seg'][i]),'lmx_seg':float(lmxr[k]['nll_seg'][i]),'tokens':clean_words(s['texts'][i])}
     seen[norm]=a
    c=list(seen.values())
   candidates.append(c)
  # baseline p(x|c) lambda=1.5, no 0.95 bias
  baseline=[]
  for c in candidates: baseline.append(min(range(len(c)),key=lambda i:(c[i]['read']+1.5*c[i]['lmc'],c[i]['read'])))
  active=[]
  for m,c in enumerate(candidates):
   if len(c)<2: continue
   # sentence with baseline everywhere, then candidate-specific errors
   errs=[]
   for a in c:
    parts=[c2[baseline[j]]['text'] if j!=m else a['text'] for j,c2 in enumerate(candidates)]
    errs.append(edits(ref,clean_words(' '.join(parts))))
   for i,j in itertools.combinations(range(len(c)),2):
    if errs[i]==errs[j]: continue
    x=np.array([c[i][k]-c[j][k] for k in ('read','lmc','lmx','votes','words','tok','lmc_seg','lmx_seg')],float)
    active.append((i,j,errs[i]<errs[j],x,disfl_pair(c[i],c[j])))
   pair_rows.extend((uid,m,group_key(ds,uid),*z) for z in active[-sum(1 for _ in itertools.combinations(range(len(c)),2)):]) if False else None
   # append directly, symmetric directions
   for i,j,y,x,df in active[-(len(active) if False else 0):]: pass
   # redo local pairs to avoid slicing ambiguity
   for i,j in itertools.combinations(range(len(c)),2):
    if errs[i]==errs[j]: continue
    x=np.array([c[i][k]-c[j][k] for k in ('read','lmc','lmx','votes','words','tok','lmc_seg','lmx_seg')],float); df=disfl_pair(c[i],c[j]); y=int(errs[i]<errs[j])
    pair_rows.append({'uid':uid,'seg':m,'group':group_key(ds,uid),'x':x,'y':y,'disfl':df})
    pair_rows.append({'uid':uid,'seg':m,'group':group_key(ds,uid),'x':-x,'y':1-y,'disfl':df})
  utter.append({'ds':ds,'uid':uid,'ref':ref,'candidates':candidates,'baseline':baseline,'group':group_key(ds,uid),'row':row})
 return utter,pair_rows

def add_features(x,disfl,threshold,kind):
 # base 8 + interaction 5. kind=base uses first 8 only
 dr,dc,dx,dv,dw,dt,dcs,dxs=x; small=abs(dr)<threshold
 if kind=='base': return x
 return np.r_[x,dr*small,dc*small,dc*disfl,dr*disfl,dv*small]

def fit_model(pairs,C,threshold,kind):
 X=np.array([add_features(p['x'],p['disfl'],threshold,kind) for p in pairs]); y=np.array([p['y'] for p in pairs]); mu=X.mean(0); sd=X.std(0); sd[sd<1e-8]=1
 model=LogisticRegression(C=C,fit_intercept=False,solver='liblinear',max_iter=1000).fit((X-mu)/sd,y)
 return model,mu,sd

def choose(c,model,mu,sd,threshold,kind):
 if len(c)==1:return 0
 wins=[0]*len(c)
 for i,j in itertools.combinations(range(len(c)),2):
  x=np.array([c[i][k]-c[j][k] for k in ('read','lmc','lmx','votes','words','tok','lmc_seg','lmx_seg')],float); z=(add_features(x,disfl_pair(c[i],c[j]),threshold,kind)-mu)/sd; score=float(model.decision_function([z])[0])
  if score>0 or (score==0 and c[i]['read']<=c[j]['read']): wins[i]+=1
  else:wins[j]+=1
 return max(range(len(c)),key=lambda i:(wins[i],-c[i]['read']))

def decode(u,method,model=None,mu=None,sd=None,threshold=6,kind='interaction'):
 picks=[]
 for m,c in enumerate(u['candidates']):
  if method=='read': picks.append(min(range(len(c)),key=lambda i:c[i]['read']))
  elif method=='pxc': picks.append(min(range(len(c)),key=lambda i:c[i]['read']+1.5*c[i]['lmc']))
  elif method=='grid': picks.append(min(range(len(c)),key=lambda i:c[i]['read']+GRID[0]*c[i]['lmc']-GRID[1]*c[i]['lmx']-GRID[2]*c[i]['votes']-2*repeat_count(c[i])))
  elif method=='lr': picks.append(choose(c,model,mu,sd,threshold,kind))
 return clean_words(' '.join(c[i]['text'] for c,i in zip(u['candidates'],picks)))

def score(utts,method,**kw):
 e=w=0
 for u in utts: e+=edits(u['ref'],decode(u,method,**kw));w+=len(u['ref'])
 return 100*e/w,e,w

def oracle_score(utts):
 # exhaustive segment DP over edit-distance rows
 total=words=0
 for u in utts:
  ref=u['ref']; cur=list(range(len(ref)+1))
  for c in u['candidates']:
   best=None
   for a in c:
    nxt=cur[:]
    for h in clean_words(a['text']):
     z=[nxt[0]+1]
     for j in range(1,len(ref)+1):z.append(min(nxt[j]+1,z[j-1]+1,nxt[j-1]+(ref[j-1]!=h)))
     nxt=z
    best=nxt if best is None else [min(x,y) for x,y in zip(best,nxt)]
   cur=best
  total+=cur[-1];words+=len(ref)
 return 100*total/words,total,words

def tune_grid(dev):
 global GRID
 best=(1e9,None)
 for g in itertools.product([1,1.5,2,2.5],[0,.5,1,1.5],[0,4,8,12]):
  GRID=g; s=score(dev,'grid')[0]
  if s<best[0]:best=(s,g)
 GRID=best[1]; return best

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=Path('exp/results/table2-aligned'));ap.add_argument('--data',type=Path,default=Path(DEFAULT_DATA_ROOT));ap.add_argument('--kind',choices=['base','interaction'],default='interaction');args=ap.parse_args()
 dev=[]; test=[]; pairs=[]
 for ds in DEV:
  u,p=load_data(args.run,args.data,ds);dev+=u;pairs+=p
 for ds in TEST:
  u,_=load_data(args.run,args.data,ds);test+=u
 tune_grid(dev); print('grid',GRID,'dev',score(dev,'grid'))
 print('baseline dev/test', {m:(score(dev,m)[0],score(test,m)[0]) for m in ('read','pxc')})
 # CV over utterance groups, tune C and threshold by validation WER
 groups=np.array([u['group'] for u in dev]); uniq=list(dict.fromkeys(groups)); idx=np.arange(len(dev)); gkf=GroupKFold(5); cv=[]
 for C in [0.01,.1,1,10]:
  for th in [3,6,10]:
   vals=[]
   for tr,va in gkf.split(idx,groups=groups):
    train_u={dev[i]['uid'] for i in tr}; train_p=[p for p in pairs if p['uid'] in train_u]; model,mu,sd=fit_model(train_p,C,th,args.kind); vals.append(score([dev[i] for i in va],'lr',model=model,mu=mu,sd=sd,threshold=th,kind=args.kind)[1:])
   err=sum(x[0] for x in vals); words=sum(x[1] for x in vals); cv.append((100*err/words,C,th))
 print('cv',sorted(cv)[:5]); _,C,th=min(cv); model,mu,sd=fit_model(pairs,C,th,args.kind)
 print('final',args.kind,'C',C,'threshold',th,'dev',score(dev,'lr',model=model,mu=mu,sd=sd,threshold=th,kind=args.kind),'test',score(test,'lr',model=model,mu=mu,sd=sd,threshold=th,kind=args.kind))
 print('grid test',score(test,'grid'),'oracle test',oracle_score(test))
 print('coef',list(zip(['dREAD','dLMc','dLMx','dVote','dWords','dTok','dLMc_seg','dLMx_seg','dREAD_small','dLMc_small','dLMc_disfl','dREAD_disfl','dVote_small'][:len(model.coef_[0])],model.coef_[0].tolist())))
if __name__=='__main__':main()
