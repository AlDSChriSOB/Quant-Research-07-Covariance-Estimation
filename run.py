from pathlib import Path
from helpers import fred,save
import numpy as np
from sklearn.covariance import LedoitWolf
P=Path(__file__).resolve().parent
NAMES=('SP500','NASDAQCOM','DJIA','DEXUSEU','DEXJPUS','DGS10')
data=[fred(n) for n in NAMES]
keys=sorted(set.intersection(*(set(d) for d in data)))
v=np.array([[d[k] for d in data] for k in keys]);ret=np.diff(np.log(v[:,:5]),axis=0); ret[:,4]*=-1
r=np.c_[ret,-8*np.diff(v[:,5])/100]
weights={'Equal six risk exposures':np.array([1,1,1,1,1,1])/6,'60/40 equity-duration':np.array([.2,.2,.2,0,0,.4]),'FX pair mean':np.array([0,0,0,.5,.5,0])}
assert len(r)>1500 and np.isfinite(r).all()
results=[]
for window in (63,126):
 losses={n:[[],[]] for n in ('Gaussian score',*weights)}
 start=126
 for t in range(start,len(r)-20,21):
  train,test=r[t-window:t],r[t:t+21]
  assert len(train)==window and len(test)==21
  raw=np.cov(train,rowvar=False,ddof=0);lw=LedoitWolf().fit(train).covariance_
  true=np.cov(test,rowvar=False,ddof=0)
  for i,m in enumerate((raw,lw)):
   assert np.linalg.eigvalsh(m).min()>0
   losses['Gaussian score'][i].append(np.linalg.slogdet(m)[1]+np.trace(np.linalg.solve(m,true)))
   for n,w in weights.items():
    losses[n][i].append(abs(w@m@w-w@true@w)*252*10000)
 for n,(a,b) in losses.items():
  results.append([window,len(a),n,round(float(np.mean(a)),4),round(float(np.mean(b)),4),round(float(np.mean(np.array(b)<np.array(a))*100),1)])
save(P,'Portfolio covariance shrinkage','Three US price indexes, two spot exchange rates and a duration-eight Treasury yield-change proxy are evaluated on common dated sample windows. Gaussian score and annualised portfolio variance error: lower is better. Returns are risk-exposure proxies, not executable or total-return portfolios.',('Training window','Test blocks','Metric','Sample covariance','Ledoit–Wolf','Shrinkage wins (% of blocks)'),results,{'levels_matched':len(keys),'first_date':keys[0],'last_date':keys[-1],'test_length':21,'rows':results,'raw_data_shared':False})
print(results)
