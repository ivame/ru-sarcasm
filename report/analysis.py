from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).parent
dev = pd.read_csv(root/'calibration_scores.csv')
test = pd.read_csv(root/'predictions.csv')
assert set(dev.id).isdisjoint(test.id)
def score(y,p):
    y,p=np.asarray(y),np.asarray(p)
    tp = ((y==1)&(p==1)).sum(axis=-1)
    tn = ((y==0)&(p==0)).sum(axis=-1)
    errors = (y!=p).sum(axis=-1)
    return tp/(2*tp+errors)+tn/(2*tn+errors)
grid = np.unique(np.r_[0,np.quantile(dev.query('qwen_label==1').verifier_margin,np.arange(.1,1,.1))])
def choose(d):
    return grid[np.argmax([score(d.reference_label,d.qwen_label*(d.verifier_margin>t)) for t in grid])]
t=choose(dev)
print(t,pd.Series([choose(dev.drop(i)) for i in dev.index]).value_counts())
y=test.human_label.to_numpy()
q=test.qwen_label.to_numpy()
v=(test.verifier_margin.to_numpy()>t).astype(int)
p=q*v
assert (p==test.cascade_label).all()
for a in [q,v,p]:
    print(score(y,a),pd.crosstab(y,a))
rng=np.random.default_rng(42)
idx=np.hstack([rng.choice(g,(10000,len(g))) for g in [np.flatnonzero(y==k) for k in (0,1)]])
print(np.quantile(score(y[idx],p[idx])-score(y[idx],q[idx]),[.025,.975]))

# Independent threshold for the standalone verifier, fitted only on dev.
solo_grid=np.unique(np.r_[0,np.quantile(dev.verifier_margin,np.arange(.1,1,.1))])
solo_t=solo_grid[np.argmax([score(dev.reference_label,dev.verifier_margin>u) for u in solo_grid])]
solo=(test.verifier_margin.to_numpy()>solo_t).astype(int)
print('Standalone threshold, Macro-F1, F1+, accuracy:',solo_t,score(y,solo),
      2*(y*solo).sum()/(y.sum()+solo.sum()),(y==solo).mean())
print(pd.crosstab(y,solo))
