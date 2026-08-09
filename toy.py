"""
Toy Models of Superposition, from scratch (Elhage et al., Anthropic 2022).

The model: n features -> squeeze to m<n hidden dims via W -> back up via W^T ->
add bias -> ReLU. Trained to reconstruct the input. Features are SPARSE (mostly
zero) and have importance weights. The question: how does the model pack n
features into only m dimensions?

Key knobs:
  - sparsity S: probability a feature is ZERO on a given example (higher = sparser)
  - importance: weight on each feature's reconstruction error

Findings we reproduce:
  1. Dense features (low sparsity): model keeps only the top-m features, each in
     its own orthogonal direction (like PCA). Extra features are dropped.
  2. Sparse features (high sparsity): model represents MORE than m features, in
     superposition -- overlapping, non-orthogonal directions.
  3. Those directions arrange into clean geometric shapes (pentagons, etc.).
"""
import numpy as np

def make_batch(n, batch, sparsity, rng):
    """Each feature is Uniform(0,1) with prob (1-sparsity), else 0."""
    vals = rng.uniform(0,1,(batch,n))
    mask = rng.random((batch,n)) > sparsity     # keep with prob (1-sparsity)
    return vals*mask

class ToyModel:
    def __init__(self, n, m, seed=0):
        rng=np.random.default_rng(seed)
        self.W = rng.normal(0,1.0/np.sqrt(n),(n,m))   # feature -> hidden (n x m)
        self.b = np.zeros(n)
        self.n=n; self.m=m
    def forward(self, x):
        h = x @ self.W               # (batch, m)  squeeze
        out = h @ self.W.T + self.b  # (batch, n)  unsqueeze (tied weights)
        return np.maximum(0, out)    # ReLU — critical for superposition
    def loss(self, x, importance):
        out=self.forward(x)
        return np.mean(importance*(x-out)**2)

def train(n, m, sparsity, importance, steps=8000, lr=0.02, batch=1024, seed=0):
    model=ToyModel(n,m,seed)
    rng=np.random.default_rng(seed+1)
    # Adam on W and b
    mW=np.zeros_like(model.W); vW=np.zeros_like(model.W)
    mb=np.zeros_like(model.b); vb=np.zeros_like(model.b); t=0
    for s in range(steps):
        x=make_batch(n,batch,sparsity,rng)
        h=x@model.W; out=h@model.W.T+model.b; relu=np.maximum(0,out)
        # gradient of mean(importance*(x-relu)^2)
        d=-2*importance*(x-relu)/ (batch*n)   # dL/d(relu)
        d=d*(out>0)                            # through ReLU
        # out = h@W.T + b ; h = x@W
        gb=d.sum(0)
        gWT=h.T@d          # (m x n) from out=h@W.T -> dL/dW.T
        gW_from_out=(d@model.W)  # (batch x m) flows to h
        gW = x.T@gW_from_out + gWT.T   # (n x m)
        t+=1
        for (P,g,mm,vv) in [(model.W,gW,mW,vW)]:
            mm[:]=0.9*mm+0.1*g; vv[:]=0.999*vv+0.001*g*g
            P-=lr*(mm/(1-0.9**t))/(np.sqrt(vv/(1-0.999**t))+1e-8)
        mb[:]=0.9*mb+0.1*gb; vb[:]=0.999*vb+0.001*gb*gb
        model.b-=lr*(mb/(1-0.9**t))/(np.sqrt(vb/(1-0.999**t))+1e-8)
    return model

def feature_stats(model):
    """For each feature i: its represented norm ||W_i||, and how much it overlaps
    others. Returns norms and the WtW matrix (feature interactions)."""
    W=model.W
    norms=np.linalg.norm(W,axis=1)
    WtW=W@W.T
    return norms, WtW

if __name__=="__main__":
    # sanity: 5 features into 2 dims, sparse -> expect a pentagon
    n,m=5,2
    imp=np.ones(n)
    model=train(n,m,sparsity=0.9,importance=imp,seed=0)
    norms,WtW=feature_stats(model)
    print("5 features in 2 dims, high sparsity:")
    print("feature norms:", np.round(norms,2))
    print("all represented?", np.all(norms>0.3))
    # angles between consecutive features
    W=model.W
    angs=np.sort(np.arctan2(W[:,1],W[:,0]))
    diffs=np.diff(np.concatenate([angs,[angs[0]+2*np.pi]]))*180/np.pi
    print("angular gaps (deg):", np.round(np.sort(diffs),1), "(pentagon ~72 each)")
