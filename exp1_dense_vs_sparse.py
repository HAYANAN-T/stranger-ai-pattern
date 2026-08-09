"""
Experiment 1: the core contrast. Same model (20 features -> 5 dims). Change ONLY
how sparse the world is. Watch what the model chooses to store.

Dense world: features appear together constantly -> model can only keep 5, one
per dimension, orthogonally (like PCA). It DROPS the other 15.

Sparse world: features rarely co-occur -> model crams ALL 20 into 5 dims in
superposition, accepting a little interference because collisions are rare.
"""
import json, numpy as np
from toy import train, feature_stats

def count_represented(model, thresh=0.5):
    norms,_=feature_stats(model)
    return int(np.sum(norms>thresh)), norms

if __name__=="__main__":
    n,m=20,5
    imp=np.ones(n)   # equal importance so the only variable is sparsity
    res={"sparsity":[],"represented":[],"norms":{}}
    print(f"{n} features, {m} dimensions. How many features get stored?\n")
    print(f"{'world':>14s} {'sparsity':>9s} {'features stored':>16s}")
    for label,sp in [("dense",0.0),("mild",0.7),("sparse",0.9),("very sparse",0.99)]:
        model=train(n,m,sparsity=sp,importance=imp,steps=6000,seed=0)
        k,norms=count_represented(model)
        res["sparsity"].append(sp); res["represented"].append(k)
        res["norms"][label]=norms.tolist()
        print(f"{label:>14s} {sp:9.2f} {k:12d} / {n}")
    print(f"\nDense: only {res['represented'][0]} stored (= the {m} dimensions, orthogonally).")
    print(f"Very sparse: {res['represented'][-1]} stored -- MORE features than dimensions,")
    print("packed in superposition. The model hides extra concepts in the geometry.")
    json.dump(res, open("exp1_results.json","w"), indent=2)
    print("Saved exp1_results.json")
