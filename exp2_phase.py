"""
Experiment 2: the phase change. Sweep sparsity finely and measure how many
features get packed into the fixed m dimensions. The transition from "store m,
orthogonally" to "store many, in superposition" is not gradual mush -- it has
a characteristic shape, a genuine phase change (Elhage et al.).
"""
import json, numpy as np
from toy import train, feature_stats

if __name__=="__main__":
    n,m=20,5; imp=np.ones(n)
    sparsities=[0.0,0.3,0.5,0.6,0.7,0.8,0.85,0.9,0.93,0.96,0.98,0.99,0.995]
    res={"sparsity":[],"represented":[],"ratio":[]}
    print(f"{n} features into {m} dims. Packing vs sparsity:\n")
    print(f"{'sparsity':>9s} {'stored':>7s} {'x capacity':>11s}")
    for sp in sparsities:
        model=train(n,m,sparsity=sp,importance=imp,steps=5000,seed=0)
        norms,_=feature_stats(model)
        k=int(np.sum(norms>0.5))
        res["sparsity"].append(sp); res["represented"].append(k); res["ratio"].append(k/m)
        print(f"{sp:9.3f} {k:5d} {k/m:10.1f}x")
    print(f"\nBelow the transition: ~{m} features (one per dimension).")
    print(f"Above it: up to {n}, i.e. {n/m:.0f}x more features than dimensions.")
    json.dump(res, open("exp2_results.json","w"), indent=2)
    print("Saved exp2_results.json")
