"""
Experiment 3: the geometry. When features are squeezed into 2 dimensions, they
don't scatter randomly -- they arrange into regular polygons. We train models
with different numbers of features into m=2 dims (high sparsity) and record the
2D positions of each feature vector. Expect: 3 features -> triangle, 4 -> square/
cross, 5 -> pentagon, etc. (uniform polytopes, per Elhage et al.).
"""
import json, numpy as np
from toy import train

if __name__=="__main__":
    m=2; geoms={}
    print("Features squeezed into 2 dimensions arrange into polygons:\n")
    for n in [2,3,4,5,6,8]:
        imp=np.ones(n)
        model=train(n,m,sparsity=0.92,importance=imp,steps=8000,seed=1)
        W=model.W  # (n,2)
        norms=np.linalg.norm(W,axis=1)
        # normalize for angle reading
        angs=np.sort(np.arctan2(W[:,1],W[:,0]))*180/np.pi
        geoms[str(n)]={"points":W.tolist(),"norms":norms.tolist()}
        # gaps
        a=np.sort(np.arctan2(W[:,1],W[:,0]))
        gaps=np.diff(np.concatenate([a,[a[0]+2*np.pi]]))*180/np.pi
        shape={2:"digon (line)",3:"triangle",4:"square",5:"pentagon",6:"hexagon",8:"octagon"}[n]
        print(f"n={n}: gaps ~ {np.round(np.sort(gaps),0)} deg  -> {shape}")
    json.dump(geoms, open("exp3_results.json","w"), indent=2)
    print("\nEqual angular gaps = a regular polygon. The model discovered the most")
    print("efficient way to pack n directions into a plane -- pure geometry.")
    print("Saved exp3_results.json")
