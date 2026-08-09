# The Strangest Pattern Hidden Inside Every Modern AI Model — code

From-scratch NumPy reproduction of SUPERPOSITION — how a network stores more
features than it has neurons by packing them into geometric structures
(Elhage et al., "Toy Models of Superposition," Anthropic 2022).

Requires: `pip install numpy`  (no deep-learning framework)

## Core
- `toy.py` — the toy model: n sparse features -> squeeze to m<n dims via W ->
  unsqueeze via W^T + bias -> ReLU (ReLU is critical — it lets the model suppress
  interference from overlapping features). Trained with a hand-written Adam loop
  to reconstruct the input. A feature is "stored" if its direction ||W_i|| is
  large. Sanity check: 5 features into 2 dims at high sparsity -> a pentagon
  (feature directions ~72 degrees apart).

## Experiments
1. `exp1_dense_vs_sparse.py` -> exp1_results.json
   20 features into 5 dims, four sparsity levels. RESULT: dense world stores ~5
   (one per dimension, the classical limit); very sparse stores all 20 — 4x more
   features than dimensions, packed in superposition.
2. `exp2_phase.py` -> exp2_results.json
   Fine sparsity sweep. RESULT: features-per-dimension sits near 1.0 below a
   threshold, then climbs steeply to 4.0 — a PHASE CHANGE, not a smooth ramp.
3. `exp3_geometry.py` -> exp3_results.json
   Features squeezed into 2 dims for n = 3,4,5,6. RESULT: 4 -> perfect square
   (90 deg apart), 5 -> perfect pentagon (72 deg apart). n=3 and n=6 form
   ANTIPODAL PAIRS rather than clean triangle/hexagon — a real, documented
   behavior for equal-importance features, reported honestly in the article.

## Honest notes (also in the article)
- Toy model with clean synthetic features; real networks are larger, messier,
  and higher-dimensional. These reproduce the QUALITATIVE phenomena (capacity
  jump, phase change, geometry), not the full richness of real models.
- The perfect polygons are partly an artifact of the toy's simplicity; the
  original authors flagged the geometry as "too clean to be true" and partly
  idiosyncratic. The antipodal-pair cases are the honest counterexamples.
- Superposition is a leading, well-supported hypothesis (backed by these toys and
  by sparse-autoencoder results on real models), not a fully closed question.

All *_results.json are the actual outputs used for the article's charts.
All data is synthetic; no copyrighted material or figures were reproduced.
