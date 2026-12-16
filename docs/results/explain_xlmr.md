# Text explanations on the XLM-R style model (X-Fact test claims)

60 claims, 5 per language. Higher deletion drop and insertion
gain mean the highlighted words matter more to the model. The app uses word removal.
Rebuild: `python -m ml.explain.compare_xlmr`.

| Method | Deletion drop | Insertion gain | Time per post (ms) |
|---|---|---|---|
| Word removal (used in the app) | 0.1011 | 0.0838 | 112 |
| LIME | 0.1093 | 0.1171 | 438 |
| SHAP library (partition, summed per word) | 0.0994 | 0.1096 | 2917 |

The model itself is weak (macro-F1 0.58), so these words show what it reacts to, not why
a claim is true or false.
