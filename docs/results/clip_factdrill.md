# Image-caption match (multilingual CLIP) on FactDrill images

Each fact-check's image with its own headline (matched) or another headline in the same
language (mismatched). The threshold flags at most 10% of matched pairs in one half of
the images (0.2127); results use the other half.
Easier than real out-of-context posts, where the caption is about a similar event.
Rebuild: `python -m ml.consistency.factdrill_pairs`.

| Language | Pairs | ROC-AUC | Mismatches caught | Matched pairs wrongly flagged |
|---|---|---|---|---|
| all | 162 | 0.765 | 0.580 | 0.173 |
| en | 40 | 0.963 | 0.700 | 0.000 |
| hi | 44 | 0.826 | 0.591 | 0.091 |
| mr | 42 | 0.758 | 0.619 | 0.191 |
| ta | 36 | 0.386 | 0.389 | 0.444 |
