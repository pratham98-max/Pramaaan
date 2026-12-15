# Image-caption match (multilingual CLIP) on FactDrill images

Each fact-check's image with its own headline (matched) or another headline in the same
language (mismatched). The threshold flags at most 10% of matched pairs in one half of
the images (0.2127); results use the other half.
Easier than real out-of-context posts, where the caption is about a similar event.
Rebuild: `python -m ml.consistency.factdrill_pairs`.

The app checks only en, hi, mr, chosen from this table, so their row is
optimistic. Calibrated on those languages alone the threshold would be 0.2255. The app scores a whole post,
not a fact-checker's headline. Intervals: 95% bootstrap over pairs.

| Language | Pairs | ROC-AUC (95% CI) | Mismatches caught | Matched pairs wrongly flagged |
|---|---|---|---|---|
| all | 162 | 0.765 (0.69-0.84) | 0.580 | 0.173 |
| en+hi+mr (checked by the app) | 126 | 0.852 (0.79-0.91) | 0.635 | 0.095 |
| en | 40 | 0.963 (0.90-1.00) | 0.700 | 0.000 |
| hi | 44 | 0.826 (0.70-0.94) | 0.591 | 0.091 |
| mr | 42 | 0.758 (0.59-0.90) | 0.619 | 0.191 |
| ta | 36 | 0.386 (0.23-0.58) | 0.389 | 0.444 |
