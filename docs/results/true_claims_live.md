# True claims through the live pipeline (X-Fact, Tamil)

50 X-Fact claims rated true by fact-checkers, sent as posts with no image. Rebuild: `python -m ml.text.eval_true_claims` (live: results change with Google's index).

- Called misleading (likely_false or false): **0 of 50 (0.0%)**
- All bands: uncertain 50
- Claims with any source shown: 8; with a fact-checker's rating applied (supports or contradicts): 0. With few ratings this test
  says little about wrong matches; it shows how often true claims are left alone.
- Tamil only, in fact-checkers' wording; English, Hindi, Marathi and Bengali are not
  measured because X-Fact has (almost) no true claims in them.

