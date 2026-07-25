# v3.1 methodology fix

This version preserves the v3 framework while correcting the remaining
validation issues.

## Main changes

- ILPD hyperparameters, calibration method and the Recall 0.90 threshold are
  selected entirely inside each outer training split.
- Every locked threshold is transferred to its untouched outer validation fold.
- The 25 outer-fold metric distribution is the primary ILPD evidence.
- Patient-averaged repeated OOF probabilities are retained only as an
  auxiliary work-point analysis.
- Diabetes model selection uses explicit equivalence tolerances and therefore
  does not allow negligible floating-point differences to determine the winner.
- Subgroup estimates include stratified Bootstrap 95% confidence intervals.

## Quick validation

```powershell
python run_v3_1_methodology_fix.py --quick --phase ilpd
```

## Formal run

```powershell
python run_v3_1_methodology_fix.py
```
