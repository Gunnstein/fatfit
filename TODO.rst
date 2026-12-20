TODO
====

Planned functionality for fatfit, roughly in order of priority.
Items marked (*) are the suggested first steps.

Evaluating test results against design rules
--------------------------------------------

1. Detail category from test data (*)

   ``fit.get_detail_category(...)``: characteristic stress range at 2e6
   cycles (95 % survival, 75 % confidence, free or fixed slope), rounded
   down to the nearest EN 1993-1-9 detail category.

2. Comparison with a reference curve

   Check whether test data are consistent with a given detail category or
   ``fatpack`` endurance curve: one-sided test of the intercept with fixed
   slope, and the fraction of specimens below the curve.

3. Prediction-type design bound (EN 1990 Annex D)

   ``method="prediction"`` with k = t * sqrt(1 + 1/n) as an alternative to
   the tolerance limit, with a warning for small samples.

Inference
---------

4. Parameter confidence intervals (*)

   ``fit.get_parameter_confidence_interval(name, confidence, method)`` for
   m, log10 C and gamma, by the Wald method or the profile likelihood.

5. Likelihood ratio test for pooling (*)

   Do two or more series (stress ratios, labs, as-welded vs post-weld
   treated) follow the same curve? Separate vs joint fit, optionally with
   a common slope (intercepts differ only). Builds on ``split_by``.

6. ASTM E739 linearity test

   F-test for a linear relationship when there are replicates at the
   stress levels.

Diagnostics and output
----------------------

7. Residuals and probability plots (*)

   ``fit.get_residuals()`` returning a ``scipy.stats.CensoredData`` so that
   run-outs stay censored, and probability plot positions (Kaplan-Meier
   with run-outs) for choosing the life distribution.

8. Summary

   ``fit.summary()``: parameters, std with confidence interval, R**2, AIC,
   number of specimens, failures and run-outs, design values.

Larger extensions
-----------------

9. Variable amplitude tests

    Specimens tested under a load spectrum: Miner equivalent stress range
    per specimen, which depends on m, so m is estimated together with the
    curve.

10. Data input and output

    ``FatigueTestData.from_dataframe(...)``, ``to_dataframe()`` and reading
    CSV files.

Done
----

- Plotting: ``fatfit.plotting`` (version 0.5.0).

Decided against
---------------

- Bilinear and knee-point endurance curves.
- Staircase / fatigue limit estimation (a different statistical problem).
- SWT model: use ``WalkerModel(gamma=0.5)``.
