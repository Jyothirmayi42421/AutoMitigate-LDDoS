# Verification record

Checks performed on CPU under Python 3.12 with the generated fixtures included here.

* 17 pytest cases passed, including Gymnasium validation, reference isolation, frozen re-scoring, policy checkpoint loading, conformal ranking, exact signed ranks and per-class calibration.
* The extended demo with --both and --tune completed. It exercised temporal and pointwise models, baselines, learned and fixed policy evaluation, ablations, sensitivity analysis and plots. The included example checkpoint is from this tuned demo. Its cutoff and score weights differ from the default fixed operating point.
* A reduced ten-seed fixture run exercised the aggregate statistics code. The notebook was schema validated. Colab itself and CUDA were not run.
* The primary release manifest was retrieved, but file downloads returned a verification page. The external raw files were not loaded. The public CSV feature compatibility, timestamps, session isolation, published scores and full training budgets have not been validated. There is no substitution of fixture results for empirical data.

Only load trusted checkpoints. Keep raw research data and generated outputs outside version control. The supplied rights notice leaves the choice of public software license to the rights holder.
