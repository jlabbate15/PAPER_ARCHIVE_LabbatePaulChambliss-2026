"""Shared code for comparing EP loss fractions with the Gamma_c and Delta_res proxies.

Used by both GammaC_sum_rho_vs_Bcrit_beta.ipynb (QI beta scan) and
GammaC_Dres_vs_Bcrit_Dres_optimized.ipynb (Dres_optimized QA equilibrium), so the two
compute the proxies with exactly the same code and settings.

  gamma_c.py                  Gamma_c side (desc-env): "Gamma_c(B_crit)" and "<gamma_c^2>(B_crit)"
  delta_res.py                Delta_res side, notebook-facing runner (desc-env)
  compute_delta_res_Bcrit.py  Delta_res worker (firm3d_revisions env, pinned DESC_TrappedRes)
  run_delta_res.slurm         same worker as a 1-node debug job (for large equilibria)
  plotting.py                 fonts and the loss-fraction / proxy overlay plot

The two ways of comparing (see ../proxy_metrics/proxy_metrics.pdf):
  pitch-local (unitless):  sum_rho <gamma_c*^2>        vs  sum_rho delta_res
  v*tau_b-weighted (1/T):  sum_rho dGamma_c/d(1/lambda) vs  sum_rho dDelta_res/d(1/lambda)
"""
