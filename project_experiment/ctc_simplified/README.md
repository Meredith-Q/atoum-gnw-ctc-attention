# Simplified CTC workflow

This notebook extends the original AToum 40-area firing-rate model with a synchrony-dependent phase gate on selected existing excitatory FLN links.

- **Stage 0:** the visual group (V1, V2, V4) uses its instantaneous phase coherence R(t) to scale pairwise phase effects on visual FLN links.
- **Stage 1:** the workspace group (F1, F2, F3, F4, 7a, 7b) uses its own R(t), threshold, and maximum modulation depth.
- **Stage 2:** the original model and modified model are run live, with matched V1 stimulus/noise/seed, at 170 pA and seed 53. CTC maximum depths are 0.5 (visual) and 1.0 (workspace); the new synchrony thresholds are 0.65 for both groups. The cell reports whether this selected seed still passes selectively after adding synchrony dependence.

The phase-gate rule is `gain_ij(t) = 1 + g_max * S(R(t)) * cos(theta_i - theta_j)`, where `S(R) = clip((R - R_threshold)/(1 - R_threshold), 0, 1)`. Thus group synchrony sets the modulation envelope, and pairwise phase difference sets whether a particular link is strengthened or weakened. Below threshold, the CTC modulation is zero and the original FLN gain is retained. The thresholds are explicit modeling assumptions and should be explored, not treated as measured biological constants.

All Stage 0–2 figures are produced from simulations run in the notebook. No scan tables, saved trajectories, or saved plots are loaded. Stage 2 uses a seed selected from a previous scan, so it is an illustrative trial rather than an unbiased probability estimate.
