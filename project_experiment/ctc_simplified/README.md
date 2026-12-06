# Simplified CTC workflow

This notebook extends the original AToum 40-area firing-rate model with synchrony-dependent phase gating on selected existing excitatory FLN links.

- **Stage 0:** visual-area FLN links use visual-group synchrony.
- **Stage 1:** workspace FLN links use workspace-group synchrony.
- **Stage 2:** runs the original and CTC models live under matched stimulus, noise, and seed settings.

A single `CTC_GATE` value controls the maximum modulation depth in both visual and workspace groups. At full synchrony, each selected link gain ranges from `1 - CTC_GATE` to `1 + CTC_GATE`; below the group's synchrony threshold, its gain remains 1. The visual and workspace synchrony thresholds stay independently configurable.

With `CTC_GATE = 0`, both groups have unit gain and the CTC model should match the original model's rate trajectories under an identical seed and protocol. Increasing the shared value enables stronger synchrony-dependent modulation in both groups. Stage 2 uses a candidate 170 pA stimulus and one seed; it is illustrative, not a success-rate estimate. All figures are generated from live simulations, and the notebook does not read saved result traces or images.
