# Simplified CTC workflow

Open `Simplified_CTC_Stages_0-2.ipynb` and run its cells from top to bottom.

- Stage 0 gates existing FLN links between V1, V2, and V4 using their pairwise phases.
- Stage 1 phase-gates existing directed FLN pathways among F1, F2, F3, F4, 7a, and 7b; within-area recurrence is unchanged.
- Stage 2 compares the original FLN model with FLN plus both visual and workspace CTC gates using paired seeds and the AToum Figure 2 criterion: area index 23 (9/46d) firing rate >20 Hz at the final 500 ms time point. The saved result tables report catch-trial probability. Stage 2 loads those results rather than rerunning the scan; the trajectory cell loads the saved 50-seed rate traces.

The notebook intentionally omits parameter grids, mutual information, attention-decay experiments, re-entry currents, and internal-current plots.

The visual and workspace gates apply only within their selected groups, so they do not automatically gate connections between those groups.

Visual and workspace FLN groups use the same pairwise phase-gain formula, with independent `VISUAL_CTC_GAIN` and `WORKSPACE_CTC_GAIN` settings (0.5 visual gain, 1.0 workspace gain in the current notebook). Each is continuous and has no separate workspace synchrony threshold.

The refined scan holds the protocol fixed at 500 ms, V1 pulses from 100–150 ms, and 5 pA excitatory/inhibitory noise while lowering stimulus current. Results and paired per-seed endpoint rates are saved in `downward_stimulus_fine_scan_summary.csv` and `downward_stimulus_fine_scan_trials.csv`. This criterion measures one PFC area at the endpoint, not sustained workspace activity.


The broader observed scan band is 160–170 pA, with the strongest independent validation at 165–170 pA: FLN-only produced 0/50 endpoint catches, while FLN + CTC produced 9/50 (18%), 15/50 (30%), and 19/50 (38%) at 160, 165, and 170 pA. At 175 pA, CTC reached 26/50 (52%) but FLN-only also had 1/50 catch, so it falls outside the strict zero-observed-baseline criterion. These finite-seed results do not prove a true zero baseline probability.

Independent validation used new paired seeds 51–100. Combined discovery plus validation gives 0/100 FLN catches and 35/100 CTC catches at 165 pA; at 170 pA it gives 0/100 and 44/100. At 175 pA the rates are 1/50 and 26/50, so the strict selective criterion is met at 165–170 pA in these observed samples. See `downward_stimulus_candidate_summary.csv`.


## Area-trajectory check

`all_area_trajectories_170pA_seeds51-100.npz` stores full 40-area rates for 50 paired seeds at 170 pA. `all_area_activity_170pA_seeds51-100.png` plots every area; `workspace_pfc_trajectories_170pA.png` focuses on the six-area workspace mean and 9/46d endpoint area. The corresponding per-area summary is `all_area_trajectory_summary_170pA.csv`. The sustained 20 Hz six-area criterion was not used as the Stage 2 catch-trial label.
