# Final model demonstration

This folder contains a same-seed comparison for a clear, reproducible model demonstration. All three conditions use seed 1 and the same V4 stimulus. This is an example trajectory, not a statistical validation or an estimate of ignition probability.

Open `Final Model Showcase.ipynb` for the presentation notebook. It explains the three-step model and plots the saved comparison without launching a new simulation.

## Three-step presentation

1. **Original model:** the original 40-area AToum rate model and FLN anatomy. This condition has no CTC, no 8l cue, and no added workspace re-entry.
2. **CTC visual attention:** V4 receives visual input, 8l receives the attention cue, and area phases modulate the selected directed long-range FLN group. Workspace re-entry is off.
3. **CTC plus workspace maintenance:** the six workspace areas (F1, F2, F3, F4, 7a, 7b) form an instantaneous phase-coherence readout. That coherence gates workspace re-entry, which is also weighted by the model's smooth ignition signal.

The re-entry gate is an explicit model extension. It is distinct from FLN anatomy and from the existing pairwise CTC gate on long-range excitation.

## Reproduce the displayed run

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe project_experiment\final_result\run_final_showcase.py
```

The script runs all three conditions with **seed 1** and saves the aligned trajectories in `showcase_seed_1_trace.csv`, a three-row comparison in `showcase_seed_1_summary.csv`, and the comparison figure `showcase_seed_1.png`. It also saves all 40 areas' excitatory population rates in `showcase_seed_1_all_area_rates.npz` and their 40-panel line plot in `showcase_seed_1_all_area_lines.png`. The Notebook displays these area traces alongside the mean-rate, phase-coherence, and re-entry plots. The script stops with an error if the final condition no longer meets the model's ignition criterion (workspace mean rate ≥20 Hz for 50 ms), so changes to code or settings cannot silently present a failed final run as successful.

## Saved result

The summary reports both ignition readouts. Under this showcase's settings, all three seed-1 conditions have area 9/46d (Atoum Figure 2's area index 23) above 20 Hz at the last sample: 29.91, 25.29, and 26.14 Hz. But only the final condition crosses the six-area mean-rate ≥20 Hz for 50 ms criterion. This illustrates why an Atoum-style single-area endpoint marker and the project's sustained workspace ignition rule are not interchangeable.

For the final condition, ignition begins at 85.5 ms after simulation start (35.5 ms after stimulus onset). Mean workspace phase coherence is 0.982, mean re-entry gate 0.950, peak delivered re-entry current 34.42 pA, and highest single workspace-area rate 40.85 Hz. This one seed cannot establish a general effect. Also, the original Figure 2 protocol uses V1, 100–150 ms input, 200–300 pA, 50 repetitions per level, and 5 pA noise; this folder applies its endpoint readout to the showcase conditions and does not reproduce that protocol.

The settings were V4=500 pA from 50–1050 ms, 8l cue=50 pA, K=10.8 rad/s, maximum re-entry=40 pA, and workspace-coherence threshold=0.65. These are demonstration settings selected from prior exploratory work, not a validated biological parameter range. The rest of the project retains the multi-seed scans and historical outputs for analysis.
