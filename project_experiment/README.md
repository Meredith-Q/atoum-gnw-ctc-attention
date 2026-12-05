# Current CTC demonstrations

`ctc_simplified/Simplified_CTC_Stages_0-2.ipynb` is the primary working notebook. It has three stages:

1. Visual-area FLN links receive their own pairwise phase-dependent CTC gain.
2. Workspace-area FLN links receive a separate gain using the same formula.
3. The original FLN network is compared with FLN plus both CTC groups.

Stage 2 lowers V1 stimulus current and compares FLN-only with FLN + CTC using the Atoum Figure 2 endpoint rule: area index 23 (9/46d) must exceed 20 Hz at 500 ms. The refined scan, independent validation, and per-seed outcomes are saved under `ctc_simplified/`. Stage 2 displays the saved results; the Stage 0–1 cells run simulations.

`final_result/` contains a saved same-seed three-condition demonstration and the script/notebook used to view or reproduce it. That illustration includes synchrony-gated workspace re-entry; it is separate from the simplified Stage 0–2 experiment.
