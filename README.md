# AToum CTC project

This repository keeps the original AToum multi-area population-rate model, its anatomical data, a small set of RTM teaching notebooks, and a concise CTC demonstration.

## Run the notebooks

Create the project environment and start Jupyter from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --prefix .venv --name atoum --display-name "Python (atoum)"
jupyter lab
```

Use these notebooks for the current workflow:

- `final_notebooks/RTM Baseline.ipynb`: local RTM–WB circuit introduction.
- `final_notebooks/RTM Inter-area Connectivity.ipynb`: FLN-linked RTM areas.
- `final_notebooks/RTM-WB Local Networks and FLN.ipynb`: local RTM–WB networks with FLN between areas.
- `final_notebooks/Figure 2 - XX.ipynb`: original AToum catch-trial analysis.
- `project_experiment/ctc_simplified/Simplified_CTC_Stages_0-2.ipynb`: the current visual/workspace CTC demonstration; Stage 2 uses the AToum Figure 2 endpoint catch-trial rule.
- `project_experiment/final_result/Final Model Showcase.ipynb`: saved same-seed model comparison; `run_final_showcase.py` reproduces that display run.

The simplified CTC notebook presents the saved downward stimulus scan and independent validation, plus a 50-seed all-area trajectory comparison at 170 pA. Stage 0–1 remain runnable demonstrations. The saved final showcase is a separate single-seed illustration.

## Code and data

- `model_class.py`: original AToum population-rate model.
- `ctc_model.py`: the phase-oscillator and group-specific FLN-gating extension.
- `project_experiment/original_model_runner.py`: small run helpers used by the final showcase.
- `data/`: anatomical connectivity, hierarchy/spine data, paper data, and calibrated model-parameter caches.
- `simulations/`, `toolboxes/`: original model support utilities.

The notebooks retain the original model equations. CTC adds phase-dependent gain only to selected existing FLN pathways; it does not create anatomical connections.
