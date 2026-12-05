"""Minimal runners for the original model and its current CTC showcase."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import sys

import numpy as np
from brian2 import Hz, ms, pA

ROOT = Path(__file__).resolve().parents[1]
for module_path in (ROOT, ROOT / "simulations", ROOT / "toolboxes"):
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from ctc_model import CTCModel
from model_class import Model
from template_kwargs import template_kwargs
from toolboxes.model_toolbox import get_full_kwargs

DEFAULT_WORKSPACE = (b"F1", b"F2", b"F3", b"F4", b"7a", b"7b")
_CALIBRATED_PARAMS = None


def _base_params():
    """Return a fresh copy of the calibrated native AToum parameters."""
    global _CALIBRATED_PARAMS
    if _CALIBRATED_PARAMS is None:
        os.chdir(ROOT)
        _CALIBRATED_PARAMS = get_full_kwargs(dict(template_kwargs))
    return deepcopy(_CALIBRATED_PARAMS)


def _run_original_model(*, seed, params, use_ctc):
    p = dict(params or {})
    network = _base_params()
    duration_ms = float(p.get("duration_ms", 800.0))
    dt_ms = float(p.get("dt_ms", 0.5))
    stim_on_ms = float(p.get("stim_on_ms", 50.0))
    stim_off_ms = float(p.get("stim_off_ms", 500.0))
    sensory_area = p.get("sensory_area", "V4")
    sensory_area = sensory_area.encode() if isinstance(sensory_area, str) else sensory_area
    workspace = tuple(
        area.encode() if isinstance(area, str) else area
        for area in p.get("workspace_areas", DEFAULT_WORKSPACE)
    )
    current_pA = float(p.get("stimulus_current_pA", 130.0))
    gate_groups = p.get("phase_gate_groups", [])
    gate_depths = p.get("phase_gate_group_depths", [0.0] * len(gate_groups))

    network.update({
        "run_t": duration_ms * ms,
        "dt": dt_ms * ms,
        "stim_on": stim_on_ms * ms,
        "stim_off": stim_off_ms * ms,
        "i_ext": current_pA * pA,
        "active_area": [sensory_area],
        "workspace_areas": list(workspace),
        "sigma_e": float(p.get("sigma_e_pA", 0.0)) * pA,
        "sigma_i": float(p.get("sigma_i_pA", 0.0)) * pA,
        "attention_baseline_gain": float(p.get("attention_baseline_gain", 1.0)),
        "attention_task_gain": float(p.get("task_gain", 0.0)),
        "attention_task_on": stim_on_ms * ms,
        "attention_task_off": stim_off_ms * ms,
        "attention_task_tau": float(p.get("task_decay_tau_ms", 100.0)) * ms,
        "attention_ignition_threshold_hz": float(p.get("ignition_threshold_hz", 20.0)) * Hz,
        "attention_control_area": p.get("attention_control_area"),
        "attention_control_current": float(p.get("attention_control_current_pA", 0.0)) * pA,
        "attention_control_on": float(p.get("attention_control_on_ms", stim_on_ms)) * ms,
        "attention_control_off": float(p.get("attention_control_off_ms", stim_off_ms)) * ms,
        "attention_reentry_gain": float(p.get("attention_reentry_gain", 0.0)),
        "attention_reentry_current": float(p.get("attention_reentry_current_pA", 0.0)) * pA,
        "attention_sensory_floor_hz": float(p.get("attention_sensory_floor_hz", 5.0)) * Hz,
        "attention_ignition_slope_hz": float(p.get("attention_ignition_slope_hz", 2.0)) * Hz,
        "workspace_reentry_current": float(p.get("workspace_reentry_current_pA", 0.0)) * pA,
        "workspace_reentry_phase_gate_enabled": bool(p.get("workspace_reentry_phase_gate_enabled", False)),
        "workspace_reentry_phase_threshold": float(p.get("workspace_reentry_phase_threshold", 0.65)),
        "experiment_attention_mode": p.get("attention_mode", "synchrony"),
        "phase_frequency_overrides_hz": {
            sensory_area: float(p.get("phase_frequency_s_hz", 10.0)),
            **{area: float(p.get("phase_frequency_w_hz", 10.3)) for area in workspace},
            **p.get("phase_frequency_overrides_hz", {}),
        },
        "phase_network_areas": list(p.get("phase_network_areas", [])),
        "phase_gate_groups": gate_groups,
        "phase_gate_group_depths": gate_depths,
    })

    np.random.seed(int(seed))
    if use_ctc:
        model = CTCModel(
            talky=False,
            network_params=network,
            phase_mean_hz=float(p.get("phase_frequency_hz", p.get("phase_frequency_s_hz", 40.0))),
            phase_frequency_spread_hz=float(p.get("phase_frequency_spread_hz", 0.3)),
            phase_coupling_rad_s=float(p.get("K_rad_s", 2.5)),
            phase_seed=10000 + int(seed),
        )
    else:
        model = Model(talky=False, network_params=network)

    model.run()
    names = model.network_params[b"area_list"]
    source_idx = names.index(sensory_area)
    workspace_idx = [names.index(area) for area in workspace]
    time_ms = np.asarray(model.t_plot / ms, dtype=float)
    workspace_rates = np.asarray(model.get_r(1)[:, workspace_idx] / Hz, dtype=float)
    workspace_mean = workspace_rates.mean(axis=1)
    dt = float(np.median(np.diff(time_ms)))
    ignition_threshold = float(p.get("ignition_threshold_hz", 20.0))
    ignition_duration = float(p.get("ignition_duration_ms", 50.0))
    n_hold = max(1, int(np.ceil(ignition_duration / dt)))
    onset_ms = float(p.get("ignition_after_ms", stim_on_ms))
    above = (workspace_mean >= ignition_threshold) & (time_ms >= onset_ms)
    counts = np.convolve(above.astype(np.int32), np.ones(n_hold, dtype=np.int32), mode="valid")
    hits = np.flatnonzero(counts == n_hold)
    ignited = bool(hits.size)

    return {
        "time_ms": time_ms,
        "stimulus": np.asarray(model.i_ext[:, source_idx] / pA, dtype=float),
        "r_w_hz": workspace_mean,
        "workspace_area_rates_hz": workspace_rates,
        "workspace_phase_coherence": np.asarray(
            getattr(model, "workspace_phase_coherence", np.full_like(time_ms, np.nan)),
            dtype=float,
        ),
        "workspace_reentry_phase_gate": np.asarray(
            getattr(model, "workspace_reentry_phase_gate", np.ones_like(time_ms)),
            dtype=float,
        ),
        "workspace_reentry_current_pA": np.asarray(
            model.i_workspace_reentry[:, workspace_idx].mean(axis=1) / pA,
            dtype=float,
        ),
        "ignited": ignited,
        "ignition_latency_ms": float(time_ms[hits[0]] - onset_ms) if ignited else float("nan"),
        "ignition_onset_ms": float(time_ms[hits[0]]) if ignited else float("nan"),
        "model": model,
    }


def simulate_native_baseline(*, seed=1, params=None):
    """Run the native AToum model without phase oscillators or CTC gates."""
    return _run_original_model(seed=seed, params=params, use_ctc=False)


def simulate_joint(*, seed=1, params=None):
    """Run the native AToum model with configured CTC and workspace gates."""
    return _run_original_model(seed=seed, params=params, use_ctc=True)
