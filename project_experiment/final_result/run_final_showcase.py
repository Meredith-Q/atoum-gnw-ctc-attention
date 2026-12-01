"""Reproduce the single-seed Stage 3 demonstration in this folder."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brian2 import Hz


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "project_experiment"))

from original_model_runner import simulate_joint, simulate_native_baseline  # noqa: E402


WORKSPACE = ["F1", "F2", "F3", "F4", "7a", "7b"]
SEED = 1
PARAMS = {
    "duration_ms": 1900.0,
    "dt_ms": 0.5,
    "stim_on_ms": 50.0,
    "stim_off_ms": 1050.0,
    "stimulus_current_pA": 500.0,
    "sensory_area": "V4",
    "workspace_areas": WORKSPACE,
    "attention_control_area": "8l",
    "attention_control_current_pA": 50.0,
    "attention_control_on_ms": 50.0,
    "attention_control_off_ms": 1050.0,
    "task_gain": 1.0,
    "attention_mode": "synchrony",
    "g_sw": 0.95,
    "phase_gate_strength": 1.0,
    "K_rad_s": 10.8,
    "phase_frequency_s_hz": 10.0,
    "phase_frequency_w_hz": 10.3,
    "phase_frequency_overrides_hz": {
        "8l": 40.0,
        "V1": 41.0,
        "V2": 41.0,
        "V4": 41.0,
        **{area: 40.0 for area in WORKSPACE},
    },
    "phase_network_areas": ["8l", "V1", "V2", "V4", *WORKSPACE],
    "phase_gate_areas": ["8l", "V1", "V2", "V4", *WORKSPACE],
    "common_frequency_hz": 40.5,
    "phase_diffusion_rad_sqrt_s": 0.0,
    "phase_offset_rad": 0.0,
    "ignition_threshold_hz": 20.0,
    "ignition_duration_ms": 50.0,
    "phase_window_ms": 50.0,
    "workspace_reentry_current_pA": 40.0,
    "workspace_reentry_phase_gate_enabled": True,
    "workspace_reentry_phase_threshold": 0.65,
}


def main():
    baseline_params = {
        **PARAMS,
        "attention_control_current_pA": 0.0,
        "task_gain": 0.0,
        "workspace_reentry_current_pA": 0.0,
        "workspace_reentry_phase_gate_enabled": False,
    }
    ctc_params = {
        **PARAMS,
        "workspace_reentry_current_pA": 0.0,
        "workspace_reentry_phase_gate_enabled": False,
    }
    runs = {
        "original_model": simulate_native_baseline(seed=SEED, params=baseline_params),
        "ctc_visual_attention": simulate_joint(seed=SEED, params=ctc_params),
        "ctc_plus_sync_gated_reentry": simulate_joint(seed=SEED, params=PARAMS),
    }
    result = runs["ctc_plus_sync_gated_reentry"]
    if not result["ignited"]:
        raise RuntimeError(
            f"Showcase seed {SEED} no longer ignites with the saved settings; "
            "check code/version before presenting."
        )

    time_ms = result["time_ms"]
    stimulus_mask = (time_ms >= PARAMS["stim_on_ms"]) & (time_ms < PARAMS["stim_off_ms"])
    post_stimulus_mask = time_ms >= PARAMS["stim_off_ms"]
    data = {"time_ms": time_ms, "stimulus_V4_pA": result["stimulus"]}
    atoum_pfc_index = 23  # Figure 2 notebook's pfc_area index (9/46d).
    summary_rows = []
    all_area_rates = {}
    all_area_names = None
    for condition, run in runs.items():
        rates_hz = np.asarray(run["model"].get_r(1) / Hz, dtype=float)
        pfc_rate_hz = rates_hz[:, atoum_pfc_index]
        area_names = run["model"].network_params[b"area_list"]
        decoded_area_names = [
            area.decode("utf-8") if isinstance(area, bytes) else str(area)
            for area in area_names
        ]
        if all_area_names is None:
            all_area_names = decoded_area_names
        elif decoded_area_names != all_area_names:
            raise ValueError("Area order differs between showcase conditions")
        all_area_rates[condition] = rates_hz.T
        pfc_area_label = area_names[atoum_pfc_index]
        if isinstance(pfc_area_label, bytes):
            pfc_area_label = pfc_area_label.decode("utf-8")
        data[f"{condition}_workspace_mean_rate_hz"] = run["r_w_hz"]
        data[f"{condition}_pfc_9_46d_rate_hz"] = pfc_rate_hz
        data[f"{condition}_workspace_phase_coherence"] = run["workspace_phase_coherence"]
        data[f"{condition}_reentry_gate"] = run["workspace_reentry_phase_gate"]
        data[f"{condition}_reentry_current_pA"] = run["workspace_reentry_current_pA"]
        for index, area in enumerate(WORKSPACE):
            data[f"{condition}_{area}_rate_hz"] = run["workspace_area_rates_hz"][:, index]
        coherence_values = run["workspace_phase_coherence"]
        def finite_mean(values):
            valid = values[np.isfinite(values)]
            return float(valid.mean()) if valid.size else np.nan

        mean_coherence = finite_mean(coherence_values)
        summary_rows.append({
            "seed": SEED,
            "condition": condition,
            "ignited": bool(run["ignited"]),
            "ignition_onset_ms": run["ignition_onset_ms"],
            "latency_from_stimulus_ms": run["ignition_latency_ms"],
            "atoum_pfc_area_index": atoum_pfc_index,
            "atoum_pfc_area_label": pfc_area_label,
            "atoum_pfc_endpoint_rate_hz": float(pfc_rate_hz[-1]),
            "atoum_style_endpoint_gt20hz": bool(pfc_rate_hz[-1] > 20.0),
            "mean_workspace_coherence": mean_coherence,
            "mean_workspace_coherence_during_stimulus": finite_mean(coherence_values[stimulus_mask]),
            "mean_workspace_coherence_post_stimulus": finite_mean(coherence_values[post_stimulus_mask]),
            "mean_reentry_gate": (
                float(run["workspace_reentry_phase_gate"].mean())
                if run["workspace_reentry_current_pA"].max() > 0 else np.nan
            ),
            "peak_reentry_current_pA": float(run["workspace_reentry_current_pA"].max()),
            "peak_single_workspace_area_rate_hz": float(run["workspace_area_rates_hz"].max()),
        })
    pd.DataFrame(data).to_csv(OUT / "showcase_seed_1_trace.csv", index=False)
    np.savez_compressed(
        OUT / "showcase_seed_1_all_area_rates.npz",
        time_ms=time_ms,
        area_names=np.asarray(all_area_names, dtype=str),
        **all_area_rates,
    )

    summary = pd.DataFrame(summary_rows)
    summary["stimulus_pA"] = PARAMS["stimulus_current_pA"]
    summary["workspace_reentry_max_pA"] = PARAMS["workspace_reentry_current_pA"]
    summary["phase_gate_threshold"] = PARAMS["workspace_reentry_phase_threshold"]
    summary.to_csv(OUT / "showcase_seed_1_summary.csv", index=False)

    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    labels = {
        "original_model": "Original model",
        "ctc_visual_attention": "CTC visual attention",
        "ctc_plus_sync_gated_reentry": "CTC + sync-gated re-entry",
    }
    colors = {"original_model": "tab:blue", "ctc_visual_attention": "tab:orange",
              "ctc_plus_sync_gated_reentry": "tab:green"}
    for condition, run in runs.items():
        axes[0].plot(time_ms, run["r_w_hz"], color=colors[condition], label=labels[condition])
    axes[0].set_title("Workspace mean rate")
    axes[0].axhline(20.0, color="black", linestyle="--", label="Ignition threshold (20 Hz)")
    axes[0].axvspan(50.0, 1050.0, color="grey", alpha=0.18, label="V4 stimulus")
    axes[0].set_ylabel("Rate (Hz)")
    axes[0].legend(fontsize=8)

    for condition, run in runs.items():
        pfc_rate_hz = np.asarray(run["model"].get_r(1)[:, atoum_pfc_index] / Hz, dtype=float)
        axes[1].plot(time_ms, pfc_rate_hz, color=colors[condition], label=labels[condition])
        axes[1].scatter(time_ms[-1], pfc_rate_hz[-1], color=colors[condition], s=20)
    axes[1].axhline(20.0, color="black", linestyle="--", label="Atoum endpoint cutoff (20 Hz)")
    axes[1].set_title("Atoum-style readout: area 9/46d at final time point")
    axes[1].set_ylabel("Rate (Hz)")
    axes[1].legend(fontsize=8)

    axes[2].plot(time_ms, runs["ctc_visual_attention"]["workspace_phase_coherence"],
                 label="CTC visual attention")
    axes[2].plot(time_ms, result["workspace_phase_coherence"],
                 label="CTC + sync-gated re-entry")
    axes[2].set_ylabel("Workspace coherence")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend(fontsize=8)

    axes[3].plot(time_ms, runs["ctc_visual_attention"]["workspace_reentry_current_pA"],
                 color="tab:orange", label="CTC visual attention")
    axes[3].plot(time_ms, result["workspace_reentry_current_pA"],
                 color="tab:green", label="CTC + sync-gated re-entry")
    axes[3].set_ylabel("Re-entry (pA)")
    axes[3].set_xlabel("Time (ms)")
    axes[3].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle("Same-seed comparison: original model → CTC → synchrony-gated re-entry")
    fig.tight_layout()
    fig.savefig(OUT / "showcase_seed_1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    line_conditions = list(runs)
    line_colors = {"original_model": "tab:blue", "ctc_visual_attention": "tab:orange",
                   "ctc_plus_sync_gated_reentry": "tab:green"}
    workspace_set = set(WORKSPACE)
    line_fig, line_axes = plt.subplots(8, 5, figsize=(18, 18), sharex=True)
    line_axes = line_axes.ravel()
    for area_index, (axis, area_name) in enumerate(zip(line_axes, all_area_names)):
        for condition in line_conditions:
            axis.plot(time_ms, all_area_rates[condition][area_index],
                      color=line_colors[condition], linewidth=0.8, label=labels[condition])
        axis.axvspan(PARAMS["stim_on_ms"], PARAMS["stim_off_ms"], color="grey", alpha=0.13)
        axis.set_title(f"{area_name}" + (" (workspace)" if area_name in workspace_set else ""),
                       fontsize=9, color="darkred" if area_name in workspace_set else "black")
        axis.grid(alpha=0.2)
        axis.tick_params(labelsize=7)
        if area_index // 5 == 7:
            axis.set_xlabel("Time (ms)", fontsize=8)
        if area_index % 5 == 0:
            axis.set_ylabel("Rate (Hz)", fontsize=8)
    for axis in line_axes[len(all_area_names):]:
        axis.set_visible(False)
    handles, legend_labels = line_axes[0].get_legend_handles_labels()
    line_fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False,
                    bbox_to_anchor=(0.5, 0.975), fontsize=9)
    line_fig.suptitle("Firing-rate traces for all 40 brain areas", y=0.995)
    line_fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.0, w_pad=0.8)
    line_fig.savefig(OUT / "showcase_seed_1_all_area_lines.png", dpi=180,
                     bbox_inches="tight")
    plt.close(line_fig)
    print(summary.to_string(index=False))
    print(f"Saved showcase outputs under {OUT}")


if __name__ == "__main__":
    main()
