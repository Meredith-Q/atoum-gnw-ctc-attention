"""CTC phase-gating extension for the original population-rate Model."""

from __future__ import annotations

import numpy as np
from brian2 import second

from model_class import Model


class CTCModel(Model):
    """Original AToum model with dynamic phase-gated E-to-E FLN inputs.

    All original firing-rate, local synaptic, anatomical FLN, and inhibitory
    long-range equations are inherited. A Kuramoto-style phase population is
    added, and only long-range excitatory inputs to the two excitatory
    populations are multiplied by a bounded phase gate.
    """

    def __init__(
        self,
        talky=False,
        network_params=None,
        timer=False,
        timer_keys=None,
        *,
        phase_mean_hz=40.0,
        phase_frequency_spread_hz=1.0,
        phase_coupling_rad_s=15.0,
        phase_seed=0,
    ):
        self.phase_mean_hz = float(phase_mean_hz)
        self.phase_frequency_spread_hz = float(phase_frequency_spread_hz)
        self.phase_coupling_rad_s = float(phase_coupling_rad_s)
        self.phase_seed = int(phase_seed)
        self.experiment_attention_mode = "intensity"

        phase_parameters = np.asarray(
            [
                self.phase_mean_hz,
                self.phase_frequency_spread_hz,
                self.phase_coupling_rad_s,
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(phase_parameters)):
            raise ValueError("All phase parameters must be finite")
        if self.phase_mean_hz <= 0:
            raise ValueError("phase_mean_hz must be positive")
        if self.phase_frequency_spread_hz < 0:
            raise ValueError("phase_frequency_spread_hz must be non-negative")
        if self.phase_frequency_spread_hz >= self.phase_mean_hz:
            raise ValueError("phase_frequency_spread_hz must be smaller than phase_mean_hz")
        if self.phase_coupling_rad_s < 0:
            raise ValueError("phase_coupling_rad_s must be non-negative")

        super().__init__(
            talky=talky,
            network_params=network_params,
            timer=timer,
            timer_keys=timer_keys,
        )
        self.experiment_attention_mode = str(
            self.network_params.get("experiment_attention_mode", "intensity")
        )
        if self.experiment_attention_mode not in {"none", "intensity", "synchrony", "both"}:
            raise ValueError("Unknown experiment_attention_mode")
        self._initialize_phase_state()
        self.workspace_phase_coherence = np.zeros(self.n_t, dtype=float)
        self.workspace_reentry_phase_gate = np.ones(self.n_t, dtype=float)
        if self.workspace_indices:
            initial_phases = self.phase_rad[0, self.workspace_indices]
            initial_coherence = float(abs(np.exp(1j * initial_phases).mean()))
            self.workspace_phase_coherence[0] = initial_coherence
            if bool(self.network_params.get("workspace_reentry_phase_gate_enabled", False)):
                threshold = float(self.network_params.get("workspace_reentry_phase_threshold", 0.65))
                if not 0.0 <= threshold < 1.0:
                    raise ValueError("workspace_reentry_phase_threshold must be in [0, 1)")
                self.workspace_reentry_phase_gate[0] = float(
                    np.clip((initial_coherence - threshold) / (1.0 - threshold), 0.0, 1.0)
                )

    def get_workspace_reentry_phase_gate(self, i_t):
        """Gate workspace re-entry by synchrony among the selected workspace phases.

        The gate is zero below the configured coherence threshold and rises
        linearly to one at perfect phase alignment. This is separate from the
        pairwise FLN phase gate used for long-range E-to-E transmission.
        """
        p = self.network_params
        if not self.workspace_indices:
            self.workspace_reentry_phase_gate[i_t] = 1.0
            return 1.0
        phases = self.phase_rad[i_t - 1, self.workspace_indices]
        coherence = float(abs(np.exp(1j * phases).mean()))
        self.workspace_phase_coherence[i_t] = coherence
        if not bool(p.get("workspace_reentry_phase_gate_enabled", False)):
            self.workspace_reentry_phase_gate[i_t] = 1.0
            return 1.0
        threshold = float(p.get("workspace_reentry_phase_threshold", 0.65))
        if not 0.0 <= threshold < 1.0:
            raise ValueError("workspace_reentry_phase_threshold must be in [0, 1)")
        gate = float(np.clip((coherence - threshold) / (1.0 - threshold), 0.0, 1.0))
        self.workspace_reentry_phase_gate[i_t] = gate
        return gate

    def get_attention_task_gain(self, i_t):
        if self.experiment_attention_mode not in {"intensity", "both"}:
            return 0.0
        return float(self.attention_task_trace[i_t])

    def get_phase_task_gain(self, i_t):
        if self.experiment_attention_mode not in {"synchrony", "both"}:
            return 0.0
        return float(self.attention_task_trace[i_t])

    def _initialize_phase_state(self):
        """Create area phases and normalized incoming FLN phase weights."""
        rng = np.random.default_rng(self.phase_seed)
        self.phase_frequency_hz = rng.uniform(
            self.phase_mean_hz - self.phase_frequency_spread_hz,
            self.phase_mean_hz + self.phase_frequency_spread_hz,
            size=self.n_area,
        )
        frequency_overrides = self.network_params.get(
            "phase_frequency_overrides_hz", {}
        )
        area_names = self.network_params.get(b"area_list", [])
        for area, frequency in frequency_overrides.items():
            area = area.encode("utf-8") if isinstance(area, str) else area
            if area not in area_names:
                raise ValueError(f"Unknown phase-frequency area: {area!r}")
            frequency = float(frequency)
            if not np.isfinite(frequency) or frequency <= 0:
                raise ValueError("Per-area phase frequencies must be finite and positive")
            self.phase_frequency_hz[area_names.index(area)] = frequency
        self.phase_rad = np.empty((self.n_t, self.n_area), dtype=float)
        self.phase_rad[0] = rng.uniform(0.0, 2.0 * np.pi, size=self.n_area)

        phase_weights = np.nan_to_num(
            np.asarray(self.fln_m, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
        )
        phase_weights = np.clip(phase_weights, 0.0, None)
        np.fill_diagonal(phase_weights, 0.0)
        row_sums = phase_weights.sum(axis=1, keepdims=True)
        self.phase_weights = np.divide(
            phase_weights,
            row_sums,
            out=np.zeros_like(phase_weights),
            where=row_sums > 0,
        )
        # Optional restriction for a targeted attention experiment. Phase
        # oscillators outside this set free-run, while the selected areas keep
        # the original directed FLN weights and are renormalized within-set.
        phase_network_areas = self.network_params.get("phase_network_areas")
        self.phase_network_indices = None
        if phase_network_areas:
            phase_indices = []
            for area in phase_network_areas:
                area = area.encode("utf-8") if isinstance(area, str) else area
                if area not in area_names:
                    raise ValueError(f"Unknown phase-network area: {area!r}")
                phase_indices.append(area_names.index(area))
            self.phase_network_indices = np.asarray(sorted(set(phase_indices)), dtype=int)
            mask = np.zeros_like(self.phase_weights, dtype=bool)
            mask[np.ix_(self.phase_network_indices, self.phase_network_indices)] = True
            self.phase_weights = np.where(mask, self.phase_weights, 0.0)
            row_sums = self.phase_weights.sum(axis=1, keepdims=True)
            self.phase_weights = np.divide(
                self.phase_weights, row_sums,
                out=np.zeros_like(self.phase_weights), where=row_sums > 0,
            )

        # Each group gates only links whose source and target are both in
        # that group. Separate groups prevent accidental gating between them.
        phase_gate_groups = self.network_params.get("phase_gate_groups", [])
        self.phase_gate_group_indices = []
        for group in phase_gate_groups:
            gate_indices = []
            for area in group:
                area = area.encode("utf-8") if isinstance(area, str) else area
                if area not in area_names:
                    raise ValueError(f"Unknown phase-gate area: {area!r}")
                gate_indices.append(area_names.index(area))
            self.phase_gate_group_indices.append(
                np.asarray(sorted(set(gate_indices)), dtype=int)
            )

        configured_depths = self.network_params.get(
            "phase_gate_group_depths", [0.0] * len(self.phase_gate_group_indices)
        )
        if len(configured_depths) != len(self.phase_gate_group_indices):
            raise ValueError(
                "phase_gate_group_depths must have one value for each phase_gate_groups entry"
            )
        self.phase_gate_group_depths = [float(value) for value in configured_depths]
        if any(not np.isfinite(value) or not 0.0 <= value <= 1.0
               for value in self.phase_gate_group_depths):
            raise ValueError("Each phase gate group depth must be finite and in [0, 1]")
        configured_sync_thresholds = self.network_params.get(
            "phase_gate_group_sync_thresholds",
            [0.65] * len(self.phase_gate_group_indices),
        )
        if len(configured_sync_thresholds) != len(self.phase_gate_group_indices):
            raise ValueError(
                "phase_gate_group_sync_thresholds must have one value for each phase_gate_groups entry"
            )
        self.phase_gate_group_sync_thresholds = [
            float(value) for value in configured_sync_thresholds
        ]
        if any(not np.isfinite(value) or not 0.0 <= value < 1.0
               for value in self.phase_gate_group_sync_thresholds):
            raise ValueError(
                "Each phase-gate synchrony threshold must be finite and in [0, 1)"
            )
        self.phase_gate_history = np.ones(
            (self.n_t, self.n_area, self.n_area), dtype=np.float32
        )
        self.phase_gate_group_coherence = np.zeros(
            (self.n_t, len(self.phase_gate_group_indices)), dtype=float
        )
        self.phase_gate_sync_envelope = np.zeros_like(
            self.phase_gate_group_coherence
        )
        for group_idx, (indices, threshold) in enumerate(zip(
                self.phase_gate_group_indices,
                self.phase_gate_group_sync_thresholds)):
            initial_coherence = float(
                abs(np.exp(1j * self.phase_rad[0, indices]).mean())
            )
            self.phase_gate_group_coherence[0, group_idx] = initial_coherence
            self.phase_gate_sync_envelope[0, group_idx] = np.clip(
                (initial_coherence - threshold) / (1.0 - threshold), 0.0, 1.0
            )

    def get_longrange_gate_matrix(self, i_t):
        """Advance area phases and return target-by-source E-to-E gates."""
        dt_seconds = float(self.network_params["dt"] / second)
        previous = self.phase_rad[i_t - 1]
        phase_difference = previous[None, :] - previous[:, None]
        network_phase_drive = np.sum(
            self.phase_weights * np.sin(phase_difference), axis=1
        )
        if self.phase_network_indices is not None:
            selected = np.zeros(self.n_area, dtype=bool)
            selected[self.phase_network_indices] = True
            network_phase_drive = np.where(selected, network_phase_drive, 0.0)
        coupling = self.phase_coupling_rad_s * (1.0 + self.get_phase_task_gain(i_t))
        deterministic_increment = (
            2.0 * np.pi * self.phase_frequency_hz
            + coupling * network_phase_drive
        ) * dt_seconds
        self.phase_rad[i_t] = np.mod(
            previous + deterministic_increment,
            2.0 * np.pi,
        )

        phase_difference = (
            self.phase_rad[i_t][None, :] - self.phase_rad[i_t][:, None]
        )
        phase_alignment = np.cos(phase_difference)
        if self.phase_gate_group_indices:
            # Global group synchrony scales the pairwise phase gate. Below the
            # configured coherence threshold, CTC modulation is off; above it,
            # pairwise phase alignment can modulate existing FLN links.
            gate = np.ones_like(phase_alignment)
            for group_idx, (group_indices, group_depth, threshold) in enumerate(zip(
                    self.phase_gate_group_indices,
                    self.phase_gate_group_depths,
                    self.phase_gate_group_sync_thresholds)):
                coherence = float(
                    abs(np.exp(1j * self.phase_rad[i_t, group_indices]).mean())
                )
                sync_envelope = float(np.clip(
                    (coherence - threshold) / (1.0 - threshold), 0.0, 1.0
                ))
                self.phase_gate_group_coherence[i_t, group_idx] = coherence
                self.phase_gate_sync_envelope[i_t, group_idx] = sync_envelope
                group_gain = (
                    1.0
                    + group_depth * sync_envelope * phase_alignment
                )
                gate[np.ix_(group_indices, group_indices)] = group_gain[
                    np.ix_(group_indices, group_indices)
                ]
        else:
            gate = np.ones_like(phase_alignment)
        self.phase_gate_history[i_t] = gate
        return gate

    def get_phase(self):
        """Return area phase traces in radians, shape (time, area)."""
        return self.phase_rad

    def get_phase_gate(self):
        """Return phase-gate traces, shape (time, target, source)."""
        return self.phase_gate_history

    def get_phase_gate_group_coherence(self):
        """Return instantaneous synchrony R(t), shape (time, gate group)."""
        return self.phase_gate_group_coherence

    def get_phase_gate_sync_envelope(self):
        """Return normalized synchrony envelopes that scale phase gates."""
        return self.phase_gate_sync_envelope
