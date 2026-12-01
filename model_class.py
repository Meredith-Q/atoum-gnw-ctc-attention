
###################################################################
###################################################################
## 
## 
## Large Scale Model of a Maccaque Cortex
## 
## 
## 
## 


###################################################################
###################################################################
## IMPORT SECTION 
## 
## 

from tqdm.notebook import tqdm
import numpy as np
import brian2 as br
from IPython.display import Math, Latex
from sympy import latex
from timer import Timer

pA = br.pA
nA = br.nA
Hz = br.Hz
second = br.second
ms = br.ms

import plotly as plty
import plotly.figure_factory as ff
import plotly.graph_objects as go
import plotly.express as px


notebook_relative_location = "../"


###################################################################
###################################################################
## CLASS
## 


class Model:

    n_area: int
    hier_vals: np.ndarray
    fln_m: np.ndarray
    fb: np.ndarray
    t_plot: np.ndarray
    n_t: int
    xi_1: np.ndarray
    xi_2: np.ndarray
    xi_i: np.ndarray
    i_ext: np.ndarray
    time_idx: np.ndarray
    area_idx: np.ndarray
    s_1n: np.ndarray
    s_2n: np.ndarray
    s_1a: np.ndarray
    s_2a: np.ndarray
    s_i: np.ndarray
    i_1: np.ndarray
    i_2: np.ndarray
    i_i: np.ndarray
    r_1: np.ndarray
    r_2: np.ndarray
    r_i: np.ndarray
    noise_1: np.ndarray
    noise_2: np.ndarray
    noise_i: np.ndarray
    lr_spinecount: np.ndarray
    w_e_n: np.ndarray
    w_e_a: np.ndarray
    w_i_n: np.ndarray
    w_i_a: np.ndarray
    j_ns: np.ndarray
    j_nc: np.ndarray
    j_as: np.ndarray
    j_ac: np.ndarray
    r_1_: np.ndarray
    r_2_: np.ndarray
    r_i_: np.ndarray

    def __init__(self,
                talky=False, network_params=None,timer=False,timer_keys=None):
        if network_params is None:
            network_params = {}
        self.network_params = network_params
        self.area_act = network_params['active_area']
        self.talky = talky
        self.timer = timer
        self.timer_keys = timer_keys

        self.initiate()


    #############################################################################################
    #############################################################################################
    ## INITIATE MODEL
    ##

    def initiate(self):
        self.load_anatomical_data()
        self.normalize_fln()
        self.set_time()
        self.set_noise()
        self.set_stimulus()
        self.set_attention_dynamics()
        self.set_containers()
        self.set_initial_state()
        self.compute_couplings()
        self.initiate_timer()

    def load_anatomical_data(self):
        ###################################################################################
        ## Load anatomical data.
        ## Adding the anatomical data to self.network_params
        ## Creating self.hier_vals : 1D numpy array 
        ## Creating self.n_area : int

        ## Extracting area number
        self.n_area = self.network_params['area_number']

        ## Loading anatomical data
        if "connectivity_file" in self.network_params.keys():
            f_name = self.network_params["connectivity_file"]

        try:
            with open('data/'+f_name, 'rb') as f_:
                anat_data = np.load(f_, encoding='bytes', allow_pickle=True)
        except FileNotFoundError:
            with open(notebook_relative_location+'data/'+f_name, 'rb') as f_:
                anat_data = np.load(f_, encoding='bytes', allow_pickle=True)


        self.network_params.update(anat_data)
        
        ## Loading hierarchy
        if "hierarchy" in self.network_params.keys():
            self.hier_vals = self.network_params['hierarchy']
        else:
            f_name = self.network_params['spine_count_file']

            try:
                with open('data/'+f_name, 'rb') as f_:
                    self.hier_vals = np.load(f_)
            except FileNotFoundError:
                with open(notebook_relative_location+'data/'+f_name, 'rb') as f_:
                    self.hier_vals = np.load(f_)

        self.hier_vals = self.hier_vals/np.max(self.hier_vals) # Normalizing hierarchy

    def normalize_fln(self):
        ###################################################################################
        ## Compress the range of the FLNs, and then renormalize so FLNs into
        ## each area sum to 1.
        ## Creating self.fln_m : 2D numpy array

        p = self.network_params

        ## Fln[i,j] : connection from area j to area i
        fln_m = p['fln_a'] * p[b'fln'] ** p['fln_b']  ## Equation (11) 
        if len(fln_m.shape) == 2:  # If not, fln_m is a number and the network has only one area
            fln_m = np.nan_to_num((fln_m.T/np.nansum(fln_m, 1)).T)  # Normalization needed after custom scaling of fln

        ## Creating class vars
        if len(fln_m.shape) == 2:
            self.fln_m = fln_m[:self.n_area,:self.n_area]
            self.sln = p[b'sln'][:self.n_area,:self.n_area]
            self.fb = (1-p[b'sln'])[:self.n_area,:self.n_area]
        else:
            self.fln_m = fln_m
            self.sln = p[b'sln']
            self.fb = (1-p[b'sln'])

    def set_time(self):
        ###################################################################################
        ## Define time.
        ## Creating self.t_plot : 1D numpy array
        ## Creating self.n_t : int

        p = self.network_params
        self.t_plot = np.linspace(0, p['run_t'], int(p['run_t'] / p['dt']) + 1)
        self.n_t = len(self.t_plot)

    def set_noise(self):
        ###################################################################################
        ## Define noise.
        ## Creating self.xi_1 : 1D numpy array
        ## Creating self.xi_2 : 1D numpy array
        ## Creating self.xi_i : 1D numpy array 

        self.xi_1 = np.random.randn(self.n_t, self.n_area)
        self.xi_2 = np.random.randn(self.n_t, self.n_area)
        self.xi_i = np.random.randn(self.n_t, self.n_area)

    def get_attention_gain(self):
        """Return the dimensionless attentional gain over time."""
        return self.attention_gain

    def get_attention_ignition(self):
        """Return the smooth workspace ignition fraction over time (0 to 1)."""
        return self.attention_ignition

    def set_initial_state(self):
        ###################################################################################
        ## Define initial state.
        ## All values have been computed experimentally to match the steady state of the network
        
        p = self.network_params

        s_1n_init = p["s_1n_init"]
        s_2n_init = p["s_2n_init"]
        s_1a_init = p["s_1a_init"]
        s_2a_init = p["s_2a_init"]
        s_i_init = p["s_i_init"]
        i_1_init = 0 * pA
        i_2_init = 0 * pA
        i_i_init = 0 * pA
        r_1_init = p["r_init"]
        r_2_init = p["r_init"]
        r_i_init = p["ri_init"]

        self.s_1n[0, :] = s_1n_init
        self.s_1n = np.tile(self.network_params['s_1n_init'],self.n_t).reshape((self.n_t,self.n_area)) 
        self.s_2n[0, :] = s_2n_init
        self.s_2n = np.tile(self.network_params['s_2n_init'],self.n_t).reshape((self.n_t,self.n_area)) 
        self.s_1a[0, :] = s_1a_init
        self.s_1a = np.tile(self.network_params['s_1a_init'],self.n_t).reshape((self.n_t,self.n_area)) 
        self.s_2a[0, :] = s_2a_init
        self.s_2a = np.tile(self.network_params['s_2a_init'],self.n_t).reshape((self.n_t,self.n_area)) 
        self.s_i[0, :] = s_i_init
        self.i_1[0, :] = i_1_init
        self.i_2[0, :] = i_2_init
        self.i_i[0, :] = i_i_init
        self.r_1[0, :] = r_1_init
        self.r_2[0, :] = r_2_init
        self.r_i[0, :] = r_i_init

    def set_stimulus(self):
        ###################################################################################
        ## Define the stimulus.

        p = self.network_params
        self.i_ext = np.zeros((self.n_t, self.n_area)) * pA
        self.time_idx = (self.t_plot > p['stim_on']) & (self.t_plot <= p['stim_off'])


        self.sensory_indices = []
        for area in self.area_act:
            self.area_idx = p[b'area_list'].index(area)
            self.sensory_indices.append(self.area_idx)
            self.i_ext[self.time_idx, self.area_idx] = p['i_ext']

        self.vigilance = self.i_ext*0
        if "vigilance" in p.keys():
            self.vigilance += p["vigilance"]

        if "vigilance_value" in p.keys():
            vigilance = self.compute_vigilance(p['vigilance_value'])
            self.vigilance += vigilance

    def set_attention_dynamics(self):
        """Prepare task-driven gain and resolve workspace/sensory populations."""
        p = self.network_params
        self.attention_baseline_gain = float(p.get('attention_baseline_gain', 1.0))
        self.attention_task_amplitude = float(p.get('attention_task_gain', 0.0))
        self.attention_reentry_gain = float(p.get('attention_reentry_gain', 0.0))
        self.attention_reentry_current = p.get('attention_reentry_current', 0 * pA)
        # Optional top-down cue current delivered to a selected frontal area.
        # A zero default preserves the original AToum equations.
        self.attention_control_current = p.get('attention_control_current', 0 * pA)
        self.attention_control_area_index = None
        # Optional GNW maintenance extension: workspace activity feeds back
        # onto excitatory populations in the workspace itself. Defaults to 0,
        # leaving the original AToum equations unchanged.
        self.workspace_reentry_current = p.get('workspace_reentry_current', 0 * pA)
        self.attention_sensory_floor = p.get('attention_sensory_floor_hz', 5 * Hz)
        self.attention_ignition_threshold = p.get('attention_ignition_threshold_hz', 20 * Hz)
        self.attention_ignition_slope = p.get('attention_ignition_slope_hz', 2 * Hz)

        if self.attention_task_amplitude < 0 or self.attention_reentry_gain < 0:
            raise ValueError("Attention task and re-entry gains must be non-negative")
        if self.attention_ignition_slope <= 0 * Hz:
            raise ValueError("attention_ignition_slope_hz must be positive")

        area_names = p[b'area_list']
        control_area = p.get('attention_control_area')
        if self.attention_control_current < 0 * pA:
            raise ValueError("attention_control_current must be non-negative")
        if self.attention_control_current > 0 * pA:
            if control_area is None:
                raise ValueError("Set attention_control_area when attention_control_current is positive")
            if isinstance(control_area, str):
                control_area = control_area.encode('utf-8')
            if control_area not in area_names:
                raise ValueError(f"Unknown attention-control area: {control_area!r}")
            self.attention_control_area_index = area_names.index(control_area)
        workspace_areas = p.get('workspace_areas', [])
        self.workspace_indices = [area_names.index(area) for area in workspace_areas]
        if (self.attention_reentry_gain > 0 or
                self.attention_reentry_current > 0 * pA or
                self.workspace_reentry_current > 0 * pA) and not self.workspace_indices:
            raise ValueError(
                "Set network_params['workspace_areas'] to enable ignition feedback"
            )

        task_on = p.get('attention_task_on', p['stim_on'])
        task_off = p.get('attention_task_off', p['stim_off'])
        self.attention_control_on = p.get('attention_control_on', task_on)
        self.attention_control_off = p.get('attention_control_off', task_off)
        task_tau = p.get('attention_task_tau', 50 * ms)
        if task_tau <= 0 * ms:
            raise ValueError("attention_task_tau must be positive")
        self.attention_task_trace = np.zeros(self.n_t, dtype=float)
        task_active = (self.t_plot >= task_on) & (self.t_plot <= task_off)
        task_decay = self.t_plot > task_off
        self.attention_task_trace[task_active] = self.attention_task_amplitude
        self.attention_task_trace[task_decay] = (
            self.attention_task_amplitude
            * np.exp(-(self.t_plot[task_decay] - task_off) / task_tau)
        )
        self.stimulus_seen = False

    def set_containers(self):
        ###################################################################################
        ## Define containers.

        self.s_1n = np.zeros((self.n_t, self.n_area))
        self.s_2n = np.zeros((self.n_t, self.n_area))
        self.s_1a = np.zeros((self.n_t, self.n_area))
        self.s_2a = np.zeros((self.n_t, self.n_area))
        self.s_i = np.zeros((self.n_t, self.n_area))
        self.i_1 = np.zeros((self.n_t, self.n_area)) * pA
        self.i_2 = np.zeros((self.n_t, self.n_area)) * pA
        self.i_i = np.zeros((self.n_t, self.n_area)) * pA
        self.i_loc_1 = np.zeros((self.n_t, self.n_area)) * pA
        self.i_loc_2 = np.zeros((self.n_t, self.n_area)) * pA
        self.i_loc_i = np.zeros((self.n_t, self.n_area)) * pA
        self.i_lr_1 = np.zeros((self.n_t, self.n_area)) * pA
        self.i_lr_2 = np.zeros((self.n_t, self.n_area)) * pA
        self.i_lr_i = np.zeros((self.n_t, self.n_area)) * pA
        self.r_1 = np.zeros((self.n_t, self.n_area)) * Hz
        self.r_2 = np.zeros((self.n_t, self.n_area)) * Hz
        self.r_i = np.zeros((self.n_t, self.n_area)) * Hz
        self.attention_gain = np.full(
            self.n_t, self.attention_baseline_gain, dtype=float
        )
        self.attention_ignition = np.zeros(self.n_t, dtype=float)
        self.i_reentry = np.zeros((self.n_t, self.n_area)) * pA
        self.i_workspace_reentry = np.zeros((self.n_t, self.n_area)) * pA
        self.i_attention_control = np.zeros((self.n_t, self.n_area)) * pA
        self.noise_1 = np.zeros((self.n_t, self.n_area)) * pA 
        self.noise_2 = np.zeros((self.n_t, self.n_area)) * pA
        self.noise_i = np.zeros((self.n_t, self.n_area)) * pA

    def compute_couplings(self):
        ###################################################################################
        ## Precompute additional variables.

        self.compute_local_couplings()

        self.compute_lr_couplings()


    def compute_local_couplings(self):

        p = self.network_params

        self.z = p['z_min'] + self.hier_vals*(1-p['z_min'])
        self.zI = p['zI_min'] + self.hier_vals*(1-p['zI_min'])

        z = self.z
        zI = self.zI
        kappa = p['kappa_loc']
        gN = p['gN']
        gA = p['gA']
        Gs = p['g_s']
        Gc = p['g_c']
        G0 = p['g_0']
        Gei = p['j_gei']
        Gie = p['g_ie'] 

        zeta = self.zeta = self.compute_zeta(p['tau_g'],p['gamma_g'],p['c_1'],p['g_i'],p['j_gii']) 
        
        self.j_ns = z * kappa * gN * Gs # Equation (7) 
        self.j_as = z * (1-kappa) * gA * Gs # Equation (8)
        self.j_nc = 0*pA
        self.j_ac = 0*pA



        self.j_nie = zI * Gie * gN # Equation (10)
        self.j_aie = 0*pA


    def compute_lr_couplings(self):

        p = self.network_params
        fln = self.fln_m
        sln = self.sln
        k_ff = p['nu_ff_n']
        k_fb = p['nu_fb_n']
        nu_ff = p['nu_ff_e']
        nu_fb = p['nu_fb_e']
        G = p['G']
        Gi = p['Gi']
        gN = p['gN']
        gA = p['gA']
        z = self.z
        zI = self.zI

        self.w_e_n_int = w_e_n_int = fln * ( sln * k_ff * nu_ff + (1-sln) * k_fb * nu_fb )
        w_e_a_int = fln * ( sln * (1-k_ff) * nu_ff + (1-sln) * (1-k_fb) * nu_fb ) 
        w_i_n_int = fln * ( sln * k_ff * (1-nu_ff) + (1-sln) * k_fb * (1-nu_fb) )
        w_i_a_int = fln * ( sln * (1-k_ff) * (1-nu_ff) + (1-sln) * (1-k_fb) * (1-nu_fb) ) 

        
        self.w_e_n = G * gN * ( z * w_e_n_int.T).T # Equation (16)
        self.w_e_a = G * gA * ( z * w_e_a_int.T).T # Equation (18)
        self.w_i_n = Gi * gN *( zI * w_i_n_int.T).T # Equation (19)
        self.w_i_a = Gi * gA *( zI * w_i_a_int.T).T # Equation (20)


    def initiate_timer(self):
        if self.timer:
            self.timer_object = Timer(self.timer_keys,self.n_t)
            

    #############################################################################################
    #############################################################################################
    ## RUN MODEL
    ##
    def _excitatory_f_i_curve(self,
            i: np.array,
            i_t: float):
            p = self.network_params
            return self.f(i[i_t, :], p['a_e'], p['b_e'], p['d_e'])

    def _inhibitory_f_i_curve(self,
            i: np.array,
            i_t: float):
            p = self.network_params
            return self.f_i(i[i_t, :], p['g_i'], p['c_1'], p['c_0'], p['r_0'])

    def get_longrange_gate_matrix(self, i_t):
        """Optional target-by-source gate for long-range E-to-E inputs.

        The original model returns ``None`` so its long-range currents are
        calculated exactly as before. Extensions can override this hook and
        return a non-negative matrix with shape ``(n_area, n_area)``.
        """
        return None

    def get_workspace_reentry_phase_gate(self, i_t):
        """Optional scalar gate applied only to workspace re-entry current."""
        return 1.0

    def get_attention_task_gain(self, i_t):
        """Return the task-related multiplicative gain applied to sensory input."""
        return float(self.attention_task_trace[i_t])



    def run(self):
        p = self.network_params
        fixed_vars = p['fixed_vars']
        s_1n,s_2n,s_1a,s_2a,s_i = self.s_1n,self.s_2n,self.s_1a,self.s_2a,self.s_i
        r_1,r_2,r_i = self.r_1,self.r_2,self.r_i

        tau_n,gamma_n,tau_a,gamma_a,tau_g,gamma_g,tau_r,dt = p['tau_n'],p['gamma_n'],p['tau_a'],p['gamma_a'],p['tau_g'],p['gamma_g'],p['tau_r'],p['dt']

        noise_1, noise_2, noise_i = self.noise_1,self.noise_2,self.noise_i

        sigma_e,sigma_i = p['sigma_e'],p['sigma_i']

        xi_1,xi_2,xi_i = self.xi_1, self.xi_2, self.xi_i

        j_ns,j_as,j_nc,j_ac =  self.j_ns,self.j_as,self.j_nc,self.j_ac

        j_gei,j_gii = p['j_gei'],p['j_gii']

        j_nie,j_aie = self.j_nie,self.j_aie


        w_e_n,w_e_a,w_i_n,w_i_a = self.w_e_n,self.w_e_a,self.w_i_n,self.w_i_a

        custom_range = range(1, self.n_t)
        if self.talky:
            custom_range = tqdm(custom_range)

        for i_t in custom_range:
            if (self.attention_control_area_index is not None
                    and self.attention_control_on <= self.t_plot[i_t] <= self.attention_control_off):
                self.i_attention_control[i_t, self.attention_control_area_index] = (
                    self.attention_control_current
                )

            # Update the smooth ignition signal from the previous time step to
            # avoid an algebraic loop in this explicit Euler model.
            if self.workspace_indices:
                workspace_rate_hz = float(
                    np.mean(r_1[i_t - 1, self.workspace_indices]) / Hz
                )
                threshold_hz = float(self.attention_ignition_threshold / Hz)
                slope_hz = float(self.attention_ignition_slope / Hz)
                logistic_input = np.clip(
                    (workspace_rate_hz - threshold_hz) / slope_hz, -60, 60
                )
                ignition_fraction = 1.0 / (1.0 + np.exp(-logistic_input))
            else:
                ignition_fraction = 0.0
            self.attention_ignition[i_t] = ignition_fraction
            self.attention_gain[i_t] = (
                self.attention_baseline_gain
                + self.get_attention_task_gain(i_t)
                + self.attention_reentry_gain * ignition_fraction
            )

            workspace_reentry_phase_gate = self.get_workspace_reentry_phase_gate(i_t)
            if self.workspace_reentry_current > 0 * pA:
                self.i_workspace_reentry[i_t, self.workspace_indices] = (
                    self.workspace_reentry_current * ignition_fraction
                    * workspace_reentry_phase_gate
                )

            # Re-entry is enabled only after a sensory stimulus has occurred
            # and the target sensory population remains active.
            if np.any(self.i_ext[i_t, self.sensory_indices] > 0 * pA):
                self.stimulus_seen = True
            if self.stimulus_seen and self.attention_reentry_current > 0 * pA:
                for sensory_idx in self.sensory_indices:
                    if r_1[i_t - 1, sensory_idx] >= self.attention_sensory_floor:
                        self.i_reentry[i_t, sensory_idx] = (
                            self.attention_reentry_current * ignition_fraction
                        )

            if self.timer:
                self.timer_object.initiate('s')

            ## Update sn
            d_s1n = dt * (-s_1n[i_t - 1, :] / tau_n + gamma_n * (1 - s_1n[i_t - 1, : ]) * r_1[i_t - 1, :]) # Equation (3)
            s_1n[i_t, :] = s_1n[i_t - 1, :] + d_s1n

            d_s2n = dt * (-s_2n[i_t - 1, :] / tau_n + gamma_n * (1 - s_2n[i_t - 1, : ]) * r_2[i_t - 1, :]) # Equation (3)
            s_2n[i_t, :] = s_2n[i_t - 1, :] + d_s2n


            ## Update sa
            d_s1a = dt * (-s_1a[i_t - 1, :] / tau_a + gamma_a * (1 - s_1a[i_t - 1, : ]) * r_1[i_t - 1, :]) # Equation (4)
            s_1a[i_t, :] = s_1a[i_t - 1, :] + d_s1a

            d_s2a = dt * (-s_2a[i_t - 1, :] / tau_a + gamma_a * (1 - s_2a[i_t - 1, : ]) * r_2[i_t - 1, :]) # Equation (4)
            s_2a[i_t, :] = s_2a[i_t - 1, :] + d_s2a

            ## Update si
            d_si = dt * (-s_i[i_t - 1, : ] / tau_g + gamma_g * r_i[i_t - 1, :]) # Equation (5) (Mismatch)
            s_i[i_t, :] = s_i[i_t - 1, :] + d_si


            if self.timer:
                self.timer_object.add_time('s',i_t)


            if self.timer:
                self.timer_object.initiate('noise')
 
            ## Update noise
            d_noise1 = dt * (-noise_1[i_t - 1, :] / tau_a + xi_1[i_t, :] * sigma_e / np.sqrt(dt * tau_a) ) # Equation (14) (Mismatch)
            noise_1[i_t, :] = noise_1[i_t - 1, : ] + d_noise1

            d_noise2 = dt * (-noise_2[i_t - 1, :] / tau_a + xi_2[i_t, :] * sigma_e / np.sqrt(dt * tau_a) ) # Equation (14) (Mismatch)
            noise_2[i_t, :] = noise_2[i_t - 1, : ] + d_noise2

            d_noisei = dt * (-noise_i[i_t - 1, :] / tau_a + xi_i[i_t, :] * sigma_i / np.sqrt(dt * tau_a) ) # Equation (14) (Mismatch)
            noise_i[i_t, :] = noise_i[i_t - 1, : ] + d_noisei

            if self.timer:
                self.timer_object.add_time('noise',i_t)

            if self.timer:
                self.timer_object.initiate('local_current')


            ## Update local currents
            self.i_loc_1[i_t, :] = (j_ns * s_1n[i_t, :] + j_nc * s_2n[i_t, :] + # Equation (7)
                    j_as * s_1a[i_t, :] + j_ac * s_2a[i_t, :] + # Equation (8)
                    j_gei * s_i[i_t, : ]) # Equation (9)

            self.i_loc_2[i_t, :] = (j_ns * s_2n[i_t, :] + j_nc * s_1n[i_t, :] + # Equation (7)
                    j_as * s_2a[i_t, :] + j_ac * s_1a[i_t, :] + # Equation (8)
                    j_gei * s_i[i_t, : ]) # Equation (9)

            self.i_loc_i[i_t, :] = (j_nie * s_1n[i_t, :] + j_nie * s_2n[i_t, :] + # Equation (7)
                    j_aie * s_1a[i_t, :] + j_aie * s_2a[i_t, :] + # Equation (8)
                    j_gii * s_i[i_t, : ]) # Equation (9)


            if self.timer:
                self.timer_object.add_time('local_current',i_t)

            if self.timer:
                self.timer_object.initiate('lr_current')

            ## Update longrange currents
            longrange_gate = self.get_longrange_gate_matrix(i_t)
            if longrange_gate is None:
                # Preserve the original ungated model path and its arithmetic.
                self.i_lr_1[i_t, :] = np.clip(
                    np.dot(s_1n[i_t, :], w_e_n.T) + np.dot(s_1a[i_t, :], w_e_a.T),
                    0*pA, 300*pA,
                )
                self.i_lr_2[i_t, :] = np.clip(
                    np.dot(s_2n[i_t, :], w_e_n.T) + np.dot(s_2a[i_t, :], w_e_a.T),
                    0*pA, 300*pA,
                )
            else:
                longrange_gate = np.asarray(longrange_gate, dtype=float)
                expected_shape = (self.n_area, self.n_area)
                if longrange_gate.shape != expected_shape:
                    raise ValueError(
                        "Long-range gate must have target-by-source shape "
                        f"{expected_shape}; got {longrange_gate.shape}"
                    )
                if not np.all(np.isfinite(longrange_gate)) or np.any(longrange_gate < 0):
                    raise ValueError("Long-range gate must be finite and non-negative")
                gated_w_e_n = w_e_n * longrange_gate
                gated_w_e_a = w_e_a * longrange_gate
                self.i_lr_1[i_t, :] = np.clip(
                    np.dot(s_1n[i_t, :], gated_w_e_n.T)
                    + np.dot(s_1a[i_t, :], gated_w_e_a.T),
                    0*pA, 300*pA,
                )
                self.i_lr_2[i_t, :] = np.clip(
                    np.dot(s_2n[i_t, :], gated_w_e_n.T)
                    + np.dot(s_2a[i_t, :], gated_w_e_a.T),
                    0*pA, 300*pA,
                )
            self.i_lr_i[i_t, :] = np.clip(
                np.dot(s_1n[i_t, :] + s_2n[i_t, :], w_i_n.T)
                + np.dot(s_1a[i_t, :] + s_2a[i_t, :], w_i_a.T),
                0*pA, 300*pA,
            )


            if self.timer:
                self.timer_object.add_time('lr_current',i_t)

            if self.timer:
                self.timer_object.initiate('current')

            # Update full currents
            self.i_1[i_t, :] = (
                self.i_loc_1[i_t, :] + self.i_lr_1[i_t, :] + p['i_bg_e']
                + self.noise_1[i_t, :] + self.vigilance[i_t, :]
                + self.i_ext[i_t, :] * self.attention_gain[i_t]
                + self.i_reentry[i_t, :]
                + self.i_workspace_reentry[i_t, :]
                + self.i_attention_control[i_t, :]
            )
            self.i_2[i_t, :] = (self.i_loc_2[i_t, :] + self.i_lr_2[i_t, :] + p['i_bg_e']
                                + self.noise_2[i_t, :] + self.vigilance[i_t, :]
                                + self.i_workspace_reentry[i_t, :]
                                + self.i_attention_control[i_t, :])
            self.i_i[i_t, :] = self.i_loc_i[i_t, :] + self.i_lr_i[i_t, :] + p['i_bg_i'] + self.noise_i[i_t, :] 

            if self.timer:
                self.timer_object.add_time('current',i_t)

            if self.timer:
                self.timer_object.initiate('fr')

        
            ## Update firing rates
            r1_ = self._excitatory_f_i_curve(self.i_1,i_t)
            dr1 = dt * (-r_1[i_t - 1, :] / tau_r + r1_ / tau_r)
            r_1[i_t, :] = r_1[i_t - 1, :] + dr1

            r2_ = self._excitatory_f_i_curve(self.i_2,i_t)
            dr2 = dt * (-r_2[i_t - 1, :] / tau_r + r2_ / tau_r)
            r_2[i_t, :] = r_2[i_t - 1, :] + dr2

            ri_ = self._inhibitory_f_i_curve(self.i_i,i_t)
            dri = dt * (-r_i[i_t - 1, :] / tau_r + ri_ / tau_r)
            r_i[i_t, :] = r_i[i_t - 1, :] + dri




    #############################################################################################
    #############################################################################################
    ## COMPUTATIONS FUNCTIONS
    ##

    def compute_inhibitory_hierarchy(self):


        p = self.network_params

        self.zeta_2 = (2 * p['c_1'] * p['j_gei'] * p['tau_g'] * p['gamma_g'] /
                  (p['c_1'] * p['j_gii'] * p['tau_g'] * p['gamma_g'] - p['g_i']))


        self.j_nie_grad = 1 / (2 * p['j_gei'] * self.zeta) * (211.2*pA - (210+self.hier_vals*(440-210))*pA -
                                                 10.7*pA)/ self.zeta_2

        self.j_nie_grad /= self.j_nie_grad.max()


    #############################################################################################
    #############################################################################################
    ## STATIC FUNCTIONS 
    ##

    @staticmethod
    def f(i, a=.27*Hz/pA, b=108*Hz, d=.308*second):
        return (a * i - b) / (1 - np.exp(-d * (a * i - b))) ## Equation (19)

    @staticmethod
    def f_i(i, g_i=4., c_1=.615*Hz/pA, c_0=177*Hz, r_0=5.5*Hz):
        rate = 1 / g_i * (c_1 * i - c_0) + r_0 ## Equation (20)
        return rate * (rate > 0)

    @staticmethod
    def compute_zeta(tau_g,gamma_1,c_1,g_I,JII):
        return (tau_g*gamma_1*c_1)/(g_I+np.abs(JII)*tau_g*gamma_1*c_1)


    @staticmethod
    def compute_beta(tau_g,gamma_1,c_1,g_I,JII,ibgi,c0,r0):
        return (tau_g*gamma_1)*(c_1*ibgi+g_I*r0-c0)/(g_I-np.abs(JII)*tau_g*gamma_1*c_1)

    #############################################################################################
    #############################################################################################
    ## GETTING FUNCTIONS 
    ##

    def get_r(self, i=1):
        if i == 1:
            return self.r_1
        else:
            return self.r_2

    def get_ri(self):
        return self.r_i

    def get_sn(self, i=1):
        if i == 1:
            return self.s_1n
        else:
            return self.s_2n

    def get_sa(self, i=1):
        if i == 1:
            return self.s_1a
        else:
            return self.s_2a

    def get_si(self):
        return self.s_i

    def get_i(self, i=1):
        if i == 1:
            return self.i_1
        elif i == 2:
            return self.i_2
        elif i == 'i':
            return self.network_params['j_gei']*self.s_i
        else:
            return self.i_ext

    def get_spec_i(self, exc=True, nmda=True, i=1):
        p = self.network_params
        if exc and nmda and i == 1:
            return np.dot(self.s_1n, self.w_e_n.T)
        elif exc and (not nmda) and i == 1:
            return np.dot(self.s_1a, self.w_e_a.T)
        elif exc and nmda and i == 0:
            return np.dot(self.s_2n, self.w_e_n.T)
        elif exc and (not nmda) and i == 0:
            return np.dot(self.s_2a, self.w_e_a.T)
        elif (not exc) and nmda:
            return np.dot(self.s_1n + self.s_2n, self.w_i_n.T)
        elif (not exc) and (not nmda):
            return np.dot(self.s_1a + self.s_2a, self.w_i_a.T)

    def get_local_i(self, rec=True, nmda=True, i=1):
        if rec and nmda and i == 1:
            return self.j_ns * self.s_1n
        elif rec and (not nmda) and i == 1:
            return self.j_as * self.s_1a
        elif rec and nmda and i == 0:
            return self.j_ns * self.s_2n
        elif rec and (not nmda) and i == 0:
            return self.j_as * self.s_2a
        elif (not rec) and nmda and i == 1:
            return self.j_nc * self.s_2n
        elif (not rec) and (not nmda) and i == 1:
            return self.j_ac * self.s_2a
        elif (not rec) and nmda and i == 0:
            return self.j_nc * self.s_1n
        elif (not rec) and (not nmda) and i == 0:
            return self.j_ac * self.s_1a

    def get_ii(self):
        return self.i_i

    def get_noise(self, i=1):
        if i == 1:
            return self.noise_1
        else:
            return self.noise_2

    def get_noisei(self):
        return self.noise_i

    #############################################################################################
    #############################################################################################
    ## Misc FUNCTIONS 
    ##

    def compute_vigilance(self,vigilance_value):
        vigilance_matrix = self.i_ext*0
        vigilance_matrix[:,10:] = vigilance_value
        return vigilance_matrix

class RTMAreaModel:
    """One local RTM/WB excitatory-inhibitory pair per named area.

    The RTM cell is the excitatory cell and the Wang-Buzsaki (WB) cell is the
    local inhibitory interneuron. They are connected within each area only;
    there are no inter-area synapses in this model.
    """

    equations = """
    dv/dt = (I_app + I_inh
        - gNa*m_inf**3*h*(v-vNa)
        - gK*n**4*(v-vK)
        - gL*(v-vL))/C_m : volt
    dh/dt = alpha_h*(1-h)-beta_h*h : 1
    dn/dt = alpha_n*(1-n)-beta_n*n : 1
    alpha_m = (1.28/ms)/exprel(-(v/mV+54)/4) : Hz
    beta_m = (1.4/ms)/exprel((v/mV+27)/5) : Hz
    alpha_h = (0.128/ms)*exp(-(v/mV+50)/18) : Hz
    beta_h = (4/ms)/(1+exp(-(v/mV+27)/5)) : Hz
    alpha_n = (0.16/ms)/exprel(-(v/mV+52)/5) : Hz
    beta_n = (0.5/ms)*exp(-(v/mV+57)/40) : Hz
    m_inf = alpha_m/(alpha_m+beta_m) : 1
    I_app = input_current(t, area_index) : amp/meter**2
    I_inh = g_inh*(E_inh-v) : amp/meter**2
    dg_inh/dt = -g_inh/tau_inh : siemens/meter**2
    area_index : integer (constant)
    """

    wb_equations = """
    dv/dt = (I_app - gNa*m_inf**3*h*(v-vNa)
        - gK*n**4*(v-vK) - gL*(v-vL) + I_exc)/C_m : volt
    dh/dt = alpha_h*(1-h)-beta_h*h : 1
    dn/dt = alpha_n*(1-n)-beta_n*n : 1
    alpha_m = (1/ms)/exprel(-(v/mV+35)/10) : Hz
    beta_m = 4*exp(-(v/mV+60)/18)/ms : Hz
    alpha_h = 0.07*exp(-(v/mV+58)/20)/ms : Hz
    beta_h = 1/(1+exp(-(v/mV+28)/10))/ms : Hz
    alpha_n = (0.1/ms)/exprel(-(v/mV+34)/10) : Hz
    beta_n = 0.125*exp(-(v/mV+44)/80)/ms : Hz
    m_inf = alpha_m/(alpha_m+beta_m) : 1
    I_app = 0*amp/meter**2 : amp/meter**2
    I_exc = g_exc*(E_exc-v) : amp/meter**2
    dg_exc/dt = -g_exc/tau_exc : siemens/meter**2
    area_index : integer (constant)
    """

    def __init__(
        self,
        area_names,
        *,
        run_duration=500 * br.ms,
        integration_dt=0.01 * br.ms,
        base_current=0.0,
        pulse_current=0.12,
        pulse_on=100 * br.ms,
        pulse_off=5000 * br.ms,
        stimulated_areas=("V4",),
        wb_inhibition_conductance=0.5 * br.msiemens / br.cm**2,
        excitatory_to_wb_conductance=0.1 * br.msiemens / br.cm**2,
    ):
        self.area_names = [
            name.decode("utf-8") if isinstance(name, bytes) else str(name)
            for name in area_names
        ]
        if not self.area_names:
            raise ValueError("area_names must contain at least one area")
        self.run_duration = run_duration
        self.integration_dt = integration_dt
        self.base_current = float(base_current)
        self.pulse_current = float(pulse_current)
        self.pulse_on = pulse_on
        self.pulse_off = pulse_off
        self.wb_inhibition_conductance = wb_inhibition_conductance
        self.excitatory_to_wb_conductance = excitatory_to_wb_conductance
        self.stimulated_areas = [
            name.decode("utf-8") if isinstance(name, bytes) else str(name)
            for name in stimulated_areas
        ]
        missing = [name for name in self.stimulated_areas if name not in self.area_names]
        if missing:
            raise ValueError(f"Unknown stimulated area(s): {missing}")
        if run_duration <= 0 * br.ms or integration_dt <= 0 * br.ms:
            raise ValueError("run_duration and integration_dt must be positive")

        dt_seconds = float(integration_dt / br.second)
        duration_seconds = float(run_duration / br.second)
        n_steps = int(np.ceil(duration_seconds / dt_seconds)) + 1
        input_times = np.arange(n_steps) * dt_seconds * br.second
        pulse_active = (
            (input_times >= pulse_on)
            & (input_times <= pulse_off)
        )
        current_by_area = np.full(len(self.area_names), self.base_current)
        for area in self.stimulated_areas:
            current_by_area[self.area_names.index(area)] = self.pulse_current
        self.input_current_uA_cm2 = np.where(
            pulse_active[:, None],
            current_by_area[None, :],
            self.base_current,
        )
        current_array = self.input_current_uA_cm2 * br.uA / br.cm**2
        input_current = br.TimedArray(current_array, dt=integration_dt)

        namespace = {
            "C_m": 1.0 * br.uF / br.cm**2,
            "gNa": 100.0 * br.msiemens / br.cm**2,
            "gK": 80.0 * br.msiemens / br.cm**2,
            "gL": 0.1 * br.msiemens / br.cm**2,
            "vNa": 50.0 * br.mV,
            "vK": -100.0 * br.mV,
            "vL": -67.0 * br.mV,
            "E_inh": -75.0 * br.mV,
            "E_exc": 0.0 * br.mV,
            "tau_inh": 10.0 * br.ms,
            "tau_exc": 2.0 * br.ms,
            "input_current": input_current,
        }
        self.group = br.NeuronGroup(
            len(self.area_names),
            self.equations,
            threshold="v > 0*mV",
            reset="v = -65*mV",
            method="rk4",
            dt=integration_dt,
            namespace=namespace,
        )
        self.group.v = -64.9997224337346 * br.mV
        self.group.h = 0.596111046346827
        self.group.n = 0.317681167579781
        self.group.area_index = np.arange(len(self.area_names), dtype=int)
        self.group.g_inh = 0 * br.siemens / br.meter**2
        self.wb_group = br.NeuronGroup(
            len(self.area_names),
            self.wb_equations,
            threshold="v > 0*mV",
            reset="v = -65*mV",
            method="exponential_euler",
            dt=integration_dt,
            namespace={
                "C_m": 1.0 * br.uF / br.cm**2,
                "gNa": 35.0 * br.msiemens / br.cm**2,
                "gK": 9.0 * br.msiemens / br.cm**2,
                "gL": 0.1 * br.msiemens / br.cm**2,
                "vNa": 55.0 * br.mV,
                "vK": -90.0 * br.mV,
                "vL": -65.0 * br.mV,
                "E_exc": 0.0 * br.mV,
                "tau_exc": 2.0 * br.ms,
            },
        )
        self.wb_group.v = -65.0 * br.mV
        self.wb_group.h = 0.6
        self.wb_group.n = 0.3
        self.wb_group.area_index = np.arange(len(self.area_names), dtype=int)
        self.wb_group.g_exc = 0 * br.siemens / br.meter**2

        self.e_to_i = br.Synapses(
            self.group, self.wb_group,
            on_pre="g_exc_post += g_exc_jump",
            namespace={"g_exc_jump": excitatory_to_wb_conductance},
        )
        self.e_to_i.connect(j="i")
        self.i_to_e = br.Synapses(
            self.wb_group, self.group,
            on_pre="g_inh_post += g_inh_jump",
            namespace={"g_inh_jump": wb_inhibition_conductance},
        )
        self.i_to_e.connect(j="i")
        self.voltage_monitor = br.StateMonitor(
            self.group, "v", record=True, dt=integration_dt
        )
        self.wb_voltage_monitor = br.StateMonitor(
            self.wb_group, "v", record=True, dt=integration_dt
        )
        self.spike_monitor_e = br.SpikeMonitor(self.group)
        self.spike_monitor_i = br.SpikeMonitor(self.wb_group)
        self.network = br.Network(
            self.group, self.wb_group, self.e_to_i, self.i_to_e,
            self.voltage_monitor, self.wb_voltage_monitor,
            self.spike_monitor_e, self.spike_monitor_i,
        )
        self.time_ms = None
        self.voltage_mv = None
        self.wb_voltage_mv = None
        self.spike_times_by_area = None
        self.wb_spike_times_by_area = None

    def run(self):
        """Run local RTM/WB circuits and store voltages and spike times."""
        self.network.run(self.run_duration, namespace={})
        self.time_ms = np.asarray(self.voltage_monitor.t / br.ms)
        self.voltage_mv = np.asarray(self.voltage_monitor.v / br.mV).T
        self.wb_voltage_mv = np.asarray(self.wb_voltage_monitor.v / br.mV).T
        self.input_current_uA_cm2 = self.input_current_uA_cm2[:len(self.time_ms)]
        self.spike_times_by_area = [
            np.asarray(self.spike_monitor_e.spike_trains()[i] / br.ms)
            for i in range(len(self.area_names))
        ]
        self.wb_spike_times_by_area = [
            np.asarray(self.spike_monitor_i.spike_trains()[i] / br.ms)
            for i in range(len(self.area_names))
        ]
        return self.voltage_mv

