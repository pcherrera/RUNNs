import sys; import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uzawa_ultraweak2.py

Resuelve el problema Ultra-Weak (Fuente H^-2):
    -u'' = delta'(x - 0.5)
Usa AdjointRitzModel (u = -r'') para inicialización y DipoleUltraWeakUzawaLSGDModel para correcciones.

INCLUYE:
- Estrategia experimental: Cálculo del residuo fuerte global -u_k'' - f en H^-2 (s=-2) para TODAS las fases.
"""

import os
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
os.environ["KERAS_BACKEND"] = "jax"
import keras
jax.config.update("jax_enable_x64", True)
keras.config.set_floatx('float64')
# Configuración de backend

# Importaciones locales
from integration import MonteCarlo1D as MC1D, make_dual_data_generator
from models import u_net, HybridSirenNet
from equispaced_initializer import EquispacedKernelInitializer, EquispacedBiasInitializer
from losses import AdjointRitzModel, DipoleUltraWeakUzawaLSGDModel
from callbacks import LossVarianceCallback

# Importaciones de Fourier
from fourier_utils import dominant_frequency_analysis, get_kappa_bounds_cumulative
from importance_sampling import ImportanceSamplingMC1D

# --- CONFIGURACIÓN ESTILOS PLOT ---
plt.rc('font', family='serif', size=12)
plt.rc('lines', linewidth=1.5)
plt.rc('axes', grid=True)
PLOTS_FLAG = "ultraweak_strong_residual_h2"

# =============================================================================
# 1. PARÁMETROS
# =============================================================================
DOMAIN_A, DOMAIN_B = -1.0, 1.0
X0_LOC = 0.0
SOURCE_LOCATION = jnp.array([[X0_LOC]])
SEED_INIT = 42

def EXACT(x):
    # Solución para -u'' = delta'(0) en [-1, 1]
    return jnp.where(x < 0.0, 0.5 * (x + 1), 0.5 * (x - 1))

UZAWA_ITERATIONS = 2
K_ADAM_SCHEDULE = [3*1000, 3*1500, 3*2000, 3*2500, 3*2500, 3*2500, 3*2500] 
K_LS_SCHEDULE   = [3*1000, 3*1500, 3*2000, 3*2500, 3*2500, 3*2500,3*2500]
EPOCHS = [100]+UZAWA_ITERATIONS*[2500] 
LEARNING_RATE = [8e-5]+[8e-5,8e-5,5e-5,1e-4]
N_NEURONS = 30
N_LAYERS = 1
JITTER_RATIO = 1e-10
USE_LS = True
USE_JACOBI = True
VAR_FREQ = 10000
VAR_SAMPLES = 2
P_ORDER = 3

# Configuración de Red
def relu_cb(x):
    return jax.nn.relu(jnp.pow(x,3))
ACTIVATION_FN = relu_cb
FIRST_KERNEL_INITIALIZER = "he_uniform"
FIRST_BIAS_INITIALIZER = "he_uniform"
KERNEL_INITIALIZER = "he_uniform"
BIAS_INITIALIZER = "he_uniform"
SOBOLEV_S = -2

# Configuración Fourier (Percentiles de energía)
PERC_LOW =  0.05    # 5% energía
PERC_HIGH = 0.95  # 95% energía

def get_mc_configs(step_idx):
    idx = min(step_idx, len(K_ADAM_SCHEDULE) - 1)
    k_adam, k_ls = K_ADAM_SCHEDULE[idx], K_LS_SCHEDULE[idx]
    
    # Volvemos a la cuadratura estándar MC1D con orden P=3
    mc_adam = MC1D(K=k_adam, A=DOMAIN_A, B=DOMAIN_B, P=P_ORDER)
    mc_ls   = MC1D(K=k_ls,   A=DOMAIN_A, B=DOMAIN_B, P=P_ORDER)
    
    return mc_adam, mc_ls

def eval_dd_net(net, params_flat, x):
    if isinstance(params_flat, list):
        t_vars = params_flat[:-1]
        nt_vars = params_flat[-1:]
    else: 
        vals = [v.value for v in params_flat]
        t_vars = vals[:-1]
        nt_vars = vals[-1:]
    return net.s_ddbwd(t_vars, nt_vars, x).reshape(-1, 1)

def eval_net(net, params_flat, x):
    if isinstance(params_flat, list):
        t_vars = params_flat[:-1]
        nt_vars = params_flat[-1:]
    else: 
        vals = [v.value for v in params_flat]
        t_vars = vals[:-1]
        nt_vars = vals[-1:]
    return net.s_call(t_vars, nt_vars, x).reshape(-1, 1)

def make_net_wrapper(net, params_flat):
    if isinstance(params_flat, list):
        t_vars = params_flat[:-1]
        nt_vars = params_flat[-1:]
    else: 
        vals = [v.value for v in params_flat]
        t_vars = vals[:-1]
        nt_vars = vals[-1:]
    
    def func(x):
        x_reshaped = x.reshape(-1, 1)
        return net.s_call(t_vars, nt_vars, x_reshaped).flatten()
    return func

def format_scientific_y_axis(ax, threshold=1e-1):
    formatter = ticker.FuncFormatter(
        lambda y, pos: f"{y:.1e}" if abs(y) > threshold else f"{y:.4f}"
    )
    ax.yaxis.set_major_formatter(formatter)

def get_dipole_spectral_bounds(domain_len, num_points=5000, low_perc=0.1, high_perc=1-1e-12, s_val=-2.0):
    fs = num_points / domain_len 
    freqs = np.linspace(0, fs/2, num_points//2)
    omegas = 2 * np.pi * freqs
    raw_power = freqs ** 2 
    raw_power[0] = 0.0 
    weight = (1.0 + omegas**2) ** s_val
    weighted_power = raw_power * weight
    cum_power = np.cumsum(weighted_power)
    
    if cum_power[-1] > 0:
        cum_power /= cum_power[-1]
    
    idx_min = np.searchsorted(cum_power, low_perc)
    idx_max = np.searchsorted(cum_power, high_perc)
    k_min = freqs[idx_min]
    k_max = freqs[idx_max]
    
    return k_min, k_max, freqs, np.sqrt(weighted_power)

# =============================================================================
# 2. EJECUCIÓN
# =============================================================================

print("\n" + "="*60)
print(" ULTRA-WEAK UZAWA ADAPTATIVO (RESIDUO FUERTE GLOBAL)")
print("="*60)

history_data = [] 
transition_points = []
full_global_error_history = []
full_variance_history = []
full_variance_epochs = []
spectral_history = [] 

key_gen = jax.random.PRNGKey(1234)

# -------------------------------------------------------------------------
# A. BASELINE: ADJOINT RITZ (Referencia)
# -------------------------------------------------------------------------
print("\n--- BASELINE: ADJOINT RITZ ---")
keras.utils.set_random_seed(SEED_INIT)

mc_adam_bl, mc_ls_bl = get_mc_configs(0)
k_min_bl, k_max_bl, dipole_freqs, dipole_ncpsd = get_dipole_spectral_bounds(
    domain_len=DOMAIN_B-DOMAIN_A, 
    num_points=5000,
    low_perc=PERC_LOW, 
    high_perc=PERC_HIGH
)
print(f"   > [FFT] Kappa bounds detectados teóricos: [{k_min_bl:.2f}, {k_max_bl:.2f}]")

net_ritz = HybridSirenNet(
    A=DOMAIN_A, B=DOMAIN_B, N=N_NEURONS, n_layers=N_LAYERS,
    kappa_min=k_min_bl, kappa_max=k_max_bl, seed=42,
    impose_bc=True,
    use_fourier=False,
    bc_type='poly',
    hidden_activation=ACTIVATION_FN,
    kernel_initializer=KERNEL_INITIALIZER,
    bias_initializer=BIAS_INITIALIZER,
    first_kernel_initializer=FIRST_KERNEL_INITIALIZER,
    first_bias_initializer=FIRST_BIAS_INITIALIZER
)

model_ritz = AdjointRitzModel(
    mc_config=mc_adam_bl, r_model=net_ritz, source_location=SOURCE_LOCATION, 
    exact_sol=EXACT, mc_config_ls=mc_ls_bl, jitter=JITTER_RATIO, 
    use_ls=USE_LS, error_integration_points=5000
)
model_ritz.compile(learning_rate=LEARNING_RATE[0])
model_ritz(jnp.zeros((1,1)))

gen_ritz = make_dual_data_generator(mc_adam_bl, mc_ls_bl, key_gen)
cb_ritz_var = LossVarianceCallback(mc_adam_bl, frequency=VAR_FREQ, samples=VAR_SAMPLES)

hist_ritz = model_ritz.fit(gen_ritz, steps_per_epoch=1, epochs=sum(EPOCHS), verbose=0, callbacks=[cb_ritz_var])

ritz_history_error = hist_ritz.history['relative_error']
ritz_var_history = cb_ritz_var.history_variance
ritz_var_epochs = cb_ritz_var.history_epochs
print(f"   > Baseline Final Error: {ritz_history_error[-1]:.4f}%")

# -------------------------------------------------------------------------
# B. UZAWA FASE 0 (Inicialización)
# -------------------------------------------------------------------------
accumulated_u_funcs = [] 

print("\n--- UZAWA FASE 0 ---")
keras.utils.set_random_seed(SEED_INIT) 

transition_points.append(0)
mc_adam_0, mc_ls_0 = get_mc_configs(0)

net0 = HybridSirenNet(
    A=DOMAIN_A, B=DOMAIN_B, N=N_NEURONS, n_layers=N_LAYERS,
    kappa_min=k_min_bl, kappa_max=k_max_bl, seed=SEED_INIT,
    impose_bc=True,
    use_fourier=False,
    bc_type="poly",
    hidden_activation=ACTIVATION_FN,
    kernel_initializer=KERNEL_INITIALIZER,
    bias_initializer=BIAS_INITIALIZER,
    first_kernel_initializer=FIRST_KERNEL_INITIALIZER,
    first_bias_initializer=FIRST_BIAS_INITIALIZER
)

model0 = AdjointRitzModel(
    mc_config=mc_adam_0, r_model=net0, source_location=SOURCE_LOCATION, exact_sol=EXACT,
    mc_config_ls=mc_ls_0, jitter=JITTER_RATIO, use_ls=USE_LS,
    error_integration_points=5000
)
model0.compile(learning_rate=LEARNING_RATE[0])
model0(jnp.zeros((1,1)))

key_gen = jax.random.PRNGKey(1234) 
gen0 = make_dual_data_generator(mc_adam_0, mc_ls_0, key_gen)
cb_var_0 = LossVarianceCallback(mc_adam_0, frequency=VAR_FREQ, samples=VAR_SAMPLES)

hist0 = model0.fit(gen0, steps_per_epoch=1, epochs=EPOCHS[0], verbose=0, callbacks=[cb_var_0])

full_global_error_history.extend(hist0.history['relative_error'])
full_variance_history.extend(cb_var_0.history_variance)
var_epochs_offset = [e + transition_points[-1] for e in cb_var_0.history_epochs]
full_variance_epochs.extend(var_epochs_offset)

transition_points.append(len(full_global_error_history))

params0 = [v.value for v in model0.trainable_variables]
accumulated_u_funcs.append((net0, params0))
history_data.append({'name': 'Phase 0', 'loss': hist0.history['loss'], 'model': net0, 'params': params0})
print(f"   > Phase 0 Error: {full_global_error_history[-1]:.4f}%")


# -------------------------------------------------------------------------
# C. FASES K (Correcciones Adaptativas)
# -------------------------------------------------------------------------
for k in range(UZAWA_ITERATIONS):
    print(f"\n--- UZAWA FASE {k+1} (Corrección r^{k}) ---")
    mc_adam_k, mc_ls_k = get_mc_configs(k+1)
    
    x_dense = jnp.linspace(DOMAIN_A, DOMAIN_B, 9000)
    dx = (DOMAIN_B - DOMAIN_A) / 9000

    # =========================================================================
    # ESTRATEGIA ARTÍCULO: s=-2 en residuo fuerte para k=0; s=0 en error proxy para k>=1
    # =========================================================================
    
    if k == 0:
        # A. Calculamos el espectro de la solución ACTUAL (la red acumulada)
        # -----------------------------------------------------------------
        # Reconstruimos u_prev acumulado: Suma de (-r_i'')
        u_vals = jnp.zeros_like(x_dense)
        current_funcs_snapshot = list(accumulated_u_funcs)
        
        for net_i, params_i in current_funcs_snapshot:
            # u = -r''
            r_dd = eval_dd_net(net_i, params_i, x_dense.reshape(-1, 1)).flatten()
            u_vals = u_vals - r_dd 
            
        # FFT numérica de nuestra solución actual
        
        freqs_fft = np.fft.rfftfreq(len(u_vals), d=dx)
        # Escalamiento por dx para aproximar transformada continua
        #u_hat_num = np.fft.rfft(u_vals) * dx  
        N_PADDED = len(u_vals) * 10
        u_hat_num = np.fft.rfft(u_vals, n=N_PADDED)
        freqs_fft = np.fft.rfftfreq(N_PADDED, d=dx)
        # B. Calculamos el espectro del RESIDUO FUERTE distribucional
        # -----------------------------------------------------------------
        omegas = 2 * jnp.pi * freqs_fft
        f_hat_analytic = 1j * omegas * jnp.exp(-1j * omegas * X0_LOC)
        residual_hat = (omegas**2) * u_hat_num - f_hat_analytic
        
        residual_diff = np.abs(residual_hat)
        residual_diff[0] = 0.0
        
        k_min_k, k_max_k = get_kappa_bounds_cumulative(
            freqs_fft, residual_diff, 
            low_perc=PERC_LOW, high_perc=PERC_HIGH, s=SOBOLEV_S
        )
        spectral_history.append({
            'freqs': freqs_fft, 
            'amps': residual_diff, 
            'k_max': k_max_k,      
            's_val': SOBOLEV_S,    
            'name': f"Residuo Fuerte Fase {k+1}",
            'epoch': sum(EPOCHS[:k+1])    # <--- AÑADIR ESTO
        })
        print(f"   > [FFT] Kappa bounds detectados (Residuo H^-2): [{k_min_k:.2f}, {k_max_k:.2f}]")
    else:
        # Para k >= 1, usamos el NCPSD del error con s=0 sobre -r"_{k-1}
        last_net, last_params = accumulated_u_funcs[-1]
        
        r_dd_prev = eval_dd_net(last_net, last_params, x_dense.reshape(-1, 1)).flatten()
        correction_vals = -r_dd_prev # Esto es -r_{k-1}''
        
        freqs_fft = np.fft.rfftfreq(len(correction_vals), d=dx)
        correction_hat = np.fft.rfft(correction_vals) * dx
        
        correction_diff = np.abs(correction_hat)
        correction_diff[0] = 0.0
        
        # NCPSD con s=0 porque la corrección en L2 es proxy del error en L2
        k_min_k, k_max_k = get_kappa_bounds_cumulative(
            freqs_fft, correction_diff, 
            low_perc=PERC_LOW, high_perc=PERC_HIGH, s=0
        )
        
        spectral_history.append({
            'freqs': freqs_fft, 
            'amps': correction_diff,
            'k_max': k_max_k,      
            's_val': 0,    
            'name': f"Correction Proxy Phase {k+1}",
            'epoch': sum(EPOCHS[:k+1])    # <--- AÑADIR ESTO
        })
        print(f"   > [FFT] Kappa bounds detectados (Correction Proxy L2): [{k_min_k:.2f}, {k_max_k:.2f}]")

    # --------------------------------------------------------
    # 2. DEFINICIÓN DE RED HÍBRIDA ADAPTATIVA
    # --------------------------------------------------------
    net_k = HybridSirenNet(
        A=DOMAIN_A, B=DOMAIN_B, N=N_NEURONS, n_layers=N_LAYERS+1,
        kappa_min=k_min_k, kappa_max=k_max_k, 
        seed=1000 + k + 1,
        impose_bc=True,
        use_fourier=True,
        hidden_activation=ACTIVATION_FN,
        kernel_initializer=KERNEL_INITIALIZER,
        bias_initializer=BIAS_INITIALIZER,
        first_bias_initializer=FIRST_BIAS_INITIALIZER,
        first_kernel_initializer=FIRST_KERNEL_INITIALIZER
    )
    
    current_funcs_snapshot = list(accumulated_u_funcs)
    
    def u_prev_wrapper(x_eval):
        val = jnp.zeros((x_eval.shape[0], 1))
        for net_i, params_i in current_funcs_snapshot:
            r_dd = eval_dd_net(net_i, params_i, x_eval)
            val = val - r_dd 
        return val
        
    model_k = DipoleUltraWeakUzawaLSGDModel(
        mc_config=mc_adam_k, r_model=net_k, source_location=SOURCE_LOCATION, 
        u_prev_fn=u_prev_wrapper, exact_sol=EXACT,
        mc_config_ls=mc_ls_k, jitter=JITTER_RATIO, use_ls=USE_LS,
        error_integration_points=5000
    )
    model_k.compile(learning_rate=LEARNING_RATE[k+1] if (k+1) < len(LEARNING_RATE) else LEARNING_RATE[-1])
    model_k(jnp.zeros((1,1)))
    
    # --------------------------------------------------------
    # 3. ENTRENAMIENTO
    # --------------------------------------------------------
    key_gen, subkey = jax.random.split(key_gen)
    gen_k = make_dual_data_generator(mc_adam_k, mc_ls_k, subkey)
    cb_var_k = LossVarianceCallback(mc_adam_k, frequency=VAR_FREQ, samples=VAR_SAMPLES)
    
    hist_k = model_k.fit(gen_k, steps_per_epoch=1, epochs=EPOCHS[k+1], verbose=0, callbacks=[cb_var_k])
    
    full_global_error_history.extend(hist_k.history['relative_error'])
    full_variance_history.extend(cb_var_k.history_variance)
    var_epochs_offset = [e + transition_points[-1] for e in cb_var_k.history_epochs]
    full_variance_epochs.extend(var_epochs_offset)
    
    transition_points.append(len(full_global_error_history))
    
    params_k = [v.value for v in model_k.trainable_variables]
    accumulated_u_funcs.append((net_k, params_k))
    history_data.append({'name': f'Correction {k+1}', 'loss': hist_k.history['loss'], 'model': net_k, 'params': params_k})
    
    print(f"   > Phase {k+1} Error: {full_global_error_history[-1]:.4f}%")

# =============================================================================
# 3. PLOTTING
# =============================================================================
print("\n" + "="*60)
print(" GENERATING PLOTS")
print("="*60)

x_plot = jnp.linspace(DOMAIN_A, DOMAIN_B, 5000).reshape(-1, 1)
u_exact_plot = EXACT(x_plot)

# GRAPH 1: CONVERGENCE
print(" > Plotting Convergence...")
plt.figure(figsize=(6, 4))
x_axis_uzawa = range(0, len(full_global_error_history))
x_axis_ritz = range(0, len(ritz_history_error))
plt.loglog(x_axis_ritz, ritz_history_error, 'r-', linewidth=1.5, alpha=0.8, label='Adj. Ritz')
plt.loglog(x_axis_uzawa, full_global_error_history, 'b-', linewidth=2, label='Uzawa')

plt.axvline(x=EPOCHS[0], color='black', linestyle=':', alpha=0.6, label=r'$u^{k+1} \leftarrow u^k+\delta^k$')
for boundary in transition_points[:-1]:
    if boundary > 0:
        plt.axvline(x=boundary, color='black', linestyle=':', alpha=0.6)

plt.xlabel("Epochs")
plt.ylabel(r'Relative $L_2$ Error (%)', fontsize=10)
plt.title(r"Uzawa vs Adjoint Convergence")
plt.grid(True, which="both", ls="--", alpha=0.4)
plt.legend(loc='best')
plt.tight_layout()


# GRAPH 2: EMPIRICAL LOSS VARIANCE
print(" > Plotting Empirical Loss Variance...")
plt.figure(figsize=(6, 4))
plt.loglog(ritz_var_epochs, ritz_var_history, 'r-o', linewidth=1.5, markersize=4, label='Adj. Ritz Variance')
plt.loglog(full_variance_epochs, full_variance_history, 'b-o', linewidth=1.5, markersize=4, label='Uzawa Variance')

accumulated_epoch = 0
plt.axvline(x=EPOCHS[0], color='black', linestyle=':', alpha=0.6)
for ep in EPOCHS:
    accumulated_epoch += ep
    plt.axvline(x=accumulated_epoch, color='black', linestyle=':', alpha=0.4)

plt.xlabel("Epochs (t)")
plt.ylabel(r"Variance $\sigma^2_{\mathcal{L}_k}$")
plt.title(f"Loss Variance Evolution\n(Samples={VAR_SAMPLES}, Freq={VAR_FREQ})")
plt.grid(True, which="both", ls="--", alpha=0.4)
plt.legend(loc='best')
plt.tight_layout()


# GRAPH 3: LOSS
print(" > Plotting Loss vs Limit...")
num_steps = len(history_data)
cols = 3
rows = int(np.ceil(num_steps / cols))
plt.figure(figsize=(6 * cols, 4 * rows))

for i, data in enumerate(history_data):
    ax = plt.subplot(rows, cols, i+1)
    loss_hist = jnp.array(data['loss'])
    epochs = range(1, len(loss_hist) + 1)
    ax.plot(epochs, loss_hist, label=f"Loss {data['name']}", color='blue', linewidth=1.5)
    
    if jnp.all(loss_hist > 0): ax.set_yscale('log')
    else: ax.set_yscale('linear')
        
    ax.set_title(f"Training {data['name']}", fontsize=14)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(r'$\mathcal{L}(r)$', fontsize=12)
    ax.grid(True, alpha=0.5)

plt.tight_layout()


# GRAPH 4: VALUES u(x)
print(" > Plotting Values u(x)...")
plt.figure(figsize=(6* cols, 4 * rows))

p0 = history_data[0]['params']
u_accumulated = -eval_dd_net(history_data[0]['model'], p0, x_plot)

ax = plt.subplot(rows, cols, 1)
ax.plot(x_plot, u_exact_plot, 'k-', linewidth=1, alpha=0.5, label='Exact')
ax.plot(x_plot, u_accumulated, 'r--', linewidth=1.5, label='$u^0$ (-r0\'\')')
ax.set_title("Initialization $u^0$", fontsize=14)
ax.legend()
ax.grid(True)

for k in range(1, len(history_data)):
    ax = plt.subplot(rows, cols, k+1)
    data_k = history_data[k]
    r_dd_val = eval_dd_net(data_k['model'], data_k['params'], x_plot)
    
    u_prev = u_accumulated.copy()
    u_accumulated -= r_dd_val 
    
    ax.plot(x_plot, u_exact_plot, 'k-', linewidth=1, alpha=0.3, label='Exact')
    ax.plot(x_plot, u_prev, 'r--', linewidth=1, alpha=0.5, label=f'Prev $u^{{{k-1}}}$')
    ax.plot(x_plot, u_accumulated, 'b-', linewidth=1.5, label=f'New $u^{{{k}}}$')
    
    ax.set_title(f"Correction {k}", fontsize=14)
    ax.legend()
    ax.grid(True)

plt.tight_layout()


# GRAPH 5: CORRECTIONS r''(x)
print(" > Plotting Corrections r''(x)...")
cols = 3
rows = int(np.ceil((len(history_data)-1) / cols))
if rows == 0: rows = 1
plt.figure(figsize=(3*1.1 * cols, 2*1.1 * rows))

for k in range(1, len(history_data)):
    ax = plt.subplot(rows, cols, k)
    format_scientific_y_axis(ax, 1e-1)
    data_k = history_data[k]
    r_dd_val = eval_dd_net(data_k['model'], data_k['params'], x_plot)
    
    ax.plot(x_plot, r_dd_val, 'g-', linewidth=1.5, label=f"$r''_{{{k}}}$ (Update)")
    ax.set_title(f"Correction Term $r''_{{{k-1}}}$", fontsize=12)
    ax.set_xlabel("x")
    ax.legend()
    ax.grid(True)

plt.tight_layout()


# GRAPH 6: SPATIAL ERROR DISTRIBUTION
print(" > Plotting Spatial Error Distribution...")
p0 = history_data[0]['params']
u_accumulated_err = -eval_dd_net(history_data[0]['model'], p0, x_plot)

num_corrections = len(history_data)
cols = 2
rows = int(np.ceil(num_corrections / cols))

plt.figure(figsize=(6* cols, 4 * rows))

ax = plt.subplot(rows, cols, 1)
spatial_error = u_exact_plot - u_accumulated_err
ax.plot(x_plot, spatial_error,"-b", linewidth=1.5)
ax.set_title("Error - Initialization", fontsize=14)
format_scientific_y_axis(ax, threshold=1e-3)
ax.grid(True)

for k in range(1, len(history_data)):
    ax = plt.subplot(rows, cols, k+1)
    data_k = history_data[k]
    r_dd_val = eval_dd_net(data_k['model'], data_k['params'], x_plot)
    u_accumulated_err -= r_dd_val
    spatial_error = u_exact_plot - u_accumulated_err
    
    ax.plot(x_plot, spatial_error,"-b", linewidth=1.5)
    ax.set_title(f"Error - Iteration $k={k}$", fontsize=14)
    ax.set_xlabel('$x$')
    ax.grid(True, linestyle='--', alpha=0.6)
    format_scientific_y_axis(ax, threshold=1e-3)
    
    max_err = jnp.max(jnp.abs(spatial_error))
    ax.text(0.5, 0.9, f'Max Error: {max_err:.4e}', 
            transform=ax.transAxes, ha='center', fontsize=12,
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='lightgray'))

plt.tight_layout()


# -----------------------------------------------------------------------------
# GRAPH 7: NCPSD (Faithful Sobolev Weights)
# -----------------------------------------------------------------------------
print(" > Generando NCPSD con pesos de Sobolev H^s...")
if len(spectral_history) > 0:
    plt.figure(figsize=(6, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(spectral_history)))
    global_f_max = 0.0 
    
    for i, data in enumerate(spectral_history):
        if isinstance(data, dict):
            freqs = data['freqs']
            amps = data['amps']
            kappa = data.get('k_max', 0) 
            s_val = data.get('s_val', SOBOLEV_S) 
            label_name = data['name']
            epoch_val = data.get('epoch', 'N/A')
        else:
            freqs, amps, kappa, s_val, label_name = data
            epoch_val = 'N/A' 

        omegas = 2 * jnp.pi * freqs
        psd_weighted = (amps**2) * jnp.power(1.0 + omegas**2, s_val)
        
        total_power = jnp.sum(psd_weighted)
        if total_power > 1e-15:
            ncpsd = jnp.cumsum(psd_weighted) / total_power
            
            f_min_exact = float(jnp.interp(0.05, ncpsd, freqs))
            f_max_exact = float(jnp.interp(0.95, ncpsd, freqs))
            
            global_f_max = max(global_f_max, f_max_exact)
            full_label = rf"Epoch {epoch_val} ($s={s_val}$): $\kappa \in [2\pi \cdot {f_min_exact:.1f}, 2\pi \cdot {f_max_exact:.1f}]$"            
            
            plt.semilogx(freqs, ncpsd, linewidth=2, color=colors[i], label=full_label)
            plt.scatter([f_min_exact, f_max_exact], [0.05, 0.95], color=colors[i], s=50, zorder=5)
                  
    plt.axhline(y=0.95, color='red', linestyle='--', alpha=0.4, label='95% Threshold')
    plt.axhline(y=0.05, color='red', linestyle='--', alpha=0.4, label='5% Threshold')

    plt.title("NCPSD Bandwidth Selection", fontsize=14)
    plt.xlabel(r"$\xi$", fontsize=14)
    plt.ylabel(r"$\mathrm{NCPSD}_s(\xi)$", fontsize=14)
    
    if global_f_max > 0:
        plt.xlim(1e-1, global_f_max * 1.5)
        
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.legend(loc='best', fontsize=9, framealpha=0.6)
    plt.tight_layout()
    

# -----------------------------------------------------------------------------
# GRAPH: SANITY CHECK - ERROR vs CORRECTION (-r'')
# -----------------------------------------------------------------------------
print(" > Plotting Sanity Check: Error vs Correction (-r'')...")

num_plots = len(history_data) - 1
if num_plots > 0:
    cols = min(num_plots, 3)
    rows = int(np.ceil(num_plots / cols))
    
    plt.figure(figsize=(6 * cols, 4 * rows))
    
    p0 = history_data[0]['params']
    u_accumulated = -eval_dd_net(history_data[0]['model'], p0, x_plot)
    
    for k in range(1, len(history_data)):
        ax = plt.subplot(rows, cols, k)
        
        prev_error = u_exact_plot - u_accumulated
        
        data_k = history_data[k]
        r_dd_val = eval_dd_net(data_k['model'], data_k['params'], x_plot)
        correction_val = -r_dd_val
        
        ax.plot(x_plot, prev_error, 'r--', linewidth=2.0, alpha=0.6, label=f'Error ($e^{{{k-1}}}$)')
        ax.plot(x_plot, correction_val, 'b-', linewidth=1.5, alpha=0.8, label=f'Correction ($-r_{{{k-1}}}^{{\prime\prime}}$)')
        
        ax.set_title(f"Iteration {k} (Correction {k})", fontsize=16)
        ax.set_xlabel("x", fontsize=16)
        ax.tick_params(axis='both', labelsize=16)
        
        ax.legend(fontsize=16, loc='best', framealpha=0.1)
        ax.grid(True, linestyle='--', alpha=0.5)
        
        u_accumulated += correction_val

    plt.tight_layout()
    
else:
    print(" ! No hay suficientes fases para graficar correcciones.")
    
# ------------------------------------------------------------
# GRAPH 5: FFT SPECTRUM ANALYSIS 
# ------------------------------------------------------------
print(" > Generando Gráfica 2b: Espectro FFT Normalizado (Stem de Alta Densidad)...")
num_ffts = len(spectral_history)

if num_ffts > 0:
    plt.figure(figsize=(4 * num_ffts, 4))
    
    for i, spec in enumerate(spectral_history):
        freqs = spec['freqs']
        amps = spec['amps']
        kappa = spec.get('k_max', 20.0)
        
        ax = plt.subplot(1, num_ffts, i+1)
        
        max_val = jnp.max(amps) if jnp.max(amps) > 1e-9 else 1.0
        norm_amps = amps / max_val
        
        mask_visible = (freqs > 0) & (freqs < 60) 
        
        f_vis = freqs[mask_visible]
        a_vis = norm_amps[mask_visible]
        
        is_dominant = (a_vis >= 1.0) 
        
        f_red = f_vis[~is_dominant]
        a_red = a_vis[~is_dominant]
        
        if len(f_red) > 0:
            markerline, stemlines, baseline = ax.stem(
                f_red, a_red, 
                linefmt='r-', markerfmt='ro', basefmt=" ", 
                label='Spectrum'
            )
            plt.setp(stemlines, 'linewidth', 0.5, 'alpha', 0.5)
            plt.setp(markerline, 'markersize', 1.5, 'alpha', 0.6)
        
        ax.set_title(f"{spec['name']}")
        ax.set_xlabel("Frequency (cycles/unit)")
        ax.set_ylabel("Normalized Amplitude")
        ax.set_ylim(0, 1.15)
        
        limit_x = max(20, 2 * kappa / (2*np.pi)) 
        ax.set_xlim(0, limit_x)
        
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    

# -----------------------------------------------------------------------------
# GRAPH 6: FINAL ERROR COMPARISON (SIDE BY SIDE) - WITH L2 ERROR LABELS
# -----------------------------------------------------------------------------
print(" > Plotting Final Errors (Side by Side)...")

params_ritz = [v.value for v in model_ritz.trainable_variables]
u_ritz_val = -eval_dd_net(net_ritz, params_ritz, x_plot)

p0 = history_data[0]['params']
u_uzawa_final = -eval_dd_net(history_data[0]['model'], p0, x_plot)

for k in range(1, len(history_data)):
    data_k = history_data[k]
    r_dd_k = eval_dd_net(data_k['model'], data_k['params'], x_plot)
    u_uzawa_final -= r_dd_k 

error_ritz = u_exact_plot - u_ritz_val
error_uzawa = u_exact_plot - u_uzawa_final

dx_plot = (DOMAIN_B - DOMAIN_A) / len(x_plot)
l2_err_ritz = jnp.sqrt(jnp.sum(error_ritz**2) * dx_plot)
l2_err_uzawa = jnp.sqrt(jnp.sum(error_uzawa**2) * dx_plot)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(x_plot, error_ritz, 'r-', linewidth=1.5, alpha=0.9, 
             label=rf'$L_2$ Error Adj. Ritz ($L_2$: {l2_err_ritz:.2e})')
axes[0].set_title(r"Final Error: Adj. Ritz ($u - u_{Ritz}$)", fontsize=14)
axes[0].set_xlabel(r"$x$", fontsize=16)
axes[0].set_ylabel(r"Pointwise Error", fontsize=16)
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(loc='best', fontsize=16)

axes[1].plot(x_plot, error_uzawa, 'b-', linewidth=1.5, alpha=0.9, 
             label=rf'$L_2$ Error Uzawa (: {l2_err_uzawa:.2e})')
axes[1].set_title(r"Final Error: Uzawa ($u - u^k$)", fontsize=16)
axes[1].set_xlabel(r"$x$", fontsize=16)
axes[1].set_ylabel(r"Pointwise Error", fontsize=16)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(loc='best', fontsize=16)

axes[0].tick_params(axis='both', labelsize=16)
axes[1].tick_params(axis='both', labelsize=16)

plt.tight_layout()


# -----------------------------------------------------------------------------
# GRAPH 7: SOLUTION COMPARISON (EXACT vs RITZ vs UZAWA)
# -----------------------------------------------------------------------------
print(" > Plotting Solution Comparison (Exact vs Ritz vs Uzawa)...")

plt.figure(figsize=(8, 5))
plt.plot(x_plot, u_exact_plot, 'k-', linewidth=2.5, alpha=0.7, label='Exact Solution')
plt.plot(x_plot, u_ritz_val, 'r-', linewidth=2.0, alpha=0.8, label='Adj. Ritz Solution')
plt.plot(x_plot, u_uzawa_final, 'b-', linewidth=2.5, alpha=0.9, label='Uzawa Solution')
plt.title("Solution Comparison: Exact vs Adjoint Ritz vs Uzawa", fontsize=14)
plt.xlabel("Domain x", fontsize=12)
plt.ylabel("u(x)", fontsize=12)
plt.grid(True, which="both", linestyle='--', alpha=0.5)
plt.legend(loc='best', fontsize=11, framealpha=0.9)
plt.tight_layout()


print("\nSCRIPT FINALIZADO CON ÉXITO.")

# =============================================================================
# CSV EXPORT FOR PGFPLOTS (CON SUBMUESTREO ESTRICTO)
# =============================================================================
import pandas as pd
import os

CSV_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(CSV_DIR, exist_ok=True)
exp_name = "exp_1_3_ultraweak"

# Límite de puntos para que LaTeX no explote (aprox 300 puntos por curva)
MAX_PTS = 450000

# 1. Convergence (Relative Error) - Suele ser muy pequeño, no necesita submuestreo
df_conv = pd.DataFrame({
    'Epoch': range(len(full_global_error_history)),
    'Uzawa_Error': full_global_error_history
})
if 'ritz_history_error' in locals():
    pd.DataFrame({
        'Epoch': range(len(ritz_history_error)),
        'Ritz_Error': ritz_history_error
    }).to_csv(os.path.join(CSV_DIR, f'convergence_ritz_{exp_name}.csv'), index=False)
df_conv.to_csv(os.path.join(CSV_DIR, f'convergence_{exp_name}.csv'), index=False)

# --- SUBMUESTREO ESPACIAL (x_plot tiene 5000 puntos originalmente) ---
step_sp = max(1, len(x_plot) // MAX_PTS)
idx_sp = list(range(0, len(x_plot), step_sp))
if idx_sp[-1] != len(x_plot) - 1: idx_sp.append(len(x_plot) - 1)

idx_sp = np.array(idx_sp)

# Extraer y convertir a numpy array
x_sub = np.array(x_plot).flatten()[idx_sp]
# 2. Final Error Side by Side
err_uzawa_flat = error_uzawa.flatten() if 'error_uzawa' in locals() else (u_exact_plot - u_accumulated).flatten()
df_final = pd.DataFrame({
    'x': x_sub,
    'Error_Uzawa': err_uzawa_flat[idx_sp]
})
if 'error_ritz' in locals():
    df_final['Error_Ritz'] = error_ritz.flatten()[idx_sp]
df_final.to_csv(os.path.join(CSV_DIR, f'final_error_{exp_name}.csv'), index=False)

# 3. Corrections (if available)
if len(history_data) > 1:
    p0 = history_data[0]['params']
    u_accum_temp = -eval_dd_net(history_data[0]['model'], p0, x_plot).flatten()
    
    for k in range(1, len(history_data)):
        prev_error = u_exact_plot.flatten() - u_accum_temp
        correction_val = -eval_dd_net(history_data[k]['model'], history_data[k]['params'], x_plot).flatten()
            
        df_corr = pd.DataFrame({
            'x': x_sub,
            'Error_prev': prev_error[idx_sp],
            'Correction': correction_val[idx_sp]
        })
        df_corr.to_csv(os.path.join(CSV_DIR, f'error_correction_{exp_name}_k{k}.csv'), index=False)
        u_accum_temp += correction_val

# 4. Spectral NCPSD (Submuestreo Ultra Agresivo de 450,000 -> ~300 puntos)
if 'spectral_history' in locals() and len(spectral_history) > 0:
    for i, data in enumerate(spectral_history):
        if isinstance(data, dict):
            freqs = data['freqs']
            amps = data['amps']
            s_val = data.get('s_val', -2)
        else:
            freqs, amps, kappa, s_val, label_name = data
            
        omegas = 2 * jnp.pi * freqs
        psd_weighted = (amps**2) * jnp.power(1.0 + omegas**2, s_val)
        total_power = jnp.sum(psd_weighted)
        
        if total_power > 1e-15:
            ncpsd = jnp.cumsum(psd_weighted) / total_power
            
            # Submuestreo de frecuencias
            step_freq = max(1, len(freqs) // MAX_PTS)
            idx_fq = list(range(0, len(freqs), step_freq))
            if idx_fq[-1] != len(freqs) - 1: idx_fq.append(len(freqs) - 1)
            
            df_ncpsd = pd.DataFrame({
                'Frequency': freqs[idx_fq],
                'NCPSD': np.array(ncpsd)[idx_fq] # Aseguramos que sea array de numpy/jax evaluable
            })
            df_ncpsd.to_csv(os.path.join(CSV_DIR, f'ncpsd_{exp_name}_phase{i}.csv'), index=False)

print(f"\n[SUCCESS] Archivos CSV submuestreados a ~{MAX_PTS} puntos y exportados a {CSV_DIR}")