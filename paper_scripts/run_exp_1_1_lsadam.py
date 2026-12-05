import sys; import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ritz_uzawa2.py
Actualizado con Cuadratura Dinámica y Búsqueda Empírica de Frecuencias (Initialization.pdf)
"""

import os
import time
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from fourier_utils import dominant_frequency_analysis
from fourier_utils import get_kappa_bounds_cumulative

# --- PARÁMETRO DE CONFIGURACIÓN ---
PLOTS_FLAG = "exp.2.1" 

# Configuración de backend
os.environ["KERAS_BACKEND"] = "jax"
import keras

# Importaciones locales
from integration import MonteCarlo1D as MC1D, make_data_generator, make_dual_data_generator
from losses import RitzLSGDModel, WeakUzawaLSGDModel
from models import u_net, HybridSirenNet
from callbacks import LossVarianceCallback, GradientVarianceCallback 

# --- CONFIGURACIÓN ESTILOS PLOT ---
plt.rc('font', family='serif', size=12)
plt.rc('lines', linewidth=1.5)
plt.rc('axes', grid=True)

# --- PARÁMETROS DEL PROBLEMA ---
LOW_PERC = 0.05
HIGH_PERC = 0.95
SOBOLEV_S = -1
DOMAIN_A = -1.0
DOMAIN_B = 1.0
P_ORDER = 3

# =============================================================================
# 1. CONFIGURACIÓN DE CUADRATURA DINÁMICA (SCHEDULES)
# =============================================================================
K_ADAM_SCHEDULE = [9000, 9000, 9000, 9000]
K_LS_SCHEDULE   = [3*3000, 3*3000, 3*3000, 3*3000, 3*3000, 3*3000]

def get_mc_configs(step_idx):
    idx_adam = min(step_idx, len(K_ADAM_SCHEDULE) - 1)
    idx_ls   = min(step_idx, len(K_LS_SCHEDULE) - 1)
    
    k_adam = K_ADAM_SCHEDULE[idx_adam]
    k_ls   = K_LS_SCHEDULE[idx_ls]
    
    print(f"   > [Cuadratura Dinámica] Paso {step_idx}: K_ADAM={k_adam}, K_LS={k_ls}")
    
    config_adam = MC1D(K=k_adam, A=DOMAIN_A, B=DOMAIN_B, P=P_ORDER)
    config_ls   = MC1D(K=k_ls,   A=DOMAIN_A, B=DOMAIN_B, P=P_ORDER)
    
    return config_adam, config_ls


# CONFIGURACIÓN DE ENTRENAMIENTO
UZAWA_ITERATIONS = 2
EPOCHS = [1000] + [1000, 1000]

VAR_FREQ = 10000       
VAR_SAMPLES = 3
JITTER_RATIO = [1e-11] + [1e-11, 5.56e-13, 1e-11, 1e-11, 1e-11]

N_LAYERS_u0 = 1
N_NEURONS = [30]
N_SIREN_NEURONS = [30] + [30, 30, 30, 30, 30]
N_SIREN_LAYERS = 1

STEPS_PER_EPOCH = 1
VERBOSE = 0
USE_LS = True
USE_JACOBI = True

c = 1
LEARNING_RATE = [1e-2, 1e-3, 1e-3]

EXACT = lambda x : jnp.sin(c*jnp.pi*x)
EXACT_PRIME = lambda x : (c*jnp.pi)*jnp.cos(c*jnp.pi*x)
SOURCE_ORIGINAL = lambda x : (c * jnp.pi)**2 * jnp.sin(c*jnp.pi*x)

# --- PREPARAR DATOS DE VALIDACIÓN ---
key_val = jax.random.PRNGKey(42)
MC_CONFIG_VAL = MC1D(K=3*1000, A=DOMAIN_A, B=DOMAIN_B, P=P_ORDER)
val_points, val_weights = MC_CONFIG_VAL(key_val)
val_du_exact = EXACT_PRIME(val_points)
val_norm_exact_sq = jnp.sum(val_weights * jnp.square(val_du_exact))

dummy_x = jnp.zeros((1, 1))

hidden_activation = jnp.tanh
first_kernel_initializer = "glorot_uniform"
first_bias_initializer= "glorot_uniform"
kernel_initializer = "glorot_uniform"
bias_initializer = "glorot_uniform"


# -----------------------------------------------------------------------------
# 2. ENTRENAMIENTO MODELO DE REFERENCIA (RITZ ESTÁNDAR)
# -----------------------------------------------------------------------------
print("\n" + "="*50)
print(" COMPARATIVA: ENTRENANDO MODELO RITZ ESTÁNDAR")
print("="*50)

config_adam_ritz, config_ls_ritz = get_mc_configs(0)
keras.utils.set_random_seed(42)

def f_source_fn(x): 
    return SOURCE_ORIGINAL(x.reshape(-1, 1)).reshape(-1, 1)

(_, _, _), freqs_f, amps_f = dominant_frequency_analysis(f_source_fn, DOMAIN_A, DOMAIN_B, target_resolution=0.1)
k_min_ritz, k_max_ritz = get_kappa_bounds_cumulative(freqs_f, amps_f, low_perc=LOW_PERC, high_perc=HIGH_PERC, s=SOBOLEV_S)

TOTAL_EPOCHS_RITZ = sum(EPOCHS)
LR_RITZ = LEARNING_RATE[0] 

net_ritz = HybridSirenNet(
      A=DOMAIN_A, B=DOMAIN_B, N=N_SIREN_NEURONS[0], n_layers=N_SIREN_LAYERS, 
      kappa_min=k_min_ritz, kappa_max=k_max_ritz, seed=42,
      first_kernel_initializer=first_kernel_initializer, first_bias_initializer=first_bias_initializer, 
      hidden_activation=hidden_activation, kernel_initializer=kernel_initializer, bias_initializer=bias_initializer, use_fourier=True
)

model_ritz = RitzLSGDModel(
    mc_config=config_adam_ritz, 
    u_model=net_ritz, 
    source=SOURCE_ORIGINAL, 
    exact=EXACT, 
    mc_config_ls=config_ls_ritz, 
    jitter_ratio=JITTER_RATIO[0],
    use_ls=USE_LS,
    use_jacobi=USE_JACOBI
)
model_ritz.compile(learning_rate=LR_RITZ)
model_ritz(dummy_x) 


key_ritz_gen = jax.random.PRNGKey(42)
key_ritz_gen, subkey_ritz = jax.random.split(key_ritz_gen)
train_gen_ritz = make_dual_data_generator(config_adam_ritz, config_ls_ritz, subkey_ritz)

cb_ritz_var = LossVarianceCallback(mc_config=config_adam_ritz, frequency=VAR_FREQ, samples=VAR_SAMPLES, seed=9999)
cb_ritz_grad = GradientVarianceCallback(mc_config=config_adam_ritz, frequency=VAR_FREQ, samples=VAR_SAMPLES, seed=9999)

print(f" > Iniciando Ritz Estándar por {TOTAL_EPOCHS_RITZ} epochs...")
start_time_ritz = time.time()

hist_ritz = model_ritz.fit(
    train_gen_ritz, steps_per_epoch=STEPS_PER_EPOCH, epochs=TOTAL_EPOCHS_RITZ, verbose=VERBOSE, callbacks=[cb_ritz_var,cb_ritz_grad]
)

if USE_LS:
    ls_metrics_ritz = model_ritz.final_ls_correction()
    hist_ritz.history['relative_error'][-1] = ls_metrics_ritz['relative_error']
    hist_ritz.history['loss'][-1] = ls_metrics_ritz['loss']

end_time_ritz = time.time()
ritz_history_error = hist_ritz.history['relative_error']
ritz_var_history = cb_ritz_var.history_variance
ritz_var_epochs = cb_ritz_var.history_epochs
ritz_grad_history = cb_ritz_grad.history_grad_var

print(f" > Ritz Estándar Finalizado. Error Final: {ritz_history_error[-1]:.4f}%")

# -----------------------------------------------------------------------------
# 3. PROCESO ITERATIVO UZAWA (DINÁMICO)
# -----------------------------------------------------------------------------
print("\n" + "="*50)
print(" MÉTODO DE UZAWA (Empirical Initialization)")
print("="*50)

start_time_uzawa = time.time()
key_data_gen = jax.random.PRNGKey(42)

full_global_error_history = []
transition_points = [0]
history_data = [] 
cached_dd_funcs = []
cached_d_funcs = []
cached_val_funcs = []
current_accumulated_du_val = jnp.zeros_like(val_du_exact)
full_variance_history = []     
full_variance_epochs = []  
full_grad_variance_history = []
full_grad_variance_epochs = []    
full_grad_norm_history = []
current_total_epochs = 0       
fft_logs = []

# === PASO 0: BASE u0 ===
print("=== Iteración 0 (Base u0) ===")
mc_adam_0, mc_ls_0 = get_mc_configs(0)
keras.utils.set_random_seed(42)
print("   > [FFT Analysis] Analizando espectro de la fuente f para u0...")
k_min_0, k_max_0 = get_kappa_bounds_cumulative(freqs_f, amps_f, low_perc=LOW_PERC, high_perc=HIGH_PERC, s=SOBOLEV_S)
fft_logs.append((freqs_f, amps_f, k_max_0, SOBOLEV_S, "Epoch 0"))

net0 = HybridSirenNet(
      A=DOMAIN_A, B=DOMAIN_B, N=N_SIREN_NEURONS[0], n_layers=N_SIREN_LAYERS, 
      kappa_min=k_min_0, kappa_max=k_max_0, seed=42,
      first_kernel_initializer=first_kernel_initializer, first_bias_initializer=first_bias_initializer, 
      hidden_activation=hidden_activation, kernel_initializer=kernel_initializer, bias_initializer=bias_initializer, use_fourier=True
)

model0 = RitzLSGDModel(
    mc_adam_0, net0, SOURCE_ORIGINAL, EXACT, 
    mc_config_ls=mc_ls_0, jitter_ratio=JITTER_RATIO[0], 
    use_ls=USE_LS, use_jacobi=USE_JACOBI
)
model0.compile(learning_rate=LEARNING_RATE[0])
model0(dummy_x)


cb0_var = LossVarianceCallback(mc_adam_0, frequency=VAR_FREQ, samples=VAR_SAMPLES, seed=9999)
cb0_grad = GradientVarianceCallback(mc_adam_0, frequency=VAR_FREQ, samples=VAR_SAMPLES, seed=9999)

key_data_gen = jax.random.PRNGKey(42) 
key_data_gen, subkey_0 = jax.random.split(key_data_gen)
train_gen_0 = make_dual_data_generator(mc_adam_0, mc_ls_0, subkey_0)

hist0 = model0.fit(train_gen_0, steps_per_epoch=STEPS_PER_EPOCH, epochs=EPOCHS[0], verbose=VERBOSE, callbacks=[cb0_var,cb0_grad])
n_params_0 = sum([jnp.size(w) for w in model0.trainable_variables])
mean_grad_sq_0 = hist0.history['grads']
grad_norm_0 = [np.sqrt(m * n_params_0) for m in mean_grad_sq_0]
full_grad_norm_history.extend(grad_norm_0)

full_variance_history.extend(cb0_var.history_variance)
full_variance_epochs.extend([e + current_total_epochs for e in cb0_var.history_epochs])
full_grad_variance_history.extend(cb0_grad.history_grad_var)
full_grad_variance_epochs.extend([e + current_total_epochs for e in cb0_grad.history_epochs])
current_total_epochs += EPOCHS[0]

if USE_LS:
    ls_metrics = model0.final_ls_correction()
    hist0.history['loss'][-1] = ls_metrics['loss']
    hist0.history['relative_error'][-1] = ls_metrics['relative_error']

full_global_error_history.extend(hist0.history['relative_error'])
transition_points.append(len(full_global_error_history))

params0 = [jnp.array(w) for w in model0.trainable_variables]
ph0, pl0 = params0[:-1], params0[-1:]
history_data.append({
    'loss': hist0.history['loss'],
    'limit': -0.5 * val_norm_exact_sq, 
    'name': '$u^0$',
    'model': net0,
    'params': params0
})

u0_dd_fn = lambda x: net0.s_ddbwd(ph0, pl0, x.reshape(-1, 1)).reshape(-1, 1)
u0_d_fn  = lambda x: net0.s_dbwd(ph0, pl0, x.reshape(-1, 1)).reshape(-1, 1)
u0_val_fn = lambda x: net0.s_call(ph0, pl0, x.reshape(-1, 1)).reshape(-1, 1)

cached_dd_funcs.append(u0_dd_fn)
cached_d_funcs.append(u0_d_fn)
cached_val_funcs.append(u0_val_fn)

current_accumulated_du_val += net0.s_dbwd(ph0, pl0, val_points).reshape(-1, 1)
print(f"   > Error Global H1 Final $u^0$: {full_global_error_history[-1]:.4f}%")

def eval_net(net, params, x):
    ph, pl = params[:-1], params[-1:]
    return jax.vmap(lambda xi: net.s_call(ph, pl, xi))(x).reshape(-1,1)

def eval_d_fn(d_fn_candidate, x):
    if hasattr(d_fn_candidate, 'func'):
        fn_pure = d_fn_candidate.func
        ph = d_fn_candidate.args[0]
        pl = d_fn_candidate.args[1]
        return jax.vmap(lambda xi: fn_pure(ph, pl, xi))(x).reshape(-1, 1)
    else:
        return d_fn_candidate(x).reshape(-1, 1)

# === PASOS k: CORRECCIONES r_k ===
for k in range(UZAWA_ITERATIONS):
    phase_name = f"r^{k}" 
    print(f"=== Iteración {k+1} (Corrección {phase_name}) ===")
    
    mc_adam_k, mc_ls_k = get_mc_configs(k + 1)
    
    def current_u_prime_fn(x):
        total = jnp.zeros((x.shape[0], 1))
        for d_fn in cached_d_funcs: total += d_fn(x)
        return total
        
    print(f"   > [FFT Analysis] Analizando espectro para r^{k}...")
    def rk_source_fn(x):
        if k == 0:
            return -net0.s_ddbwd(ph0, pl0, x.reshape(-1, 1)).reshape(-1, 1) - f_source_fn(x)
        else:
            return eval_net(history_data[-1]['model'], history_data[-1]['params'], x.reshape(-1, 1)).reshape(-1, 1)

    # For r^0 we use s=-1 (since we are analyzing (u^0)''+f proxy). For r^k we use s=1.
    s_val = -1 if k == 0 else 1
    (_, _, _), freqs_rk, amps_rk = dominant_frequency_analysis(rk_source_fn, DOMAIN_A, DOMAIN_B, target_resolution=0.1)
    k_min_k, k_max_k = get_kappa_bounds_cumulative(freqs_rk, amps_rk, low_perc=LOW_PERC, high_perc=HIGH_PERC, s=s_val)
    fft_logs.append((freqs_rk, amps_rk, k_max_k, s_val, f"Epoch {k+1}"))

    net_k = HybridSirenNet(
          A=DOMAIN_A, B=DOMAIN_B, N=N_SIREN_NEURONS[k], n_layers=N_SIREN_LAYERS, 
          kappa_min=k_min_k, kappa_max=k_max_k, seed=123+k,
          first_kernel_initializer=first_kernel_initializer, first_bias_initializer=first_bias_initializer, 
          hidden_activation=hidden_activation, kernel_initializer=kernel_initializer, bias_initializer=bias_initializer, use_fourier=True
    )
    
    model_k = WeakUzawaLSGDModel(
        mc_config=mc_adam_k,       
        u_model=net_k, 
        source=SOURCE_ORIGINAL,      
        u_prime_fn=current_u_prime_fn, 
        exact=EXACT,
        mc_config_ls=mc_ls_k,      
        jitter_ratio=JITTER_RATIO[k+1],
        use_ls=USE_LS,
        use_jacobi=USE_JACOBI
    )       
    
    lr_idx = k + 1 if (k + 1) < len(LEARNING_RATE) else -1
    model_k.compile(learning_rate=LEARNING_RATE[lr_idx])
    model_k(dummy_x)


    cb_k_var = LossVarianceCallback(mc_adam_k, frequency=VAR_FREQ, samples=VAR_SAMPLES, seed=1000 + k + 1)
    cb_k_grad = GradientVarianceCallback(mc_adam_k, frequency=VAR_FREQ, samples=VAR_SAMPLES, seed=1000 + k + 1)

    key_data_gen, subkey = jax.random.split(key_data_gen)
    train_gen_k = make_dual_data_generator(mc_adam_k, mc_ls_k, subkey)

    ep_idx = k+1 if (k+1) < len(EPOCHS) else -1
    hist_k = model_k.fit(train_gen_k, steps_per_epoch=STEPS_PER_EPOCH, epochs=EPOCHS[ep_idx], verbose=VERBOSE, callbacks=[cb_k_var, cb_k_grad])
    
    n_params_k = sum([jnp.size(w) for w in model_k.trainable_variables])
    mean_grad_sq_k = hist_k.history['grads']
    grad_norm_k = [np.sqrt(m * n_params_k) for m in mean_grad_sq_k]
    full_grad_norm_history.extend(grad_norm_k)
    
    full_variance_history.extend(cb_k_var.history_variance)
    full_variance_epochs.extend([e + current_total_epochs for e in cb_k_var.history_epochs])
    full_grad_variance_history.extend(cb_k_grad.history_grad_var)
    full_grad_variance_epochs.extend([e + current_total_epochs for e in cb_k_grad.history_epochs])
    current_total_epochs += EPOCHS[ep_idx]
    
    if USE_LS:
        ls_metrics = model_k.final_ls_correction()
        hist_k.history['loss'][-1] = ls_metrics['loss']
        hist_k.history['relative_error'][-1] = ls_metrics['relative_error']
        
    full_global_error_history.extend(hist_k.history['relative_error'])
    transition_points.append(len(full_global_error_history))
    
    current_error_prime = val_du_exact - current_accumulated_du_val
    norm_error_sq = jnp.sum(val_weights * jnp.square(current_error_prime))
    params_k = [jnp.array(w) for w in model_k.trainable_variables]
    ph_k, pl_k = params_k[:-1], params_k[-1:]
    
    history_data.append({
        'loss': hist_k.history['loss'],
        'limit': -0.5 * norm_error_sq,
        'name': f'${phase_name}$',
        'model': net_k,
        'params': params_k
    })
    
    rk_dd_fn = jax.tree_util.Partial(net_k.s_ddbwd, params_k)
    cached_dd_funcs.append(rk_dd_fn)    
    rk_d_fn  = jax.tree_util.Partial(net_k.s_dbwd, ph_k, pl_k)
    cached_d_funcs.append(rk_d_fn)
    rk_val_fn = jax.tree_util.Partial(net_k.s_call, ph_k, pl_k)
    cached_val_funcs.append(rk_val_fn)

    current_accumulated_du_val += net_k.s_dbwd(ph_k, pl_k, val_points).reshape(-1, 1)
    print(f"   > Error Global acumulado tras {phase_name}: {full_global_error_history[-1]:.4f}%")

end_time_uzawa = time.time()
print(f" > [TIME] Tiempo Uzawa: {end_time_uzawa - start_time_uzawa:.4f}s")

# -----------------------------------------------------------------------------
# 4. PLOTTING 
# -----------------------------------------------------------------------------
x_plot = jnp.linspace(DOMAIN_A, DOMAIN_B, 6000).reshape(-1, 1)
u_exact_val = EXACT(x_plot)
du_exact_val = EXACT_PRIME(x_plot)

# -----------------------------------------------------------------------------
# GRAPH 1: CONVERGENCE (Uzawa vs Ritz)
# -----------------------------------------------------------------------------
print(" > Plotting Convergence...")
plt.figure(figsize=(6, 4))
x_axis = range(0, len(full_global_error_history))
x_axis_ritz = range(0, len(ritz_history_error))

plt.loglog(x_axis, full_global_error_history, 'b--', linewidth=2, label='Uzawa')
plt.loglog(x_axis_ritz, ritz_history_error, 'r--', linewidth=2., alpha=0.8, label='Ritz')

plt.axvline(x=EPOCHS[0], color='black', linestyle=':', alpha=0.6, label=r'$u^{k+1} \leftarrow u^k+r^k$')
for boundary in transition_points[:-1]:
    if boundary > 0:
        plt.axvline(x=boundary, color='black', linestyle=':', alpha=0.6)

plt.xlabel("Epochs", fontsize=12)
plt.ylabel(r'Relative $H^1_0$ Error (%)', fontsize=10)
plt.title(r"Uzawa vs Ritz Convergence", fontsize=12)
plt.tick_params(axis='y', labelsize=12)
plt.tick_params(axis='x', labelsize=12)
plt.grid(True, which="both", ls="--", alpha=0.4)
plt.legend(loc='best', fontsize=12)
plt.tight_layout()






# -----------------------------------------------------------------------------
# GRAPH 3: LOSS vs LIMIT 
# -----------------------------------------------------------------------------
print(" > Plotting Loss vs Limit...")
num_steps = len(history_data)
cols = 3
rows = int(np.ceil(num_steps / cols))
plt.figure(figsize=(6 * cols, 4 * rows))

for i, data in enumerate(history_data):
    ax = plt.subplot(rows, cols, i+1)
    loss_hist = jnp.array(data['loss'])
    final_loss_val = loss_hist[-1]
    limit = data['limit']
    name = data['name']
    epochs = range(1, len(loss_hist) + 1)
    
    ax.plot(epochs, loss_hist-limit, label=f'Loss {name}: -{final_loss_val:.2e} ', color='blue', linewidth=1.5)
    ax.axhline(y=limit, color='r', linestyle='--', label=f'Limit: -{limit:.2e}', linewidth=1.5)
    ax.set_yscale('log')
    
    ax.set_title(f'Training Phase: {name}', fontsize=20)
    ax.set_xlabel('Epoch', fontsize=20)
    ylab = r'$\mathcal{L}(u)-\min_u \mathcal{L}(u)$' if i == 0 else rf'$\mathcal{{L}}_{{{i-1}}}(r)-\min_r \mathcal{{L}}_{{{i-1}}}(r) $'
    ax.set_ylabel(ylab, fontsize=20)
    
    ax.tick_params(axis='both', labelsize=20)
    ax.legend(loc='best', fontsize=20)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)

plt.tight_layout()



# -----------------------------------------------------------------------------
# GRAPH 4: FINAL ERROR COMPARISON (SIDE BY SIDE)
# -----------------------------------------------------------------------------
print(" > Plotting Final Errors (Side by Side)...")
params_ritz = [jnp.array(w) for w in model_ritz.trainable_variables]
u_ritz = eval_net(net_ritz, params_ritz, x_plot) 

p0 = history_data[0]['params']
u_accumulated = eval_net(history_data[0]['model'], p0, x_plot)
for k in range(1, len(history_data)):
    u_accumulated += eval_net(history_data[k]['model'], history_data[k]['params'], x_plot)

error_ritz_val = u_exact_val - u_ritz
error_uzawa_val = u_exact_val - u_accumulated

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(x_plot, error_ritz_val, 'r-', linewidth=1.5, alpha=0.9, label='Error Ritz')
axes[0].set_title(r"Final Error: Ritz ($u - u_{Ritz}$)", fontsize=16)
axes[0].set_xlabel(r"$x$", fontsize=16)
axes[0].set_ylabel(r"Pointwise Error", fontsize=16)
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(loc='best', fontsize=12)
axes[0].ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)

axes[1].plot(x_plot, error_uzawa_val, 'b-', linewidth=1.5, alpha=0.9, label='Error Uzawa')
axes[1].set_title(r"Final Error: Uzawa ($u - u^k$)", fontsize=16)
axes[1].set_xlabel(r"$x$", fontsize=16)
axes[1].set_ylabel(r"Pointwise Error", fontsize=16)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(loc='best', fontsize=12)
axes[1].ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)

plt.tight_layout()



# =============================================================================
# CSV EXPORT FOR PGFPLOTS
# =============================================================================
import pandas as pd
import os

CSV_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(CSV_DIR, exist_ok=True)
exp_name = "exp_1_1_lsadam"

# 1. Convergence (Relative Error)
df_conv = pd.DataFrame({
    'Epoch': range(len(full_global_error_history)),
    'Uzawa_Error': full_global_error_history
})
if 'ritz_history_error' in locals():
    df_conv_ritz = pd.DataFrame({
        'Epoch': range(len(ritz_history_error)),
        'Ritz_Error': ritz_history_error
    })
    df_conv_ritz.to_csv(os.path.join(CSV_DIR, f'convergence_ritz_{exp_name}.csv'), index=False)

df_conv.to_csv(os.path.join(CSV_DIR, f'convergence_{exp_name}.csv'), index=False)

# 2. Final Error Side by Side
df_final = pd.DataFrame({
    'x': x_plot.flatten(),
    'Error_Uzawa': error_uzawa_val.flatten() if 'error_uzawa_val' in locals() else (u_exact_val - u_accumulated).flatten()
})
if 'error_ritz_val' in locals():
    df_final['Error_Ritz'] = error_ritz_val.flatten()

df_final.to_csv(os.path.join(CSV_DIR, f'final_error_{exp_name}.csv'), index=False)

# 3. Corrections (if available)
if len(history_data) > 1:
    # Obtener parámetros de u^0
    p0 = history_data[0]['params']
    ph0, pl0 = p0[:-1], p0[-1:]
    
    # Valores acumulados iniciales (predicción y derivada de u^0)
    u_accum_temp = eval_net(history_data[0]['model'], p0, x_plot).flatten()
    u_accum_der_temp = history_data[0]['model'].s_dbwd(ph0, pl0, x_plot).flatten()
    
    for k in range(1, len(history_data)):
        # 1. Error previo (función y derivada)
        prev_error = u_exact_val.flatten() - u_accum_temp
        prev_error_der = du_exact_val.flatten() - u_accum_der_temp
        
        # 2. Corrección actual (función y derivada)
        pk = history_data[k]['params']
        ph_k, pl_k = pk[:-1], pk[-1:]
        
        correction_val = eval_net(history_data[k]['model'], pk, x_plot).flatten()
        correction_der = history_data[k]['model'].s_dbwd(ph_k, pl_k, x_plot).flatten()
            
        # 3. Guardar todo en el DataFrame
        df_corr = pd.DataFrame({
            'x': x_plot.flatten(),
            'Error_prev': prev_error,
            'Correction': correction_val,
            'Error_prev_der': prev_error_der,
            'Correction_der': correction_der
        })
        df_corr.to_csv(os.path.join(CSV_DIR, f'error_correction_{exp_name}_k{k}.csv'), index=False)
        
        # 4. Actualizar los acumuladores para la siguiente fase
        u_accum_temp += correction_val
        u_accum_der_temp += correction_der

# 4. Spectral NCPSD (if fft_logs is available)
if 'fft_logs' in locals() and len(fft_logs) > 0:
    for i, data in enumerate(fft_logs):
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
            df_ncpsd = pd.DataFrame({
                'Frequency': freqs,
                'NCPSD': ncpsd
            })
            df_ncpsd.to_csv(os.path.join(CSV_DIR, f'ncpsd_{exp_name}_phase{i}.csv'), index=False)

print(f"\n[SUCCESS] CSV files for {exp_name} exported to {CSV_DIR}")
