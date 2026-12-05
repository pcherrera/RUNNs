#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_exp_strong_2d.py
====================
Section 5.4: Strong formulation: 2D Poisson problem.
Demonstrates passive variance reduction and convergence acceleration of the 
Ritz-Uzawa Strong (S1) scheme compared to a standard PINN baseline.

Equation:
    -\\Delta u = f(x, y)   in \\Omega = (-1, 1)^2
    u = 0                 on \\partial\\Omega

Manufactured Solution:
    u*(x, y) = sin(\\pi x) * sin(\\pi y)
    f(x, y)  = 2 \\pi^2 * sin(\\pi x) * sin(\\pi y)

Outputs:
    - convergence_pinn.csv / convergence_uzawa.csv (Figure 18)
    - grad_variance_pinn.csv / grad_variance.csv   (Figure 20)
    - heatmap_k0.csv, heatmap_k1.csv               (Figures 19 & 21)
    - heatmap_pinn.csv, solution_final.csv         (Figure 22)
"""

import os
import sys
import pickle
import jax
import jax.numpy as jnp
import numpy as np
import optax
import matplotlib.pyplot as plt
import pandas as pd

jax.config.update("jax_enable_x64", True)

# Ensure root is in path for imports
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from integration import MonteCarlo2D

# --- CONFIGURACIÓN GLOBAL ---
FORCE_RETRAIN = False
N_TEST = 100

# Directorios de salida
CSV_DIRS = [
    os.path.join(ROOT_DIR, "results", "strong_2d", "csv_data"),
]
CKPT_DIR = os.path.join(ROOT_DIR, "results", "strong_2d", "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)
for d in CSV_DIRS:
    os.makedirs(d, exist_ok=True)

# --- Red neuronal con JAX puro ---
def relu3(x):
    return jnp.power(jax.nn.relu(x), 3)

def tanh_act(x):
    return jnp.tanh(x)

class StrongNet2D:
    def __init__(self, n_fourier=64, sigma_ff=2.0, n_hidden=4, neurons=20, activation=tanh_act):
        self.n_fourier = n_fourier
        self.sigma_ff = sigma_ff
        self.n_hidden = n_hidden
        self.neurons = neurons
        self.activation = activation
        self.input_dim = 2 * n_fourier

    def _bc_envelope(self, xy):
        x, y = xy[0], xy[1]
        return (1.0 - x) * (1.0 + x) * (1.0 - y) * (1.0 + y)

    def init_params(self, key, k_min=1.0, k_max=10.0):
        keys = jax.random.split(key, self.n_hidden + 4)
        
        # Muestreo log-uniforme de frecuencias
        log_k_min = jnp.log(jnp.maximum(k_min, 1e-8))
        log_k_max = jnp.log(jnp.maximum(k_max, 1e-8))
        log_mags = jax.random.uniform(keys[1], shape=(self.n_fourier,), minval=log_k_min, maxval=log_k_max)
        kappas = jnp.exp(log_mags)
        
        # Pesos y Sesgos de Fourier entrenables (Wang et al.)
        W_in = jax.random.uniform(keys[0], shape=(2, self.n_fourier), minval=-1.0, maxval=1.0)
        b_in = jax.random.uniform(keys[1], shape=(self.n_fourier,), minval=-jnp.pi, maxval=jnp.pi)
        
        theta_H = [(W_in, b_in)]
        for i in range(self.n_hidden):
            in_dim = self.n_fourier if i == 0 else self.neurons
            std = jnp.sqrt(2.0 / (in_dim + self.neurons))
            W = jax.random.normal(keys[i+2], (in_dim, self.neurons)) * std
            b = jnp.zeros(self.neurons)
            theta_H.append((W, b))
            
        W_out = jnp.zeros((self.neurons, 1))
        return kappas, theta_H, W_out

    def forward(self, kappas, theta_H, W_out, xy):
        W_in, b_in = theta_H[0]
        z = kappas * jnp.dot(xy, W_in) + b_in
        h = jnp.sin(z)
        
        for W, b in theta_H[1:]:
            h = self.activation(jnp.dot(h, W) + b)
        out = jnp.dot(h, W_out).squeeze()
        return out * self._bc_envelope(xy)

    def laplacian(self, kappas, theta_H, W_out, xy):
        def u_scalar(z):
            return self.forward(kappas, theta_H, W_out, z)
            
        g = jax.grad(u_scalar)
        _, d_xx = jax.jvp(g, (xy,), (jnp.array([1.0, 0.0]),))
        _, d_yy = jax.jvp(g, (xy,), (jnp.array([0.0, 1.0]),))
        
        return d_xx[0] + d_yy[1]

def get_batch_fns(net):
    v_batch = jax.vmap(net.forward, in_axes=(None, None, None, 0))
    lap_batch = jax.vmap(net.laplacian, in_axes=(None, None, None, 0))
    return v_batch, lap_batch

def get_kappa_bounds_2d_ncpsd(residual_fn, a=-1.0, b=1.0, N=128, N_pad=None, low_perc=0.05, high_perc=0.75, s=0):
    # 1. Malla 2D
    x = jnp.linspace(a, b, N)
    dx = (b - a) / (N - 1)
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    pts = jnp.stack([X.ravel(), Y.ravel()], axis=-1)
    
    # 2. Evaluar residuo
    Z = residual_fn(pts).reshape(N, N)
    
    # 3. FFT 2D
    if N_pad is not None:
        fft_vals = jnp.fft.fft2(Z, s=(N_pad, N_pad))
        freqs = jnp.fft.fftfreq(N_pad, d=dx)
    else:
        fft_vals = jnp.fft.fft2(Z)
        freqs = jnp.fft.fftfreq(N, d=dx)
        
    FX, FY = jnp.meshgrid(freqs, freqs, indexing='ij')
    
    # 4. Magnitud Radial
    F_radial = jnp.sqrt(FX**2 + FY**2)
    omegas = 2 * jnp.pi * F_radial
    
    # 5. PSD de Sobolev
    psd = (jnp.abs(fft_vals)**2) * jnp.power(1.0 + omegas**2, s)
    
    # 6. Aplanar y ordenar por Frecuencia Radial
    F_flat = F_radial.flatten()
    psd_flat = psd.flatten()
    
    # Excluir la frecuencia 0 (DC)
    mask = F_flat > 1e-5
    F_flat = F_flat[mask]
    psd_flat = psd_flat[mask]
    
    sort_idx = jnp.argsort(F_flat)
    f_sorted = F_flat[sort_idx]
    psd_sorted = psd_flat[sort_idx]
    
    # 7. NCPSD
    cum_psd = jnp.cumsum(psd_sorted)
    total_power = cum_psd[-1]
    
    if total_power < 1e-15:
        return 1.0, 10.0
        
    ncpsd = cum_psd / total_power
    
    # 8. Interpolación y Mapeo a kappa
    f_min = jnp.interp(low_perc, ncpsd, f_sorted)
    f_max = jnp.interp(high_perc, ncpsd, f_sorted)
    
    k_min = 2 * jnp.pi * f_min
    k_max = 2 * jnp.pi * f_max
    
    return max(1.0, float(k_min)), max(float(k_min)*1.2, float(k_max))

EPOCHS_PHASE0 = 2000
EPOCHS_CORR   = 2000
LR_PHASE0     = 1e-3
LR_CORR       = 1e-3
RHO           = 1.0
UZAWA_ITERS   = 2

net = StrongNet2D(n_fourier=64, sigma_ff=2.0, n_hidden=4, neurons=20, activation=tanh_act)
v_batch, lap_batch = get_batch_fns(net)

def exact_fn(pts):
    return jnp.sin(jnp.pi * pts[:, 0]) * jnp.sin(jnp.pi * pts[:, 1])

def source_fn(pts):
    return 2.0 * (jnp.pi**2) * jnp.sin(jnp.pi * pts[:, 0]) * jnp.sin(jnp.pi * pts[:, 1])

xs = jnp.linspace(-1.0, 1.0, 50)
ys = jnp.linspace(-1.0, 1.0, 50)
XE, YE = jnp.meshgrid(xs, ys, indexing='ij')
eval_pts = jnp.stack([XE.ravel(), YE.ravel()], axis=-1)
u_exact_eval = exact_fn(eval_pts)
source_eval = source_fn(eval_pts)
w_eval = jnp.full((len(eval_pts),), (2.0 / 49.0)**2)

# Seminorma Laplaciana H2
lap_exact_eval = -source_eval # -f
lap_exact_norm = jnp.sqrt(jnp.sum(w_eval * lap_exact_eval**2))

def get_u_k_fn(accumulated):
    def u_k(pts):
        total = jnp.zeros(pts.shape[0])
        for kappas_j, theta_H_j, wo_j in accumulated:
            total += RHO * v_batch(kappas_j, theta_H_j, wo_j, pts)
        return total
    return u_k

def get_lap_u_k_fn(accumulated):
    def lap_u_k(pts):
        total = jnp.zeros(pts.shape[0])
        for kappas_j, theta_H_j, wo_j in accumulated:
            total += RHO * lap_batch(kappas_j, theta_H_j, wo_j, pts)
        return total
    return lap_u_k

# --- Entrenamiento Híbrido ---
def train_hybrid(kappas, theta_H, W_out, data_generator, lap_u_k_fn, epochs, lr, key, use_ls=True):
    optimizer = optax.adam(lr)
    opt_state = optimizer.init((theta_H, W_out))
    
    @jax.jit
    def ls_step(th, batch):
        pts, w = batch
        f_val = source_fn(pts)
        lap_u = lap_u_k_fn(pts)
        
        jac = jax.jacfwd(lap_batch, argnums=2)(kappas, th, jnp.zeros_like(W_out), pts)
        B_phi = jac.reshape(pts.shape[0], -1) 
        
        b = -(lap_u + f_val)
        
        A = jnp.einsum('k,ki,kj->ij', w, B_phi, B_phi)
        rhs = jnp.einsum('k,k,ki->i', w, b, B_phi)
        
        jitter = 1e-10 * jnp.maximum(jnp.max(jnp.diag(A)), 1e-16)
        A_reg = A + jitter * jnp.eye(A.shape[0])
        
        new_W_out = jax.scipy.linalg.solve(A_reg, rhs, assume_a='pos')
        return new_W_out.reshape(-1, 1)

    @jax.jit
    def adam_step(th, wo, opt_state, batch):
        pts, w = batch
        f_val = source_fn(pts)
        lap_u = lap_u_k_fn(pts)
        
        def loss_fn(params):
            th_, wo_ = params
            lap_delta = lap_batch(kappas, th_, wo_, pts)
            residual = lap_delta + lap_u + f_val
            return jnp.sum(w * residual**2)
            
        loss_val, grads = jax.value_and_grad(loss_fn)((th, wo))
        updates, new_opt_state = optimizer.update(grads, opt_state)
        new_th = jax.tree_util.tree_map(lambda p, u: p + u, th, updates[0])
        new_wo = wo + updates[1]
        return new_th, new_wo, new_opt_state, loss_val

    @jax.jit
    def compute_rel_error(th, wo):
        lap_delta = lap_batch(kappas, th, wo, eval_pts)
        lap_u = lap_u_k_fn(eval_pts)
        lap_total = lap_u + lap_delta
        err_sq = jnp.sum(w_eval * (lap_total - lap_exact_eval)**2)
        return jnp.sqrt(err_sq) / lap_exact_norm * 100.0

    @jax.jit
    def compute_grad_variance(th, wo, keys_50):
        def single_batch_grad(th_, wo_, batch):
            pts, w = batch
            f_val = source_fn(pts)
            lap_u = lap_u_k_fn(pts)
            def loss_fn(p):
                p_h, p_o = p
                lap_delta = lap_batch(kappas, p_h, p_o, pts)
                residual = lap_delta + lap_u + f_val
                return jnp.sum(w * residual**2)
            return jax.grad(loss_fn)((th_, wo_))
            
        batches = jax.vmap(data_generator)(keys_50)
        grads = jax.vmap(single_batch_grad, in_axes=(None, None, 0))(th, wo, batches)
        
        def tree_var_sum(g):
            return jnp.sum(jnp.var(g, axis=0))
            
        ph_vars = jax.tree_util.tree_map(tree_var_sum, grads[0])
        wo_var = tree_var_sum(grads[1])
        return sum(jax.tree_util.tree_leaves(ph_vars)) + wo_var

    history_err = []
    history_var = []
    history_var_epochs = []
    err = 0.0
    
    for epoch in range(epochs):
        key, subkey = jax.random.split(key)
        pts, w = data_generator(subkey)
        
        # 1. LS Step
        if use_ls:
            W_out_ls = ls_step(theta_H, (pts, w))
            if not jnp.isnan(W_out_ls).any():
                W_out = W_out_ls
            
        # 2. Evaluate (Every 10 epochs)
        if epoch % 10 == 0:
            err = compute_rel_error(theta_H, W_out)
            history_err.append(float(err))
            
        # 2.5 Variance Tracking (Every 50 epochs)
        if epoch % 50 == 0:
            key, var_key = jax.random.split(key)
            keys_50 = jax.random.split(var_key, 50)
            var_val = compute_grad_variance(theta_H, W_out, keys_50)
            history_var.append(float(var_val))
            history_var_epochs.append(epoch)
            
        # 3. Adam Step
        theta_H, W_out, opt_state, loss_val = adam_step(theta_H, W_out, opt_state, (pts, w))
        
        if (epoch + 1) % 100 == 0:
            print(f"    Epoch {epoch+1:4d}/{epochs} - Loss: {float(loss_val):.4e} - Rel Err: {float(err):.2f}%", flush=True)

    # Final LS step
    if use_ls:
        key, subkey = jax.random.split(key)
        pts, w = data_generator(subkey)
        W_out_ls = ls_step(theta_H, (pts, w))
        if not jnp.isnan(W_out_ls).any():
            W_out = W_out_ls
        
    return theta_H, W_out, history_err, history_var, history_var_epochs

def main():
    print("\n=========================================================")
    print("Running Experiment 5.4: 2D Strong Poisson (LS/Adam & Variance)")
    print("=========================================================")
    
    def lap_zero_fn(pts):
        return jnp.zeros(pts.shape[0])

    mc = MonteCarlo2D(Nx=55, Ny=55, P=0)

    # Checkpoint paths
    ckpt_pinn = os.path.join(CKPT_DIR, "pinn_baseline.pkl")
    ckpt_0    = os.path.join(CKPT_DIR, "phase_0.pkl")

    key_master = jax.random.PRNGKey(42)
    key_init_pinn_uzawa, key_train_pinn_uzawa = jax.random.split(key_master)
    _, subkey = jax.random.split(key_init_pinn_uzawa)

    # --- PINN BASELINE ---
    print("\n--- 1. PINN Baseline (2000 Epochs) ---")
    EPOCHS_TOTAL_PINN = EPOCHS_PHASE0 + UZAWA_ITERS * EPOCHS_CORR
    if os.path.exists(ckpt_pinn) and not FORCE_RETRAIN:
        print("  > Cargando PINN Baseline desde checkpoint...")
        with open(ckpt_pinn, "rb") as f:
            kappas_pinn, theta_H_pinn, wo_pinn, hist_pinn, var_pinn, var_ep_pinn = pickle.load(f)
    else:
        kappas_pinn, theta_H_pinn, wo_pinn = net.init_params(subkey, k_min=1.0, k_max=10.0)
        theta_H_pinn, wo_pinn, hist_pinn, var_pinn, var_ep_pinn = train_hybrid(
            kappas_pinn, theta_H_pinn, wo_pinn, mc, lap_zero_fn, EPOCHS_TOTAL_PINN, LR_PHASE0, key_train_pinn_uzawa, use_ls=True
        )
        with open(ckpt_pinn, "wb") as f:
            pickle.dump((kappas_pinn, theta_H_pinn, wo_pinn, hist_pinn, var_pinn, var_ep_pinn), f)

    # --- UZAWA PHASE 0 ---
    print("\n--- 2. Uzawa Phase 0 (u^0) ---")
    key, subkey = jax.random.split(key_init_pinn_uzawa)
    if os.path.exists(ckpt_0) and not FORCE_RETRAIN:
        print("  > Cargando Fase 0 desde checkpoint...")
        with open(ckpt_0, "rb") as f:
            kappas0, theta_H0, wo0, hist_u0, var_u0, var_ep_u0 = pickle.load(f)
    else:
        kappas0, theta_H0, wo0 = net.init_params(subkey, k_min=1.0, k_max=10.0)
        theta_H0, wo0, hist_u0, var_u0, var_ep_u0 = train_hybrid(
            kappas0, theta_H0, wo0, mc, lap_zero_fn, EPOCHS_PHASE0, LR_PHASE0, key_train_pinn_uzawa, use_ls=True
        )
        with open(ckpt_0, "wb") as f:
            pickle.dump((kappas0, theta_H0, wo0, hist_u0, var_u0, var_ep_u0), f)

    accumulated = [(kappas0, theta_H0, wo0 / RHO)] 
    hist_uzawa = hist_u0.copy()

    # --- UZAWA ITERATIONS ---
    delta_visualizations = []
    mesh_sizes = [75, 95]

    for k in range(UZAWA_ITERS):
        print(f"\n--- 3. Uzawa Iteration k={k+1} (Correction delta^{k}) ---")
        lap_u_k = get_lap_u_k_fn(accumulated)
        u_k_eval = get_u_k_fn(accumulated)(eval_pts)
        e_k_eval = u_exact_eval - u_k_eval
        
        def residual_k_fn(pts):
            return get_lap_u_k_fn(accumulated)(pts) + source_fn(pts)
            
        if k == 0:
            N_kappa = 128
            N_pad_kappa = None
            low_p = 0.05
        else:
            N_kappa = 256
            N_pad_kappa = 1024
            low_p = 0.01

        k_min_k, k_max_k = get_kappa_bounds_2d_ncpsd(
            residual_fn=residual_k_fn,
            a=-1.0, b=1.0, N=N_kappa, N_pad=N_pad_kappa, low_perc=low_p, high_perc=0.75, s=0
        )
        print(f"  > NCPSD Bounds: kappa in [{k_min_k:.2f}, {k_max_k:.2f}]")
        
        ckpt_k = os.path.join(CKPT_DIR, f"phase_{k+1}.pkl")
        if os.path.exists(ckpt_k) and not FORCE_RETRAIN:
            print(f"  > Cargando Fase {k+1} desde checkpoint...")
            with open(ckpt_k, "rb") as f:
                kappas_k, theta_H_k, wo_k, hist_k, var_k, var_ep_k, delta_vis_k = pickle.load(f)
                delta_visualizations.append(delta_vis_k)
        else:
            key_init_k = jax.random.PRNGKey(123 + k)
            net_k = StrongNet2D(n_fourier=64, sigma_ff=2.0, n_hidden=4, neurons=20, activation=tanh_act)
            kappas_k, theta_H_k, wo_k = net_k.init_params(key_init_k, k_min=k_min_k, k_max=k_max_k)
            
            current_lr = LR_CORR
            N_k = mesh_sizes[min(k, len(mesh_sizes)-1)]
            mc_k = MonteCarlo2D(Nx=N_k, Ny=N_k, P=0)
            print(f"  > Densidad de integración: {N_k}x{N_k} ({N_k**2} puntos)")
            
            theta_H_k, wo_k, hist_k, var_k, var_ep_k = train_hybrid(
                kappas_k, theta_H_k, wo_k, mc_k, lap_u_k, EPOCHS_CORR, current_lr, key_train_pinn_uzawa, use_ls=True
            )
            
            delta_k_eval = v_batch(kappas_k, theta_H_k, wo_k, eval_pts)
            r_true_eval = lap_u_k(eval_pts) + source_fn(eval_pts)
            r_approx_eval = - lap_batch(kappas_k, theta_H_k, wo_k, eval_pts)
            delta_vis_k = (e_k_eval, delta_k_eval, r_true_eval, r_approx_eval, k, var_k, var_ep_k)
            delta_visualizations.append(delta_vis_k)
            
            with open(ckpt_k, "wb") as f:
                pickle.dump((kappas_k, theta_H_k, wo_k, hist_k, var_k, var_ep_k, delta_vis_k), f)
        
        accumulated.append((kappas_k, theta_H_k, wo_k))
        hist_uzawa.extend(hist_k)

    # --- Evaluaciones Finales ---
    epochs_pinn = np.arange(0, len(hist_pinn)) * 10
    epochs_uzawa = np.arange(0, len(hist_uzawa)) * 10

    full_var_history = list(var_u0)
    full_var_epochs = list(var_ep_u0)
    offset = EPOCHS_PHASE0
    for idx, item in enumerate(delta_visualizations):
        _, _, _, _, k_idx, v_k, v_ep_k = item
        full_var_history.extend(v_k)
        full_var_epochs.extend([e + offset for e in v_ep_k])
        offset += EPOCHS_CORR

    u_final = get_u_k_fn(accumulated)(eval_pts)
    u_pinn_eval = v_batch(kappas_pinn, theta_H_pinn, wo_pinn, eval_pts)
    error_pinn = u_exact_eval - u_pinn_eval

    # --- DataFrames a Guardar ---
    df_conv_pinn = pd.DataFrame({'Epoch': epochs_pinn, 'Error_H2': hist_pinn})
    df_conv_uzawa = pd.DataFrame({'Epoch': epochs_uzawa, 'Error_H2': hist_uzawa})
    df_var = pd.DataFrame({'Epoch': full_var_epochs, 'Variance': full_var_history})
    df_var_pinn = pd.DataFrame({'Epoch': var_ep_pinn, 'Variance': var_pinn})
    
    df_pinn_err = pd.DataFrame({
        'x': XE.ravel(),
        'y': YE.ravel(),
        'error_pinn': error_pinn.ravel()
    })
    
    df_sol = pd.DataFrame({
        'x': XE.ravel(),
        'y': YE.ravel(),
        'u_exact': u_exact_eval.ravel(),
        'u_pred': u_final.ravel(),
        'error': (u_exact_eval - u_final).ravel()
    })

    # Guardar en todas las rutas requeridas
    print("\n--- Guardando archivos CSV ---")
    for out_dir in CSV_DIRS:
        os.makedirs(out_dir, exist_ok=True)
        df_conv_pinn.to_csv(os.path.join(out_dir, "convergence_pinn.csv"), index=False)
        df_conv_uzawa.to_csv(os.path.join(out_dir, "convergence_uzawa.csv"), index=False)
        df_var.to_csv(os.path.join(out_dir, "grad_variance.csv"), index=False)
        df_var_pinn.to_csv(os.path.join(out_dir, "grad_variance_pinn.csv"), index=False)
        df_pinn_err.to_csv(os.path.join(out_dir, "heatmap_pinn.csv"), index=False, sep='\t')
        df_sol.to_csv(os.path.join(out_dir, "solution_final.csv"), index=False, sep='\t')
        
        # Heatmaps para cada k
        for _, (e_k, d_k, r_true, r_approx, k, _, _) in enumerate(delta_visualizations):
            df_heat = pd.DataFrame({
                'x': XE.ravel(),
                'y': YE.ravel(),
                'error_u': e_k.ravel(),
                'delta': (d_k * RHO).ravel(),
                'residual_true': r_true.ravel(),
                'residual_approx': r_approx.ravel()
            })
            df_heat.to_csv(os.path.join(out_dir, f"heatmap_k{k}.csv"), index=False, sep='\t')
            
        print(f"  [OK] CSVs exportados a {out_dir}")

    print("\n=========================================================")
    print("Experiment 5.4 finished successfully!")
    print("=========================================================")

if __name__ == "__main__":
    main()
