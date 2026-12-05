import sys; import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import time
import jax
import jax.numpy as jnp
import pandas as pd
import numpy as np

# Configuración de backend
os.environ["KERAS_BACKEND"] = "jax"
import keras

# Importaciones locales
from integration import MonteCarlo1D as MC1D, make_dual_data_generator
from losses import RitzLSGDModel, WeakUzawaLSGDModel
from models import HybridSirenNet
from callbacks import GlobalH1ErrorCallback

# --- PARÁMETROS DEL PROBLEMA ---
LOW_PERC = 0.05
HIGH_PERC = 0.95
SOBOLEV_S = -1
DOMAIN_A = -1.0
DOMAIN_B = 1.0
P_ORDER = 3
c = 1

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

# Configuración de red y optimización
N_SIREN_NEURONS = 30
N_SIREN_LAYERS = 1
LEARNING_RATE = [1e-3, 1e-3, 1e-3, 1e-3, 1e-3]
EPOCHS = [1000, 1000, 1000, 1000, 1000]  # u0, r0, r1, r2, r3
UZAWA_ITERATIONS = 4      # 4 corrections: r0, r1, r2, r3

# Frecuencias fijas para simplicidad en c=1
k_min_0, k_max_0 = 1.0, 5.0

# Callback personalizado que tiene soporte para rho
class GlobalH1ErrorCallbackWithRho(keras.callbacks.Callback):
    def __init__(self, accumulated_du_values, u_net_object, points, weights, du_exact, norm_exact_sq, rho):
        super().__init__()
        self.acc_du = accumulated_du_values
        self.u_net = u_net_object
        self.points = points
        self.weights = weights
        self.du_exact = du_exact
        self.norm_exact_sq = norm_exact_sq
        self.rho = rho
        self.history_error = []

        def _compute_error_pure(params_h, params_l, accumulated, pts, wts, exact, norm_sq):
            du_current = self.u_net.s_dbwd(params_h, params_l, pts).reshape(-1, 1)
            # Apply rho to the current correction
            du_total = accumulated + self.rho * du_current
            diff = exact - du_total
            error_sq = jnp.sum(wts * jnp.square(diff))
            return 100.0 * jnp.sqrt(error_sq / (norm_sq + 1e-16))

        self._compute_jit = jax.jit(_compute_error_pure)

    def on_epoch_end(self, epoch, logs=None):
        current_vars = [v.value for v in self.model.trainable_variables]
        params_h = current_vars[:-1]
        current_linear_weights = current_vars[-1] 
        
        # Simulación LS
        new_linear_weights = self.model.solve_least_squares(params_h, self.points, self.weights)
        
        if jnp.any(jnp.isnan(new_linear_weights)):
            params_l_to_use = [current_linear_weights]
        else:
            params_l_to_use = [new_linear_weights]
        
        rel_err = self._compute_jit(
            params_h, 
            params_l_to_use, 
            self.acc_du, 
            self.points, 
            self.weights, 
            self.du_exact, 
            self.norm_exact_sq
        )
        
        err_val = float(rel_err)
        self.history_error.append(err_val)

# Valores de rho a estudiar
rho_list = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5]
results = {}

for rho in rho_list:
    print(f"\n=========================================")
    print(f" Corriendo Uzawa con rho = {rho}")
    print(f"=========================================")
    
    # Reiniciar semillas
    keras.utils.set_random_seed(42)
    key_data_gen = jax.random.PRNGKey(42)
    
    # Cuadratura
    mc_adam = MC1D(K=9000, A=DOMAIN_A, B=DOMAIN_B, P=P_ORDER)
    mc_ls   = MC1D(K=9000, A=DOMAIN_A, B=DOMAIN_B, P=P_ORDER)
    
    # Acumulador
    current_accumulated_du_val = jnp.zeros_like(val_du_exact)
    error_history = []
    
    # --- PASO 0: BASE u0 ---
    net0 = HybridSirenNet(
        A=DOMAIN_A, B=DOMAIN_B, N=N_SIREN_NEURONS, n_layers=N_SIREN_LAYERS, 
        kappa_min=k_min_0, kappa_max=k_max_0, seed=42, use_fourier=True
    )
    model0 = RitzLSGDModel(
        mc_adam, net0, SOURCE_ORIGINAL, EXACT, 
        mc_config_ls=mc_ls, jitter_ratio=1e-11, 
        use_ls=True, use_jacobi=True
    )
    model0.compile(learning_rate=LEARNING_RATE[0])
    model0(dummy_x)
    
    cb0 = GlobalH1ErrorCallback(
        accumulated_du_values=current_accumulated_du_val, 
        u_net_object=net0, 
        points=val_points, 
        weights=val_weights, 
        du_exact=val_du_exact, 
        norm_exact_sq=val_norm_exact_sq
    )
    
    key_data_gen, subkey_0 = jax.random.split(key_data_gen)
    train_gen_0 = make_dual_data_generator(mc_adam, mc_ls, subkey_0)
    
    model0.fit(train_gen_0, steps_per_epoch=1, epochs=EPOCHS[0], verbose=0, callbacks=[cb0])
    
    # Aplicar LS final para u0
    ls_metrics = model0.final_ls_correction()
    cb0.history_error[-1] = ls_metrics['relative_error']
    error_history.extend(cb0.history_error)
    
    params0 = [jnp.array(w) for w in model0.trainable_variables]
    ph0, pl0 = params0[:-1], params0[-1:]
    
    # u0' acumulado (sin factor rho)
    current_accumulated_du_val += net0.s_dbwd(ph0, pl0, val_points).reshape(-1, 1)
    
    # Funciones de derivadas acumuladas para las siguientes correcciones
    cached_d_funcs = [lambda x: net0.s_dbwd(ph0, pl0, x.reshape(-1, 1)).reshape(-1, 1)]
    
    # --- PASOS k: CORRECCIONES r_k ---
    for k in range(UZAWA_ITERATIONS):
        # Definir la derivada acumulada actual: u^k' = u0' + rho * sum(r^j')
        def make_u_prime_fn(funcs):
            return lambda x: jnp.sum(jnp.array([f(x) for f in funcs]), axis=0)
            
        current_u_prime_fn = make_u_prime_fn(list(cached_d_funcs))
        
        net_k = HybridSirenNet(
            A=DOMAIN_A, B=DOMAIN_B, N=N_SIREN_NEURONS, n_layers=N_SIREN_LAYERS, 
            kappa_min=k_min_0, kappa_max=k_max_0, seed=123+k, use_fourier=True
        )
        
        model_k = WeakUzawaLSGDModel(
            mc_config=mc_adam,       
            u_model=net_k, 
            source=SOURCE_ORIGINAL,      
            u_prime_fn=current_u_prime_fn, 
            exact=EXACT,
            mc_config_ls=mc_ls,      
            jitter_ratio=1e-11,
            use_ls=True,
            use_jacobi=True
        )
        model_k.compile(learning_rate=LEARNING_RATE[k+1])
        model_k(dummy_x)
        
        cb_k = GlobalH1ErrorCallbackWithRho(
            accumulated_du_values=current_accumulated_du_val, 
            u_net_object=net_k, 
            points=val_points, 
            weights=val_weights, 
            du_exact=val_du_exact, 
            norm_exact_sq=val_norm_exact_sq,
            rho=rho
        )
        
        key_data_gen, subkey = jax.random.split(key_data_gen)
        train_gen_k = make_dual_data_generator(mc_adam, mc_ls, subkey)
        
        model_k.fit(train_gen_k, steps_per_epoch=1, epochs=EPOCHS[k+1], verbose=0, callbacks=[cb_k])
        
        # LS final para r_k
        ls_metrics = model_k.final_ls_correction()
        ph_k = [v.value for v in model_k.trainable_variables[:-1]]
        pl_k = [v.value for v in model_k.trainable_variables[-1:]]
        
        du_pred_val = net_k.s_dbwd(ph_k, pl_k, val_points).reshape(-1, 1)
        du_total = current_accumulated_du_val + rho * du_pred_val
        final_err = 100.0 * jnp.sqrt(jnp.sum(val_weights * jnp.square(val_du_exact - du_total)) / (val_norm_exact_sq + 1e-16))
        
        cb_k.history_error[-1] = float(final_err)
        error_history.extend(cb_k.history_error)
        
        # Actualizar acumulador de validación
        current_accumulated_du_val += rho * du_pred_val
        
        # Añadir la derivada de la corrección multiplicada por rho al acumulador para la siguiente fase
        def make_rk_d_fn(n_net, params, r_factor):
            ph, pl = params[:-1], params[-1:]
            return lambda x: r_factor * n_net.s_dbwd(ph, pl, x.reshape(-1, 1)).reshape(-1, 1)
            
        cached_d_funcs.append(make_rk_d_fn(net_k, [jnp.array(w) for w in model_k.trainable_variables], rho))
        
        print(f"   > Iteración {k+1} Finalizada. Error acumulado actual: {final_err:.4f}%")
        
    results[rho] = error_history

# Exportar resultados a CSV
CSV_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(CSV_DIR, exist_ok=True)

for rho, error_history in results.items():
    df = pd.DataFrame({
        'Epoch': range(len(error_history)),
        'Error': error_history
    })
    df.to_csv(os.path.join(CSV_DIR, f'convergence_rho_{rho}.csv'), index=False)

print(f"\n[SUCCESS] Todos los CSVs se exportaron correctamente a {CSV_DIR}")
