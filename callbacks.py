#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Callbacks personalizados para el entrenamiento Ritz-Uzawa.
"""

import jax
import jax.numpy as jnp
import keras
import os

# Aseguramos consistencia con la precisión
keras.config.set_floatx("float64")

# =============================================================================
# 1. CALLBACK ORIGINAL (H1 / Derivadas) - NO TOCADO
# =============================================================================
class GlobalH1ErrorCallback(keras.callbacks.Callback):
    """
    Calcula el error relativo H1 Global simulando un paso 'Post-LS'.
    Ideal para problemas Ritz estándar donde se minimiza la energía.
    """
    
    def __init__(self, accumulated_du_values, u_net_object, points, weights, du_exact, norm_exact_sq):
        super().__init__()
        self.acc_du = accumulated_du_values
        self.u_net = u_net_object
        self.points = points
        self.weights = weights
        self.du_exact = du_exact
        self.norm_exact_sq = norm_exact_sq
        self.history_error = []

        # --- Función JIT para calcular error ---
        def _compute_error_pure(params_h, params_l, accumulated, pts, wts, exact, norm_sq):
            # 1. Calcular derivada del modelo actual (r_k o u_0)
            du_current = self.u_net.s_dbwd(params_h, params_l, pts).reshape(-1, 1)
            
            # 2. Sumar a lo acumulado de etapas anteriores
            du_total = accumulated + du_current
            
            # 3. Calcular diferencia con exacto
            diff = exact - du_total
            
            # 4. Norma Energía del error
            error_sq = jnp.sum(wts * jnp.square(diff))
                                    
            # 5. Error Relativo (%)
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
        
        if logs is not None:
             logs['val_error_H1'] = err_val


# =============================================================================
# 2. NUEVO CALLBACK ADICIONAL (L2 / Valores) - PARA UZAWA ULTRA-DÉBIL
# =============================================================================
class GlobalL2UzawaCallback(keras.callbacks.Callback):
    """
    Calcula el error relativo L2 Global sobre la solución u(x).
    Soporta la lógica Ultra-Débil donde u = u_prev - r''.
    
    Args:
        is_correction (bool): 
            - True: Calcula u_total = u_prev - Net''(x) (Uzawa Ultra-Weak)
            - False: Calcula u_total = u_prev + Net(x) (Ritz Adjoint / Standard)
    """
    
    def __init__(self, u_prev_values, u_net_object, points, weights, u_exact, norm_exact_sq, is_correction=False):
        super().__init__()
        self.u_prev = u_prev_values
        self.u_net = u_net_object
        self.points = points
        self.weights = weights
        self.u_exact = u_exact
        self.norm_exact_sq = norm_exact_sq
        self.is_correction = is_correction
        self.history_error = []

        # --- Función JIT para calcular error L2 ---
        def _compute_metric_stateless(params_h, params_l, u_prev, pts, wts, exact, norm_sq):
            full_params = params_h + params_l
            
            if self.is_correction:
                # MODO UZAWA: u_new = u_prev - r''
                r_dd_pred = self.u_net.s_ddbwd(full_params, pts).reshape(-1, 1)
                u_total = u_prev - r_dd_pred
            else:
                # MODO ESTÁNDAR: u_new = u_prev + u_net
                # Nota: s_call usa argumentos separados (hidden, linear)
                u_pred = self.u_net.s_call(params_h, params_l, pts).reshape(-1, 1)
                u_total = u_prev + u_pred
            
            diff = exact - u_total
            error_sq = jnp.sum(wts * jnp.square(diff))
            return 100.0 * jnp.sqrt(error_sq / (norm_sq + 1e-16))

        self._compute_jit = jax.jit(_compute_metric_stateless)

    def on_epoch_end(self, epoch, logs=None):
        current_vars = [v.value for v in self.model.trainable_variables]
        params_h = current_vars[:-1]
        current_linear_weights = current_vars[-1] 
        
        # Simulación LS en validación
        try:
            new_linear_weights = self.model.solve_least_squares(params_h, self.points, self.weights)
            
            # Protección contra NaNs
            if jnp.any(jnp.isnan(new_linear_weights)):
                params_l_to_use = [current_linear_weights]
            else:
                params_l_to_use = [new_linear_weights]
        except Exception:
            params_l_to_use = [current_linear_weights]
        
        # Calcular Error
        rel_err = self._compute_jit(
            params_h, 
            params_l_to_use, 
            self.u_prev, 
            self.points, 
            self.weights, 
            self.u_exact, 
            self.norm_exact_sq
        )
        
        err_val = float(rel_err)
        self.history_error.append(err_val)
        
        if logs is not None:
             logs['val_error_L2'] = err_val


# =============================================================================
# 3. CALLBACK DE VARIANZA - NO TOCADO
# =============================================================================
class LossVarianceCallback(keras.callbacks.Callback):
    """
    Calcula la varianza empírica del Loss cada 'frequency' epochs.
    """
    def __init__(self, mc_config, frequency=100, samples=50, seed=12345):
        super().__init__()
        self.mc = mc_config
        self.freq = frequency
        self.samples = samples
        self.key = jax.random.PRNGKey(seed)
        
        self.history_variance = []
        self.history_epochs = []
        self._jit_loss = None

    def on_train_begin(self, logs=None):
        if hasattr(self.model, 'compute_loss_for_adam'):
            self._jit_loss = jax.jit(self.model.compute_loss_for_adam)
        else:
            print("Warning: Model does not have compute_loss_for_adam. Variance callback might fail.")

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.freq != 0:
            return

        current_vars = [v.value for v in self.model.trainable_variables]
        params_h = current_vars[:-1]
        params_l = current_vars[-1:]

        loss_values = []
        for _ in range(self.samples):
            self.key, subkey = jax.random.split(self.key)
            points, weights = self.mc(subkey)
            val = self._jit_loss(params_h, params_l, points, weights)
            loss_values.append(val)
            
        variance = jnp.var(jnp.array(loss_values))
        self.history_variance.append(float(variance))
        self.history_epochs.append(epoch + 1)
        
class EigenvalueMonitorCallback(keras.callbacks.Callback):
    """
    Monitorea la estabilidad de la matriz de LS al inicio de cada epoch.
    Considera si el precondicionador de Jacobi está activo o no.
    """
    def __init__(self, points, weights, use_jacobi_flag, frequency=10):
        super().__init__()
        self.points = points
        self.weights = weights
        self.use_jacobi = use_jacobi_flag # Flag booleano
        self.freq = frequency
        self.history_max_ev = []
        self.history_cond = []

        # Función JIT para extraer métricas
        def _get_matrix_stats(params_h):
            # 1. Construir matriz base B
            d_phi = self.model.u_net.s_dfwd_vect(params_h, self.points)
            w = self.weights.reshape(-1, 1).squeeze()
            B = jnp.einsum('k,ki,kj->ij', w, d_phi, d_phi)
            
            # 2. Aplicar Jacobi solo si el flag está activo
            # Usamos jax.lax.cond para que el JIT respete la lógica del flag
            def apply_jacobi(mat):
                diag_B = jnp.diag(mat)
                scales = jnp.sqrt(jnp.maximum(diag_B, 1e-12))
                return mat / jnp.outer(scales, scales)

            def no_precond(mat):
                return mat

            B_final = jax.lax.cond(self.use_jacobi, apply_jacobi, no_precond, B)
            
            # 3. Métricas espectrales
            evs = jnp.linalg.eigvalsh(B_final)
            l_max = evs[-1]
            l_min = jnp.maximum(evs[0], 1e-16)
            
            return l_max, l_max / l_min

        self._compute_stats_jit = jax.jit(_get_matrix_stats)

    def on_epoch_begin(self, epoch, logs=None):
        if epoch % self.freq != 0:
            return

        # Capturamos las variables del modelo (usando la API de Keras 3/JAX)
        # En RitzLSGDModel, trainable_variables[0:-1] son los parámetros de la red
        current_vars = [v.value for v in self.model.trainable_variables]
        params_h = current_vars[:-1] 

        l_max, cond = self._compute_stats_jit(params_h)
        
        self.history_max_ev.append(float(l_max))
        self.history_cond.append(float(cond))

        # Imprimir para ver el progreso en la consola
        status = "Jacobi ON" if self.use_jacobi else "Jacobi OFF"
        print(f"\n[Epoch {epoch}] {status} -> λ_max: {l_max:.4e} | Cond: {cond:.2e}")
        
        
class GradientVarianceCallback(keras.callbacks.Callback):
    """
    Calcula la varianza empírica del Gradiente de la Loss cada 'frequency' epochs.
    Realiza múltiples muestreos Monte Carlo (sin actualizar pesos) para estimar
    la varianza del vector gradiente.
    
    Métrica reportada: Traza de la matriz de covarianza (suma de las varianzas de cada componente).
    """
    def __init__(self, mc_config, frequency=100, samples=50, seed=12345):
        super().__init__()
        self.mc = mc_config
        self.freq = frequency
        self.samples = samples
        self.key = jax.random.PRNGKey(seed)
        
        self.history_grad_var = []
        self.history_epochs = []
        self._jit_grad = None

    def on_train_begin(self, logs=None):
        if hasattr(self.model, 'compute_loss_for_adam'):
            # Creamos una función JIT que calcula el gradiente completo (hidden + linear)
            # respecto a los parámetros, usando la función de loss estándar del modelo.
            def full_grad_fn(p_h, p_l, pts, wts):
                # argnums=(0, 1) deriva respecto a params_hidden y params_linear
                return jax.grad(self.model.compute_loss_for_adam, argnums=(0, 1))(p_h, p_l, pts, wts)
            
            self._jit_grad = jax.jit(full_grad_fn)
        else:
            print("Warning: Model does not have compute_loss_for_adam. GradientVarianceCallback might fail.")

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.freq != 0:
            return

        # 1. Obtener parámetros actuales (Snapshot)
        current_vars = [v.value for v in self.model.trainable_variables]
        # Asumimos la estructura: [hidden_layers..., linear_layer]
        params_h = current_vars[:-1]
        params_l = current_vars[-1:]

        grad_vectors = []

        # 2. Muestreo Monte Carlo repetido
        for _ in range(self.samples):
            self.key, subkey = jax.random.split(self.key)
            points, weights = self.mc(subkey)
            
            # Calcular gradientes para este batch
            g_h, g_l = self._jit_grad(params_h, params_l, points, weights)
            
            # Aplanar la estructura de árboles (listas de arrays) a un único vector plano 1D
            leaves_h, _ = jax.tree_util.tree_flatten(g_h)
            leaves_l, _ = jax.tree_util.tree_flatten(g_l)
            
            # Concatenar todos los componentes (ravel asegura que sean planos)
            flat_grad = jnp.concatenate([jnp.ravel(l) for l in leaves_h + leaves_l])
            grad_vectors.append(flat_grad)
            
        # 3. Calcular Estadísticas
        # Stackear: (Samples, Num_Params)
        grad_matrix = jnp.stack(grad_vectors)
        
        # Varianza Total = Suma de las varianzas de cada peso individual (Traza de Covarianza)
        # axis=0 calcula la varianza a través de los samples
        total_variance = jnp.sum(jnp.var(grad_matrix, axis=0))
        
        val = float(total_variance)
        self.history_grad_var.append(val)
        self.history_epochs.append(epoch + 1)
        
        # Registrar en logs para que aparezca en la barra de progreso o TensorBoard
        if logs is not None:
             logs['grad_var'] = val
             
        # Opcional: Imprimir en consola para monitoreo inmediato
        # print(f" [GradVar] Epoch {epoch+1}: {val:.4e}")