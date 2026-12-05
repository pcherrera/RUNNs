import jax, os
os.environ["KERAS_BACKEND"] = "jax"
import jax.numpy as jnp
import keras
import jax.scipy.linalg
jax.config.update("jax_enable_x64", True)
keras.backend.set_floatx("float64")
from linear_solvers import solve_least_squares_jacobi_jitter
# %% Vainilla Ritz
class RitzModel(keras.Model):
    def __init__(self, mc_config, u_model, source, exact, **kwargs):
        super().__init__(**kwargs)
        self.u_net = u_model
        self.mc = mc_config       
        self.f = source           
        self.exact = exact        

    def call(self, inputs):
        return self.u_net(inputs)

    def compute_loss_and_updates(self, trainable_vars, non_trainable_vars, metrics_vars, 
                                 points, weights, training=False, optimizer_variables=None):
        
        params_hidden = trainable_vars[:-1] 
        params_linear = trainable_vars[-1:] 
   
        u_pred = self.u_net.s_call(params_hidden, params_linear, points).reshape(-1, 1)
        du_pred = self.u_net.s_dbwd(params_hidden, params_linear, points).reshape(-1, 1)
        
        f_val = self.f(points)
        integrand = 0.5 * jnp.square(du_pred) - (f_val * u_pred)
        loss = jnp.sum(weights * integrand)
        
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        du_exact = jax.vmap(grad_exact_fn)(points)
        
        error_sq = jnp.square(du_exact - du_pred)
        norm_error = jnp.sum(weights * error_sq)
        norm_exact_sq = jnp.sum(weights * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))
        
        return loss, (loss, norm_error, relative_error, non_trainable_vars, metrics_vars)
    
    def train_step(self, state, data):
        (trainable_variables, non_trainable_variables, optimizer_variables, metrics_variables) = state
        
        points, weights = data
        
        grad_fn = jax.value_and_grad(self.compute_loss_and_updates, argnums=0, has_aux=True)
        (loss, aux_data), grads = grad_fn(trainable_variables, non_trainable_variables, metrics_variables, points, weights)
        
        (_, norm_error, relative_error, new_non_trainable, new_metrics) = aux_data

        new_trainable, new_optimizer = self.optimizer.stateless_apply(optimizer_variables, grads, trainable_variables)

        grads_flat, _ = jax.tree_util.tree_flatten(grads)
        sum_sq_grads = jnp.sum(jnp.array([jnp.sum(jnp.square(g)) for g in grads_flat]))
        total_params = sum([g.size for g in grads_flat])
        mean_grad_sq = sum_sq_grads / total_params

        logs = {
            'loss': loss, 
            'error': norm_error,            
            'relative_error': relative_error, 
            'grads': mean_grad_sq           
        }
        
        return logs, (new_trainable, new_non_trainable, new_optimizer, new_metrics)

    def compile(self, learning_rate=1e-2, run_eagerly=False):
        super(RitzModel, self).compile(run_eagerly=run_eagerly)
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
# %% WeakUzawa
class WeakUzawa(keras.Model):
    def __init__(self, mc_config, u_model, source, u_prime_fn, exact, regularizer=1e-10, **kwargs):
        super().__init__(**kwargs)
        self.u_net = u_model
        self.mc = mc_config       
        self.f = source           
        self.exact = exact
        self.u_prime_fn = u_prime_fn # Función agnóstica para u_prev'

    def call(self, inputs):
        return self.u_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear_fixed, points, weights):
        # 1. Predicciones actuales (corrección r)
        u_pred = self.u_net.s_call(params_hidden, params_linear_fixed, points).reshape(-1, 1)
        du_pred = self.u_net.s_dbwd(params_hidden, params_linear_fixed, points).reshape(-1, 1)
        
        # 2. Datos externos
        f_val = self.f(points)
        du_prev = self.u_prime_fn(points).reshape(-1, 1) # Derivada acumulada anterior

        # 3. Funcional de Energía Modificado (Weak Uzawa)
        # L(r) = 0.5*(r')^2 + (u_prev' * r') - (f * r)
        integrand = 0.5 * jnp.square(du_pred) + (du_prev * du_pred) - (f_val * u_pred)
        
        return jnp.sum(weights * integrand)
    
    def train_step(self, state, data):
        (trainable_variables, non_trainable_variables, optimizer_variables, metrics_variables) = state
        
        points, weights = data
        
        grad_fn = jax.value_and_grad(self.compute_loss_and_updates, argnums=0, has_aux=True)
        (loss, aux_data), grads = grad_fn(trainable_variables, non_trainable_variables, metrics_variables, points, weights)
        
        (_, norm_error, relative_error, new_non_trainable, new_metrics) = aux_data

        new_trainable, new_optimizer = self.optimizer.stateless_apply(optimizer_variables, grads, trainable_variables)

        grads_flat, _ = jax.tree_util.tree_flatten(grads)
        sum_sq_grads = jnp.sum(jnp.array([jnp.sum(jnp.square(g)) for g in grads_flat]))
        total_params = sum([g.size for g in grads_flat])
        mean_grad_sq = sum_sq_grads / total_params

        logs = {
            'loss': loss, 
            'error': norm_error,            
            'relative_error': relative_error, 
            'grads': mean_grad_sq           
        }
        
        return logs, (new_trainable, new_non_trainable, new_optimizer, new_metrics)

    def compile(self, learning_rate=1e-2, run_eagerly=False):
        super(WeakUzawa, self).compile(run_eagerly=run_eagerly)
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)


# %% RitzLSGD
class RitzLSGDModel(keras.Model):
    def __init__(self, mc_config, u_model, source, exact, mc_config_ls=None, 
                 jitter_ratio=1e-12, use_ls=True, use_jacobi=True, error_integration_points=6000, **kwargs):
        super().__init__(**kwargs)
        self.u_net = u_model
        
        # Configuración principal (Gradientes/Adam)
        self.mc = mc_config       
        
        # Configuración específica para LS (si no se proporciona, usa la de Adam)
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        
        self.f = source           
        self.exact = exact
        self.jitter_ratio = jitter_ratio
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi
        
        # --- CONFIGURACIÓN PARA ERROR DETERMINISTA ---
        self.x_error_grid = jnp.linspace(self.mc.A, self.mc.B, error_integration_points).reshape(-1, 1)
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        self.du_exact_det = jax.vmap(grad_exact_fn)(self.x_error_grid)
        exact_sq = jnp.square(self.du_exact_det).squeeze()
        self.norm_exact_sq_det = jax.scipy.integrate.trapezoid(exact_sq, x=self.x_error_grid.squeeze())

    def call(self, inputs):
        return self.u_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        u_pred = self.u_net.s_call(params_hidden, params_linear, points).reshape(-1, 1)
        du_pred = self.u_net.s_dbwd(params_hidden, params_linear, points).reshape(-1, 1)
        f_val = self.f(points)
        integrand = 0.5 * jnp.square(du_pred) - (f_val * u_pred)
        return jnp.sum(weights * integrand)

    def solve_least_squares(self, params_hidden, points, weights):
        phi = self.u_net.s_call_vect(params_hidden, points)     
        d_phi = self.u_net.s_dfwd_vect(params_hidden, points)   
        f_vals = self.f(points).reshape(-1, 1)
        w = weights.reshape(-1, 1).squeeze()
        B = jnp.einsum('k,ki,kj->ij', w, d_phi, d_phi)
        F = jnp.einsum('k,k,ki->i', w, f_vals.squeeze(), phi)
        
        if self.use_jacobi:
            w_opt = solve_least_squares_jacobi_jitter(B, F, jitter_ratio=self.jitter_ratio)
        else:
            scale_proxy = jnp.max(jnp.diag(B))
            alpha = self.jitter_ratio * scale_proxy
            B_reg = B + alpha * jnp.eye(B.shape[0])
            w_opt = jax.scipy.linalg.solve(B_reg, F, assume_a='pos')
        return w_opt.reshape(-1, 1)

    def _compute_deterministic_error(self, params_hidden, params_linear):
        du_pred = self.u_net.s_dbwd(params_hidden, params_linear, self.x_error_grid).reshape(-1, 1)
        error_sq = jnp.square(self.du_exact_det - du_pred).squeeze()
        norm_error = jax.scipy.integrate.trapezoid(error_sq, x=self.x_error_grid.squeeze())
        relative_error = 100.0 * jnp.sqrt(norm_error / (self.norm_exact_sq_det + 1e-16))
        return norm_error, relative_error
            
    def final_ls_correction(self):
        current_vars = [v.value for v in self.trainable_variables]
        params_hidden = current_vars[:-1]
        old_linear_weights = current_vars[-1] 
        
        key_final = jax.random.key(99999)
        # USA self.mc_ls
        points, weights = self.mc_ls(key_final)
        
        new_linear_weights = self.solve_least_squares(params_hidden, points, weights)
        
        if jnp.any(jnp.isnan(new_linear_weights)):
            print("!!! WARNING: LS correction devolvió NaNs. Manteniendo pesos anteriores.")
            new_linear_weights = old_linear_weights
        else:
            self.trainable_variables[-1].assign(new_linear_weights)
            print(f"OK: Pesos lineales actualizados (Usando puntos LS). Norma: {jnp.linalg.norm(new_linear_weights):.4f}")
        
        norm_error, relative_error = self._compute_deterministic_error(params_hidden, [new_linear_weights])
        
        u_pred = self.u_net.s_call(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        f_vals = self.f(points).reshape(-1, 1)
        du_pred_stoch = self.u_net.s_dbwd(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        integrand = 0.5 * jnp.square(du_pred_stoch) - (f_vals * u_pred)
        loss_val = jnp.sum(weights * integrand)

        return {
            'loss': float(loss_val),
            'error': float(norm_error),
            'relative_error': float(relative_error)
        }
    
    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        
        # DESEMPAQUETADO DUAL
        (points_adam, weights_adam), (points_ls, weights_ls) = data

        params_hidden = trainable_vars[:-1]
        params_linear = trainable_vars[-1:] 
        
        # PASO 1: LS (con puntos LS)
        if self.use_ls:
            candidate_weights = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            is_nan = jnp.any(jnp.isnan(candidate_weights))
            safe_linear_weights = jnp.where(is_nan, params_linear[0], candidate_weights)
            current_params_linear = [safe_linear_weights]
        else:
            current_params_linear = params_linear

        # PASO 2: Métricas Deterministas
        norm_error, relative_error = self._compute_deterministic_error(params_hidden, current_params_linear)
        
        # Loss evaluada en puntos Adam
        u_pred_eval = self.u_net.s_call(params_hidden, current_params_linear, points_adam).reshape(-1, 1)
        f_vals_eval = self.f(points_adam).reshape(-1, 1)
        du_pred_eval = self.u_net.s_dbwd(params_hidden, current_params_linear, points_adam).reshape(-1, 1)
        integrand = 0.5 * jnp.square(du_pred_eval) - (f_vals_eval * u_pred_eval)
        loss_val_eval = jnp.sum(weights_adam * integrand)

        # PASO 3: Gradientes (con puntos Adam)
        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            _, grads_hidden = grad_fn(params_hidden, current_params_linear, points_adam, weights_adam)
            zeros_linear_grad = [jnp.zeros_like(w) for w in params_linear]
            grads_full = list(grads_hidden) + zeros_linear_grad
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            _, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)

        grads_flat, _ = jax.tree_util.tree_flatten(grads_full)
        sum_sq_grads = jnp.sum(jnp.array([jnp.sum(jnp.square(g)) for g in grads_flat]))
        total_params = sum([g.size for g in grads_flat])
        mean_grad_sq = sum_sq_grads / total_params

        vars_to_update = list(params_hidden) + list(params_linear)
        new_vars_full, new_optimizer_vars = self.optimizer.stateless_apply(
            optimizer_variables, grads_full, vars_to_update
        )
        
        new_params_hidden_adam = new_vars_full[:-1]
        if self.use_ls:
            final_trainable_vars = new_params_hidden_adam + current_params_linear
        else:
            final_trainable_vars = new_params_hidden_adam + new_vars_full[-1:]

        logs = {
            'loss': loss_val_eval, 
            'error': norm_error,
            'relative_error': relative_error,
            'grads': mean_grad_sq 
        }
        
        return logs, (final_trainable_vars, non_trainable_vars, new_optimizer_vars, metrics_variables)
        
    def compile(self, learning_rate=1e-2, run_eagerly=False):
        super(RitzLSGDModel, self).compile(run_eagerly=run_eagerly)
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

class StandardPINNs(keras.Model):
    """
    Modelo PINN estándar (Forma Fuerte) con soporte para Least Squares.
    Minimiza el residuo L2: || -u'' - f ||^2
    """
    def __init__(self, mc_config, u_model, source, exact_prime, 
                 mc_config_ls=None, jitter_ratio=1e-10, use_ls=True, use_jacobi=True, **kwargs):
        super().__init__(**kwargs)
        self.u_net = u_model
        self.mc = mc_config       
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        self.f = source           
        self.exact_prime = exact_prime
        self.jitter_ratio = jitter_ratio
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi

    def call(self, inputs):
        return self.u_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        d2u = self.u_net.s_ddbwd(params_hidden, params_linear, points).reshape(-1, 1)
        f_val = self.f(points).reshape(-1, 1)
        residual = -d2u - f_val
        return jnp.sum(weights * jnp.square(residual))

    def solve_least_squares(self, params_hidden, points, weights):
        # B_phi = -phi''
        d2_phi = self.u_net.s_ddfwd_vect(params_hidden, points)
        f_vals = self.f(points).reshape(-1, 1)
        w = weights.reshape(-1, 1).squeeze()

        B_phi = -d2_phi
        A = jnp.einsum('k,ki,kj->ij', w, B_phi, B_phi)
        b = jnp.einsum('k,k,ki->i', w, f_vals.squeeze(), B_phi)

        if self.use_jacobi:
            w_opt = solve_least_squares_jacobi_jitter(A, b, jitter_ratio=self.jitter_ratio)
        else:
            scale_proxy = jnp.maximum(jnp.max(jnp.diag(A)), 1e-16)
            alpha = self.jitter_ratio * scale_proxy
            A_reg = A + alpha * jnp.eye(A.shape[0])
            w_opt = jax.scipy.linalg.solve(A_reg, b, assume_a='pos')
            
        return w_opt.reshape(-1, 1)

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        (points_adam, weights_adam), (points_ls, weights_ls) = data

        params_hidden = trainable_vars[:-1]
        params_linear = trainable_vars[-1:] 
        
        if self.use_ls:
            candidate_weights = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            is_nan = jnp.any(jnp.isnan(candidate_weights))
            safe_linear_weights = jnp.where(is_nan, params_linear[0], candidate_weights)
            current_params_linear = [safe_linear_weights]
        else:
            current_params_linear = params_linear

        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            loss_val, grads_hidden = grad_fn(params_hidden, current_params_linear, points_adam, weights_adam)
            zeros_linear_grad = [jnp.zeros_like(w) for w in params_linear]
            grads_full = list(grads_hidden) + zeros_linear_grad
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            loss_val, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)
        
        # Error Relativo H1_0
        du_pred = self.u_net.s_dbwd(params_hidden, current_params_linear, points_adam).reshape(-1, 1)
        du_exact = self.exact_prime(points_adam).reshape(-1, 1)
        
        error_sq = jnp.square(du_exact - du_pred)
        norm_error = jnp.sum(weights_adam * error_sq)
        norm_exact_sq = jnp.sum(weights_adam * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))

        vars_to_update = list(params_hidden) + list(params_linear)
        new_vars_full, new_optimizer_vars = self.optimizer.stateless_apply(
            optimizer_variables, grads_full, vars_to_update
        )
        new_params_hidden_adam = new_vars_full[:-1]
        
        if self.use_ls:
            final_trainable_vars = new_params_hidden_adam + current_params_linear
        else:
            final_trainable_vars = new_params_hidden_adam + new_vars_full[-1:]

        # Metrics logging
        grads_flat, _ = jax.tree_util.tree_flatten(grads_full)
        sum_sq_grads = jnp.sum(jnp.array([jnp.sum(jnp.square(g)) for g in grads_flat]))
        total_params = sum([g.size for g in grads_flat])
        mean_grad_sq = sum_sq_grads / total_params

        logs = {
            'loss': loss_val, 
            'error': norm_error,
            'relative_error': relative_error,
            'grads': mean_grad_sq
        }
        
        return logs, (final_trainable_vars, non_trainable_vars, new_optimizer_vars, metrics_variables)

    def final_ls_correction(self):
        current_vars = [v.value for v in self.trainable_variables]
        params_hidden = current_vars[:-1]
        old_linear_weights = current_vars[-1] 
        
        key_final = jax.random.key(99999)
        points, weights = self.mc_ls(key_final)
        
        new_linear_weights = self.solve_least_squares(params_hidden, points, weights)
        if jnp.any(jnp.isnan(new_linear_weights)):
            print("!!! WARNING: LS correction devolvió NaNs. Manteniendo pesos anteriores.")
            new_linear_weights = old_linear_weights
        else:
            self.trainable_variables[-1].assign(new_linear_weights)
            print(f"OK: Pesos lineales actualizados (Usando puntos LS). Norma: {jnp.linalg.norm(new_linear_weights):.4f}")

        # Métricas
        du_pred = self.u_net.s_dbwd(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        du_exact = self.exact_prime(points).reshape(-1, 1)
        error_sq = jnp.square(du_exact - du_pred)
        norm_error = jnp.sum(weights * error_sq)
        norm_exact_sq = jnp.sum(weights * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))
        
        loss_val = self.compute_loss_for_adam(params_hidden, [new_linear_weights], points, weights)

        return {
            'loss': float(loss_val),
            'error': float(norm_error),
            'relative_error': float(relative_error)
        }

    def compile(self, learning_rate=1e-2, run_eagerly=False):
        super().compile(run_eagerly=run_eagerly)
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        
# %% WeakUzawasLSGD
class WeakUzawaLSGDModel(keras.Model):
    def __init__(self, mc_config, u_model, source, u_prime_fn, exact, 
                 mc_config_ls=None,
                 jitter_ratio=1e-10, use_ls=True, use_jacobi=True, **kwargs):
        super().__init__(**kwargs)
        self.u_net = u_model
        self.mc = mc_config       
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        self.f = source           
        self.exact = exact
        self.u_prime_fn = u_prime_fn 
        self.jitter_ratio = jitter_ratio
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi

    def call(self, inputs):
        return self.u_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        u_pred = self.u_net.s_call(params_hidden, params_linear, points).reshape(-1, 1)
        du_pred = self.u_net.s_dbwd(params_hidden, params_linear, points).reshape(-1, 1)
        f_val = self.f(points)
        du_prev = self.u_prime_fn(points).reshape(-1, 1)
        integrand = 0.5 * jnp.square(du_pred) + (du_prev * du_pred) - (f_val * u_pred)
        return jnp.sum(weights * integrand)

    def solve_least_squares(self, params_hidden, points, weights):
        phi = self.u_net.s_call_vect(params_hidden, points)      
        d_phi = self.u_net.s_dfwd_vect(params_hidden, points)    
        f_vals = self.f(points).reshape(-1, 1)
        du_prev = self.u_prime_fn(points).reshape(-1, 1)
        w = weights.reshape(-1, 1).squeeze()     

        B = jnp.einsum('k,ki,kj->ij', w, d_phi, d_phi)
        F_source = jnp.einsum('k,k,ki->i', w, f_vals.squeeze(), phi)
        F_correction = jnp.einsum('k,k,ki->i', w, du_prev.squeeze(), d_phi)
        F = F_source - F_correction

        if self.use_jacobi:
            w_opt = solve_least_squares_jacobi_jitter(B, F, jitter_ratio=self.jitter_ratio)
        else:
            scale_proxy = jnp.max(jnp.diag(B))
            alpha = self.jitter_ratio * scale_proxy
            B_reg = B + alpha * jnp.eye(B.shape[0])
            w_opt = jax.scipy.linalg.solve(B_reg, F, assume_a='pos')
            
        return w_opt.reshape(-1, 1)
    
    def final_ls_correction(self):
        current_vars = [v.value for v in self.trainable_variables]
        params_hidden = current_vars[:-1]
        old_linear_weights = current_vars[-1] 
        
        key_final = jax.random.key(99999)
        # USAR self.mc_ls
        points, weights = self.mc_ls(key_final)
        
        new_linear_weights = self.solve_least_squares(params_hidden, points, weights)
        
        if jnp.any(jnp.isnan(new_linear_weights)):
            print("!!! WARNING: La solución de Least Squares devolvió NaNs. SE OMITE la actualización de pesos.")
            weights_to_use = old_linear_weights
        else:
            self.trainable_variables[-1].assign(new_linear_weights)
            print(f"OK: Pesos lineales (Weak Uzawa) actualizados. Norma: {jnp.linalg.norm(new_linear_weights):.4f}")
            weights_to_use = new_linear_weights
        
        du_pred = self.u_net.s_dbwd(params_hidden, [weights_to_use], points).reshape(-1, 1)
        du_prev = self.u_prime_fn(points).reshape(-1, 1)
        
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        du_exact = jax.vmap(grad_exact_fn)(points)
        
        total_du_estimated = du_prev + du_pred
        error_sq = jnp.square(du_exact - total_du_estimated)
        norm_error = jnp.sum(weights * error_sq) 
        norm_exact_sq = jnp.sum(weights * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))
        
        u_pred = self.u_net.s_call(params_hidden, [weights_to_use], points).reshape(-1, 1)
        f_vals = self.f(points).reshape(-1, 1)
        integrand = 0.5 * jnp.square(du_pred) + (du_prev * du_pred) - (f_vals * u_pred)
        loss_val = jnp.sum(weights * integrand)

        return {
            'loss': float(loss_val),
            'error': float(norm_error),
            'relative_error': float(relative_error)
        }

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        
        # DESEMPAQUETADO DUAL
        (points_adam, weights_adam), (points_ls, weights_ls) = data

        params_hidden = trainable_vars[:-1]
        params_linear = trainable_vars[-1:] 
        
        # PASO 1: LS (con puntos LS)
        if self.use_ls:
            candidate_weights = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            is_nan = jnp.any(jnp.isnan(candidate_weights))
            safe_linear_weights = jnp.where(is_nan, params_linear[0], candidate_weights)
            current_params_linear = [safe_linear_weights]
        else:
            current_params_linear = params_linear

        # PASO 2: Gradientes (con puntos Adam)
        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            loss_val, grads_hidden = grad_fn(params_hidden, current_params_linear, points_adam, weights_adam)
            zeros_linear_grad = [jnp.zeros_like(w) for w in params_linear]
            grads_full = list(grads_hidden) + zeros_linear_grad
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            loss_val, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)
        
        # PASO 3: Métricas (Evaluadas en puntos Adam)
        du_pred = self.u_net.s_dbwd(params_hidden, current_params_linear, points_adam).reshape(-1, 1)
        du_prev = self.u_prime_fn(points_adam).reshape(-1, 1)
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        du_exact = jax.vmap(grad_exact_fn)(points_adam)
        
        total_du = du_prev + du_pred
        error_sq = jnp.square(du_exact - total_du)
        norm_error = jnp.sum(weights_adam * error_sq)
        norm_exact_sq = jnp.sum(weights_adam * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))

        # PASO 4: Actualización Adam
        vars_to_update = list(params_hidden) + list(params_linear)
        new_vars_full, new_optimizer_vars = self.optimizer.stateless_apply(
            optimizer_variables, grads_full, vars_to_update
        )
        new_params_hidden_adam = new_vars_full[:-1]
        
        if self.use_ls:
            final_trainable_vars = new_params_hidden_adam + current_params_linear
        else:
            final_trainable_vars = new_params_hidden_adam + new_vars_full[-1:]

        grads_flat, _ = jax.tree_util.tree_flatten(grads_full)
        sum_sq_grads = jnp.sum(jnp.array([jnp.sum(jnp.square(g)) for g in grads_flat]))
        total_params = sum([g.size for g in grads_flat])
        mean_grad_sq = sum_sq_grads / total_params

        logs = {
            'loss': loss_val, 
            'error': norm_error,
            'relative_error': relative_error,
            'grads': mean_grad_sq
        }
        
        return logs, (final_trainable_vars, non_trainable_vars, new_optimizer_vars, metrics_variables)

    def compile(self, learning_rate=1e-2, run_eagerly=False):
        super(WeakUzawaLSGDModel, self).compile(run_eagerly=run_eagerly)
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

class StrongUzawaLSGDModel(keras.Model):
    """
    Modelo Uzawa especializado para la Formulación Fuerte (Strong Form - Approach 1 S1).
    Minimiza el residuo fuerte en L2: L(\delta) = || B\delta + B(u_prev) - f ||_{L^2}^2
    Asume el operador de Poisson 1D: B(u) = -u''
    """
    def __init__(self, mc_config, u_model, source, u_prev_dd_fn, u_prev_d_fn, exact_prime, 
                 mc_config_ls=None, jitter_ratio=1e-10, use_ls=True, use_jacobi=True, **kwargs):
        super().__init__(**kwargs)
        self.u_net = u_model
        self.mc = mc_config       
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        self.f = source           
        self.u_prev_dd_fn = u_prev_dd_fn 
        self.u_prev_d_fn = u_prev_d_fn   
        self.exact_prime = exact_prime
        self.jitter_ratio = jitter_ratio
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi

    def call(self, inputs):
        return self.u_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        d2_delta = self.u_net.s_ddbwd(params_hidden, params_linear, points).reshape(-1, 1)
        f_val = self.f(points).reshape(-1, 1)
        d2_u_prev = self.u_prev_dd_fn(points).reshape(-1, 1)
        
        B_delta = -d2_delta
        B_u_prev = -d2_u_prev
        
        residual = B_delta + B_u_prev - f_val
        
        # Rescale del residuo (opcional, como en el PDF para normalización)
        residual_prev = B_u_prev - f_val
        normalization = jnp.sum(weights * jnp.square(residual_prev)) + 1e-12
        
        return jnp.sum(weights * jnp.square(residual)) / normalization

    def solve_least_squares(self, params_hidden, points, weights):
        d2_phi = self.u_net.s_ddfwd_vect(params_hidden, points)
        f_vals = self.f(points).reshape(-1, 1)
        d2_u_prev = self.u_prev_dd_fn(points).reshape(-1, 1)
        w = weights.reshape(-1, 1).squeeze()

        B_phi = -d2_phi
        B_u_prev = -d2_u_prev

        A = jnp.einsum('k,ki,kj->ij', w, B_phi, B_phi)
        residual_prev = f_vals.squeeze() - B_u_prev.squeeze()
        b = jnp.einsum('k,k,ki->i', w, residual_prev, B_phi)

        if self.use_jacobi:
            w_opt = solve_least_squares_jacobi_jitter(A, b, jitter_ratio=self.jitter_ratio)
        else:
            scale_proxy = jnp.maximum(jnp.max(jnp.diag(A)), 1e-16)
            alpha = self.jitter_ratio * scale_proxy
            A_reg = A + alpha * jnp.eye(A.shape[0])
            w_opt = jax.scipy.linalg.solve(A_reg, b, assume_a='pos')
            
        return w_opt.reshape(-1, 1)

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        
        # Desempaquetado dual (puntos de Adam vs puntos de LS)
        (points_adam, weights_adam), (points_ls, weights_ls) = data

        params_hidden = trainable_vars[:-1]
        params_linear = trainable_vars[-1:] 
        
        if self.use_ls:
            candidate_weights = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            is_nan = jnp.any(jnp.isnan(candidate_weights))
            safe_linear_weights = jnp.where(is_nan, params_linear[0], candidate_weights)
            current_params_linear = [safe_linear_weights]
        else:
            current_params_linear = params_linear

        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            loss_val, grads_hidden = grad_fn(params_hidden, current_params_linear, points_adam, weights_adam)
            zeros_linear_grad = [jnp.zeros_like(w) for w in params_linear]
            grads_full = list(grads_hidden) + zeros_linear_grad
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            loss_val, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)
        
        # Error Relativo H1_0
        d_delta = self.u_net.s_dbwd(params_hidden, current_params_linear, points_adam).reshape(-1, 1)
        d_u_prev = self.u_prev_d_fn(points_adam).reshape(-1, 1)
        d_exact = self.exact_prime(points_adam).reshape(-1, 1)
        
        total_d_u = d_u_prev + d_delta
        error_sq = jnp.square(d_exact - total_d_u)
        norm_error = jnp.sum(weights_adam * error_sq)
        norm_exact_sq = jnp.sum(weights_adam * jnp.square(d_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))

        vars_to_update = list(params_hidden) + list(params_linear)
        new_vars_full, new_optimizer_vars = self.optimizer.stateless_apply(
            optimizer_variables, grads_full, vars_to_update
        )
        new_params_hidden_adam = new_vars_full[:-1]
        
        if self.use_ls:
            final_trainable_vars = new_params_hidden_adam + current_params_linear
        else:
            final_trainable_vars = new_params_hidden_adam + new_vars_full[-1:]

        # Metrics logging
        grads_flat, _ = jax.tree_util.tree_flatten(grads_full)
        sum_sq_grads = jnp.sum(jnp.array([jnp.sum(jnp.square(g)) for g in grads_flat]))
        total_params = sum([g.size for g in grads_flat])
        mean_grad_sq = sum_sq_grads / total_params

        logs = {
            'loss': loss_val, 
            'error': norm_error,
            'relative_error': relative_error,
            'grads': mean_grad_sq
        }
        
        return logs, (final_trainable_vars, non_trainable_vars, new_optimizer_vars, metrics_variables)

    def final_ls_correction(self):
        current_vars = [v.value for v in self.trainable_variables]
        params_hidden = current_vars[:-1]
        old_linear_weights = current_vars[-1] 
        
        key_final = jax.random.key(99999)
        points, weights = self.mc_ls(key_final)
        
        new_linear_weights = self.solve_least_squares(params_hidden, points, weights)
        if jnp.any(jnp.isnan(new_linear_weights)):
            print("!!! WARNING: LS correction devolvió NaNs. Manteniendo pesos anteriores.")
            new_linear_weights = old_linear_weights
        else:
            self.trainable_variables[-1].assign(new_linear_weights)
            print(f"OK: Pesos lineales actualizados (Usando puntos LS). Norma: {jnp.linalg.norm(new_linear_weights):.4f}")

        # Métricas
        d_delta = self.u_net.s_dbwd(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        d_u_prev = self.u_prev_d_fn(points).reshape(-1, 1)
        d_exact = self.exact_prime(points).reshape(-1, 1)
        
        total_d_u = d_u_prev + d_delta
        error_sq = jnp.square(d_exact - total_d_u)
        norm_error = jnp.sum(weights * error_sq)
        norm_exact_sq = jnp.sum(weights * jnp.square(d_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))
        
        loss_val = self.compute_loss_for_adam(params_hidden, [new_linear_weights], points, weights)

        return {
            'loss': float(loss_val),
            'error': float(norm_error),
            'relative_error': float(relative_error)
        }

    def compile(self, learning_rate=1e-2, run_eagerly=False):
        super().compile(run_eagerly=run_eagerly)
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

# %% Ultraweak
class UltraWeakUzawaLSGDModel(keras.Model):
    """
    Modelo para el paso de corrección Uzawa usando formulación DÉBIL.
    Minimiza: L(r) = 0.5*<r'', r''> - <u_prev, r''> - <f, r>
    
    Args:
        u_prime_fn: Función agnóstica (callable) que recibe 'points' y devuelve 
                    la derivada de la solución acumulada anterior (u_prev').
    """
    def __init__(self, mc_config, r_model, source, u_fn, exact, regularizer=1e-8, **kwargs):
        super().__init__(**kwargs)
        self.r_net = r_model
        self.mc = mc_config       
        self.f = source           
        self.exact = exact
        self.u_fn = u_fn # Función agnóstica para u_prev'
        self.regularizer = regularizer 

    def call(self, inputs):
        return self.u_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear_fixed, points, weights):
        # 1. Predicciones actuales (corrección r)
        r_pred = self.r_net.s_call(params_hidden, params_linear_fixed, points).reshape(-1, 1)
        d2r_pred = self.r_net.s_ddbwd(params_hidden, params_linear_fixed, points).reshape(-1, 1)
        
        # 2. Datos externos
        f_val = self.f(points)
        u_prev = self.u_fn(points).reshape(-1, 1) # Derivada acumulada anterior

        # 3. Funcional de Energía Modificado (Weak Uzawa)
        # L(r) = 0.5*(r')^2 + (u_prev' * r') - (f * r)
        integrand = 0.5 * jnp.square(d2r_pred) + (u_prev * d2r_pred) - (f_val * r_pred)
        
        return jnp.sum(weights * integrand)

    def solve_least_squares(self, params_hidden, points, weights):
        # Bases y derivadas de la corrección actual r
        phi = self.u_net.s_call_vect(params_hidden, points)      
        d2_phi = self.u_net.s_ddfwd_vect(params_hidden, points)    
        
        f_vals = self.f(points).reshape(-1, 1)
        u_prev = self.u_fn(points).reshape(-1, 1)
        w = weights.reshape(-1, 1)            

        # Matriz A (Rigidez):
        A = jnp.einsum('k,ki,kj->ij', w.squeeze(), d2_phi, d2_phi)
        
        # Vector b modificado:
        # Variación de -<f, r>  -> contribuye <f, phi_i>
        # Variación de <u, r''> -> contribuye <u', phi_i'>
        # Sistema: A*c - <u, phi''> = <f, phi>  =>  A*c = <f, phi> + <u', phi'>
        
        b_source = jnp.einsum('k,k,ki->i', w.squeeze(), f_vals.squeeze(), phi)
        b_correction = jnp.einsum('k,k,ki->i', w.squeeze(), u_prev.squeeze(), d2_phi)
        
        b = b_source + b_correction

        N = A.shape[0]
        A_reg = A + self.regularizer * jnp.eye(N)
        c_optimal = jnp.linalg.solve(A_reg, b)
        
        return c_optimal.reshape(-1, 1)
    
    def final_ls_correction(self):
        # Similar a RitzGDLS pero considerando el error global con u_prev
        current_vars = [v.value for v in self.trainable_variables]
        params_hidden = current_vars[:-1]
        
        key_final = jax.random.key(99999)
        points, weights = self.mc(key_final)
        
        # 1. Resolver LS con puntos frescos
        new_linear_weights = self.solve_least_squares(params_hidden, points, weights)
        self.trainable_variables[-1].assign(new_linear_weights)
        print(f"OK: Pesos lineales (Weak Uzawa) actualizados. Norma: {jnp.linalg.norm(new_linear_weights):.4f}")
        
        # 2. Calcular Métricas Globales
        # Error = u_exact' - (u_prev' + r')
        du_pred = self.u_net.s_dbwd(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        du_prev = self.u_prime_fn(points).reshape(-1, 1)
        
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        du_exact = jax.vmap(grad_exact_fn)(points)
        
        total_du_estimated = du_prev + du_pred
        error_sq = jnp.square(du_exact - total_du_estimated)
        norm_error = jnp.sum(weights * error_sq) 
        
        norm_exact_sq = jnp.sum(weights * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))
        
        # Recalcular loss con los nuevos pesos lineales
        u_pred = self.u_net.s_call(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        f_vals = self.f(points).reshape(-1, 1)
        integrand = 0.5 * jnp.square(du_pred) + (du_prev * du_pred) - (f_vals * u_pred)
        loss_val = jnp.sum(weights * integrand)

        return {
            'loss': float(loss_val),
            'error': float(norm_error),
            'relative_error': float(relative_error)
        }

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        points, weights = data

        params_hidden = trainable_vars[:-1]
        params_linear = trainable_vars[-1:] 
        
        # --- PASO 1: MÍNIMOS CUADRADOS (Actualizar Lineal) ---
        new_linear_weights_array = self.solve_least_squares(params_hidden, points, weights)
        new_params_linear = [new_linear_weights_array]

        # --- PASO 2: GRADIENTES (Para Adam) ---
        grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
        loss_val, grads_hidden = grad_fn(params_hidden, new_params_linear, points, weights)
        
        # --- PASO 3: CÁLCULO DE MÉTRICAS (Error Global) ---
        du_pred = self.u_net.s_dbwd(params_hidden, new_params_linear, points).reshape(-1, 1)
        du_prev = self.u_prime_fn(points).reshape(-1, 1)
        
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        du_exact = jax.vmap(grad_exact_fn)(points)
        
        total_du = du_prev + du_pred
        
        error_sq = jnp.square(du_exact - total_du)
        norm_error = jnp.sum(weights * error_sq)
        norm_exact_sq = jnp.sum(weights * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))

        # --- PASO 4: ACTUALIZACIÓN ADAM ---
        zeros_linear_grad = [jnp.zeros_like(w) for w in params_linear]
        grads_full = list(grads_hidden) + zeros_linear_grad
        vars_full = list(params_hidden) + list(params_linear)

        new_vars_full, new_optimizer_vars = self.optimizer.stateless_apply(
            optimizer_variables, grads_full, vars_full
        )
        new_params_hidden_adam = new_vars_full[:-1]
        final_trainable_vars = new_params_hidden_adam + new_params_linear

        # Metrics logging
        grads_flat, _ = jax.tree_util.tree_flatten(grads_full)
        sum_sq_grads = jnp.sum(jnp.array([jnp.sum(jnp.square(g)) for g in grads_flat]))
        total_params = sum([g.size for g in grads_flat])
        mean_grad_sq = sum_sq_grads / total_params

        logs = {
            'loss': loss_val, 
            'error': norm_error,
            'relative_error': relative_error,
            'grads': mean_grad_sq
        }
        
        return logs, (final_trainable_vars, non_trainable_vars, new_optimizer_vars, metrics_variables)

    def compile(self, learning_rate=1e-2, run_eagerly=False):
        super(UltraWeakUzawaLSGDModel, self).compile(run_eagerly=run_eagerly)
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)  
        
# %% RitzLSGD Dirac RHS
class DiracRitzLSGDModel(RitzLSGDModel):
    """
    Modelo Ritz especializado para fuentes puntuales (Delta de Dirac).
    J(u) = 0.5 * ||u'||^2 - u(x0)
    """
    def __init__(self, mc_config, u_model, source_location, exact, **kwargs):
        # source_location es la coordenada x0 (ej: 0.5)
        super().__init__(mc_config, u_model, source_location, exact, **kwargs)
        self.x0 = jnp.array(source_location).reshape(1, 1)

    # 1. Sobrescribimos la Loss para Adam (Energía cinética - Potencial puntual)
    def compute_loss_for_adam(self, params_hidden, params_linear_fixed, points, weights):
        du_pred = self.u_net.s_dbwd(params_hidden, params_linear_fixed, points).reshape(-1, 1)
        # Integral de energía cinética
        kinetic = 0.5 * jnp.sum(weights * jnp.square(du_pred))
        
        # Evaluación puntual (Delta de Dirac)
        u_at_x0 = self.u_net.s_call(params_hidden, params_linear_fixed, self.x0)
        potential = - u_at_x0 
        
        return kinetic + jnp.squeeze(potential)

    # 2. Sobrescribimos el sistema LS (b_i = phi_i(x0))
    def solve_least_squares(self, params_hidden, points, weights):
        d_phi = self.u_net.s_dfwd_vect(params_hidden, points)
        w = weights.reshape(-1, 1)
        
        # Matriz A (Rigidez) - Igual que siempre
        A = jnp.einsum('k,ki,kj->ij', w.squeeze(), d_phi, d_phi)

        # Vector b (Fuente puntual) - phi evaluada en x0
        phi_at_x0 = self.u_net.s_call_vect(params_hidden, self.x0)
        b = phi_at_x0.squeeze()

        N = A.shape[0]
        A_reg = A + self.regularizer * jnp.eye(N)
        c_optimal = jnp.linalg.solve(A_reg, b)
        return c_optimal.reshape(-1, 1)

    # 3. NECESARIO: Sobrescribimos final_ls_correction
    # La versión del padre fallaría porque intenta hacer self.f(points)
    def final_ls_correction(self):
        current_vars = [v.value for v in self.trainable_variables]
        params_hidden = current_vars[:-1]
        
        # Generar nuevos puntos para validación final
        key_final = jax.random.key(99999)
        points, weights = self.mc(key_final)
        
        # Actualizar pesos lineales con lógica Dirac
        new_linear_weights = self.solve_least_squares(params_hidden, points, weights)
        self.trainable_variables[-1].assign(new_linear_weights)
        print(f"OK: Pesos lineales (Dirac Ritz) actualizados. Norma: {jnp.linalg.norm(new_linear_weights):.4f}")
        
        # Recalcular Loss real
        du_pred = self.u_net.s_dbwd(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        kinetic = 0.5 * jnp.sum(weights * jnp.square(du_pred))
        
        u_at_x0 = self.u_net.s_call(params_hidden, [new_linear_weights], self.x0)
        loss_val = kinetic - jnp.squeeze(u_at_x0)
        
        # Calcular error vs Exacta
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        du_exact = jax.vmap(grad_exact_fn)(points)
        
        error_sq = jnp.square(du_exact - du_pred)
        norm_error = jnp.sum(weights * error_sq) 
        norm_exact_sq = jnp.sum(weights * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))
        
        return {
            'loss': float(loss_val),
            'error': float(norm_error),
            'relative_error': float(relative_error)
        }
# %% Weak Uzawa Dirac RHS
class DiracWeakUzawaLSGDModel(WeakUzawaLSGDModel):
    """
    Modelo Uzawa especializado para fuentes puntuales (Delta de Dirac).
    Minimiza: L(r) = 0.5*<r', r'> + <u_prev', r'> - r(x0)
    
    Args:
        source_location: JAX array (o lista) con la coordenada x0.
        u_prime_fn: Función que devuelve la derivada acumulada u_prev'(x).
    """
    def __init__(self, mc_config, u_model, source_location, u_prime_fn, exact, **kwargs):
        # Pasamos source_location como 'source' para cumplir la firma, pero lo guardamos como x0
        super().__init__(mc_config, u_model, source_location, u_prime_fn, exact, **kwargs)
        self.x0 = jnp.array(source_location).reshape(1, 1)

    def compute_loss_for_adam(self, params_hidden, params_linear_fixed, points, weights):
        # 1. Predicciones actuales (corrección r)
        # r_pred se necesita para la fuente puntual, du_pred para la energía
        r_at_x0 = self.u_net.s_call(params_hidden, params_linear_fixed, self.x0)
        du_pred = self.u_net.s_dbwd(params_hidden, params_linear_fixed, points).reshape(-1, 1)
        
        # 2. Información previa
        du_prev = self.u_prime_fn(points).reshape(-1, 1)

        # 3. Funcional Híbrido
        # Parte Integral: 0.5*(r')^2 + (u_prev' * r')
        energy_density = 0.5 * jnp.square(du_pred) + (du_prev * du_pred)
        integral_term = jnp.sum(weights * energy_density)
        
        # Parte Puntual: - <f, r>  =>  - r(x0)
        source_term = - jnp.squeeze(r_at_x0)
        
        return integral_term + source_term

    def solve_least_squares(self, params_hidden, points, weights):
        # --- Matriz A (Rigidez) ---
        # <phi_i', phi_j'> (Igual que siempre)
        d_phi = self.u_net.s_dfwd_vect(params_hidden, points)
        w = weights.reshape(-1, 1)
        A = jnp.einsum('k,ki,kj->ij', w.squeeze(), d_phi, d_phi)
        
        # --- Vector b ---
        # Ecuación variacional: a(r, v) = l(v) - a(u_prev, v)
        # b_i = <f, phi_i> - <u_prev', phi_i'>
        
        # 1. Término fuente: <delta, phi_i> = phi_i(x0)
        phi_at_x0 = self.u_net.s_call_vect(params_hidden, self.x0) # Shape (1, N)
        b_source = phi_at_x0.squeeze()
        
        # 2. Término corrección: integral(u_prev' * phi_i')
        du_prev = self.u_prime_fn(points).reshape(-1, 1)
        b_correction = jnp.einsum('k,k,ki->i', w.squeeze(), du_prev.squeeze(), d_phi)
        
        b = b_source - b_correction

        # Resolución
        N = A.shape[0]
        A_reg = A + self.regularizer * jnp.eye(N)
        c_optimal = jnp.linalg.solve(A_reg, b)
        
        return c_optimal.reshape(-1, 1)
        
    def final_ls_correction(self):
        # Sobrescribimos porque el original intentaría hacer self.f(points)
        
        current_vars = [v.value for v in self.trainable_variables]
        params_hidden = current_vars[:-1]
        
        # Nuevos puntos de integración
        key_final = jax.random.key(99999)
        points, weights = self.mc(key_final)
        
        # 1. Actualizar pesos lineales
        new_linear_weights = self.solve_least_squares(params_hidden, points, weights)
        self.trainable_variables[-1].assign(new_linear_weights)
        print(f"OK: Pesos lineales (Dirac Uzawa) actualizados. Norma: {jnp.linalg.norm(new_linear_weights):.4f}")
        
        # 2. Recalcular Loss (Usando lógica Dirac)
        du_pred = self.u_net.s_dbwd(params_hidden, [new_linear_weights], points).reshape(-1, 1)
        du_prev = self.u_prime_fn(points).reshape(-1, 1)
        r_at_x0 = self.u_net.s_call(params_hidden, [new_linear_weights], self.x0)
        
        integral_term = jnp.sum(weights * (0.5 * jnp.square(du_pred) + du_prev * du_pred))
        loss_val = integral_term - jnp.squeeze(r_at_x0)

        # 3. Métricas de Error Global (vs Exacta)
        # Error = u_exact' - (u_prev' + r')
        grad_exact_fn = jax.grad(lambda x_in: jnp.sum(self.exact(x_in)))
        du_exact = jax.vmap(grad_exact_fn)(points)
        
        total_du_estimated = du_prev + du_pred
        error_sq = jnp.square(du_exact - total_du_estimated)
        norm_error = jnp.sum(weights * error_sq) 
        
        norm_exact_sq = jnp.sum(weights * jnp.square(du_exact))
        relative_error = 100.0 * jnp.sqrt(norm_error / (norm_exact_sq + 1e-16))

        return {
            'loss': float(loss_val),
            'error': float(norm_error),
            'relative_error': float(relative_error)
        }    

# %% DipoleUltraWeakUzawaLSGDModel
class DipoleUltraWeakUzawaLSGDModel(keras.Model):
    """
    Modelo Uzawa (k > 0) con cálculo de error determinista.
    Minimiza J(r) = 0.5 ||r''||^2 - (u_prev, r'') + r'(x0).
    """
    def __init__(self, mc_config, r_model, source_location, u_prev_fn, exact_sol, 
                 mc_config_ls=None, jitter=1e-10, use_ls=True, use_jacobi=True, 
                 error_integration_points=5000, **kwargs):
        super().__init__(**kwargs)
        self.r_net = r_model
        self.mc = mc_config
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        self.x0 = jnp.array(source_location).reshape(1, 1)
        self.u_prev_fn = u_prev_fn
        self.exact_sol = exact_sol
        self.jitter = jitter
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi
        
        # --- CONFIGURACIÓN ERROR DETERMINISTA ---
        self.x_grid = jnp.linspace(self.mc.A, self.mc.B, error_integration_points).reshape(-1, 1)
        self.u_exact_det = self.exact_sol(self.x_grid)
        self.norm_exact_sq_det = jax.scipy.integrate.trapezoid(
            jnp.square(self.u_exact_det).squeeze(), 
            x=self.x_grid.squeeze()
        )

    def call(self, inputs):
        return self.r_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        d2r = self.r_net.s_ddbwd(params_hidden, params_linear, points).reshape(-1, 1)
        u_prev = self.u_prev_fn(points).reshape(-1, 1)
        integral_term = 0.5 * jnp.square(d2r) - (u_prev * d2r)
        dr_at_x0 = self.r_net.s_dbwd(params_hidden, params_linear, self.x0)
        return jnp.sum(weights * integral_term) + jnp.squeeze(dr_at_x0)

    def solve_least_squares(self, params_hidden, points, weights):
        d2_phi = self.r_net.s_ddfwd_vect(params_hidden, points)
        u_prev = self.u_prev_fn(points).reshape(-1, 1)
        w = weights.reshape(-1, 1)
        
        A = jnp.einsum('k,ki,kj->ij', w.squeeze(), d2_phi, d2_phi)
        b_integral = jnp.einsum('k,k,ki->i', w.squeeze(), u_prev.squeeze(), d2_phi)
        d_phi_at_x0 = self.r_net.s_dfwd_vect(params_hidden, self.x0)
        b = b_integral - d_phi_at_x0.squeeze()
        
        if self.use_jacobi:
            return solve_least_squares_jacobi_jitter(A, b, jitter_ratio=self.jitter).reshape(-1, 1)
        
        scale = jnp.maximum(jnp.max(jnp.diag(A)), 1e-16)
        A_reg = A + self.jitter * scale * jnp.eye(len(A))
        return jax.scipy.linalg.solve(A_reg, b, assume_a='pos').reshape(-1, 1)

    def _compute_deterministic_error(self, params_hidden, params_linear):
        """Calcula el error L2 relativo usando jax.scipy.integrate.trapezoid"""
        # u_pred = u_prev(grid) - r''(grid)
        d2r = self.r_net.s_ddbwd(params_hidden, params_linear, self.x_grid).reshape(-1, 1)
        u_prev_val = self.u_prev_fn(self.x_grid).reshape(-1, 1)
        u_pred = u_prev_val - d2r
        
        error_sq = jnp.square(self.u_exact_det - u_pred).squeeze()
        norm_error_sq = jax.scipy.integrate.trapezoid(error_sq, x=self.x_grid.squeeze())
        
        relative_error = 100.0 * jnp.sqrt(norm_error_sq / (self.norm_exact_sq_det + 1e-16))
        return relative_error

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        (points_adam, weights_adam), (points_ls, weights_ls) = data
        
        params_hidden, params_linear = trainable_vars[:-1], trainable_vars[-1:]
        current_linear = params_linear
        
        if self.use_ls:
            new_linear = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            current_linear = [new_linear]

        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            loss_val, grads_hidden = grad_fn(params_hidden, current_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + [jnp.zeros_like(current_linear[0])]
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            loss_val, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)

        new_vars, new_opt_vars = self.optimizer.stateless_apply(optimizer_variables, grads_full, trainable_vars)
        final_vars = new_vars[:-1] + current_linear if self.use_ls else new_vars
        
        # 3. Cálculo Error Determinista
        rel_error = self._compute_deterministic_error(final_vars[:-1], final_vars[-1:])

        return {
            'loss': loss_val, 
            'relative_error': rel_error 
        }, (final_vars, non_trainable_vars, new_opt_vars, metrics_variables)

    def compile(self, learning_rate=1e-3):
        super().compile()
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
# %% DipoleUltraweaUzawaLSGDModel
class DipoleUltraWeakUzawaLSGDModel(keras.Model):
    """
    Modelo Uzawa Ultra-Débil para correcciones r^k.
    Minimiza J(r) = 0.5 ||r''||^2 - (u_prev, r'') + r'(x0)
    """
    def __init__(self, mc_config, r_model, source_location, u_prev_fn, mc_config_ls=None, 
                 jitter=1e-10, use_ls=True, use_jacobi=True, **kwargs):
        super().__init__(**kwargs)
        self.r_net = r_model
        self.mc = mc_config
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        self.x0 = jnp.array(source_location).reshape(1, 1)
        self.u_prev_fn = u_prev_fn # Función callable u^k(x)
        self.jitter = jitter
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi

    def call(self, inputs):
        return self.r_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        d2r = self.r_net.s_ddbwd(params_hidden, params_linear, points).reshape(-1, 1)
        u_prev = self.u_prev_fn(points).reshape(-1, 1)
        
        # Loss J(r) = 0.5*||r''||^2 + b(u, r) - l(r)
        # Ultraweak: b(u,r) = -(u, r'')
        # Fuente dipolo: l(r) = -r'(x0)
        # Total: 0.5(r'')^2 - u*r'' + r'(x0)
        
        integral_term = 0.5 * jnp.square(d2r) - (u_prev * d2r)
        dr_at_x0 = self.r_net.s_dbwd(params_hidden, params_linear, self.x0)
        
        return jnp.sum(weights * integral_term) + jnp.squeeze(dr_at_x0)

    def solve_least_squares(self, params_hidden, points, weights):
        d2_phi = self.r_net.s_ddfwd_vect(params_hidden, points)
        u_prev = self.u_prev_fn(points).reshape(-1, 1)
        w = weights.reshape(-1, 1)
        
        # A_ij = <phi_i'', phi_j''>
        A = jnp.einsum('k,ki,kj->ij', w.squeeze(), d2_phi, d2_phi)
        
        # RHS b_i:
        # Variación dJ/dc_i = <r'', phi_i''> - (u, phi_i'') + phi_i'(x0) = 0
        # => <r'', phi_i''> = (u, phi_i'') - phi_i'(x0)
        b_integral = jnp.einsum('k,k,ki->i', w.squeeze(), u_prev.squeeze(), d2_phi)
        d_phi_at_x0 = self.r_net.s_dfwd_vect(params_hidden, self.x0)
        
        b = b_integral - d_phi_at_x0.squeeze()
        
        if self.use_jacobi:
            return solve_least_squares_jacobi_jitter(A, b, jitter_ratio=self.jitter).reshape(-1, 1)
        
        scale = jnp.maximum(jnp.max(jnp.diag(A)), 1e-16)
        A_reg = A + self.jitter * scale * jnp.eye(len(A))
        return jax.scipy.linalg.solve(A_reg, b, assume_a='pos').reshape(-1, 1)

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        
        # DESEMPAQUETADO DUAL
        (points_adam, weights_adam), (points_ls, weights_ls) = data
        
        params_hidden = trainable_vars[:-1]
        params_linear = trainable_vars[-1:]
        current_linear = params_linear
        
        if self.use_ls:
            new_linear = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            current_linear = [new_linear]

        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            loss_val, grads_hidden = grad_fn(params_hidden, current_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + [jnp.zeros_like(current_linear[0])]
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            loss_val, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)

        new_vars, new_opt_vars = self.optimizer.stateless_apply(optimizer_variables, grads_full, trainable_vars)
        final_vars = new_vars[:-1] + current_linear if self.use_ls else new_vars
        
        return {'loss': loss_val}, (final_vars, non_trainable_vars, new_opt_vars, metrics_variables)

    def compile(self, learning_rate=1e-3):
        super().compile()
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
class DipoleUltraWeakUzawaLSGDModel(keras.Model):
    """
    Modelo Uzawa (k > 0) con cálculo de error determinista.
    Minimiza J(r) = 0.5 ||r''||^2 - (u_prev, r'') + r'(x0).
    """
    def __init__(self, mc_config, r_model, source_location, u_prev_fn, exact_sol, 
                 mc_config_ls=None, jitter=1e-10, use_ls=True, use_jacobi=True, 
                 error_integration_points=5000, **kwargs):
        super().__init__(**kwargs)
        self.r_net = r_model
        self.mc = mc_config
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        self.x0 = jnp.array(source_location).reshape(1, 1)
        self.u_prev_fn = u_prev_fn
        self.exact_sol = exact_sol
        self.jitter = jitter
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi
        
        # --- CONFIGURACIÓN ERROR DETERMINISTA ---
        self.x_grid = jnp.linspace(self.mc.A, self.mc.B, error_integration_points).reshape(-1, 1)
        self.u_exact_det = self.exact_sol(self.x_grid)
        self.norm_exact_sq_det = jax.scipy.integrate.trapezoid(
            jnp.square(self.u_exact_det).squeeze(), 
            x=self.x_grid.squeeze()
        )

    def call(self, inputs):
        return self.r_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        d2r = self.r_net.s_ddbwd(params_hidden, params_linear, points).reshape(-1, 1)
        u_prev = self.u_prev_fn(points).reshape(-1, 1)
        integral_term = 0.5 * jnp.square(d2r) - (u_prev * d2r)
        dr_at_x0 = self.r_net.s_dbwd(params_hidden, params_linear, self.x0)
        return jnp.sum(weights * integral_term) + jnp.squeeze(dr_at_x0)

    def solve_least_squares(self, params_hidden, points, weights):
        d2_phi = self.r_net.s_ddfwd_vect(params_hidden, points)
        u_prev = self.u_prev_fn(points).reshape(-1, 1)
        w = weights.reshape(-1, 1)
        
        A = jnp.einsum('k,ki,kj->ij', w.squeeze(), d2_phi, d2_phi)
        b_integral = jnp.einsum('k,k,ki->i', w.squeeze(), u_prev.squeeze(), d2_phi)
        d_phi_at_x0 = self.r_net.s_dfwd_vect(params_hidden, self.x0)
        b = b_integral - d_phi_at_x0.squeeze()
        
        if self.use_jacobi:
            return solve_least_squares_jacobi_jitter(A, b, jitter_ratio=self.jitter).reshape(-1, 1)
        
        scale = jnp.maximum(jnp.max(jnp.diag(A)), 1e-16)
        A_reg = A + self.jitter * scale * jnp.eye(len(A))
        return jax.scipy.linalg.solve(A_reg, b, assume_a='pos').reshape(-1, 1)

    def _compute_deterministic_error(self, params_hidden, params_linear):
        """Calcula el error L2 relativo usando jax.scipy.integrate.trapezoid"""
        # u_pred = u_prev(grid) - r''(grid)
        d2r = self.r_net.s_ddbwd(params_hidden, params_linear, self.x_grid).reshape(-1, 1)
        u_prev_val = self.u_prev_fn(self.x_grid).reshape(-1, 1)
        u_pred = u_prev_val - d2r
        
        error_sq = jnp.square(self.u_exact_det - u_pred).squeeze()
        norm_error_sq = jax.scipy.integrate.trapezoid(error_sq, x=self.x_grid.squeeze())
        
        relative_error = 100.0 * jnp.sqrt(norm_error_sq / (self.norm_exact_sq_det + 1e-16))
        return relative_error

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        (points_adam, weights_adam), (points_ls, weights_ls) = data
        
        params_hidden, params_linear = trainable_vars[:-1], trainable_vars[-1:]
        current_linear = params_linear
        
        if self.use_ls:
            new_linear = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            current_linear = [new_linear]

        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            loss_val, grads_hidden = grad_fn(params_hidden, current_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + [jnp.zeros_like(current_linear[0])]
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            loss_val, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)

        new_vars, new_opt_vars = self.optimizer.stateless_apply(optimizer_variables, grads_full, trainable_vars)
        final_vars = new_vars[:-1] + current_linear if self.use_ls else new_vars
        
        # 3. Cálculo Error Determinista
        rel_error = self._compute_deterministic_error(final_vars[:-1], final_vars[-1:])

        return {
            'loss': loss_val, 
            'relative_error': rel_error 
        }, (final_vars, non_trainable_vars, new_opt_vars, metrics_variables)

    def compile(self, learning_rate=1e-3):
        super().compile()
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
# %%   AdjoinRitzModel   
class AdjointRitzModel(keras.Model):
    """
    Modelo Ritz Adjunto (Ultra-Weak) para fuente Dipolo.
    Problema: -u'' = delta'(x-x0)
    Formulación: u = -r''
    Loss: J(r) = 0.5 ||r''||^2 + r'(x0)
    
    Calcula el error L2 relativo usando integración determinista (Trapezoidal).
    """
    def __init__(self, mc_config, r_model, source_location, exact_sol, 
                 mc_config_ls=None, jitter=1e-10, use_ls=True, use_jacobi=True, 
                 error_integration_points=5000, **kwargs):
        super().__init__(**kwargs)
        self.r_net = r_model
        self.mc = mc_config
        self.mc_ls = mc_config_ls if mc_config_ls is not None else mc_config
        self.x0 = jnp.array(source_location).reshape(1, 1)
        self.exact_sol = exact_sol
        self.jitter = jitter
        self.use_ls = use_ls
        self.use_jacobi = use_jacobi
        
        # --- CONFIGURACIÓN ERROR DETERMINISTA (Estilo RitzLSGD) ---
        # Malla fija de alta resolución para calcular error L2 sin ruido MC
        self.x_grid = jnp.linspace(self.mc.A, self.mc.B, error_integration_points).reshape(-1, 1)
        
        # Precomputamos la solución exacta en la malla
        # Nota: Para el dipolo, u es L2 (discontinua), evaluamos en la malla.
        self.u_exact_det = self.exact_sol(self.x_grid)
        self.norm_exact_sq_det = jax.scipy.integrate.trapezoid(
            jnp.square(self.u_exact_det).squeeze(), 
            x=self.x_grid.squeeze()
        )

    def call(self, inputs):
        return self.r_net(inputs)

    def compute_loss_for_adam(self, params_hidden, params_linear, points, weights):
        # r \in H^2 \cap H^1_0. Loss = 1/2 <r'', r''> + r'(x0)
        d2r = self.r_net.s_ddbwd(params_hidden, params_linear, points).reshape(-1, 1)
        integral_term = 0.5 * jnp.sum(weights * jnp.square(d2r))
        dr_at_x0 = self.r_net.s_dbwd(params_hidden, params_linear, self.x0)
        return integral_term + jnp.squeeze(dr_at_x0)

    def solve_least_squares(self, params_hidden, points, weights):
        d2_phi = self.r_net.s_ddfwd_vect(params_hidden, points)
        w = weights.reshape(-1, 1)
        A = jnp.einsum('k,ki,kj->ij', w.squeeze(), d2_phi, d2_phi)
        d_phi_at_x0 = self.r_net.s_dfwd_vect(params_hidden, self.x0)
        b = -d_phi_at_x0.squeeze()
        
        if self.use_jacobi:
            return solve_least_squares_jacobi_jitter(A, b, jitter_ratio=self.jitter).reshape(-1, 1)
        
        scale = jnp.maximum(jnp.max(jnp.diag(A)), 1e-16)
        A_reg = A + self.jitter * scale * jnp.eye(len(A))
        return jax.scipy.linalg.solve(A_reg, b, assume_a='pos').reshape(-1, 1)

    def _compute_deterministic_error(self, params_hidden, params_linear):
        """Calcula el error L2 relativo usando jax.scipy.integrate.trapezoid"""
        # u_pred = -r'' evaluated on x_grid
        d2r = self.r_net.s_ddbwd(params_hidden, params_linear, self.x_grid).reshape(-1, 1)
        u_pred = -d2r
        
        # Error cuadrático
        error_sq = jnp.square(self.u_exact_det - u_pred).squeeze()
        norm_error_sq = jax.scipy.integrate.trapezoid(error_sq, x=self.x_grid.squeeze())
        
        relative_error = 100.0 * jnp.sqrt(norm_error_sq / (self.norm_exact_sq_det + 1e-16))
        return relative_error

    def train_step(self, state, data):
        (trainable_vars, non_trainable_vars, optimizer_variables, metrics_variables) = state
        
        # Detectar estructura de datos (Dual o Simple)
        if isinstance(data, (tuple, list)) and len(data) == 2 and isinstance(data[0], (tuple, list)):
            (points_adam, weights_adam), (points_ls, weights_ls) = data
        else:
            points_adam, weights_adam = data
            points_ls, weights_ls = data
        
        params_hidden, params_linear = trainable_vars[:-1], trainable_vars[-1:]
        current_linear = params_linear

        # 1. LS Step
        if self.use_ls:
            new_linear = self.solve_least_squares(params_hidden, points_ls, weights_ls)
            current_linear = [new_linear]

        # 2. GD Step
        if self.use_ls:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=0)
            loss_val, grads_hidden = grad_fn(params_hidden, current_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + [jnp.zeros_like(current_linear[0])]
        else:
            grad_fn = jax.value_and_grad(self.compute_loss_for_adam, argnums=(0, 1))
            loss_val, (grads_hidden, grads_linear) = grad_fn(params_hidden, params_linear, points_adam, weights_adam)
            grads_full = list(grads_hidden) + list(grads_linear)

        new_vars, new_opt_vars = self.optimizer.stateless_apply(optimizer_variables, grads_full, trainable_vars)
        final_vars = new_vars[:-1] + current_linear if self.use_ls else new_vars
        
        # 3. Cálculo Error Determinista
        rel_error = self._compute_deterministic_error(final_vars[:-1], final_vars[-1:])

        return {
            'loss': loss_val, 
            'relative_error': rel_error 
        }, (final_vars, non_trainable_vars, new_opt_vars, metrics_variables)
    
    def compile(self, learning_rate):
        super().compile()
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        