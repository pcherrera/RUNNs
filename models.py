#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 16:20:37 2025

@author: pherrera
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
# Asegurarse de que el backend esté configurado antes de importar keras
os.environ["KERAS_BACKEND"] = "jax"

import jax
import jax.numpy as jnp
import keras
import functools
#from equispaced_initializer import EquispacedKernelInitializer, EquispacedBiasInitializer
import matplotlib.pyplot as plt

#jax.config.update("jax_enable_x64", True)
#keras.config.set_floatx('float64')

# activation functions
def relu_sq(x):
    return jnp.square(jax.nn.relu(x))
def relu_cb(x):
    return jnp.power(jax.nn.relu(x),3)
def relu_4(x):
    return jnp.power(jax.nn.relu(x),4)

# Initialization and activations
#hidden_activation = "tanh"
#hidden_activation = "relu"
#hidden_activation = relu_sq
#hidden_activation = relu_cb
#hidden_activation = relu_4

#kernel_initializer = "he_uniform"
#kernel_initializer = "he_normal"
#kernel_initializer = "glorot_uniform"
#kernel_initializer = "glorot_normal"
#kernel_initializer = EquispacedKernelInitializer


#bias_initializer = "he_uniform"
#bias_initializer = "he_normal"
#bias_initializer = "glorot_uniform"
#bias_initializer = "glorot_normal"
#bias_initializer = EquispacedBiasInitializer

# %% u_net
class u_net(keras.Model):
    def __init__(self, A, B, N, n_layers, hidden_activation=jnp.tanh, 
                 kernel_initializer="glorot_uniform", bias_initializer="glorot_uniform", 
                 impose_bc=True, **kwargs): 
        super(u_net, self).__init__(**kwargs)
        
        # Almacenamos los parámetros
        self.N = N
        self.A = A
        self.B = B
        self.impose_bc = impose_bc
        self.hidden_activation = hidden_activation
        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer
        self.n_layers = n_layers 
        
        self.hidden_layers = []
        for i in range(n_layers - 1):
            self.hidden_layers.append(
                keras.layers.Dense(units=self.N, 
                                   activation=self.hidden_activation, 
                                   kernel_initializer=self.kernel_initializer, 
                                   bias_initializer=self.bias_initializer, 
                                   use_bias=True)
            )
            
        self.hidden_layers.append(
            keras.layers.Dense(units=self.N, 
                               activation=hidden_activation, 
                               kernel_initializer=self.kernel_initializer, 
                               bias_initializer=self.bias_initializer, 
                               use_bias=True)
        )

        self.linear_layer = keras.layers.Dense(units=1, 
                                               activation=None, 
                                               kernel_initializer=None, 
                                               use_bias=False)        
      
    def build(self, input_shape):
        super(u_net, self).build(input_shape)

    # --- MÉTODOS STATEFUL ---
    def call_vect(self, inputs):
        """Salida vectorial (antes de la capa lineal)."""
        # normalización a [-1, 1] usando tus A y B
        x = 2.0 * (inputs - self.A) / (self.B - self.A) - 1.0
        for layer in self.hidden_layers:
            x = layer(x)
        
        # 3. Aplicar condicionalmente la función de corte
        if self.impose_bc:
            x = x * (inputs - self.A) * (self.B - inputs)
            
        return x
    
    def call(self, inputs):
        """
        Salida escalar consistente con s_call.
        Si el modelo ya tiene variables, usa la versión stateless (JIT) para consistencia exacta.
        Si no, usa la lógica de capas para inicializar las variables (build).
        """
        if len(self.trainable_variables) == 0:
            out = self.call_vect(inputs)
            return self.linear_layer(out)
        
        all_params = [v.value for v in self.trainable_variables]
        
        t_vars = all_params[:-1] 
        nt_vars = all_params[-1:]
        
        return self.s_call(t_vars, nt_vars, inputs)
    
    # --- Derivadas STATEFUL (Escalares) ---
    def dbwd(self, inputs):
        """Derivada stateful (du/dx) usando JAX grad."""
        x = inputs
        summed_call_fn = lambda x_in: jnp.sum(self(x_in))
        return jax.grad(summed_call_fn)(x)
    
    def ddbwd(self, inputs):
        """Segunda derivada stateful (d2u/dx2) usando JAX grad (anidado)."""
        x = inputs
        du_fn = jax.grad(lambda x_in: jnp.sum(self(x_in)))
        summed_du_fn = lambda x_in: jnp.sum(du_fn(x_in))
        return jax.grad(summed_du_fn)(x)

    # --- Derivadas STATEFUL (Vectoriales) ---

    def _get_s_call_vect_unbatched_fn(self):
        """Función helper para vmap (evita 'leaking' de trazado JAX)."""
        def s_call_vect_unbatched(x_scalar):
            return self.call_vect(x_scalar[None, :]).squeeze(axis=0)
        return s_call_vect_unbatched

    def dbwd_vect(self, inputs):
        s_jac_fn = jax.jacrev(self._get_s_call_vect_unbatched_fn())
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(inputs)
        return jnp.squeeze(jacobians, axis=-1)

    def dfwd_vect(self, inputs):
        s_jac_fn = jax.jacfwd(self._get_s_call_vect_unbatched_fn()) 
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(inputs)
        return jnp.squeeze(jacobians, axis=-1)

    def ddbwd_vect(self, inputs):
        s_hess_fn = jax.jacrev(jax.jacrev(self._get_s_call_vect_unbatched_fn()))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(inputs)
        return jnp.squeeze(hessians, axis=(-1, -2))

    def ddfwd_vect(self, inputs):
        s_hess_fn = jax.jacfwd(jax.jacfwd(self._get_s_call_vect_unbatched_fn()))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(inputs)
        return jnp.squeeze(hessians, axis=(-1, -2))


    # --- MÉTODOS STATELESS (para entrenamiento JAX) ---
    def s_call_vect(self, params, x):
        # Normalize input similar to call_vect
        y = 2.0 * (x - self.A) / (self.B - self.A) - 1.0
        
        num_hidden_params = 2 * self.n_layers
        if len(params) < num_hidden_params:
             print(f"DEBUG ERROR: params length {len(params)} < expected {num_hidden_params}. n_layers={self.n_layers}")
        
        hidden_params = params[:num_hidden_params]
        
        for i in range(self.n_layers):
            layer = self.hidden_layers[i]
            W = hidden_params[2 * i]
            b = hidden_params[2 * i + 1]
            y = layer.activation(jnp.dot(y, W) + b)
        
        # 4. Aplicar condicionalmente en la versión JIT
        if self.impose_bc:
            y = y * (x - self.A) * (self.B - x)
            
        return y

    def s_call(self, t_vars, nt_vars, x):
        phi = self.s_call_vect(t_vars, x)
        linear_W = nt_vars[0] 
        return jnp.dot(phi, linear_W)



    # --- Derivadas STATELESS (Escalares) ---
    def s_dbwd(self, t_vars, nt_vars, x):
        call_fn_wrt_x = lambda x_in: jnp.sum(self.s_call(t_vars, nt_vars, x_in))
        return jax.grad(call_fn_wrt_x, argnums=0)(x)

    def s_ddbwd(self, t_vars, nt_vars, x):
            def u_fn(x_in):
                 val = self.s_call(t_vars, nt_vars, x_in[None, :])
                 return jnp.squeeze(val)
            def du_fn(x_in):
                return jnp.sum(jax.grad(u_fn)(x_in))
            d2u_fn = jax.grad(du_fn)        
            return jax.vmap(d2u_fn)(x).reshape(-1, 1)

    # --- Derivadas STATELESS (Vectoriales) ---
    def _get_s_call_vect_unbatched_fn_stateless(self, params):
        def s_call_vect_unbatched(x_scalar):
            return self.s_call_vect(params, x_scalar[None, :]).squeeze(axis=0)
        return s_call_vect_unbatched
   
    def s_dbwd_vect(self, params, x):
        s_jac_fn = jax.jacrev(self._get_s_call_vect_unbatched_fn_stateless(params))
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(x)
        return jnp.squeeze(jacobians, axis=-1)

    def s_dfwd_vect(self, params, x):
        s_jac_fn = jax.jacfwd(self._get_s_call_vect_unbatched_fn_stateless(params)) 
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(x)
        return jnp.squeeze(jacobians, axis=-1)

    def s_ddbwd_vect(self, params, x):
        s_hess_fn = jax.jacrev(jax.jacrev(self._get_s_call_vect_unbatched_fn_stateless(params)))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(x)
        return jnp.squeeze(hessians, axis=(-1, -2))

    def s_ddfwd_vect(self, params, x):
        s_hess_fn = jax.jacfwd(jax.jacfwd(self._get_s_call_vect_unbatched_fn_stateless(params)))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(x)
        return jnp.squeeze(hessians, axis=(-1, -2))
    
    # --- VISUALIZATION METHODS ---

    def s_call_raw(self, params, x):
        y = x
        num_hidden_params = 2 * self.n_layers
        hidden_params = params[:num_hidden_params]
        for i in range(self.n_layers):
            layer = self.hidden_layers[i]
            W = hidden_params[2 * i]
            b = hidden_params[2 * i + 1]
            y = layer.activation(jnp.dot(y, W) + b)
        return y

    def s_call_draw(self, params, x):
        def unbatched_raw_fn(x_scalar):
            return self.s_call_raw(params, x_scalar[None, :]).squeeze(axis=0)
        s_jac_fn = jax.jacfwd(unbatched_raw_fn)
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(x)
        return jnp.squeeze(jacobians, axis=-1)

    def plot_raw_basis(self, params, num_points=1000):
        x_plot = jnp.linspace(self.A, self.B, num_points)[:, None]
        y_plot = self.s_call_raw(params, x_plot)
        plt.figure(figsize=(6, 4))
        plt.plot(x_plot, y_plot, linewidth=1, alpha=0.7)
        plt.title(f"Raw Basis Functions (Hidden Layer Output)\n(N={self.N})", fontsize=16)
        plt.xlabel("Domain x", fontsize=14)
        plt.ylabel(r"$\psi_i(x)$", fontsize=14)
        plt.tick_params(axis='both', labelsize=14)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()
        
    def plot_raw_dbasis(self, params, num_points=1000):
        x_plot = jnp.linspace(self.A, self.B, num_points)[:, None]
        y_plot = self.s_call_draw(params, x_plot)
        plt.figure(figsize=(6, 4))
        plt.plot(x_plot, y_plot, linewidth=1, alpha=0.7)
        plt.title(f"Raw Basis Functions Derivatives\n(N={self.N})", fontsize=16)
        plt.xlabel("Domain x", fontsize=14)
        plt.ylabel(r"$\psi'_i(x)$", fontsize=14)
        plt.tick_params(axis='both', labelsize=14)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()        

    def plot_trial_basis(self, params, num_points=1000):
        x_plot = jnp.linspace(self.A, self.B, num_points)[:, None]
        y_plot = self.s_call_vect(params, x_plot)
        plt.figure(figsize=(6, 4))
        plt.plot(x_plot, y_plot, linewidth=1, alpha=0.7)
        plt.title(r"Trial Basis Functions" + "\n" + r"$\phi_i(x) = \psi_i(x) \cdot (x-A)(B-x)$", fontsize=16)
        plt.xlabel("Domain x", fontsize=14)
        plt.ylabel(r"$\phi_i(x)$", fontsize=14)
        plt.tick_params(axis='both', labelsize=14)
        plt.axvline(x=self.A, color='k', linestyle='--', linewidth=1, label='Boundary')
        plt.axvline(x=self.B, color='k', linestyle='--', linewidth=1)
        plt.legend() 
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()   
        
    def plot_trial_dbasis(self, params, num_points=1000):
        x_plot = jnp.linspace(self.A, self.B, num_points)[:, None]
        y_plot = self.s_dfwd_vect(params, x_plot)
        plt.figure(figsize=(6, 4))
        plt.plot(x_plot, y_plot, linewidth=1, alpha=0.7)
        plt.title(r"Trial Basis Functions derivatives" + "\n" + r"$\phi'_i(x)$", fontsize=16)
        plt.xlabel("Domain x", fontsize=14)
        plt.ylabel(r"$\phi'_i(x)$", fontsize=14) 
        plt.tick_params(axis='both', labelsize=14)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()

# %% L2_net
class L2_net(keras.Model):
    def __init__(self, A, B, N, n_layers, hidden_activation=jax.nn.relu, kernel_initializer="he_uniform", bias_initializer="he_uniform", **kwargs):
        super(u_net, self).__init__(**kwargs)
        
        # Almacenamos los parámetros
        self.N = N
        self.A = A
        self.B = B
        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer
        self.n_layers = n_layers 
        
        # Capas ocultas
        self.hidden_layers = [keras.layers.Dense(units=self.N, 
                                                 activation=hidden_activation, 
                                                 kernel_initializer="he_uniform", 
                                                 bias_initializer="he_uniform", use_bias=True) for i in range(n_layers-1)]
        self.hidden_layers.append(keras.layers.Dense(units=self.N, 
                                                 activation=hidden_activation, 
                                                 kernel_initializer=self.kernel_initializer, 
                                                 bias_initializer=self.bias_initializer(min_val=self.A,max_val=self.B), use_bias=True))
        self.linear_layer = keras.layers.Dense(units=1, activation=None, kernel_initializer=None, use_bias=False)
        
    def build(self, input_shape):
        super(u_net, self).build(input_shape)

    # --- MÉTODOS STATELESS (para entrenamiento JAX) ---
    def s_call(self, t_vars, nt_vars, x):
        phi = self.s_call_vect(t_vars, x)
        linear_W = nt_vars[0]
        return jnp.dot(phi, linear_W)

    def s_call_vect(self, params, x):
        y = x
        num_hidden_params = 2 * self.n_layers
        hidden_params = params[:num_hidden_params]
        
        for i in range(self.n_layers):
            layer = self.hidden_layers[i]
            W = hidden_params[2 * i]
            b = hidden_params[2 * i + 1]
            y = layer.activation(jnp.dot(y, W) + b)
        return y

    # --- Derivadas STATELESS (Escalares) ---
    def s_dbwd(self, t_vars, nt_vars, x):
        call_fn_wrt_x = lambda x_in: jnp.sum(self.s_call(t_vars, nt_vars, x_in))
        return jax.grad(call_fn_wrt_x, argnums=0)(x)

    def s_ddbwd(self, t_vars, nt_vars, x):
            def u_fn(x_in):
                 val = self.s_call(t_vars, nt_vars, x_in[None, :])
                 return jnp.squeeze(val)
                 
            def du_fn(x_in):
                return jnp.sum(jax.grad(u_fn)(x_in))
                
            d2u_fn = jax.grad(du_fn)        
            return jax.vmap(d2u_fn)(x).reshape(-1, 1)

    # --- Derivadas STATELESS (Vectoriales) ---
    def _get_s_call_vect_unbatched_fn_stateless(self, params):
        def s_call_vect_unbatched(x_scalar):
            return self.s_call_vect(params, x_scalar[None, :]).squeeze(axis=0)
        return s_call_vect_unbatched
   
    def s_dbwd_vect(self, params, x):
        s_jac_fn = jax.jacrev(self._get_s_call_vect_unbatched_fn_stateless(params))
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(x)
        return jnp.squeeze(jacobians, axis=-1)

    def s_dfwd_vect(self, params, x):
        s_jac_fn = jax.jacfwd(self._get_s_call_vect_unbatched_fn_stateless(params))
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(x)
        return jnp.squeeze(jacobians, axis=-1)

    def s_ddbwd_vect(self, params, x):
        s_hess_fn = jax.jacrev(jax.jacrev(self._get_s_call_vect_unbatched_fn_stateless(params)))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(x)
        return jnp.squeeze(hessians, axis=(-1, -2))

    def s_ddfwd_vect(self, params, x):
        s_hess_fn = jax.jacfwd(jax.jacfwd(self._get_s_call_vect_unbatched_fn_stateless(params)))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(x)
        return jnp.squeeze(hessians, axis=(-1, -2))

#%%       
class HybridSirenNet(keras.Model):
    """
    Red híbrida SIREN modificada con soporte para diferentes Enforcing BCs y
    opción para activar/desactivar el mapeo de características de Fourier.
    """
    def __init__(self, A, B, N, n_layers, 
                 kappa_min=1.0, kappa_max=10.0, seed=42, 
                 hidden_activation=jnp.tanh,
                 use_fourier=True, # <--- NUEVO FLAG AÑADIDO
                 kernel_initializer="glorot_uniform", 
                 bias_initializer="glorot_uniform",
                 first_kernel_initializer="glorot_uniform",
                 first_bias_initializer="glorot_uniform",
                 impose_bc=True,
                 bc_type="sine", 
                 **kwargs):
        super(HybridSirenNet, self).__init__(**kwargs)
        self.N = N
        self.A = A
        self.B = B
        self.n_layers = n_layers
        self.impose_bc = impose_bc
        self.bc_type = bc_type
        self.hidden_activation = hidden_activation 
        self.use_fourier = use_fourier # Guardamos la elección
        
        self.kappa_min = kappa_min
        self.kappa_max = kappa_max

        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer

        # --- Lógica de inicialización adaptativa ---
        if self.use_fourier:
            key = jax.random.PRNGKey(seed)
            siren_limit = 1.0
            self.actual_first_kernel_init = keras.initializers.RandomUniform(minval=-siren_limit, maxval=siren_limit)
            self.actual_first_bias_init = keras.initializers.RandomUniform(minval=-jnp.pi, maxval=jnp.pi)
            
            log_min = jnp.log(self.kappa_min)
            log_max = jnp.log(self.kappa_max)
            u = jax.random.uniform(key, shape=(1, N), minval=log_min, maxval=log_max)
            self.k_vector = jnp.exp(u)
        else:
            self.actual_first_kernel_init = first_kernel_initializer
            self.actual_first_bias_init = first_bias_initializer
            self.k_vector = 1.0 # Valor seguro, no se usará
        
        # --- Definición de Capas ---
        self.first_layer = keras.layers.Dense(
            units=self.N, 
            activation=None, 
            kernel_initializer=self.actual_first_kernel_init, 
            bias_initializer=self.actual_first_bias_init, 
            use_bias=True
        )
        
        self.hidden_layers = []
        for _ in range(n_layers - 1):
            self.hidden_layers.append(
                keras.layers.Dense(
                    units=self.N, 
                    activation=self.hidden_activation, 
                    kernel_initializer=self.kernel_initializer, 
                    bias_initializer=self.bias_initializer, 
                    use_bias=True
                )
            )
        
        self.linear_layer = keras.layers.Dense(
            units=1, 
            activation=None, 
            kernel_initializer="zeros", 
            use_bias=False 
        )

    def _normalize(self, x):
        """Normaliza el dominio [A, B] a [-1, 1]"""
        return 2.0 * (x - self.A) / (self.B - self.A) - 1.0

    def _apply_bc_function(self, h, x):
        """Aplica la función de enforcing según el tipo seleccionado."""
        if not self.impose_bc:
            return h
            
        if self.bc_type == "poly":
            return h * (x - self.A) * (self.B - x)
            
        elif self.bc_type == "sine":
            x_norm_01 = (x - self.A) / (self.B - self.A)
            return h * jnp.sin(jnp.pi * x_norm_01)
            
        else:
            return h

    # --- MÉTODOS STATEFUL (Keras standard) ---    
    def call_vect(self, inputs):
        x_norm = self._normalize(inputs)
        
        h = self.first_layer(x_norm) 
        
        # APLICACIÓN CONDICIONAL DE FOURIER MAPPING
        if self.use_fourier:
            h = jnp.sin(self.k_vector * h)
        else:
            h = self.hidden_activation(h)
        
        for layer in self.hidden_layers:
            h = layer(h)
        
        # APLICAR BC MODIFICADO
        h = self._apply_bc_function(h, inputs)
            
        return h

    def call(self, inputs):
        if len(self.trainable_variables) == 0:
            out = self.call_vect(inputs)
            return self.linear_layer(out)
        
        all_params = [v.value for v in self.trainable_variables]
        t_vars = all_params[:-1] 
        nt_vars = all_params[-1:]
        
        return self.s_call(t_vars, nt_vars, inputs)

    # --- MÉTODOS STATELESS (Para JAX JIT/Grad) ---
    def s_call_vect(self, params, x):
        x_norm = self._normalize(x)
        
        w0, b0 = params[0], params[1]
        z = jnp.dot(x_norm, w0) + b0
        
        # APLICACIÓN CONDICIONAL DE FOURIER MAPPING
        if self.use_fourier:
            h = jnp.sin(self.k_vector * z)
        else:
            h = self.hidden_activation(z)
        
        idx = 2
        for i in range(self.n_layers - 1):
            w, b = params[idx], params[idx+1]
            z_layer = jnp.dot(h, w) + b
            h = self.hidden_activation(z_layer)
            idx += 2
            
        # APLICAR BC MODIFICADO
        h = self._apply_bc_function(h, x)
          
        return h

    def s_call(self, t_vars, nt_vars, x):
        phi = self.s_call_vect(t_vars, x)
        linear_W = nt_vars[0]
        return jnp.dot(phi, linear_W)

    # --- DERIVADAS (Reutilizan s_call) ---
    def s_dbwd(self, t_vars, nt_vars, x):
        call_fn_wrt_x = lambda x_in: jnp.sum(self.s_call(t_vars, nt_vars, x_in))
        return jax.grad(call_fn_wrt_x, argnums=0)(x)

    def s_ddbwd(self, t_vars, nt_vars, x):
            def u_fn(x_in):
                 val = self.s_call(t_vars, nt_vars, x_in[None, :])
                 return jnp.squeeze(val)
            def du_fn(x_in):
                return jnp.sum(jax.grad(u_fn)(x_in))
            d2u_fn = jax.grad(du_fn)        
            return jax.vmap(d2u_fn)(x).reshape(-1, 1)

    # --- DERIVADAS VECTORIALES ---
    def _get_s_call_vect_unbatched_fn_stateless(self, params):
        def s_call_vect_unbatched(x_scalar):
            return self.s_call_vect(params, x_scalar[None, :]).squeeze(axis=0)
        return s_call_vect_unbatched
   
    def s_dbwd_vect(self, params, x):
        s_jac_fn = jax.jacrev(self._get_s_call_vect_unbatched_fn_stateless(params))
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(x)
        return jnp.squeeze(jacobians, axis=-1)
    
    def s_dfwd_vect(self, params, x):
        s_jac_fn = jax.jacfwd(self._get_s_call_vect_unbatched_fn_stateless(params)) 
        batch_jac_fn = jax.vmap(s_jac_fn)
        jacobians = batch_jac_fn(x)
        return jnp.squeeze(jacobians, axis=-1)

    def s_ddbwd_vect(self, params, x):
        s_hess_fn = jax.jacrev(jax.jacrev(self._get_s_call_vect_unbatched_fn_stateless(params)))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(x)
        return jnp.squeeze(hessians, axis=(-1, -2))

    def s_ddfwd_vect(self, params, x):
        s_hess_fn = jax.jacfwd(jax.jacfwd(self._get_s_call_vect_unbatched_fn_stateless(params)))
        batch_hess_fn = jax.vmap(s_hess_fn)
        hessians = batch_hess_fn(x)
        return jnp.squeeze(hessians, axis=(-1, -2))

    # --- VISUALIZATION METHODS ---

    def plot_trial_basis(self, params, num_points=1000):
        x_plot = jnp.linspace(self.A, self.B, num_points)[:, None]
        y_plot = self.s_call_vect(params, x_plot)
        plt.figure(figsize=(8, 5))
        plt.plot(x_plot, y_plot, linewidth=1, alpha=0.7)
        
        # Título dinámico
        bc_str = r"$(x-A)(B-x)$" if self.bc_type == "poly" else r"$\sin(\pi \frac{x-A}{B-A})$"
        fourier_str = "ON" if self.use_fourier else "OFF"
        
        plt.title(f"Trial Basis (Hybrid SIREN) - Fourier Mapping: {fourier_str}\nBC: {self.bc_type} | Envelope: {bc_str}", fontsize=14)
        plt.xlabel("Domain x", fontsize=12)
        plt.ylabel(r"$\phi_i(x)$", fontsize=12)
        plt.tick_params(axis='both', labelsize=12)
        plt.axvline(x=self.A, color='k', linestyle='--', linewidth=1, label='Boundary')
        plt.axvline(x=self.B, color='k', linestyle='--', linewidth=1)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()   
        
    def plot_trial_dbasis(self, params, num_points=1000):
        x_plot = jnp.linspace(self.A, self.B, num_points)[:, None]
        y_plot = self.s_dfwd_vect(params, x_plot)
        plt.figure(figsize=(8, 5))
        plt.plot(x_plot, y_plot, linewidth=1, alpha=0.7)
        
        fourier_str = "ON" if self.use_fourier else "OFF"
        plt.title(f"Trial Basis Derivatives (BC: {self.bc_type} | Fourier: {fourier_str})", fontsize=14)
        plt.xlabel("Domain x", fontsize=12)
        plt.ylabel(r"$\phi'_i(x)$", fontsize=12) 
        plt.tick_params(axis='both', labelsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()




if __name__ == "__main__":
    print("="*60)
    print("EJECUTANDO SCRIPT DE PRUEBA DE MODELS.PY")
    print("="*60)

    # 1. Configuración del Dominio de prueba
    A_test, B_test = -1.0, 1.0
    N_test = 10
    n_layers_test = 3
    
    # Grid para evaluación numérica
    x_test = jnp.linspace(A_test, B_test, 100).reshape(-1, 1)

    # ---------------------------------------------------------
    # PRUEBA 1: u_net con Condiciones de Contorno (Hard BCs)
    # ---------------------------------------------------------
    print("\n--- [1] Probando u_net (impose_bc=True) ---")
    
    # Instanciamos el modelo
    model_unet = u_net(A=A_test, B=B_test, N=N_test, n_layers=n_layers_test, 
                       impose_bc=True, 
                       kernel_initializer="glorot_uniform", 
                       bias_initializer="zeros")

    # Inicialización diferida (Build) pasando un dummy input
    dummy_input = jnp.zeros((1, 1))
    _ = model_unet(dummy_input)
    print(f"Modelo u_net construido. Variables entrenables: {len(model_unet.trainable_variables)}")

    # Verificación numérica de BCs
    u_at_A = model_unet(jnp.array([[A_test]]))
    u_at_B = model_unet(jnp.array([[B_test]]))
    
    print(f"Predicción en A={A_test}: {u_at_A[0,0]:.2e} (Debería ser ~0.0)")
    print(f"Predicción en B={B_test}: {u_at_B[0,0]:.2e} (Debería ser ~0.0)")

    # Prueba de derivadas (Stateful)
    du = model_unet.dbwd(x_test)
    d2u = model_unet.ddbwd(x_test)
    print(f"Forma de la primera derivada du/dx: {du.shape}")
    print(f"Forma de la segunda derivada d2u/dx2: {d2u.shape}")

    # Visualización de bases
    print("Generando gráficos de bases para u_net...")
    params_unet = model_unet.trainable_variables
    model_unet.plot_trial_basis(params_unet)  

    # ---------------------------------------------------------
    # PRUEBA 2: HybridSirenNet (SIREN en primera capa ON)
    # ---------------------------------------------------------
    print("\n--- [2] Probando HybridSirenNet (Fourier=ON, kappa=5.0) ---")
    
    kappa_val = 5.0
    model_siren = HybridSirenNet(A=A_test, B=B_test, N=N_test, n_layers=n_layers_test,
                                 kappa_min=0,
                                 kappa_max=10,
                                 use_fourier=True, # Flag activado
                                 impose_bc=True)
    
    _ = model_siren(dummy_input)
    
    params_siren = model_siren.trainable_variables
    t_vars = params_siren[:-1] 
    nt_vars = params_siren[-1:] 
    
    u_siren_jit = model_siren.s_call(t_vars, nt_vars, x_test)
    print(f"Salida JIT Siren shape: {u_siren_jit.shape}")
    
    print("Generando gráficos de bases para HybridSirenNet (Fourier ON)...")
    model_siren.plot_trial_basis(params_siren)

    # ---------------------------------------------------------
    # PRUEBA 3: HybridSirenNet (SIREN en primera capa OFF)
    # ---------------------------------------------------------
    print("\n--- [3] Probando HybridSirenNet (Fourier=OFF) ---")
    
    model_siren_off = HybridSirenNet(A=A_test, B=B_test, N=N_test, n_layers=n_layers_test,
                                     use_fourier=False, # Flag desactivado
                                     impose_bc=True)
    
    _ = model_siren_off(dummy_input)
    params_siren_off = model_siren_off.trainable_variables
    
    print("Generando gráficos de bases para HybridSirenNet (Fourier OFF)...")
    model_siren_off.plot_trial_basis(params_siren_off)

    print("\nSCRIPT FINALIZADO CON ÉXITO.")