#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: alejandro
"""
import jax.numpy as jnp
import keras

# class EquispacedKernelInitializer(keras.initializers.Initializer):
    
#     def __call__(self, shape, dtype=None):
#         input_dim, n_out = shape
#         if n_out % 2 != 0:
#             raise ValueError(f"Number of output units must be even, but got {n_out}")

#         w_pattern = jnp.tile(jnp.array([1., -1.]), n_out // 2).reshape(1, n_out)
#         kernel = jnp.tile(w_pattern, (input_dim, 1))
#         return jnp.asarray(kernel, dtype=dtype)

# class EquispacedBiasInitializer(keras.initializers.Initializer):

#     def __call__(self, shape, dtype=None):
#         n_out, = shape
#         if n_out % 2 != 0:
#             raise ValueError(f"Number of output units must be even, but got {n_out}")

#         kk = jnp.arange(1, n_out//2+1).reshape(-1, 1)
#         c = kk/(n_out//2+1)
#         C = jnp.repeat(c, 2, axis=0).flatten()

#         w = jnp.array([1., -1.])
#         W = jnp.tile(w, n_out//2)

#         b = -W*C
#         return jnp.asarray(b, dtype=dtype)


####################################
####################################
####################################
####################################
####################################
####################################
    
# class EquispacedKernelInitializer(keras.initializers.Initializer):
    
#     def __call__(self, shape, dtype=None):
#         input_dim, n_out = shape
        
#         #w_pattern = jnp.tile(jnp.array([1., -1.]), n_out // 2).reshape(1, n_out)
#         # kernel = jnp.tile(w_pattern, (input_dim, 1))
#         kernel = jnp.ones((input_dim , n_out))
#         return jnp.asarray(kernel, dtype=dtype)

# class EquispacedBiasInitializer(keras.initializers.Initializer):

#     def __call__(self, shape, dtype=None):
#         n_out, = shape
#         if n_out % 2 != 0:
#             raise ValueError(f"Number of output units must be even, but got {n_out}")

#         kk = jnp.array([(k) for k in range(0, n_out)])#.reshape(-1,1)
#         C = (kk)/(n_out + 1)
#         # C = jnp.repeat(c, 2, axis = 0)
#         # w = jnp.array([1,-1])
#         W = jnp.ones_like(C)
#         b = -W*C
#         return jnp.asarray(b, dtype=dtype)


####################################
####################################
####################################
####################################
####################################

class EquispacedKernelInitializer(keras.initializers.Initializer):
    """
    Inicializador del Kernel.
    Mantiene la lógica de signos alternados (+1, -1).
    """
    def __call__(self, shape, dtype=None):
        input_dim, n_out = shape
        
        # Generamos los índices
        ii = jnp.arange(1, n_out + 1)
        
        # Generamos el patrón de signos (+1, -1, +1, ...)
        kernel = (-1)**(ii + 1)
        
        # Nos aseguramos de que tenga la forma correcta (1, n_out) o (input_dim, n_out)
        # Si se requiere broadcasting para input_dim > 1, se puede usar jnp.tile
        kernel = kernel.reshape(1, -1)
        
        # Opcional: Si necesitas que el kernel tenga dimensión completa (input_dim, n_out):
        # kernel = jnp.tile(kernel, (input_dim, 1))
        
        return jnp.asarray(kernel, dtype=dtype)

class EquispacedBiasInitializer(keras.initializers.Initializer):
    """
    Inicializador del Bias con mapeo afín.
    Distribuye los puntos de quiebre equiespaciadamente en [min_val, max_val].
    """
    def __init__(self, min_val=0.0, max_val=1.0):
        self.min_val = min_val
        self.max_val = max_val

    def __call__(self, shape, dtype=None):
        n_out, = shape
        
        # 1. Generar índices secuenciales
        ii = jnp.arange(1, n_out + 1)
        
        # 2. Calcular 't' normalizado entre (0, 1)
        # t representa la posición relativa del punto
        t = ii / (n_out + 1)
        
        # 3. Aplicar el mapeo afín x(t) = a(1-t) + b*t
        # a = self.min_val, b = self.max_val
        breaking_points = self.min_val * (1.0 - t) + self.max_val * t
        
        # 4. Calcular los pesos correspondientes (signos alternados)
        weights = (-1)**(ii + 1)
        
        # 5. Calcular el bias: b = -w * c
        b = -weights * breaking_points
        
        return jnp.asarray(b, dtype=dtype)

    def get_config(self):
        # Esto es necesario para que Keras pueda guardar/cargar el modelo
        return {"min_val": self.min_val, "max_val": self.max_val}
    
