#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
importance_sampling.py

Extensión de MonteCarlo1D para muestreo no uniforme (Importance Sampling).
Genera mallas concentradas alrededor de una singularidad para reducir la 
varianza del gradiente en problemas con baja regularidad (e.g., Dipolos).
"""

import jax
import jax.numpy as jnp
from integration import MonteCarlo1D

def make_graded_grid(A, B, num_intervals, x0, beta=2.0):
    """
    Genera una malla 1D no uniforme concentrada en x0.
    
    Args:
        A, B: Límites del dominio.
        num_intervals: Número de subintervalos.
        x0: Ubicación de la singularidad (donde se concentran los puntos).
        beta: Grado de concentración. 
              beta=1.0 -> Uniforme. 
              beta>1.0 -> Concentrada en x0 (ej: 2.5).
    """
    # 1. Malla uniforme en espacio computacional xi en [0, 1]
    xi = jnp.linspace(0, 1, num_intervals + 1)
    
    # 2. Encontrar xi_0 tal que el mapeo f(xi_0) = x0
    xi_0 = (x0 - A) / (B - A)
    
    # 3. Función de estiramiento (stretching function)
    # Deformamos la distancia a xi_0 elevándola a la potencia 'beta'
    dist = jnp.abs(xi - xi_0)
    s = jnp.power(dist, beta)
    
    # 4. Mapeo al dominio físico [A, B]
    x = jnp.where(
        xi < xi_0,
        x0 - (x0 - A) * (s / (xi_0**beta)),       # Rama izquierda
        x0 + (B - x0) * (s / ((1 - xi_0)**beta))  # Rama derecha
    )
    
    # Asegurar extremos exactos por estabilidad numérica
    x = x.at[0].set(A)
    x = x.at[-1].set(B)
    
    return x

class ImportanceSamplingMC1D(MonteCarlo1D):
    """
    Hereda de MonteCarlo1D pero implementa subintervalos 
    de ancho variable (Importance Sampling).
    """
    def __init__(self, K, A, B, order=None, concentration=2.0, singularity=0.5):
        # Inicializa la lógica base (calcula num_subintervals, etc.)
        super().__init__(K=K, A=A, B=B, P=order)
        
        # --- GENERACIÓN DE MALLA NO UNIFORME ---
        if concentration > 1.0:
            self.grid = make_graded_grid(A, B, self.num_subintervals, singularity, concentration)
        else:
            self.grid = jnp.linspace(A, B, self.num_subintervals + 1)
            
        # --- VECTORIZACIÓN DE INTERVALOS ---
        # self.scale ahora es un VECTOR (N, 1), no un escalar como en la clase base.
        # Representa el semi-ancho de CADA subintervalo individual.
        widths = self.grid[1:] - self.grid[:-1]
        self.scale_vec = (widths / 2.0).reshape(-1, 1)
        
        # Centros de cada intervalo
        self.centers = ((self.grid[:-1] + self.grid[1:]) / 2.0).reshape(-1, 1)

    # Sobrescribimos los métodos P0, P1, P3 para usar broadcasting con self.scale_vec
    
    def call_P0(self, key):
        # Regla P0: 1 punto aleatorio por intervalo
        u = jax.random.uniform(key, shape=(self.num_subintervals, 1), minval=-1.0, maxval=1.0)
        
        # Broadcasting: (N, 1) + (N, 1) * (N, 1)
        points = self.centers + self.scale_vec * u
        
        # Peso = ancho del intervalo local = 2 * scale_vec
        weights = 2.0 * self.scale_vec 
        
        return points.flatten().reshape(-1, 1), weights.flatten().reshape(-1, 1)

    def call_P1(self, key):
        # Regla P1: 2 puntos antitéticos por intervalo
        u = jax.random.uniform(key, shape=(self.num_subintervals, 1), minval=-1.0, maxval=1.0)
        local_points = jnp.concatenate([u, -u], axis=1) # (N, 2)
        
        # Broadcasting: (N, 1) + (N, 1) * (N, 2)
        points = self.centers + self.scale_vec * local_points 
        
        # Peso promedio por punto = Ancho total / 2
        w_val = (2.0 * self.scale_vec) / 2.0 
        weights = jnp.concatenate([w_val, w_val], axis=1)
        
        return points.flatten().reshape(-1, 1), weights.flatten().reshape(-1, 1)

    def call_P3(self, key):
        # Regla P3: 3 puntos estratificados por intervalo
        k1, k2, k3 = jax.random.split(key, 3)
        u1 = jax.random.uniform(k1, (self.num_subintervals, 1), minval=-1.0, maxval=-1.0/3.0)
        u2 = jax.random.uniform(k2, (self.num_subintervals, 1), minval=-1.0/3.0, maxval=1.0/3.0)
        u3 = jax.random.uniform(k3, (self.num_subintervals, 1), minval=1.0/3.0, maxval=1.0)
        
        local_points = jnp.concatenate([u1, u2, u3], axis=1) # (N, 3)
        points = self.centers + self.scale_vec * local_points
        
        # Peso promedio por punto = Ancho total / 3
        w_val = (2.0 * self.scale_vec) / 3.0
        weights = jnp.concatenate([w_val, w_val, w_val], axis=1)
        
        return points.flatten().reshape(-1, 1), weights.flatten().reshape(-1, 1)