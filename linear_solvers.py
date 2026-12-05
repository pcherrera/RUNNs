#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 19 14:42:49 2025

@author: pherrera
"""

import jax
import jax.numpy as jnp
import jax.scipy.linalg

def solve_least_squares_jacobi_jitter(B, F, jitter_ratio=1e-12):
    """
    Solves the linear system $Bw = F$ using Jacobi preconditioning 
    and Option 2 regularization (Diagonal Jitter).
    
    Args:
        B: Symmetric positive semi-definite matrix (Stiffness/Gram matrix).
        F: Right-hand side vector (Load vector).
        jitter_ratio: Relative regularization strength (default $10^{-10}$).
        
    Returns:
        w_final: Solution vector in the original basis.
    """
    # 1. Jacobi Preconditioning: Extract diagonal to compute scale factors
    diag_B = jnp.diag(B)
    # Use a small epsilon (1e-12) to prevent division by zero for inactive neurons
    scales = jnp.sqrt(jnp.maximum(diag_B, 1e-15))
    
    # 2. Normalize the system: $\tilde{B} = D^{-1/2} B D^{-1/2}$ and $\tilde{F} = D^{-1/2} F$
    # This transforms the matrix so that its diagonal elements are approximately 1.0
    B_tilde = B / jnp.outer(scales, scales)
    F_tilde = F / scales

    # 3. Option 2 Regularization (Diagonal Jitter)
    # Estimate the scale (max eigenvalue proxy). For Jacobi matrices, this is ~1.0.
    scale_proxy = jnp.max(jnp.diag(B_tilde)) 
    alpha = jitter_ratio * scale_proxy
    
    # Add the jitter to the diagonal to ensure the matrix is strictly Positive Definite
    B_reg = B_tilde + alpha * jnp.eye(B_tilde.shape[0])

    # 4. Solve the stabilized system
    # 'assume_a=pos' triggers a fast Cholesky-based solver for SPD matrices
    w_tilde = jax.scipy.linalg.solve(B_reg, F_tilde, assume_a='pos')

    # 5. Back-scaling: Transform the solution back to the original scale
    # $w_i = \tilde{w}_i / s_i$
    w_final = w_tilde / scales
    
    return w_final


def solve_least_squares_jacobi_svd(B, F, rcond_threshold=1e-10):
    """
    Solves the linear system Bw = F using Jacobi preconditioning 
    and Option 1 regularization (Truncated SVD/rcond).
    
    Args:
        B: Symmetric positive semi-definite matrix (Stiffness/Gram matrix).
        F: Right-hand side vector (Load vector).
        rcond_threshold: Relative cutoff for small singular values (default 10^-10).
        
    Returns:
        w_final: Solution vector in the original basis.
    """
    # 1. Jacobi Preconditioning: Extract diagonal to compute scale factors
    diag_B = jnp.diag(B)
    # Use a small epsilon (1e-12) to prevent division by zero for inactive neurons
    scales = jnp.sqrt(jnp.maximum(diag_B, 1e-12))
    
    # 2. Normalize the system: B_tilde = D^-1/2 * B * D^-1/2 and F_tilde = D^-1/2 * F
    # This ensures diagonal elements are ~1.0, improving numerical conditioning
    B_tilde = B / jnp.outer(scales, scales)
    F_tilde = F / scales

    # 3. Option 1 Regularization (Truncated SVD using rcond)
    # This automatically discards singular values smaller than rcond * max_singular_value.
    # It provides the most stable solution for redundant or ill-conditioned bases.
    w_tilde, _, _, _ = jnp.linalg.lstsq(B_tilde, F_tilde, rcond=rcond_threshold)

    # 4. Back-scaling: Transform the solution back to the original scale
    # w_i = w_tilde_i / s_i
    w_final = w_tilde / scales
    
    return w_final