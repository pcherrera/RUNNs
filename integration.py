#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Last edited on [MONTH], [YEAR]

@author: curiarteb
"""

import jax
import jax.numpy as jnp
import warnings
jax.config.update("jax_enable_x64", True)

class MonteCarlo1D:
    """
    Generates 1D quadrature/Monte Carlo points and weights using different schemes.

    This class supports generating points for integration over the domain [A, B].
    It can use stratified sampling based on quadrature rules of different orders (P)
    applied to subintervals, or uniform random sampling over the whole domain.

    Attributes:
        K (int): Target total number of quadrature points.
        A (float): Lower bound of the integration domain.
        B (float): Upper bound of the integration domain.
        order (int | None): Specifies the quadrature rule type:
            - 0: 1 random point per subinterval (Midpoint rule structure).
            - 1: 2 symmetric random points per subinterval (Gaussian 2-point structure).
            - 3: 3 specific random points per subinterval (Specific 3-point rule).
            - None or other: Uniform random sampling over [A, B] (call_default).
        num_subintervals (int): Number of subintervals the domain [A, B] is divided into.
        points_per_subinterval (int): Number of points generated within each subinterval.
        grid (jnp.ndarray | None): Array of subinterval boundaries, shape (num_subintervals + 1,).
                                   None if order is None.
        scale (jnp.ndarray | None): Scaling factor for each subinterval (half-width), shape (num_subintervals, 1).
                                    None if order is None.
        bias (jnp.ndarray | None): Bias factor for each subinterval (midpoint), shape (num_subintervals, 1).
                                   None if order is None.
    """

    def __init__(self, key = 1234, K = 30, A = 0.0, B = 1.0, P = 3):
        """
        Initializes the MonteCarlo1D generator.

        Args:
            K (int): Target total number of quadrature points.
            A (float): Lower bound of the integration domain.
            B (float): Upper bound of the integration domain.
            P (int | None): Quadrature order/type {0, 1, 3, None}.
                           Specifies the structure of points within subintervals.
                           If None, uses uniform sampling over the full domain.
        """
        if not isinstance(K, int) or K <= 0:
            raise ValueError("K (total points) must be a positive integer.")
        if not isinstance(A, (float, int)) or not isinstance(B, (float, int)):
             raise ValueError("A and B (domain bounds) must be numbers.")
        if B <= A:
            raise ValueError(f"Domain upper bound B={B} must be greater than lower bound A={A}.")
        
        self.key = jax.random.PRNGKey(key)
        self.K = K
        self.A = float(A)
        self.B = float(B)
        self.order = P

        self.grid = None
        self.scale = None
        self.bias = None
        self.num_subintervals = 0
        self.points_per_subinterval = 0

        # Configure based on the chosen order P for stratified/panel methods
        if self.order == 0:
            self.points_per_subinterval = 1
            self.num_subintervals = K // self.points_per_subinterval
            if K % self.points_per_subinterval != 0:
                 warnings.warn(f"K={K} not divisible by points_per_subinterval={self.points_per_subinterval} for order P={self.order}. Using K={self.num_subintervals * self.points_per_subinterval} points.")
                 self.K = self.num_subintervals * self.points_per_subinterval # Adjust K
        elif self.order == 1:
            self.points_per_subinterval = 2
            if K % self.points_per_subinterval != 0:
                raise ValueError(f"K={K} must be divisible by {self.points_per_subinterval} for order P={self.order}.")
            self.num_subintervals = K // self.points_per_subinterval
        elif self.order == 3:
            self.points_per_subinterval = 3
            if K % self.points_per_subinterval != 0:
                 raise ValueError(f"K={K} must be divisible by {self.points_per_subinterval} for order P={self.order}.")
            self.num_subintervals = K // self.points_per_subinterval
        elif self.order is None:
            # Handled by call_default, no grid setup needed here.
             self.num_subintervals = 0 # Or 1 if thinking of the whole domain
             self.points_per_subinterval = K # All points in one "interval"
        else:
            warnings.warn(f"Unsupported order P={self.order}. Falling back to default uniform sampling.")
            self.order = None # Fallback to default
            self.num_subintervals = 0
            self.points_per_subinterval = K

        # Setup grid, scale, and bias if using a stratified method (order 0, 1, or 3)
        if self.order is not None and self.num_subintervals > 0:
            # Generate boundaries for the subintervals
            self.grid = jnp.linspace(self.A, self.B, num=self.num_subintervals + 1)
            b_grid = self.grid[1:]  # Upper bounds of subintervals
            a_grid = self.grid[:-1] # Lower bounds of subintervals

            # Calculate scale (half-width) and bias (midpoint) for mapping [-1, 1] to [a, b]
            self.scale = ((b_grid - a_grid) / 2.0).reshape(-1, 1) # Shape: (num_subintervals, 1)
            self.bias = ((b_grid + a_grid) / 2.0).reshape(-1, 1) # Shape: (num_subintervals, 1)


    def _master_to_local(self, points_weights_master):
        """
        Transforms points and weights from the master element [-1, 1] to the local subintervals.

        This applies the appropriate scaling and biasing based on the pre-calculated
        `self.scale` and `self.bias` for each subinterval. It assumes the input points
        are correctly ordered corresponding to the subintervals.

        Args:
            points_weights_master (tuple): A tuple (points, weights) where:
                - points: jnp.ndarray of shape (K, 1) with points in [-1, 1].
                          Expected ordering: points for interval 0, then interval 1, ...
                - weights: jnp.ndarray of shape (K, 1) with corresponding weights for [-1, 1].

        Returns:
            tuple: A tuple (points_local, weights_local) where:
                - points_local: jnp.ndarray of shape (K, 1) scaled to the domain [A, B].
                - weights_local: jnp.ndarray of shape (K, 1) scaled for integration on [A, B].

        Raises:
            ValueError: If scale or bias haven't been initialized (e.g., if order is None).
        """
        if self.scale is None or self.bias is None:
            raise ValueError("Scale and Bias not available for master_to_local transformation (order might be None).")

        points_master, weights_master = points_weights_master # Shape (K, 1) each

        # Repeat scale/bias for each point within a subinterval
        # Example: If scale is (N_sub, 1) and points_per_subinterval is P,
        # we need scale repeated to shape (N_sub * P, 1) = (K, 1)
        scale_repeated = jnp.repeat(self.scale, self.points_per_subinterval, axis=0)
        bias_repeated = jnp.repeat(self.bias, self.points_per_subinterval, axis=0)

        # Apply affine transformation: local_pt = scale * master_pt + bias
        points_local = scale_repeated * points_master + bias_repeated

        # Apply scaling to weights: local_w = scale * master_w
        weights_local = scale_repeated * weights_master

        # Ensure final shapes are column vectors (redundant if inputs/ops are correct, but safe)
        return points_local.reshape(-1, 1), weights_local.reshape(-1, 1)

    def _rawP0(self, key):
        """Generates 1 random point and weight in [-1, 1] for each subinterval."""
        # Generate one random point per subinterval
        x = jax.random.uniform(key=key, shape=(self.num_subintervals, 1), minval=-1.0, maxval=1.0)
        # Weight for 1-point rule in [-1, 1] is 2
        w = 2.0 * jnp.ones_like(x)
        # Total points = num_subintervals * 1 = K (for P=0)
        return x, w # Shape: (K, 1)

    def _callP0(self, key):
        """Generates points/weights for order P=0 and scales them."""
        return self._master_to_local(self._rawP0(key))

    def _rawP1(self, key):
        """Generates 2 symmetric random points/weights in [-1, 1] for each subinterval."""
        # Generate N/2 base random points
        x1 = jax.random.uniform(key=key, shape=(self.num_subintervals, 1), minval=-1.0, maxval=1.0)
        # Create symmetric counterparts
        x2 = -x1
        # Stack points: [x1_interval0, x2_interval0, x1_interval1, x2_interval1, ...]
        # Need to interleave or carefully stack then reshape. Let's stack then reshape.
        x = jnp.concatenate([x1, x2], axis=1) # Shape (num_subintervals, 2)
        x = x.reshape(-1, 1) # Shape (K, 1) where K = num_subintervals * 2

        # Weight for 2-point symmetric rule in [-1, 1] is 1 for each point
        w = jnp.ones_like(x)
        return x, w # Shape: (K, 1)

    def _callP1(self, key):
        """Generates points/weights for order P=1 and scales them."""
        return self._master_to_local(self._rawP1(key))

    def _rawP3(self, key):
        """Generates 3 specific random points/weights in [-1, 1] for each subinterval."""
         # Ensure x2 avoids exactly 0 for stability in weight calculation
        x2_base = jax.random.uniform(key=key, shape=(self.num_subintervals, 1), minval=1e-9, maxval=1.0)
        x2 = x2_base**(1.0 / 3.0) # Shape (num_subintervals, 1)
        x1 = -x2                 # Shape (num_subintervals, 1)
        x12 = jnp.zeros_like(x1) # Shape (num_subintervals, 1)

        # Stack points: [x1_int0, x12_int0, x2_int0, x1_int1, x12_int1, x2_int1, ...]
        # Concatenate along a new dimension then reshape
        x = jnp.stack([x1, x12, x2], axis=1) # Shape (num_subintervals, 3, 1)
        x = x.reshape(-1, 1) # Shape (K, 1) where K = num_subintervals * 3

        # Calculate corresponding weights
        w1 = 1.0 / (3.0 * x1**2)
        w12 = 2.0 * (1.0 - 1.0 / (3.0 * x1**2)) # Corresponds to x12=0
        w2 = w1 # Same as w1 because x2**2 = x1**2

        # Stack weights similarly
        w = jnp.stack([w1, w12, w2], axis=1) # Shape (num_subintervals, 3, 1)
        w = w.reshape(-1, 1) # Shape (K, 1)

        return x, w # Shape: (K, 1)

    def _callP3(self, key):
        """Generates points/weights for order P=3 and scales them."""
        return self._master_to_local(self._rawP3(key))

    def _call_default(self, key):
        """
        Generates K points uniformly distributed in [A, B] with equal weights.
        This is standard Monte Carlo sampling over the full domain.
        """
        # Generate K points directly in the target domain [A, B]
        points = jax.random.uniform(key=key, shape=(self.K, 1), minval=self.A, maxval=self.B)

        # Assign equal weights such that sum(weights) = domain_width = B - A
        domain_width = self.B - self.A
        weights = (domain_width / self.K) * jnp.ones(shape=(self.K, 1))

        return points, weights

    def __call__(self, key):
        """
        Generates quadrature points and weights based on the initialized order.

        Args:
            key (jax.random.PRNGKey): PRNG key for random number generation.

        Returns:
            tuple: A tuple (points, weights) containing JAX arrays for quadrature points
                   (shape=(K, 1)) and corresponding weights (shape=(K, 1)).

        Raises:
            ValueError: If the internal state is inconsistent.
        """
        
        # Dispatch to the appropriate method based on the stored order
        if self.order == 0:
            if self.scale is None: raise ValueError("Inconsistent state: Order is 0 but grid/scale/bias not initialized.")
            return self._callP0(key)
        elif self.order == 1:
            if self.scale is None: raise ValueError("Inconsistent state: Order is 1 but grid/scale/bias not initialized.")
            return self._callP1(key)
        elif self.order == 3:
            if self.scale is None: raise ValueError("Inconsistent state: Order is 3 but grid/scale/bias not initialized.")
            return self._callP3(key)
        else: # Includes order = None or any other unsupported value
            # Use the default uniform sampling method
            return self._call_default(key)

class MonteCarlo2D:
    """
    Generates 2D quadrature/Monte Carlo points and weights.
    
    Currently supports:
        - P=1: Stratified antithetic sampling (P1 stochastic rule) over a 2D grid.
    """
    def __init__(self, key=1234, Nx=20, Ny=20, a=-1.0, b=1.0, P=1):
        self.key = jax.random.PRNGKey(key)
        self.Nx = Nx
        self.Ny = Ny
        self.a = float(a)
        self.b = float(b)
        self.order = P
        
        self.N_cells = Nx * Ny
        self.cell_area = ((self.b - self.a) / Nx) * ((self.b - self.a) / Ny)
        dx = (self.b - self.a) / Nx
        dy = (self.b - self.a) / Ny
        
        grid_x = jnp.linspace(self.a + dx/2, self.b - dx/2, Nx)
        grid_y = jnp.linspace(self.a + dy/2, self.b - dy/2, Ny)
        CX, CY = jnp.meshgrid(grid_x, grid_y, indexing='ij')
        
        self.centers = jnp.stack([CX.ravel(), CY.ravel()], axis=-1)
        self.half = jnp.array([dx/2.0, dy/2.0])
        
        if self.order not in [0, 1]:
            warnings.warn(f"Unsupported order P={self.order} for 2D. Defaulting to P=1.")
            self.order = 1
            
    def _callP0(self, key):
        """
        P0 Rule (Order 0) for 2D Squares (Stratified MC):
        - Master element [-1, 1]^2
        - Nodes (J=1): x1 ~ U([-1, 1]^2)
        - Master weights: w1 = 1
        - Local weights: w_local = w_master * Area_cell
        """
        r = jax.random.uniform(key, shape=(self.N_cells, 2), minval=-1.0, maxval=1.0)
        pts = self.centers + r * self.half
        weights = jnp.full((self.N_cells,), self.cell_area)
        return pts, weights
            
    def _callP1(self, key):
        """
        P1 Rule (Order 1) for 2D Squares:
        - Master element [-1, 1]^2
        - Nodes (J=2): x1 ~ U([-1, 1]^2), x2 = -x1
        - Master weights: w1 = w2 = 1/2
        - Local weights: w_local = w_master * Area_cell
        """
        # x1 distributed uniformly in [-1, 1]^2
        r = jax.random.uniform(key, shape=(self.N_cells, 2), minval=-1.0, maxval=1.0)
        
        # master_to_local mapping: x_local = center + x_master * half_width
        pts_pos = self.centers + r * self.half      # maps x1
        pts_neg = self.centers + (-r) * self.half   # maps x2 = -x1
        
        # Interleave or concatenate points
        pts = jnp.concatenate([pts_pos, pts_neg], axis=0)
        
        # Local weights = (1/2) * cell_area
        weights = jnp.full((2 * self.N_cells,), self.cell_area / 2.0)
        
        return pts, weights
        
    def __call__(self, key):
        if self.order == 0:
            return self._callP0(key)
        elif self.order == 1:
            return self._callP1(key)
        else:
            return self._callP1(key)

def make_data_generator(mc_config_obj, key_seed):
    """
    Crea un generador infinito de Python que produce pares (puntos, pesos).
    Maneja el estado aleatorio fuera del grafo compilado de JAX.
    
    Args:
        mc_config_obj: Instancia de MC1D.
        key_seed: PRNGKey inicial de JAX.
        
    Yields:
        (points, weights): Tupla compatible con Keras (x, y).
    """
    key = key_seed
    while True:
        key, subkey = jax.random.split(key)
        # Generamos los puntos usando la configuración existente
        points, weights = mc_config_obj(subkey)
        
        # Keras .fit espera tuplas (x, y) o (x, y, sample_weight).
        # Pasamos points como 'x' y weights como 'y'.
        yield (points, weights)
        

def make_dual_data_generator(mc_config_adam, mc_config_ls, key_seed):
    """
    Generador que produce dos sets de puntos independientes en cada paso:
    uno para el optimizador (Adam) y otro para la proyección (Least Squares).
    
    Returns:
        ((points_adam, weights_adam), (points_ls, weights_ls))
    """
    key = key_seed
    while True:
        key, subkey_adam, subkey_ls = jax.random.split(key, 3)
        
        # Generar puntos para Adam
        points_adam, weights_adam = mc_config_adam(subkey_adam)
        
        # Generar puntos para LS
        points_ls, weights_ls = mc_config_ls(subkey_ls)
        
        # Retornar estructura dual
        yield ((points_adam, weights_adam), (points_ls, weights_ls))