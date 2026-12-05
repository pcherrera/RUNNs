#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 21 17:00:25 2025

@author: pherrera
"""
import os
# Asegurarse de que el backend esté configurado antes de importar keras
os.environ["KERAS_BACKEND"] = "jax"
import jax.numpy as jnp
import matplotlib.pyplot as plt
# Asegúrate de importar tu clase u_net
def plot_domain_frequencies(model, exact_fn, A, B, num_points=4096, tolerance=0.01, remove_dc=True):
    """
    Grafica solo las frecuencias dominantes cuya amplitud normalizada supera la 'tolerance'.
    Ayuda a limpiar el gráfico de ruido numérico insignificante.
    
    Args:
        tolerance: Valor entre 0 y 1. (Ej: 0.01 mostrará solo frecuencias con >1% de la amplitud máxima).
    """
    print(f"Filtrando frecuencias con amplitud relativa < {tolerance}...")
    
    # 1. Muestreo y FFT
    x_vals = jnp.linspace(A, B, num_points)[:, None]
    u_pred = model(x_vals)
    u_exact = exact_fn(x_vals)
    error_signal = jnp.ravel(u_exact - u_pred)
    
    fft_coeffs = jnp.fft.rfft(error_signal)
    amplitudes = jnp.abs(fft_coeffs)
    
    # 2. Eliminar DC si se pide
    if remove_dc:
        amplitudes = amplitudes.at[0].set(0.0)
        
    # 3. Normalizar
    max_amp = jnp.max(amplitudes)
    # Evitar división por cero
    norm_amplitudes = jnp.where(max_amp > 0, amplitudes / max_amp, amplitudes)
    
    # 4. Calcular eje de Frecuencias
    dx = (B - A) / (num_points - 1)
    frequencies = jnp.fft.rfftfreq(num_points, d=dx)
    
    # --- PASO CLAVE: FILTRADO ---
    # Creamos una máscara para seleccionar solo lo que supera la tolerancia
    mask = norm_amplitudes >= tolerance
    
    filtered_freqs = frequencies[mask]
    filtered_amps = norm_amplitudes[mask]
    
    # 5. Graficar
    plt.figure(figsize=(10, 5))
    
    # Usamos 'stem' (piruletas) porque al filtrar, los datos pueden quedar dispersos
    # y 'plot' podría unir líneas de forma extraña.
    markerline, stemlines, baseline = plt.stem(filtered_freqs, filtered_amps, linefmt='r-', markerfmt='ro', basefmt='k-')
    plt.setp(stemlines, 'linewidth', 1.5)
    
    plt.title(f'Dominant Error Frequencies (Tolerance > {tolerance})', fontsize=14)
    plt.xlabel('Spatial Frequency $k$', fontsize=12)
    plt.ylabel('Normalized Amplitude', fontsize=12)
    
    # Ajustar límites
    plt.ylim(0, 1.1)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Mostrar cuántas frecuencias sobrevivieron al filtro
    print(f"Mostrando {len(filtered_freqs)} frecuencias dominantes de un total de {len(frequencies)}.")
    
    plt.tight_layout()
    plt.show()
    
def get_error_dominant_frequency(u_current_fn, exact_fn, A, B, num_points=2048):
    """
    1. Calcula el Error E(x) = u_exact(x) - u_acumulado(x).
    2. Aplica FFT.
    3. Retorna la frecuencia dominante (angular) kappa = 2*pi*f_max.
    """
    # 1. Grilla
    x_grid = jnp.linspace(A, B, num_points).reshape(-1, 1)
    
    # 2. Evaluar Exacta y Aproximación Actual
    u_ex = exact_fn(x_grid).squeeze()
    u_approx = u_current_fn(x_grid).squeeze()
    
    # 3. Señal de Error
    error_signal = u_ex - u_approx
    
    # 4. FFT
    # Restamos la media para no detectar DC
    error_signal_ac = error_signal - jnp.mean(error_signal)
    
    fft_coeffs = jnp.fft.rfft(error_signal_ac)
    amplitudes = jnp.abs(fft_coeffs)
    freqs = jnp.fft.rfftfreq(num_points, d=(B-A)/(num_points-1))
    
    # 5. Encontrar pico (Ignorando DC en índice 0)
    peak_idx = jnp.argmax(amplitudes[1:]) + 1 
    peak_freq = freqs[peak_idx] # Ciclos por unidad de longitud
    
    # Convertir a frecuencia angular kappa
    kappa_detected = 2 * jnp.pi * peak_freq
    
    return float(kappa_detected), freqs, amplitudes


def dominant_frequency_analysis(func, a, b, target_resolution=1e-1, tolerance=0.1, padding_factor=10):
    """
    Analiza la frecuencia dominante con alta resolución (Zero Padding).
    
    Args:
        padding_factor: Factor para interpolar el espectro (Zero Padding). 
                        10 significa 10x más puntos en la gráfica de frecuencia.
    """
    # 1. Calcular N con alta densidad
    # Aumentamos los puntos base para tener buena resolución de Nyquist
    num_points = 2**13 
    
    # 2. Generar malla densa
    x = jnp.linspace(a, b, num_points)
    dx = (b - a) / (num_points - 1)
    
    # 3. Evaluar la señal
    y = func(x).flatten()
    
    # --- PROCESAMIENTO CON ZERO PADDING ---
    # Esto crea la "continuidad" en el espectro
    n_padded = len(y) * padding_factor
    
    # 4. Calcular FFT con padding
    fft_vals = jnp.fft.rfft(y, n=n_padded)
    fft_magnitudes = jnp.abs(fft_vals)
    freqs = jnp.fft.rfftfreq(n_padded, d=dx)

    # 5. Máscara de Seguridad (High-Pass Filter)
    min_freq = 0.25 
    mask = freqs > min_freq
    
    # Aplicar máscara
    fft_magnitudes = jnp.where(mask, fft_magnitudes, 0.0)
    
    # 6. Encontrar el pico dominante
    idx_max = jnp.argmax(fft_magnitudes)
    max_amp = fft_magnitudes[idx_max]
    
    kappa = 2 * jnp.pi * freqs[idx_max]
    
    # 7. Determinar Ancho de Banda (kappa_min, kappa_max)
    threshold = max_amp * tolerance
    
    idx_max_int = int(idx_max)
    l = idx_max_int
    r = idx_max_int
    
    while l > 0 and fft_magnitudes[l-1] >= threshold:
        l -= 1
        
    while r < len(fft_magnitudes) - 1 and fft_magnitudes[r+1] >= threshold:
        r += 1
        
    kappa_min = 2 * jnp.pi * freqs[l]
    kappa_max = 2 * jnp.pi * freqs[r]
    
    if kappa_min < 1e-6:
        kappa_min = 2 * jnp.pi * min_freq

    return (kappa, kappa_min, kappa_max), freqs, fft_magnitudes


def get_kappa_bounds_global(freqs, amplitudes, threshold_ratio=0.00, min_kappa_limit=1.0):
    """
    Calcula kappa_min y kappa_max basándose en TODAS las frecuencias significativas,
    no solo en el ancho del pico principal.
    
    Args:
        threshold_ratio: Consideramos 'significativa' cualquier frecuencia con 
                         amplitud > threshold_ratio * max_amplitud.
        min_kappa_limit: Evita kappas extremadamente bajos que causen problemas numéricos.
    """
    # 1. Definir umbral global
    max_amp = jnp.max(amplitudes)
    threshold = max_amp * threshold_ratio
    
    # 2. Encontrar índices donde la amplitud supera el umbral
    # Esto captura picos múltiples (ej: f=5 y f=50)
    significant_indices = jnp.where(amplitudes > threshold)[0]
    
    if len(significant_indices) == 0:
        return min_kappa_limit, min_kappa_limit * 10.0 # Fallback seguro
    
    # 3. Obtener frecuencias min y max de esos índices
    idx_min = significant_indices[0]
    idx_max = significant_indices[-1]
    
    # Convertir a Kappa (Frecuencia Angular: 2*pi*f)
    # Nota: Aseguramos que no sea 0 (componente DC)
    k_min_raw = 2 * jnp.pi * freqs[idx_min]
    k_max_raw = 2 * jnp.pi * freqs[idx_max]
    
    # 4. Seguridad y Holgura
    # Forzamos un mínimo para k_min (el seno de freq muy baja es casi lineal, malo para SIREN)
    k_min = max(min_kappa_limit, k_min_raw)
    
    # Aumentamos k_max un poco (ej. 20%) para dar "espacio" a la red
    k_max = max(k_max_raw * 1.2, k_min * 2.0)
    
    return k_min, k_max


def get_kappa_bounds_cumulative(freqs, amplitudes, low_perc=0.05, high_perc=0.95, min_kappa_limit=1.0, s=0):
    """
    Calcula kappa_min y kappa_max con alta precisión usando interpolación lineal,
    ideal para procesar señales con Zero-padding.
    """
    # 0. Convertir frecuencias a frecuencia angular (rad/s)
    omegas = 2 * jnp.pi * freqs

    # 1. Calcular la Densidad Espectral de Potencia (PSD) pesada por Sobolev
    power_spectral_density = (amplitudes**2) * jnp.power(1.0 + omegas**2, s)
    
    # 2. Calcular la NCPSD (Suma acumulada normalizada)
    cumulative_power = jnp.cumsum(power_spectral_density)
    total_power = cumulative_power[-1]
    
    if total_power < 1e-15:
        return float(min_kappa_limit), float(min_kappa_limit * 10.0)
    
    ncpsd = cumulative_power / total_power
    
    # 3. INTERPOLACIÓN LINEAL (Reemplaza a jnp.where para valores "finos")
    # Encontramos la frecuencia exacta donde se cruza el percentil
    f_min_fine = jnp.interp(low_perc, ncpsd, freqs)
    f_max_fine = jnp.interp(high_perc, ncpsd, freqs)
    
    # 4. Convertir a Kappa (2 * pi * f)
    k_min_raw = 2 * jnp.pi * f_min_fine
    k_max_raw = 2 * jnp.pi * f_max_fine
    
    # 5. Aplicar límites de seguridad
    k_min = jnp.maximum(min_kappa_limit, k_min_raw)
    # Margen del 10% y asegurar que k_max > k_min
    k_max = jnp.maximum(k_max_raw * 1.1, k_min + 1.0)
    
    return float(k_min), float(k_max)