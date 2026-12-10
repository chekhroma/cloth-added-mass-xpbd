# Analytical reference formulas for added mass and hanging-chain modes
import numpy as np
from scipy.special import jn_zeros, ellipe

from .constants import G

CANTILEVER_BETA_L = np.array([1.8751040687119611, 4.6940911329741745, 7.8547574382376126, 10.995540734875467])

def chain_frequencies(L, n=3, g=G):
    return jn_zeros(0, n) / (4 * np.pi) * np.sqrt(g / L)

def cantilever_frequencies(L, B, w, n=3):
    return CANTILEVER_BETA_L[:n]**2 / (2 * np.pi * L**2) * np.sqrt(B / w)

def disk_added_mass(a, rho=1.0):
    return 8.0 / 3.0 * rho * a**3

def elliptic_disk_added_mass(a, b, rho=1.0):
    a, b = max(a, b), min(a, b)
    return 4.0 * np.pi / 3.0 * rho * a * b**2 / ellipe(1.0 - (b / a)**2)

def strip_added_mass_2d(a, rho=1.0):
    return rho * np.pi * a**2

def strip_pitch_inertia_2d(a, rho=1.0):
    return rho * np.pi * a**4 / 8.0

def wall_dipole_increment(m_inf, h, rho=1.0, parallel_wall=True):
    c = 16.0 if parallel_wall else 32.0
    return m_inf**2 / (c * np.pi * rho * h**3)

def periodic_added_mass_per_area(k, rho=1.0):
    return 2.0 * rho / abs(k)
