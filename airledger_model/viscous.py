# Viscous boundary-layer estimates for oscillating sheets
import numpy as np
from scipy.special import kve

from .constants import NU_AIR

def reynolds(omega, b, nu=NU_AIR):
    return omega * b**2 / (4.0 * nu)

def gamma_circ(Re):
    Re = np.asarray(Re, float)
    s = np.sqrt(1j * Re)
    z = -1j * s
    return 1.0 + 4j * kve(1, z) / (s * kve(0, z))

def omega_sader_unverified(Re):
    tau = np.log10(np.asarray(Re, float))
    num_r = (0.91324 - 0.48274 * tau + 0.46842 * tau**2 - 0.12886 * tau**3 + 0.044055 * tau**4
             - 0.0035117 * tau**5 + 0.00069085 * tau**6)
    den_r = (1 - 0.56964 * tau + 0.48690 * tau**2 - 0.13444 * tau**3 + 0.045155 * tau**4
             - 0.0035862 * tau**5 + 0.00069085 * tau**6)
    num_i = (-0.024134 - 0.029256 * tau + 0.016294 * tau**2 - 0.00010961 * tau**3 + 0.000064577 * tau**4
             - 0.000044510 * tau**5)
    den_i = (1 - 0.59702 * tau + 0.55182 * tau**2 - 0.18357 * tau**3 + 0.079156 * tau**4
             - 0.014369 * tau**5 + 0.0028361 * tau**6)
    return num_r / den_r + 1j * num_i / den_i

def gamma_rect_unverified(Re):
    return omega_sader_unverified(Re) * gamma_circ(Re)

def viscous_mode_estimate(f_inviscid, w, mu3d, W, nu=NU_AIR, use_rect=False, iterations=20):
    k_eff = (2 * np.pi * f_inviscid)**2 * (w + mu3d)
    f = f_inviscid
    for _ in range(iterations):
        Re = reynolds(2 * np.pi * f, W, nu)
        gam = gamma_rect_unverified(Re) if use_rect else gamma_circ(Re)
        mu_eff = mu3d * gam.real
        f_new = np.sqrt(k_eff / (w + mu_eff)) / (2 * np.pi)
        if abs(f_new - f) < 1e-12:
            f = f_new
            break
        f = f_new
    zeta = mu3d * gam.imag / (2 * (w + mu_eff))
    return dict(f=float(f), mu_eff=float(mu_eff), zeta=float(zeta), Re=float(Re), gamma=complex(gam))
