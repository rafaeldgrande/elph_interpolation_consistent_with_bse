"""Atomic (Cartesian-displacement) basis -> phonon mode basis rotation.

Applied AFTER the electron-side gauge rotation and fine-grid interpolation
(elph_gauge_chain.py) -- these two operations commute, since the mode
rotation only acts on the last (Cartesian-displacement) axis, independent
of the electron/hole band indices.

Formula matches `xctph/xctph/write_eph_h5.py`'s Step 3 exactly (mass
reduction, Hermitize, diagonalize, 1/sqrt(2*omega) zero-point
normalization, Gamma-acoustic zeroing) -- validated against the shipped
LiF `xctph` reference `eph.h5` in
`tests/test_epb_reader_vs_reference.py` (frequencies match exactly at all
8 q-points; g_nu matches to machine precision once accounting for the
expected eigenvector sign/unitary ambiguity of an independently-called
`eigh()` on (near-)degenerate phonon subspaces).

Dynamical matrices for the FINE q-grid are expected to come from QE's own
`matdyn.x` (reused directly, not reimplemented -- this piece is
architecturally independent of the electron-gauge question, see plan doc
§9 risk 4), in the same atomic-basis, real(Ry)-units convention as EPW's
own `.epb` `dynmat`.
"""

import os
import sys

import numpy as np

XCTPH_PKG_DIR = os.environ.get('XCTPH_PKG_DIR', '/Users/rdelgrande/work/packages/BerkeleyGW-4.0/xctph')
if XCTPH_PKG_DIR not in sys.path:
    sys.path.insert(0, XCTPH_PKG_DIR)

from xctph.units import amu2me  # noqa: E402


def atomic_to_mode(g_atomic, dynmat, nat, masses, typlist_num, zero_gamma_acoustic=True):
    """Rotate electron-phonon coupling from the atomic to the phonon-mode basis.

    g_atomic     : (..., nmodes, nq) complex -- any number of leading axes
                   (e.g. band indices, k/fine-k indices), last two axes are
                   (Cartesian-displacement mode, q).
    dynmat       : (nmodes, nmodes, nq) complex -- atomic-basis dynamical
                   matrix at each q (same convention as `.epb`'s `dynmat`
                   or matdyn.x's output for fine q).
    nat          : number of atoms.
    masses       : (ntyp,) float, atomic mass units.
    typlist_num  : list length nat, species index of each atom.
    zero_gamma_acoustic : if True (default), force the first 3 modes at the
                   FIRST q-point to exactly zero frequency and zero coupling
                   (matches write_eph_h5.py's convention for treating q=0
                   acoustic modes -- only meaningful if q[0] is actually Gamma).

    Returns (g_mode, frequencies):
      g_mode       : same shape as g_atomic, phonon-mode basis, already
                      divided by sqrt(2*omega) (zero-point normalized).
      frequencies  : (nmodes, nq) float, Rydberg.
    """
    nmodes = 3 * nat
    nq = dynmat.shape[-1]
    lead_shape = g_atomic.shape[:-2]

    frequencies = np.zeros((nmodes, nq), dtype=np.float64)
    g_mode = np.zeros(g_atomic.shape, dtype=np.complex128)

    for iq in range(nq):
        dyn = dynmat[..., iq]
        dynm = np.zeros((nmodes, nmodes), dtype=np.complex128)

        for i in range(nat):
            for j in range(nat):
                m_i = masses[typlist_num[i]]
                m_j = masses[typlist_num[j]]
                fac = 1.0 / (np.sqrt(m_i * m_j) * amu2me / 2.0)
                dynm[3 * i:3 * (i + 1), 3 * j:3 * (j + 1)] = dyn[3 * i:3 * (i + 1), 3 * j:3 * (j + 1)] * fac

        dynm_sym = (dynm + np.conj(dynm).T) / 2
        w2, v = np.linalg.eigh(dynm_sym)

        for imode in range(nmodes):
            if zero_gamma_acoustic and iq == 0 and imode < 3:
                frequencies[imode, iq] = 0.0
            else:
                frequencies[imode, iq] = np.sqrt(np.abs(w2[imode]))

        vm = np.empty((3 * nat, nmodes), dtype=np.complex128)
        for i in range(nat):
            m_i = masses[typlist_num[i]]
            vm[3 * i:3 * (i + 1), :] = v[3 * i:3 * (i + 1), :] / np.sqrt(m_i * amu2me / 2.0)

        g_ai = g_atomic[..., iq]  # (..., nmodes)
        g_nu = np.tensordot(g_ai, vm, axes=([-1], [0]))  # (..., nmodes)

        for imode in range(nmodes):
            if zero_gamma_acoustic and iq == 0 and imode < 3:
                g_mode[..., imode, iq] = 0.0
            else:
                g_mode[..., imode, iq] = g_nu[..., imode] / np.sqrt(2 * frequencies[imode, iq])

    return g_mode, frequencies
