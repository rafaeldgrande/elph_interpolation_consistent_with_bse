"""Self-consistency test for realspace_wannier.py using synthetic data.

Build real-space MLWFs from random u_mk(r) + random unitary U(k) at a
small coarse k-mesh, then Bloch-sum back onto the SAME coarse k-points and
check exact reconstruction of psi^W_n(k,r) = sum_m U_mn(k) psi_mk(r),
computed directly (not through the real-space round trip) as ground truth.

This validates the discrete-Fourier completeness argument in the module
docstring (full, unreduced Born-von-Karman cell -- no Wigner-Seitz
degeneracy weighting needed), independent of any real Wannier90 output.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import realspace_wannier as rw  # noqa: E402


def main():
    rng = np.random.default_rng(3)

    nc1, nc2, nc3 = 2, 2, 1
    nk = nc1 * nc2 * nc3
    nbnd_qe = 4
    num_wann = 2
    fftgrid = (4, 4, 3)
    nfft = fftgrid[0] * fftgrid[1] * fftgrid[2]

    klist_frac = np.array([[i / nc1, j / nc2, 0.0] for i in range(nc1) for j in range(nc2)])

    unk_coarse = (rng.normal(size=(nk, nbnd_qe, nfft)) + 1j * rng.normal(size=(nk, nbnd_qe, nfft)))

    def random_unitary(n):
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        q, r = np.linalg.qr(a)
        d = np.diagonal(r)
        return q * (d / np.abs(d))

    U_full = np.zeros((nbnd_qe, num_wann, nk), dtype=complex)
    for ik in range(nk):
        u = random_unitary(nbnd_qe)
        U_full[:, :, ik] = u[:, :num_wann]

    w_r, Rlist = rw.build_realspace_wannier(unk_coarse, U_full, klist_frac, nc1, nc2, nc3, fftgrid)

    r_frac = rw._real_space_frac_grid(fftgrid)

    max_diff = 0.0
    for ik in range(nk):
        kv = klist_frac[ik]

        # Ground truth, computed directly (no real-space round trip):
        kr_phase = np.exp(2j * np.pi * (r_frac @ kv))  # (nfft,)
        psi_mk = unk_coarse[ik] * kr_phase[None, :]  # (nbnd_qe, nfft)
        psi_Wn_direct = np.einsum('mn,mr->nr', U_full[:, :, ik], psi_mk)  # (num_wann, nfft)

        psi_Wn_bloch = rw.bloch_sum_fine_k(w_r, Rlist, kv, fftgrid, periodic_part=False)

        diff = np.max(np.abs(psi_Wn_bloch - psi_Wn_direct))
        max_diff = max(max_diff, diff)

    print('max abs diff (Bloch-summed vs direct, at coarse k):', max_diff)
    assert max_diff < 1e-10, 'self-consistency failed'
    print('PASS: realspace_wannier self-consistency (coarse-grid round trip)')


if __name__ == '__main__':
    main()
