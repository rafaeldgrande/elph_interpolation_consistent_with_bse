"""Real-data self-consistency check for hamiltonian_gauge_chain.py.

H^QE(k) = diag(energies) is rotated to the Wannier gauge, Fourier
transformed to real space, and interpolated back onto the SAME coarse
k-grid it came from. Eigenvalues are gauge-invariant, so this should
exactly reproduce the original QE eigenvalues regardless of any unitary
freedom in U(k) or the diagonalization -- this validates the H(R)
real-space machinery independently of the electron-phonon coupling chain,
using the same real LiF `.chk`/`.epb` data as
`test_real_data_self_consistency.py`.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, epb_reader, wigner_seitz as ws, hamiltonian_gauge_chain as hgc  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'LiF_coarse')


def main():
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'LiF.chk'))
    epb = epb_reader.read_epb(DATA_DIR, 'LiF', nq=8, nc=1, nv=3)

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    U_win = U_full[nbnd_begin:nbnd_end, :, :]

    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    nc1, nc2, nc3 = chk['mp_grid']
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nc1, nc2, nc3, w_centers_frac, chk['num_wann'], lat)

    eigvals, _ = hgc.full_chain(epb['energies'], U_win, epb['kpts'], irvec_k, ndegen_k, k_fine_frac=epb['kpts'])

    maxdiff = np.max(np.abs(np.sort(eigvals, axis=0) - np.sort(epb['energies'], axis=0)))
    print('max abs eigenvalue diff (coarse round-trip, real LiF data):', maxdiff)
    assert maxdiff < 1e-8, 'Hamiltonian chain self-consistency failed: max diff = {}'.format(maxdiff)
    print('PASS: hamiltonian_gauge_chain real-data self-consistency')


if __name__ == '__main__':
    main()
