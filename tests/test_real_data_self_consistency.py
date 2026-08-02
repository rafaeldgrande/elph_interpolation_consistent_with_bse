"""Real-data self-consistency check for the full Option F pipeline.

Uses actual `.chk` (Wannier90) and `.epb` (EPW) output from a real coarse
2x2x2 LiF calculation on Pinnacles (`tests/data/LiF_coarse/`, cell/
pseudopotentials/ecutwfc matching the real published arXiv:2502.05144
setup, not the toy xctph example) -- not synthetic/random data.

Interpolates g^QE back onto the SAME coarse k/q grid it came from
(k_fine=k_coarse, q_fine=q_coarse), then inverts the electron-gauge
rotation with the real U(k) from `.chk`. This is Phase 2 validation
strategy (a) from the implementation plan.

Requires `dis_win_max` tight enough that U(k), restricted to the epb
band window [nbnd_begin:nbnd_end), is exactly unitary at every k -- see
notes in the module docstring of `chk_reader.get_u_matrix_full` and the
project log (2026-07-30) for how this was diagnosed against the real data
(the ORIGINAL wide window, dis_win_max=20, gave near-perfect correspondence
only at Gamma and 88-91% weight elsewhere -- genuine physical
disentanglement leakage into higher bands, not a bug -- fixed by tightening
dis_win_max=15.5 into the clean 14.71-16.36 eV gap between band 6 and 7).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, epb_reader, wigner_seitz as ws, elph_gauge_chain as egc  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'LiF_coarse')
BOHR2ANG = 0.529177249


def kq_index_map(klist, qlist, tol=1e-6):
    nk, nq = klist.shape[0], qlist.shape[0]
    m = np.zeros((nk, nq), dtype=int)
    kw = np.mod(klist, 1.0)
    for ik in range(nk):
        for iq in range(nq):
            target = np.mod(klist[ik] + qlist[iq], 1.0)
            d = np.linalg.norm(np.mod(kw - target + 0.5, 1.0) - 0.5, axis=1)
            j = int(np.argmin(d))
            assert d[j] < tol, 'k+q not found on coarse grid: ik={} iq={} min_dist={}'.format(ik, iq, d[j])
            m[ik, iq] = j
    return m


def main():
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'LiF.chk'))
    epb = epb_reader.read_epb(DATA_DIR, 'LiF', nq=8, nc=1, nv=3)

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    U_win = U_full[nbnd_begin:nbnd_end, :, :]  # (num_wann, num_wann, nk)

    # Unitarity check first -- this is the real precondition for the rest of
    # this test to mean anything (see module docstring).
    max_dev = 0.0
    for ik in range(chk['num_kpts']):
        gram = U_win[:, :, ik].conj().T @ U_win[:, :, ik]
        max_dev = max(max_dev, np.max(np.abs(gram - np.eye(U_win.shape[0]))))
    print('U(k) restricted to epb band window: max unitarity deviation = {:.2e}'.format(max_dev))
    assert max_dev < 1e-8, (
        'U(k) is not unitary within the epb band window -- dis_win_max is probably too wide '
        '(allowing disentanglement leakage into bands outside [nbnd_begin, nbnd_end)); '
        'this test is not meaningful until that is fixed.')

    lat_ang = chk['real_lattice']
    lat = epb['lat']  # bohr; wigner_seitz.py is unit-agnostic (fractional coords only)
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    tau_frac = epb['pos_frac'].T

    nc1, nc2, nc3 = chk['mp_grid']
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nc1, nc2, nc3, w_centers_frac, chk['num_wann'], lat)
    irvec_g, ndegen_g, _ = ws.wigner_seitz_g(
        nc1, nc2, nc3, w_centers_frac, tau_frac, chk['num_wann'], epb['nat'], lat)
    iatm_of_mode = np.array([m // 3 for m in range(epb['nmodes'])])

    kmap = kq_index_map(epb['kpts'], epb['qpts'])
    num_wann = chk['num_wann']
    U_kq = np.zeros((num_wann, num_wann, epb['nk'], epb['nq']), dtype=complex)
    for ik in range(epb['nk']):
        for iq in range(epb['nq']):
            U_kq[:, :, ik, iq] = U_win[:, :, kmap[ik, iq]]

    g_qe = epb['gqk_ia']

    g_smooth = egc.interpolate_fine(
        g_qe, U_win, U_kq, epb['kpts'], epb['qpts'],
        irvec_k, ndegen_k, irvec_g, ndegen_g, iatm_of_mode,
        k_fine_frac=epb['kpts'], q_fine_frac=epb['qpts'],
    )

    g_qe_reco = np.zeros_like(g_qe)
    for ik in range(epb['nk']):
        for iq in range(epb['nq']):
            Uk = U_win[:, :, ik]
            Ukq = U_kq[:, :, ik, iq]
            g_qe_reco[:, :, ik, :, iq] = np.einsum('ab,bcm,dc->adm', Ukq, g_smooth[:, :, ik, :, iq], Uk.conj())

    maxdiff = np.max(np.abs(g_qe_reco - g_qe))
    relnorm = maxdiff / np.max(np.abs(g_qe))
    print('max abs diff (reconstructed vs original real g_qe):', maxdiff)
    print('relative to max|g_qe|:', relnorm)
    assert maxdiff < 1e-8, 'real-data self-consistency check failed: max diff = {}'.format(maxdiff)
    print('PASS: real-data self-consistency (LiF coarse 2x2x2, actual EPW/Wannier90 output)')


if __name__ == '__main__':
    main()
