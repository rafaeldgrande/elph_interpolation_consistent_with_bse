"""Real-data self-consistency check for the full Option F pipeline, MoS2.

Uses actual `.chk` (Wannier90) and `.epb` (EPW) output from a real coarse
MoS2 calculation on Pinnacles (`tests/data/MoS2_coarse/`): 6x6x1 electron
k-grid, 2x2x1 phonon q-grid, `num_bands=20` (bands 1-4 and 25 excluded via
`exclude_bands`, band 25 excluded because it energetically crosses band 20
throughout the BZ -- see project log 2026-07-30/31), `num_wann=15`.

Two structural differences from the LiF test
(`test_real_data_self_consistency.py`) that this test handles explicitly:

1. **nk != nq** (36 vs 4): `wigner_seitz_g`'s real-space grid (R_p, the
   phonon/atom-pair lattice) must be built with the Q-GRID dimensions
   (2,2,1), NOT the K-grid's `chk['mp_grid']` (6,6,1) -- `wigner_seitz_k`
   uses the K-grid, `wigner_seitz_g` uses the Q-grid, and these are
   genuinely different quantities that just happened to coincide for LiF's
   2x2x2/2x2x2 setup (masking this distinction there). Confirmed by EPW's
   own `wigner_seitzg`/`wigner_seitzkq` call sites: the former is always
   invoked with EPW's `(nqc1,nqc2,nqc3)`, the latter with `(nkc1,nkc2,nkc3)`.

2. **num_wann (15) < epb band window (20)**: U(k) is a genuine
   non-invertible isometry (not square/unitary), because the whole point of
   Wannierization here is dimensionality reduction below the full BSE
   window. This means rotating g^QE -> g^W -> g^QE_reconstructed via
   U(k+q) U(k+q)^dagger g^QE U(k) U(k)^dagger is an inherently LOSSY
   projection (onto the range of U(k+q) rows / U(k) columns) and is NOT
   expected to reproduce the original g^QE -- unlike LiF, where
   num_wann == nv+nc made U(k) square and unitary, so that round trip was
   an exact identity. Confirmed empirically: attempting that comparison
   for MoS2 gives relative error ~6 (nonsense), not because of a bug but
   because the test itself is the wrong one to run when num_wann < window.

   The correct self-consistency check when U(k) is non-square is to stay
   in the WANNIER gauge throughout: compute g^W(k,q) directly (step 1
   only), then separately drive it through steps 2-7 of the real-space
   Fourier chain back onto the SAME coarse k/q grid, and compare the two
   g^W's directly. This isolates the Wigner-Seitz/Fourier machinery's
   correctness (the only thing that's a pure numerical identity,
   independent of U's rank) from the U-projection's inherent, physical
   information loss (which is not being tested here at all -- it's a
   modeling choice, not a numerical correctness question).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, epb_reader, wigner_seitz as ws, elph_gauge_chain as egc  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'MoS2_coarse')

# Phonon coarse q-grid (ph.in: nq1=2, nq2=2, nq3=1) -- deliberately NOT
# chk['mp_grid'] (the electron k-grid, 6x6x1). See module docstring point 1.
NQ1, NQ2, NQ3 = 2, 2, 1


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
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'mos2.chk'))
    epb = epb_reader.read_epb(
        DATA_DIR, 'mos2', nq=4, nc=11, nv=9, exclude_bands_lo=4, exclude_bands_hi=1)

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    # num_bands (20) == nv+nc (20) here (band 21 excluded entirely, see
    # module docstring), so U_full IS already exactly the epb band window --
    # unlike LiF, no further band-window slicing is needed/possible.
    assert U_full.shape[0] == nbnd_end - nbnd_begin
    U_win = U_full  # (nbnd_red, num_wann, nk)

    max_dev = 0.0
    for ik in range(chk['num_kpts']):
        gram = U_win[:, :, ik].conj().T @ U_win[:, :, ik]
        max_dev = max(max_dev, np.max(np.abs(gram - np.eye(U_win.shape[1]))))
    print('U(k) isometry check (U^dagger U = I_num_wann): max deviation = {:.2e}'.format(max_dev))
    assert max_dev < 1e-8, 'U(k) is not an isometry within the epb band window.'

    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    tau_frac = epb['pos_frac'].T

    nkc1, nkc2, nkc3 = chk['mp_grid']
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nkc1, nkc2, nkc3, w_centers_frac, chk['num_wann'], lat)
    irvec_g, ndegen_g, _ = ws.wigner_seitz_g(
        NQ1, NQ2, NQ3, w_centers_frac, tau_frac, chk['num_wann'], epb['nat'], lat)
    iatm_of_mode = np.array([m // 3 for m in range(epb['nmodes'])])

    kmap = kq_index_map(epb['kpts'], epb['qpts'])
    nbnd_red = U_win.shape[0]
    num_wann = chk['num_wann']
    U_kq = np.zeros((nbnd_red, num_wann, epb['nk'], epb['nq']), dtype=complex)
    for ik in range(epb['nk']):
        for iq in range(epb['nq']):
            U_kq[:, :, ik, iq] = U_win[:, :, kmap[ik, iq]]

    g_qe = epb['gqk_ia']

    # Direct (step 1 only): g^W(k,q) computed straight from g^QE, no real-space round trip.
    g_w_direct = egc.rotate_coarse_to_wannier_gauge(g_qe, U_win, U_kq)

    # Full chain (steps 1-7) interpolated back onto the SAME coarse k/q grid.
    g_smooth = egc.interpolate_fine(
        g_qe, U_win, U_kq, epb['kpts'], epb['qpts'],
        irvec_k, ndegen_k, irvec_g, ndegen_g, iatm_of_mode,
        k_fine_frac=epb['kpts'], q_fine_frac=epb['qpts'],
    )

    maxdiff = np.max(np.abs(g_smooth - g_w_direct))
    relnorm = maxdiff / np.max(np.abs(g_w_direct))
    print('max abs diff (Wannier-gauge round trip vs direct g^W):', maxdiff)
    print('relative to max|g^W|:', relnorm)
    assert maxdiff < 1e-8, 'MoS2 Wannier-gauge self-consistency check failed: max diff = {}'.format(maxdiff)
    print('PASS: real-data self-consistency (MoS2 coarse 6x6x1 k / 2x2x1 q, Wannier-gauge round trip)')


if __name__ == '__main__':
    main()
