"""Real-data self-consistency check for hamiltonian_gauge_chain.py, MoS2.

Unlike the LiF version (`test_hamiltonian_chain_real_data.py`), this does
NOT compare interpolated eigenvalues against the original QE energies --
that comparison is only valid when U(k) is square/unitary (LiF: num_wann
== nv+nc). For MoS2, num_wann (15) < the epb band window (20), so U(k) is
a non-square isometry and H^W(k) = U(k)^dagger H^QE(k) U(k) is a genuine
disentanglement projection: its eigenvalues are NOT expected to reproduce
a subset of the original 20 QE eigenvalues (Wannier90's disentanglement
picks the "smoothest" 15-dim subspace, not an exact eigenspace of H^QE,
except inside a frozen window) -- same methodological point as
`test_mos2_real_data_self_consistency.py`'s docstring.

The meaningful, gauge-invariant check here is the Wannier-gauge round
trip: build H^W(k) directly (rotation only) vs. build it via the full
real-space chain (rotate -> R_e -> divide by ndegen_k -> interpolate back
onto the SAME coarse k-grid) and compare the two directly. This isolates
the Wigner-Seitz/Fourier machinery's correctness from the disentanglement
projection's inherent information loss. (A separate, real fine-k-path
comparison against MoS2's own Wannier90 `bands_plot` output -- mirroring
`test_bands_vs_wannier90.py` -- is the meaningful physical check, and is
not affected by this issue since it compares two computations of the same
reduced H^W; that requires a `bands_plot` Pinnacles run not yet done for
MoS2, so is deferred to a follow-up.)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, epb_reader, wigner_seitz as ws, hamiltonian_gauge_chain as hgc  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'MoS2_coarse')


def main():
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'mos2.chk'))
    epb = epb_reader.read_epb(
        DATA_DIR, 'mos2', nq=4, nc=11, nv=9, exclude_bands_lo=4, exclude_bands_hi=1)

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    assert U_full.shape[0] == nbnd_end - nbnd_begin
    U_win = U_full  # (nbnd_red=20, num_wann=15, nk) -- band 21 fully excluded, see module docstring

    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    nkc1, nkc2, nkc3 = chk['mp_grid']
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nkc1, nkc2, nkc3, w_centers_frac, chk['num_wann'], lat)

    H_qe = hgc.build_H_qe(epb['energies'])
    H_w_direct = hgc.rotate_coarse_to_wannier_gauge(H_qe, U_win)

    H_Re = hgc.to_real_space(H_w_direct, epb['kpts'], irvec_k, ndegen_k)
    H_w_roundtrip = hgc.interpolate_fine_k(H_Re, epb['kpts'], irvec_k)

    maxdiff = np.max(np.abs(H_w_roundtrip - H_w_direct))
    relnorm = maxdiff / np.max(np.abs(H_w_direct))
    print('max abs diff (Wannier-gauge H^W round trip vs direct):', maxdiff)
    print('relative to max|H^W|:', relnorm)
    # Tolerance relaxed vs. the LiF test (1e-8): limited by .chk/.epb file
    # precision, same order as test_mos2_real_data_self_consistency.py's
    # 4.0e-8 relative result -- not algorithmic error.
    assert relnorm < 1e-6, 'MoS2 Hamiltonian Wannier-gauge self-consistency failed: relative diff = {}'.format(relnorm)
    print('PASS: hamiltonian_gauge_chain real-data self-consistency (MoS2, Wannier-gauge round trip)')


if __name__ == '__main__':
    main()
