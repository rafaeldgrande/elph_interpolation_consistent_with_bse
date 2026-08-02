"""Real-data self-consistency check for realspace_wannier.py, using the
real LiF `UNK` files (ASCII, `wvfn_formatted=.true.`) and real `.chk` from
`tests/data/LiF_coarse/`.

Builds real-space MLWFs from the coarse UNK data + full (unrestricted)
U(k), Bloch-sums back onto the SAME coarse k-points, and compares against
the direct construction psi^W_n(k,r) = sum_m U_mn(k) psi_mk(r) computed
straight from the UNK data (no real-space round trip) -- mirrors
`test_realspace_wannier_self_consistency.py`'s synthetic-data test, but
with real cluster output.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, realspace_wannier as rw  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'LiF_coarse')


def main():
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'LiF.chk'))
    nk = chk['num_kpts']

    unk_coarse, fftgrid = rw.load_unk_coarse(DATA_DIR, nk)
    print('unk_coarse shape:', unk_coarse.shape, ' fftgrid:', fftgrid)

    U_full = chk_reader.get_u_matrix_full(chk)  # full band space, not window-restricted
    klist_frac = chk['kpt_latt'].T
    nc1, nc2, nc3 = chk['mp_grid']

    w_r, Rlist = rw.build_realspace_wannier(unk_coarse, U_full, klist_frac, nc1, nc2, nc3, fftgrid)

    r_frac = rw._real_space_frac_grid(fftgrid)
    maxdiff = 0.0
    for ik in range(nk):
        kv = klist_frac[ik]
        kr_phase = np.exp(2j * np.pi * (r_frac @ kv))
        psi_mk = unk_coarse[ik] * kr_phase[None, :]
        psi_Wn_direct = np.einsum('mn,mr->nr', U_full[:, :, ik], psi_mk)
        psi_Wn_bloch = rw.bloch_sum_fine_k(w_r, Rlist, kv, fftgrid, periodic_part=False)
        maxdiff = max(maxdiff, np.max(np.abs(psi_Wn_bloch - psi_Wn_direct)))

    print('max abs diff (Bloch-summed vs direct, real LiF UNK data):', maxdiff)
    assert maxdiff < 1e-10, 'real-data self-consistency failed: max diff = {}'.format(maxdiff)
    print('PASS: realspace_wannier real-data self-consistency (LiF coarse UNK)')


if __name__ == '__main__':
    main()
