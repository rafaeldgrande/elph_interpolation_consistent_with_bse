"""Real-data validation of overlap.py -- the piece of Option F that
connects the smooth Wannier gauge to an independently-diagonalized QE
gauge, which is the whole point of the overlap step (§9 of the plan).

Setup: a FRESH, separately-run QE `bands` calculation at the same 8
coarse k-points (`4-fine-wfn/`, converted to BerkeleyGW's WFN.h5 format
via `pw2bgw.x`+`wfn2hdf.x`) -- deliberately a SEPARATE diagonalization
instance from the one that produced `.chk`'s own U(k), so this is a
genuine test of gauge-independence, not just re-reading the same data.

Two comparisons:
1. Direct elementwise V(k) vs U(k)^dagger -- expected to DISAGREE
   substantially, since the fresh QE run has its own arbitrary
   diagonalizer gauge (different from whatever produced .chk). This is
   not a failure; it's confirmation the two diagonalizations are
   genuinely independent.
2. Gauge-invariant projector comparison: P_V = V^dagger.V (15x15,
   projector onto the Wannier subspace as seen from the fresh QE gauge)
   vs P_U = U.U^dagger (15x15, same projector as seen from .chk's own QE
   gauge). These SHOULD agree regardless of the relative gauge, since
   both represent "which physical 4-dimensional subspace is the Wannier
   space" -- the actual quantity of physical interest.
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, realspace_wannier as rw, overlap  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'LiF_coarse')


def main():
    f = h5py.File(os.path.join(DATA_DIR, 'WFN.h5'), 'r')
    ngk = f['mf_header/kpoints/ngk'][()]
    gvecs_wfn = f['wfns/gvecs'][()]
    coeffs = f['wfns/coeffs'][()]
    latvec_bohr = f['mf_header/crystal/avec'][()] * f['mf_header/crystal/alat'][()]
    recipvec = f['mf_header/crystal/bvec'][()] * f['mf_header/crystal/blat'][()]

    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'LiF.chk'))
    unk_coarse, fftgrid = rw.load_unk_coarse(DATA_DIR, chk['num_kpts'])
    U_full = chk_reader.get_u_matrix_full(chk)
    klist_frac = chk['kpt_latt'].T
    nc1, nc2, nc3 = chk['mp_grid']
    w_r, Rlist = rw.build_realspace_wannier(unk_coarse, U_full, klist_frac, nc1, nc2, nc3, fftgrid)

    max_proj_dev = 0.0
    min_direct_diff = np.inf
    for ik in range(chk['num_kpts']):
        start = sum(ngk[:ik])
        end = start + ngk[ik]
        gvecs_k = gvecs_wfn[start:end]
        cg_qe_k = coeffs[:, 0, start:end, 0] + 1j * coeffs[:, 0, start:end, 1]

        kv = klist_frac[ik]
        u_wannier_r = rw.bloch_sum_fine_k(w_r, Rlist, kv, fftgrid, periodic_part=True)
        cg_wannier = overlap.project_to_planewaves(u_wannier_r, fftgrid, gvecs_k, latvec_bohr, recipvec)
        V = overlap.compute_overlap_matrix(cg_wannier, cg_qe_k)

        U_here = U_full[:, :, ik]
        diff_direct = np.max(np.abs(V - U_here.conj().T))
        min_direct_diff = min(min_direct_diff, diff_direct)

        P_V = V.conj().T @ V
        P_U = U_here @ U_here.conj().T
        proj_dev = np.max(np.abs(P_V - P_U))
        max_proj_dev = max(max_proj_dev, proj_dev)
        print('k={}: diff_direct={:.4f}  diff_projector={:.2e}'.format(ik, diff_direct, proj_dev))

    print('max projector deviation:', max_proj_dev)
    print('min direct-elementwise diff (should be large -- confirms independent gauges):', min_direct_diff)
    assert max_proj_dev < 1e-3, 'gauge-invariant projector check failed: {}'.format(max_proj_dev)
    assert min_direct_diff > 0.1, (
        'direct comparison unexpectedly small -- the two QE runs may not be independently '
        'gauged as assumed; re-check the setup')
    print('PASS: overlap.py correctly identifies the same physical Wannier subspace '
          'from an independently-diagonalized QE gauge (real LiF data)')


if __name__ == '__main__':
    main()
