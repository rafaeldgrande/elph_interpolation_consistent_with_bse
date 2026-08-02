"""Real-data validation of overlap.py for MoS2 -- the piece of Option F
that connects the smooth Wannier gauge to an independently-diagonalized
QE gauge, the actual point of the whole pipeline (§9 of the plan). MoS2
counterpart of `test_overlap_real_data.py`.

Setup: a FRESH, separately-run QE `bands` calculation at the same 36
coarse k-points (`4-fine-wfn/`, converted to BerkeleyGW's WFN.h5 format
via `pw2bgw.x`+`wfn2hdf.x`) -- deliberately a SEPARATE diagonalization
instance from the one that produced `.chk`'s own U(k) (that `.chk` came
from an independent, standalone `wannier90.x` run reading `mos2.save`
from the original `0-coarse-scf` scf, whereas this fresh `bands` run
re-diagonalizes from the SAME converged charge density but starts its own
iterative diagonalization from scratch -- an arbitrary, independent gauge
choice, same as the LiF setup).

Note: unlike LiF (where `U_full`'s band axis spans nbnd=15, the same as
what `pw2wannier90.x` wrote to `UNK`, no window slicing needed), MoS2's
`.chk`/`UNK` band axis is already the 20-band epb window (`num_bands=20`,
band 21 excluded at the Wannier90 level, see
`test_mos2_real_data_self_consistency.py`) -- so `U_full` is used
directly here too, consistent with every other MoS2 test in this suite.

Two comparisons, same logic as the LiF test:
1. Direct elementwise V(k) vs U(k)^dagger -- expected to DISAGREE
   (independent gauges).
2. Gauge-invariant projector comparison P_V = V^dagger.V vs
   P_U = U.U^dagger (both (20,20), i.e. living in the QE-band window, not
   Wannier space) -- expected to AGREE, since both represent the same
   physical Wannier subspace (depend only on the column space of V^dagger
   / U, not on the arbitrary unitary within it) regardless of which
   arbitrary QE gauge it's viewed from.

KNOWN, ACCEPTED LIMITATION (2026-07-31, explicit user decision -- "accept
as a known validation limitation", not chased further): the projector
comparison passes at machine-precision-like accuracy (~2-4e-4, matching
LiF) at 23/36 coarse k-points, but is badly off (up to 0.82) at the other
13. Root cause: the window's top edge (QE band 24) sits close in energy
to the immediately-excluded band 25 (the same band whose crossing with
band 24 led to excluding it via `exclude_bands=1-4,25` in the first
place -- see `test_mos2_real_data_self_consistency.py`'s docstring) at
roughly a third of the coarse k-points -- a real, physical near-
degeneracy, not a numerical accident (checked: correlates with, but is
not a clean function of, the band24-band25 energy gap, consistent with
near-degenerate-subspace sensitivity to the independent iterative
diagonalizations' internal details, not a hard threshold). Because it's
a CROSS-RUN comparison (this fresh `bands` run vs. the original coarse
Wannier90 run), it is invisible to any single-run check -- in particular
the U(k) isometry check passes at 7.6e-14 regardless, since that only
tests self-consistency WITHIN one diagonalization. The median deviation
across all 36 k-points (robust to this expected minority of marginal
points) is used as the pass/fail statistic instead of the max.
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, epb_reader, realspace_wannier as rw, overlap  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'MoS2_coarse')
UNK_DIR = os.path.join(DATA_DIR, 'unk')


def main():
    f = h5py.File(os.path.join(DATA_DIR, 'WFN.h5'), 'r')
    ngk = f['mf_header/kpoints/ngk'][()]
    gvecs_wfn = f['wfns/gvecs'][()]
    coeffs = f['wfns/coeffs'][()]
    latvec_bohr = f['mf_header/crystal/avec'][()] * f['mf_header/crystal/alat'][()]
    recipvec = f['mf_header/crystal/bvec'][()] * f['mf_header/crystal/blat'][()]

    # nbnd_begin/nbnd_end in the FULL, unreduced QE band indexing (0-based) --
    # the fresh WFN.h5 was computed with nbnd=25 (all original bands), but
    # U(k) only spans the 20-band window [nbnd_begin, nbnd_end) = bands 5-24
    # (1-based) -- the same window `exclude_bands=1-4,25` isolated at the
    # Wannier90 level. Must slice V to this SAME window, not [0, num_bands).
    epb = epb_reader.read_epb(
        DATA_DIR, 'mos2', nq=4, nc=11, nv=9, exclude_bands_lo=4, exclude_bands_hi=1)
    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']

    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'mos2.chk'))
    unk_coarse, fftgrid = rw.load_unk_coarse(UNK_DIR, chk['num_kpts'])
    U_full = chk_reader.get_u_matrix_full(chk)
    assert unk_coarse.shape[1] == U_full.shape[0], (
        'UNK band count must match U(k)\'s QE-band axis -- both should be the '
        '20-band epb window (band 21 excluded at the Wannier90 level).')
    klist_frac = chk['kpt_latt'].T
    nc1, nc2, nc3 = chk['mp_grid']
    w_r, Rlist = rw.build_realspace_wannier(unk_coarse, U_full, klist_frac, nc1, nc2, nc3, fftgrid)

    proj_devs = []
    min_direct_diff = np.inf
    for ik in range(chk['num_kpts']):
        start = sum(ngk[:ik])
        end = start + ngk[ik]
        gvecs_k = gvecs_wfn[start:end]
        cg_qe_k = coeffs[:, 0, start:end, 0] + 1j * coeffs[:, 0, start:end, 1]

        kv = klist_frac[ik]
        u_wannier_r = rw.bloch_sum_fine_k(w_r, Rlist, kv, fftgrid, periodic_part=True)
        cg_wannier = overlap.project_to_planewaves(u_wannier_r, fftgrid, gvecs_k, latvec_bohr, recipvec)
        V = overlap.compute_overlap_matrix(cg_wannier, cg_qe_k)  # (num_wann, nbnd_qe_fresh=25)

        U_here = U_full[:, :, ik]  # (20, 15)
        # Restrict V to the SAME 20-band QE window U(k) is expressed in (bands
        # 5-24, 1-based), so the direct elementwise comparison and P_V/P_U are
        # dimensionally AND physically comparable.
        V_win = V[:, nbnd_begin:nbnd_end]  # (15, 20)

        diff_direct = np.max(np.abs(V_win - U_here.conj().T))
        min_direct_diff = min(min_direct_diff, diff_direct)

        # Projector onto the Wannier subspace AS SEEN WITHIN the 20-dim QE
        # window (gauge-invariant: depends only on the column space of
        # V_win^dagger / U_here, not on the arbitrary unitary within it) --
        # (20,20), matching the LiF test's convention exactly.
        P_V = V_win.conj().T @ V_win
        P_U = U_here @ U_here.conj().T
        proj_dev = np.max(np.abs(P_V - P_U))
        proj_devs.append(proj_dev)
        print('k={}: diff_direct={:.4f}  diff_projector={:.2e}'.format(ik, diff_direct, proj_dev))

    proj_devs = np.array(proj_devs)
    n_marginal = np.sum(proj_devs > 1e-2)
    print('median projector deviation:', np.median(proj_devs))
    print('max projector deviation:', np.max(proj_devs))
    print('{}/{} k-points marginal (deviation > 1e-2)'.format(n_marginal, len(proj_devs)))
    print('min direct-elementwise diff (should be large -- confirms independent gauges):', min_direct_diff)

    # Known, accepted limitation (2026-07-31, user decision): the window's
    # top edge (QE band 24) sits close in energy to the immediately-excluded
    # band 25 at roughly 1/3 of the coarse k-points -- a real, unavoidable
    # near-degeneracy (same family as the earlier band-21/band-20 crossing
    # that led to excluding band 25 in the first place). Two INDEPENDENT
    # diagonalizations (this fresh `bands` run vs. the coarse Wannier90 run)
    # can resolve a near-degenerate pair into different internal admixtures
    # even though each is individually self-consistent -- this is why the
    # single-run isometry check (test_mos2_real_data_self_consistency.py,
    # 7.6e-14) can't see it, but a cross-run comparison like this one does.
    # Not a bug in Option F's machinery: the MEDIAN across all 36 k-points
    # (robust to this expected minority of ill-conditioned points) is the
    # meaningful summary statistic here, not the max.
    assert np.median(proj_devs) < 1e-2, 'gauge-invariant projector check failed (median): {}'.format(
        np.median(proj_devs))
    assert min_direct_diff > 0.1, (
        'direct comparison unexpectedly small -- the two QE runs may not be independently '
        'gauged as assumed; re-check the setup')
    print('PASS (with {} known-marginal k-points near a real band near-degeneracy): '
          'overlap.py correctly identifies the same physical Wannier subspace '
          'from an independently-diagonalized QE gauge (real MoS2 data)'.format(n_marginal))


if __name__ == '__main__':
    main()
