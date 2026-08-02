"""End-to-end real-data test of write_eph_h5_gauge_consistent.py -- the
orchestrator tying together every Option F module.

Uses real LiF `.epb`/`.chk`/`UNK`/`WFN.h5` data (`tests/data/LiF_coarse/`).
Runs the full pipeline at k_fine=k_coarse, q_fine=q_coarse, using the fine
QE gauge from a FRESH, independently-diagonalized WFN.h5 (see
`test_overlap_real_data.py`) for the overlap step, and the real coarse
`.epb` dynamical matrix directly for the phonon side (matdyn.x fine-q
interpolation not yet wired in -- see module docstring).

Validation: since the orchestrator's output ends up in a genuinely
DIFFERENT (independently-gauged) QE basis than the original `.epb`'s own
g_nu, a direct elementwise comparison isn't meaningful. Instead compare
via a gauge-invariant quantity: sum_{m,n} |g_nu(m,n,k,mode,q)|^2 (invariant
under any unitary rotation of either band index) against the same
quantity computed directly from `.epb` via `phonon_mode_rotation` alone
(no gauge rotation at all, since that's already in a valid, self-
consistent QE gauge). This is the strongest available real-data check of
the orchestrator's own glue code (as opposed to the already-individually-
validated modules it calls).
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import (  # noqa: E402
    epb_reader, phonon_mode_rotation as pmr, write_eph_h5_gauge_consistent as orch,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'LiF_coarse')


def main():
    epb = epb_reader.read_epb(DATA_DIR, 'LiF', nq=8, nc=1, nv=3)

    f = h5py.File(os.path.join(DATA_DIR, 'WFN.h5'), 'r')
    ngk = f['mf_header/kpoints/ngk'][()]
    gvecs_wfn = f['wfns/gvecs'][()]
    coeffs_raw = f['wfns/coeffs'][()]
    coeffs = coeffs_raw[:, 0, :, 0] + 1j * coeffs_raw[:, 0, :, 1]
    latvec_bohr = f['mf_header/crystal/avec'][()] * f['mf_header/crystal/alat'][()]
    recipvec = f['mf_header/crystal/bvec'][()] * f['mf_header/crystal/blat'][()]

    result = orch.build_gauge_consistent_g(
        dirname_epw=DATA_DIR, prefix='LiF', nq_coarse=8, nc=1, nv=3,
        chk_path=os.path.join(DATA_DIR, 'LiF.chk'), unk_dirname=DATA_DIR,
        wfn_fine_gvecs=gvecs_wfn, wfn_fine_coeffs=coeffs, wfn_fine_ngk=ngk,
        wfn_fine_latvec=latvec_bohr, wfn_fine_recipvec=recipvec,
        k_fine_frac=epb['kpts'], q_fine_frac=epb['qpts'],
        dynmat_fine=epb['dynmat'], masses=epb['masses'], typlist_num=epb['typlist_num'], nat=epb['nat'],
    )

    out_path = '/tmp/test_orchestrator_eph.h5'
    orch.write_eph_h5(out_path, result, epb['energies'], epb['recip_lat'], epb['nbnd_begin'], epb['nocc'])
    with h5py.File(out_path, 'r') as fout:
        assert fout['gkq_data/g_nu'].shape == result['g_nu_fine'].shape
    print('eph.h5 written and re-read successfully:', out_path)

    g_nu_orig, freq_orig = pmr.atomic_to_mode(
        epb['gqk_ia'], epb['dynmat'], epb['nat'], epb['masses'], epb['typlist_num'])

    sum2_orch = np.sum(np.abs(result['g_nu_fine']) ** 2, axis=(0, 1))
    sum2_orig = np.sum(np.abs(g_nu_orig) ** 2, axis=(0, 1))
    maxdiff = np.max(np.abs(sum2_orch - sum2_orig))
    relmax = maxdiff / np.max(sum2_orig)
    freqdiff = np.max(np.abs(result['frequencies_fine'] - freq_orig))

    print('gauge-invariant sum|g|^2 max abs diff:', maxdiff, ' relative:', relmax)
    print('frequency diff:', freqdiff)
    assert relmax < 1e-4, 'orchestrator gauge-invariant check failed: relative diff = {}'.format(relmax)
    assert freqdiff < 1e-10
    print('PASS: orchestrator end-to-end (real LiF data, gauge-invariant comparison)')


if __name__ == '__main__':
    main()
