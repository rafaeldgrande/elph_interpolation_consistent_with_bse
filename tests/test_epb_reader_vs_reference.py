"""Cross-check epb_reader.py against the shipped LiF xctph reference eph.h5.

Reads .epb/.xml via our epb_reader.read_epb, independently reapplies the
atomic-to-mode rotation (same formula as write_eph_h5.py's Step 3), and
compares against the pre-computed reference eph.h5 shipped with xctph.
This validates epb_reader.py's parsing AND doubles as a first draft/test
of the atomic->mode rotation logic needed later in phonon_mode_rotation.py.
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import epb_reader  # noqa: E402
from elph_bse_gauge import phonon_mode_rotation  # noqa: E402

LIF_DIR = '/Users/rdelgrande/work/packages/BerkeleyGW-4.0/xctph/examples/LiF'
DIRNAME_EPW = os.path.join(LIF_DIR, '04-eph')
REF_EPH_H5 = os.path.join(LIF_DIR, '05-xctph/ref/eph.h5')


def atomic_to_mode(data):
    """Thin wrapper around phonon_mode_rotation.atomic_to_mode, unpacking
    the fields epb_reader.read_epb returns."""
    return phonon_mode_rotation.atomic_to_mode(
        data['gqk_ia'], data['dynmat'], data['nat'], data['masses'], data['typlist_num'])


def main():
    data = epb_reader.read_epb(DIRNAME_EPW, 'LiF', nq=8, nc=1, nv=3)

    gkq_nu, frequencies = atomic_to_mode(data)

    with h5py.File(REF_EPH_H5, 'r') as f:
        ref_kpts = f['gkq_header/kpts'][()]
        ref_qpts = f['gkq_header/qpts'][()]
        ref_nk = f['gkq_header/nk'][()]
        ref_nq = f['gkq_header/nq'][()]
        ref_nbnd = f['gkq_header/nbnd'][()]
        ref_nbndskip = f['gkq_header/nbndskip'][()]
        ref_energies = f['gkq_data/energies'][()]
        ref_frequencies = f['gkq_data/frequencies'][()]
        ref_g_nu = f['gkq_data/g_nu'][()]

    checks = []

    def check(name, got, want, atol=1e-8):
        ok = np.allclose(got, want, atol=atol)
        checks.append((name, ok))
        if not ok:
            maxdiff = np.max(np.abs(np.asarray(got) - np.asarray(want)))
            print('MISMATCH:', name, 'max abs diff =', maxdiff)

    check('nk', data['nk'], ref_nk)
    check('nq', data['nq'], ref_nq)
    check('nbnd_red', data['nbnd_red'], ref_nbnd)
    check('nbnd_begin', data['nbnd_begin'], ref_nbndskip)
    check('kpts', data['kpts'], ref_kpts)
    check('qpts', data['qpts'], ref_qpts)
    check('energies', data['energies'], ref_energies)
    check('frequencies', frequencies, ref_frequencies)
    check('g_nu', gkq_nu, ref_g_nu, atol=1e-6)

    n_fail = sum(1 for _, ok in checks if not ok)
    print('{}/{} checks passed'.format(len(checks) - n_fail, len(checks)))
    if n_fail:
        raise SystemExit(1)
    print('ALL PASS')


if __name__ == '__main__':
    main()
