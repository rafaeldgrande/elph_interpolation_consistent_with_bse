"""Real-data validation of matdyn_reader.py: request q2r.x/matdyn.x
interpolate back onto the SAME 4 coarse q-points already in MoS2's
`.epb`, and compare the parsed `fldyn` output directly against
`epb['dynmat']` -- the phonon-side analogue of the electron-side coarse
self-consistency checks used throughout this project.

IMPORTANT FINDING (2026-08-01): the naive comparison with `asr='no'` on
both `q2r.x` and `matdyn.x` (matching `.epb`'s nominally "unmodified"
convention) does NOT agree closely (relative diff ~0.07, isolated to the
DIAGONAL, same-atom blocks of the dynamical matrix). Root cause, verified
directly from EPW source (`EPW/src/io/io.f90::dynmat_asr`, called from
`ep_coarse_unfolding.f90`): EPW applies its own "simple" acoustic-sum-rule
correction (`dynr(:,ipol,na,jpol,na) -= sum_nb dynr(:,ipol,na,jpol,nb)`,
i.e. exactly QE's own `asr='simple'` convention) to the Gamma-point
dynamical matrix BEFORE writing it to `.epb` -- so `.epb`'s `dynmat` is
NOT the raw, unmodified `ph.x` output. Matching this with `asr='simple'`
on both `q2r.x` and `matdyn.x` closes the gap to machine precision
(relative diff 8.5e-9). This is not a bug in `matdyn_reader.py`'s parser
(confirmed separately via a synthetic round-trip test matching QE's exact
`write_dyn_on_file` format) -- it's a genuine convention mismatch that
would silently bias any downstream frequency/coupling comparison if not
accounted for.

CONSEQUENCE for future genuinely-fine-q (off-coarse-mesh) `matdyn.x` runs:
always use `asr='simple'` (matching `zasr='simple'` in `q2r.x`) to stay
consistent with `.epb`'s own convention, not `asr='no'`.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import epb_reader, matdyn_reader as mr  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'MoS2_coarse')


def main():
    epb = epb_reader.read_epb(
        DATA_DIR, 'mos2', nq=4, nc=11, nv=9, exclude_bands_lo=4, exclude_bands_hi=1)

    qpts_cart, dynmat_matdyn = mr.read_fldyn(os.path.join(DATA_DIR, 'mos2_fine_simple.dyn'), nat=epb['nat'])

    qpts_cryst = qpts_cart @ (epb['lat'] / epb['alat']).T
    kw = np.mod(epb['qpts'], 1.0)
    for iq in range(4):
        target = np.mod(qpts_cryst[iq], 1.0)
        d = np.linalg.norm(np.mod(kw - target + 0.5, 1.0) - 0.5, axis=1)
        assert d.min() < 1e-4, 'matdyn q-point {} not found in epb qpts (min dist {})'.format(iq, d.min())

    maxdiff = np.max(np.abs(dynmat_matdyn - epb['dynmat']))
    relnorm = maxdiff / np.max(np.abs(epb['dynmat']))
    print('max abs diff (matdyn fldyn, asr=simple, vs epb dynmat):', maxdiff)
    print('relative:', relnorm)
    assert relnorm < 1e-6, 'matdyn_reader real-data check failed: relative diff = {}'.format(relnorm)
    print('PASS: matdyn_reader real-data validation (MoS2, asr=simple matching EPW convention)')


if __name__ == '__main__':
    main()
