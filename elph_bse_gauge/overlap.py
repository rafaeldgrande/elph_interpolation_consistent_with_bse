"""Plane-wave overlap between the smooth Wannier gauge (from
`realspace_wannier.py`) and the actual QE fine-grid wavefunctions, closing
the loop back to the BSE's own gauge.

Reuses `wannier2bgw.py`'s plane-wave projection utility
(`planewaves.unkr_fourier_transform_cg`) directly, imported from
`BerkeleyGW-4.0/MeanField/wannier90/planewaves.py` -- confirmed
patch-independent (it's a generic real-space-periodic-function -> G-space
FFT projection, unrelated to the patched-Wannier90 "UWK" interpolation
mode; see plan doc §9).

Compatibility note: `planewaves.py`/`wannier.py` use `np.complex`,
`np.float`, `np.int` as dtype specifiers throughout -- these are plain
aliases for the Python builtins `complex`/`float`/`int` in the numpy
versions that codebase targets, but were REMOVED (not just deprecated) in
numpy >= 1.24. We restore them as attributes on the `numpy` module before
import, which is functionally identical to what they always were; this
does not change numpy's own behavior for anything else, it only makes
those three names resolvable again.
"""

import os
import sys

import numpy as np

if not hasattr(np, 'complex'):
    np.complex = complex
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'int'):
    np.int = int

WANNIER2BGW_DIR = os.environ.get(
    'WANNIER2BGW_DIR', '/Users/rdelgrande/work/packages/BerkeleyGW-4.0/MeanField/wannier90')
if WANNIER2BGW_DIR not in sys.path:
    sys.path.insert(0, WANNIER2BGW_DIR)

import planewaves as _bgw_planewaves  # noqa: E402


def project_to_planewaves(u_r, fftgrid, gvecs_k, latvec, recipvec):
    """Thin wrapper around wannier2bgw.py's `unkr_fourier_transform_cg`.

    u_r     : (nband, nfft) complex, periodic part(s) on the real-space FFT grid.
    fftgrid : (3,) int [ngx, ngy, ngz].
    gvecs_k : (ng, 3) int, Miller-index G-vectors (crystal coordinates) to project onto --
              pass the QE WFN_fi's OWN G-vector list for this k to guarantee a
              consistent, matching basis for the overlap (see module docstring).
    latvec  : (3,3) real-space lattice vectors, bohr, row convention.
    recipvec: (3,3) reciprocal lattice vectors, cartesian, WITH the 2*pi factor.

    Returns cg : (nband, ng) complex, normalized so sum_G|cg|^2 == 1 per band
    (unkr_fourier_transform_cg's own convention -- appropriate here since we
    want normalized states for the overlap).
    """
    return _bgw_planewaves.unkr_fourier_transform_cg(u_r, fftgrid, gvecs_k, latvec, recipvec)


def compute_overlap_matrix(cg_wannier, cg_qe):
    """V[j, n] = <w_j^W(k) | psi^QE_n(k)> = sum_G conj(cg_wannier[j,G]) cg_qe[n,G].

    Both inputs MUST already be projected onto the SAME G-vector list/order
    (e.g. both via `project_to_planewaves` with the identical `gvecs_k`).

    cg_wannier : (num_wann, ng) complex.
    cg_qe      : (nbnd_qe, ng) complex.

    Returns V : (num_wann, nbnd_qe) complex.
    """
    return cg_wannier.conj() @ cg_qe.T


def check_unitary_like(V, atol=1e-2):
    """Structural sanity check: if the Wannier band window and the QE band
    window span the same subspace, V should be an isometry -- rows
    orthonormal if V has more columns than rows (V @ V^dagger ~= I), or
    columns orthonormal otherwise (V^dagger @ V ~= I). Uses the FULL V (no
    truncation -- an earlier version incorrectly truncated to a square
    `min(shape)` submatrix, which silently tested only a subset of columns
    instead of the genuine isometry property; harmless for a square V but
    wrong for a rectangular one, e.g. num_wann < nbnd_qe window).  Returns
    the max deviation from the identity (does not raise -- caller decides
    what tolerance is meaningful for their band-window overlap).
    """
    gram = V @ V.conj().T if V.shape[1] >= V.shape[0] else V.conj().T @ V
    dev = np.max(np.abs(gram - np.eye(gram.shape[0])))
    return dev
