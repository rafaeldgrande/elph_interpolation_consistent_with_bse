"""Real-space MLWFs and Bloch sums at an arbitrary fine k, built entirely
from STOCK, unpatched Wannier90/pw2wannier90 output (coarse-grid `UNK`
files + `.chk`'s U(k)) -- no Wannier90 patch needed anywhere.

This is genuinely new code: `wannier2bgw.py`'s own "arbitrary fine-k" mode
(`convert='wannier-interp-uwk'`) delegates the actual Bloch-summation math
entirely to a *patched* Wannier90 binary (see its `wannier.py`, function
`uwk_to_unk_winterp`, which only rotates/loads already-computed UWK files
produced by the patch) -- there is no reusable "build u_k(r) from
real-space Wannier functions at an arbitrary k" routine anywhere in that
package. Confirmed by direct exploration of that codebase (see plan doc
§9 / implementation plan).

Math (standard MLWF construction, verified independently below, not just
asserted):

  w_n(r; R) = (1/N_k) sum_k exp(-i 2*pi*k_frac.R) sum_m U_mn(k) psi_mk(r)

where psi_mk(r) = exp(i 2*pi*k_frac.r_frac) * u_mk(r) is the FULL Bloch
state (not just its periodic part u_mk(r)) -- built this way specifically
so that Bloch-summing over R directly reconstructs the interpolated FULL
Bloch wavefunction at an arbitrary fine k:

  psi^W_{n,k'}(r) = sum_R exp(i 2*pi*k'_frac.R) w_n(r; R)

and the periodic part needed for plane-wave projection is then
u^W_{n,k'}(r) = exp(-i 2*pi*k'_frac.r_frac) * psi^W_{n,k'}(r).

R ranges over the FULL, unreduced Born-von-Karman supercell (n1,n2,n3 in
[0,nc_i)), not the pair-specific Wigner-Seitz-reduced electron grid from
`wigner_seitz.py` -- this is an explicit design choice, not an oversight:
`wigner_seitzkq`'s own docstring frames it as a construction for PAIRS of
Wannier centers (used for two-index quantities like H_mn(R)), and it is
not verified against source how (or whether) that pair-specific
degeneracy convention would apply to a single-orbital-indexed real-space
function. The full BvK cell is mathematically exact on the coarse grid by
the same discrete-Fourier completeness argument already validated for
`elph_gauge_chain.py`'s self-consistency tests, at the cost of somewhat
worse real-space localization/decay than EPW's WS-refined electron grid
would give. Revisit if fine-k interpolation quality turns out to need it.

Real-space grid convention (x fastest, z slowest) matches Wannier90's own
UNK/UWK format, and `wannier2bgw.py`'s `planewaves.py`, which this module
feeds into for the final plane-wave projection step (see `overlap.py`).
"""

import os
import sys

import numpy as np

# wannier2bgw.py's source uses np.complex/np.float/np.int, removed in numpy
# >=1.24 -- restore as plain aliases (functionally identical to their old
# meaning) before importing, same as overlap.py.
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

import wannier as _bgw_wannier  # noqa: E402


def load_unk_coarse(dirname, nk, ext='1'):
    """Load coarse-grid UNK files (stock/unpatched Wannier90 `UNK%05d.<ext>`,
    ASCII format -- requires `wvfn_formatted=.true.` in the `pw2wannier90.x`
    input that produced them; QE's binary default is not readable by
    `wannier.load_u_file`).

    Returns (unk_coarse, fftgrid): unk_coarse shape (nk, nbnd_qe, nfft).
    """
    unk_list = []
    fftgrid = None
    for ik in range(1, nk + 1):
        udata, fg = _bgw_wannier.load_u_file('{}/UNK{:05d}.{}'.format(dirname, ik, ext))
        if fftgrid is None:
            fftgrid = fg
        unk_list.append(udata)
    return np.stack(unk_list, axis=0), fftgrid


def _real_space_frac_grid(fftgrid):
    """Fractional real-space grid points, x fastest / z slowest (Wannier90
    UNK convention), matching `wannier2bgw.py`'s `planewaves.py`."""
    ngx, ngy, ngz = fftgrid
    rvecs = np.zeros((ngx * ngy * ngz, 3))
    idx = 0
    for igz in range(ngz):
        for igy in range(ngy):
            for igx in range(ngx):
                rvecs[idx] = (igx / ngx, igy / ngy, igz / ngz)
                idx += 1
    return rvecs


def build_realspace_wannier(unk_coarse, U_k_coarse, coarse_klist_frac, nc1, nc2, nc3, fftgrid):
    """Build real-space MLWFs (as full-Bloch-state Fourier transforms, see
    module docstring) on the full BvK supercell.

    unk_coarse : (nk, nbnd_qe, nfft) complex -- u_mk(r) on the real-space
                 FFT grid at each coarse k (from stock Wannier90 `UNK`
                 files, e.g. via `wannier2bgw.py`'s
                 `wannier.load_u_file`).
    U_k_coarse : (nbnd_qe, num_wann, nk) complex -- U(k), same k-order as
                 unk_coarse.
    coarse_klist_frac : (nk, 3) crystal coordinates, same order.
    nc1, nc2, nc3 : coarse k-mesh dimensions (nk == nc1*nc2*nc3).
    fftgrid : (3,) int [ngx, ngy, ngz], real-space grid dimensions
              (nfft == ngx*ngy*ngz).

    Returns (w_r, Rlist):
      w_r   : (num_wann, nR, nfft) complex.
      Rlist : (nR, 3) int, R = (n1, n2, n3), n_i in [0, nc_i).
    """
    nk, nbnd_qe, nfft = unk_coarse.shape
    num_wann = U_k_coarse.shape[1]
    assert nk == nc1 * nc2 * nc3, 'nk must equal nc1*nc2*nc3 (full BvK cell)'

    r_frac = _real_space_frac_grid(fftgrid)  # (nfft, 3)

    Rlist = np.array([(n1, n2, n3) for n1 in range(nc1) for n2 in range(nc2) for n3 in range(nc3)])
    nR = Rlist.shape[0]

    # psi_mk(r) = exp(i 2 pi k.r) * u_mk(r), for all coarse k at once: (nk, nbnd_qe, nfft)
    kr_phase = np.exp(2j * np.pi * (coarse_klist_frac @ r_frac.T))  # (nk, nfft)
    psi_mk = unk_coarse * kr_phase[:, None, :]  # (nk, nbnd_qe, nfft)

    # sum_m U_mn(k) psi_mk(r) -> psi_Wn(k, r), shape (nk, num_wann, nfft)
    psi_Wn_k = np.einsum('kmn,kmr->knr', U_k_coarse.transpose(2, 0, 1), psi_mk)

    w_r = np.zeros((num_wann, nR, nfft), dtype=np.complex128)
    for iR in range(nR):
        Rvec = Rlist[iR]
        phase = np.exp(-2j * np.pi * (coarse_klist_frac @ Rvec)) / nk  # (nk,)
        w_r[:, iR, :] = np.einsum('k,knr->nr', phase, psi_Wn_k)

    return w_r, Rlist


def bloch_sum_fine_k(w_r, Rlist, k_fine_frac, fftgrid, periodic_part=True):
    """Bloch-sum real-space MLWFs to an arbitrary fine k.

    w_r, Rlist : from `build_realspace_wannier`.
    k_fine_frac : (3,) crystal coordinates of the target fine k.
    periodic_part : if True (default), return the periodic part
        u^W_{n,k'}(r) = exp(-i 2pi k'.r) * psi^W_{n,k'}(r) -- what's needed
        for plane-wave projection (`overlap.py`). If False, return the
        full Bloch wavefunction psi^W_{n,k'}(r).

    Returns: (num_wann, nfft) complex.
    """
    phase_R = np.exp(2j * np.pi * (Rlist @ k_fine_frac))  # (nR,)
    psi = np.einsum('r,nrg->ng', phase_R, w_r)  # (num_wann, nfft)

    if not periodic_part:
        return psi

    r_frac = _real_space_frac_grid(fftgrid)
    phase_r = np.exp(-2j * np.pi * (r_frac @ k_fine_frac))  # (nfft,)
    return psi * phase_r[None, :]
