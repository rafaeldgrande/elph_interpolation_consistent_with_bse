"""Electron-side gauge rotation + coarse-to-fine interpolation of the
electron-phonon coupling, stopping deliberately BEFORE EPW's own final
(arbitrary-diagonalizer) eigenbasis rotation.

Full pipeline (every step verified directly against EPW source, not
guessed -- see file:line references in each function's docstring and in
plan doc `wannier_epw_exciton_phonon/wannier-gauge-exph-plan.md` §9):

  1. g^W(k,q)      = U(k+q)^dagger . g^QE(k,q) . U(k)              [ephbloch2wane STEP1]
  2. g(R_e,q)      = (1/N_k) sum_k exp(-i k.R_e) g^W(k,q)          [ephbloch2wane STEP3, hambloch2wan-identical pattern]
  3. g(R_e,q)     /= ndegen_k(R_e, m, n)  (zero where 0)           [wigner_divide_ndegen -- ONCE, here, NOT later]
  4. g(R_e,R_p)    = (1/N_q) sum_q exp(-i q.R_p) g(R_e,q)          [ephbloch2wanp]
  5. g(R_e,R_p)   /= ndegen_g(m, R_p, atom(mode))  (zero where 0)  [wigner_divide_ndegen_epmat -- ONCE]
  6. g~(R_e,q_fi)  = sum_{R_p} exp(i q_fi.R_p) g(R_e,R_p)          [ephwan2blochp, etf_mem==0 form, no further division]
  7. g~(k_fi,q_fi) = sum_{R_e} exp(i k_fi.R_e) g~(R_e,q_fi)        [ephwan2bloch STEP 3 ONLY -- stop here]

Step 7 output is g in the SMOOTH WANNIER GAUGE, atomic (Cartesian
displacement) basis, on the fine k/q grid. EPW's own STEP 4
(epmatf = U(k_fi+q_fi) . g~ . U(k_fi)^dagger, `wannier2bloch.f90:2273-2282`)
is intentionally never applied -- that is EPW's own arbitrary-diagonalizer
rotation, the thing Option F exists to avoid. The overlap-based rotation
into the QE gauge (see `overlap.py`) replaces it.

All k/q/R vectors are crystal (fractional / lattice-vector-multiple)
coordinates throughout, matching `wigner_seitz.py`'s convention.
"""

import numpy as np


def rotate_coarse_to_wannier_gauge(g_qe, U_k, U_kq):
    """Step 1: g^W(k,q) = U(k+q)^dagger . g^QE(k,q) . U(k), per (k,q).

    g_qe : (nbnd_qe, nbnd_qe, nk, nmodes, nq) complex -- atomic basis, QE gauge.
    U_k  : (nbnd_qe, num_wann, nk) complex -- U(k), band window matching g_qe's QE-band axis.
    U_kq : (nbnd_qe, num_wann, nk, nq) complex -- U(k+q), i.e. U(k) evaluated at k+q for
           each (k,q) pair (caller resolves the k+q -> coarse-k index map).

    Returns g_w : (num_wann, num_wann, nk, nmodes, nq) complex.
    """
    nk = g_qe.shape[2]
    nq = g_qe.shape[4]
    num_wann = U_k.shape[1]
    nmodes = g_qe.shape[3]

    g_w = np.zeros((num_wann, num_wann, nk, nmodes, nq), dtype=np.complex128)
    for ik in range(nk):
        for iq in range(nq):
            Uk = U_k[:, :, ik]
            Ukq = U_kq[:, :, ik, iq]
            # (num_wann, nbnd_qe) @ (nbnd_qe, nbnd_qe, nmodes) @ (nbnd_qe, num_wann)
            g_w[:, :, ik, :, iq] = np.einsum('ab,bcm,cd->adm', Ukq.conj().T, g_qe[:, :, ik, :, iq], Uk)
    return g_w


def to_real_space_electron(g_w_kq, klist_frac, irvec_k, ndegen_k):
    """Steps 2-3: k -> R_e Fourier transform, then divide once by ndegen_k.

    g_w_kq   : (num_wann, num_wann, nk, nmodes, nq) complex, Wannier gauge.
    klist_frac : (nk, 3) crystal coords of the coarse k-mesh actually sampled
                 (used for the phase; N_k = klist_frac.shape[0]).
    irvec_k  : (3, nrr_k) int, from wigner_seitz.wigner_seitz_k.
    ndegen_k : (nrr_k, num_wann, num_wann) int, from wigner_seitz.wigner_seitz_k.

    Returns g_Re_q : (num_wann, num_wann, nrr_k, nmodes, nq) complex.
    """
    nk = klist_frac.shape[0]
    nrr_k = irvec_k.shape[1]
    num_wann, _, _, nmodes, nq = g_w_kq.shape

    g_Re_q = np.zeros((num_wann, num_wann, nrr_k, nmodes, nq), dtype=np.complex128)
    for ir in range(nrr_k):
        Rvec = irvec_k[:, ir]
        phase = np.exp(-2j * np.pi * (klist_frac @ Rvec)) / nk  # (nk,)
        g_Re_q[:, :, ir, :, :] = np.einsum('k,abkmq->abmq', phase, g_w_kq)

    # Step 3: divide once by ndegen_k(ir, iw, iw2), zero where 0.
    for ir in range(nrr_k):
        deg = ndegen_k[ir, :, :]  # (num_wann, num_wann)
        mask = deg > 0
        factor = np.zeros_like(deg, dtype=np.float64)
        factor[mask] = 1.0 / deg[mask]
        g_Re_q[:, :, ir, :, :] *= factor[:, :, None, None]
        g_Re_q[:, :, ir, :, :][~mask, :, :] = 0.0

    return g_Re_q


def to_real_space_phonon(g_Re_q, qlist_frac, irvec_g, ndegen_g, iatm_of_mode):
    """Steps 4-5: q -> R_p Fourier transform, then divide once by ndegen_g.

    g_Re_q       : (num_wann, num_wann, nrr_k, nmodes, nq) complex.
    qlist_frac   : (nq, 3) crystal coords of the coarse q-mesh (N_q = qlist_frac.shape[0]).
    irvec_g      : (3, nrr_g) int, from wigner_seitz.wigner_seitz_g.
    ndegen_g     : (num_wann, nrr_g, natoms) int, from wigner_seitz.wigner_seitz_g
                   (already in the final (iw, ir, na) convention).
    iatm_of_mode : (nmodes,) int, iatm_of_mode[imode] = (imode)//3, 0-based atom index
                   owning each Cartesian-displacement mode.

    Returns g_Re_Rp : (num_wann, num_wann, nrr_k, nmodes, nrr_g) complex.
    """
    nq = qlist_frac.shape[0]
    nrr_g = irvec_g.shape[1]
    num_wann, _, nrr_k, nmodes, _ = g_Re_q.shape

    g_Re_Rp = np.zeros((num_wann, num_wann, nrr_k, nmodes, nrr_g), dtype=np.complex128)
    for irp in range(nrr_g):
        Rvec = irvec_g[:, irp]
        phase = np.exp(-2j * np.pi * (qlist_frac @ Rvec)) / nq  # (nq,)
        g_Re_Rp[:, :, :, :, irp] = np.einsum('q,abkmq->abkm', phase, g_Re_q)

    # Step 5: divide once by ndegen_g(iw, ir_p, iatm(mode)), zero where 0.
    # NOTE: ndegen_g's first axis (iw) indexes the electron-Wannier index that
    # matches EPW's own convention where this divides the FIRST band index of
    # the array; per wigner_divide_ndegen_epmat (wigner.f90:961-982) exactly.
    for irp in range(nrr_g):
        for imode in range(g_Re_Rp.shape[3]):
            iatm = iatm_of_mode[imode]
            deg = ndegen_g[:, irp, iatm]  # (num_wann,) -- indexes first band axis "iw"
            mask = deg > 0
            factor = np.zeros_like(deg, dtype=np.float64)
            factor[mask] = 1.0 / deg[mask]
            g_Re_Rp[:, :, :, imode, irp] *= factor[:, None, None]
            g_Re_Rp[~mask, :, :, imode, irp] = 0.0

    return g_Re_Rp


def interpolate_fine_q(g_Re_Rp, q_fine_frac, irvec_g):
    """Step 6: R_p -> q_fine Fourier interpolation (etf_mem==0 form: no
    further division, ndegen_g was already applied once in step 5).

    Returns g_Re_qfine : (num_wann, num_wann, nrr_k, nmodes, n_qfine) complex.
    """
    nrr_g = irvec_g.shape[1]
    num_wann, _, nrr_k, nmodes, _ = g_Re_Rp.shape
    n_qfine = q_fine_frac.shape[0]

    g_Re_qfine = np.zeros((num_wann, num_wann, nrr_k, nmodes, n_qfine), dtype=np.complex128)
    for iqf in range(n_qfine):
        qv = q_fine_frac[iqf]
        phase = np.exp(2j * np.pi * (irvec_g.T @ qv))  # (nrr_g,)
        g_Re_qfine[:, :, :, :, iqf] = np.einsum('r,abkmr->abkm', phase, g_Re_Rp)

    return g_Re_qfine


def interpolate_fine_k(g_Re_qfine, k_fine_frac, irvec_k):
    """Step 7: R_e -> k_fine Fourier interpolation (STEP 3 of `ephwan2bloch`
    only -- plain phase sum, cfac = exp(i k.R_e), no ndegen division here
    since it was already applied once in `to_real_space_electron`).

    STOP HERE. Do not apply any further band-index rotation -- this is the
    deliverable: g in the smooth Wannier gauge, atomic basis, fine k & q.

    Returns g_smooth : (num_wann, num_wann, n_kfine, nmodes, n_qfine) complex.
    """
    nrr_k = irvec_k.shape[1]
    num_wann, _, _, nmodes, n_qfine = g_Re_qfine.shape
    n_kfine = k_fine_frac.shape[0]

    g_smooth = np.zeros((num_wann, num_wann, n_kfine, nmodes, n_qfine), dtype=np.complex128)
    for ikf in range(n_kfine):
        kv = k_fine_frac[ikf]
        phase = np.exp(2j * np.pi * (irvec_k.T @ kv))  # (nrr_k,)
        g_smooth[:, :, ikf, :, :] = np.einsum('r,abrmq->abmq', phase, g_Re_qfine)

    return g_smooth


def interpolate_fine(g_qe, U_k_coarse, U_kq_coarse, klist_frac, qlist_frac,
                      irvec_k, ndegen_k, irvec_g, ndegen_g, iatm_of_mode,
                      k_fine_frac, q_fine_frac):
    """Convenience wrapper chaining all 7 steps."""
    g_w = rotate_coarse_to_wannier_gauge(g_qe, U_k_coarse, U_kq_coarse)
    g_Re_q = to_real_space_electron(g_w, klist_frac, irvec_k, ndegen_k)
    g_Re_Rp = to_real_space_phonon(g_Re_q, qlist_frac, irvec_g, ndegen_g, iatm_of_mode)
    g_Re_qfine = interpolate_fine_q(g_Re_Rp, q_fine_frac, irvec_g)
    g_smooth = interpolate_fine_k(g_Re_qfine, k_fine_frac, irvec_k)
    return g_smooth
