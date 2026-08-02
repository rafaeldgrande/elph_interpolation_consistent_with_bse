"""Electron Hamiltonian real-space interpolation chain -- H^QE(k) -> H^W(R_e)
-> H^W(k_fine), diagonalized.

Mirrors `elph_gauge_chain.py`'s electron-side steps exactly (same
`irvec_k`/`ndegen_k` Wigner-Seitz grid, same rotate -> Fourier-to-R_e ->
divide-once-by-ndegen -> Fourier-to-fine-k pattern -- matches EPW's own
`hambloch2wan`/`hamwan2bloch` pair, `bloch2wannier.f90:22`,
`wannier2bloch.f90:21`), but for the electron Hamiltonian instead of the
electron-phonon coupling. No q/mode axis.

Purpose: independent validation of the real-space electron-gauge machinery
(plan doc §9 validation strategies (b) and (c)) -- H^QE(k) at the coarse
k-points is exactly diag(energies) in the QE eigenbasis (QE's own
diagonalization *is* that basis, by construction, so there are no
off-diagonal QE-gauge matrix elements to obtain separately). Interpolating
this to a fine k and diagonalizing gives band energies (comparable against
Wannier90's own `bands_plot` interpolation) and the fine-grid rotation
matrix `cufkk`-equivalent (needed to reproduce EPW's own `prtgkk` output).
"""

import numpy as np


def build_H_qe(energies):
    """H^QE(k) = diag(energies(:,k)), per k. energies: (nbnd, nk) real (Ry).
    Returns (nbnd, nbnd, nk) complex.
    """
    nbnd, nk = energies.shape
    H = np.zeros((nbnd, nbnd, nk), dtype=np.complex128)
    for ik in range(nk):
        H[:, :, ik] = np.diag(energies[:, ik].astype(np.complex128))
    return H


def rotate_coarse_to_wannier_gauge(H_qe, U_k):
    """H^W(k) = U(k)^dagger . H^QE(k) . U(k), per k."""
    nk = H_qe.shape[2]
    num_wann = U_k.shape[1]
    H_w = np.zeros((num_wann, num_wann, nk), dtype=np.complex128)
    for ik in range(nk):
        Uk = U_k[:, :, ik]
        H_w[:, :, ik] = Uk.conj().T @ H_qe[:, :, ik] @ Uk
    return H_w


def to_real_space(H_w_k, klist_frac, irvec_k, ndegen_k):
    """H(R_e) = (1/N_k) sum_k exp(-i k.R_e) H^W(k), divided once by ndegen_k.

    Matches `hambloch2wan` (bloch2wannier.f90:22) STEP 2 exactly, plus the
    single `wigner_divide_ndegen` division (verified separately in
    `elph_gauge_chain.to_real_space_electron`'s docstring/derivation).
    """
    nk = klist_frac.shape[0]
    nrr_k = irvec_k.shape[1]
    num_wann = H_w_k.shape[0]

    H_Re = np.zeros((num_wann, num_wann, nrr_k), dtype=np.complex128)
    for ir in range(nrr_k):
        Rvec = irvec_k[:, ir]
        phase = np.exp(-2j * np.pi * (klist_frac @ Rvec)) / nk
        H_Re[:, :, ir] = np.einsum('k,abk->ab', phase, H_w_k)

    for ir in range(nrr_k):
        deg = ndegen_k[ir, :, :]
        mask = deg > 0
        factor = np.zeros_like(deg, dtype=np.float64)
        factor[mask] = 1.0 / deg[mask]
        H_Re[:, :, ir] *= factor  # entries with deg==0 get factor 0, already zeroed

    return H_Re


def interpolate_fine_k(H_Re, k_fine_frac, irvec_k):
    """H^W(k_fine) = sum_{R_e} exp(i k_fine.R_e) H(R_e). No further division
    (ndegen_k already applied once in `to_real_space`).
    """
    nrr_k = irvec_k.shape[1]
    num_wann = H_Re.shape[0]
    n_kfine = k_fine_frac.shape[0]

    H_kfine = np.zeros((num_wann, num_wann, n_kfine), dtype=np.complex128)
    for ikf in range(n_kfine):
        kv = k_fine_frac[ikf]
        phase = np.exp(2j * np.pi * (irvec_k.T @ kv))
        H_kfine[:, :, ikf] = np.einsum('r,abr->ab', phase, H_Re)

    return H_kfine


def diagonalize(H_kfine):
    """Diagonalize H^W(k_fine) at each k. Returns (eigvals, cuf):
    eigvals: (num_wann, n_kfine) real, ascending per k.
    cuf: (num_wann, num_wann, n_kfine) complex, columns = eigenvectors
         (this is EPW's own `cufkk`, i.e. the arbitrary-diagonalizer
         rotation Option F's electron-phonon chain deliberately avoids --
         only used HERE, for validation against EPW's own equivalently
         arbitrary-gauge output, never fed back into the production g
         pipeline).
    """
    num_wann, _, n_kfine = H_kfine.shape
    eigvals = np.zeros((num_wann, n_kfine))
    cuf = np.zeros((num_wann, num_wann, n_kfine), dtype=np.complex128)
    for ikf in range(n_kfine):
        w, v = np.linalg.eigh(H_kfine[:, :, ikf])
        eigvals[:, ikf] = w
        cuf[:, :, ikf] = v
    return eigvals, cuf


def full_chain(energies, U_k, klist_frac, irvec_k, ndegen_k, k_fine_frac):
    """Convenience wrapper: energies(QE gauge, coarse) -> H^W(k_fine),
    diagonalized."""
    H_qe = build_H_qe(energies)
    H_w = rotate_coarse_to_wannier_gauge(H_qe, U_k)
    H_Re = to_real_space(H_w, klist_frac, irvec_k, ndegen_k)
    H_kfine = interpolate_fine_k(H_Re, k_fine_frac, irvec_k)
    return diagonalize(H_kfine)
