"""Self-consistency test for elph_gauge_chain.py using synthetic (random)
data -- validates the internal mathematical consistency of the 7-step
pipeline (steps 2-7: Fourier transform to real space and back, with the
ndegen divisions) independent of any real EPW/Wannier90 run.

Test: interpolate g back onto the SAME coarse k/q grid used to build it
(k_fine = k_coarse, q_fine = q_coarse), then invert the electron-gauge
rotation (step 1) with U(k+q) . g_smooth . U(k)^dagger. This should exactly
reproduce the original random g_qe input, since the discrete Fourier
transform to a minimal Wigner-Seitz real-space set and back is an exact
identity on the original sampled grid (this is precisely the completeness
property `wigner_seitz.py`'s internal degeneracy-sum check already
guarantees).

This does NOT test agreement with actual EPW output (that needs a real
.chk/.epb from a cluster run, see Phase 2 of the implementation plan) --
it only proves the chain's own math is self-consistent, i.e. catches sign
errors, wrong Fourier convention, or wrong normalization in this
implementation.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import elph_gauge_chain as egc  # noqa: E402
from elph_bse_gauge import wigner_seitz as ws  # noqa: E402


def kq_index_map(klist_frac, qlist_frac):
    """For each (ik, iq), find the index of (k_ik + q_iq) mod 1 in klist_frac."""
    nk = klist_frac.shape[0]
    nq = qlist_frac.shape[0]
    kmap = np.zeros((nk, nq), dtype=int)
    klist_wrapped = np.mod(klist_frac, 1.0)
    for ik in range(nk):
        for iq in range(nq):
            target = np.mod(klist_frac[ik] + qlist_frac[iq], 1.0)
            diffs = np.linalg.norm(np.mod(klist_wrapped - target + 0.5, 1.0) - 0.5, axis=1)
            kmap[ik, iq] = int(np.argmin(diffs))
            assert diffs[kmap[ik, iq]] < 1e-8, 'k+q not found on coarse grid'
    return kmap


def random_unitary(n, rng):
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(a)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph


def main():
    rng = np.random.default_rng(42)

    nc1, nc2, nc3 = 2, 1, 1
    nk = nc1 * nc2 * nc3
    nq = nc1 * nc2 * nc3
    num_wann = 2
    nat = 1
    nmodes = 3 * nat

    klist_frac = np.array([[i / nc1, 0.0, 0.0] for i in range(nc1)])
    qlist_frac = np.array([[i / nc1, 0.0, 0.0] for i in range(nc1)])

    lat = np.eye(3)

    w_centers = np.zeros((3, num_wann))
    tau = np.zeros((3, nat))
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nc1, nc2, nc3, w_centers, num_wann, lat)
    irvec_g, ndegen_g, _ = ws.wigner_seitz_g(nc1, nc2, nc3, w_centers, tau, num_wann, nat, lat)
    iatm_of_mode = np.array([imode // 3 for imode in range(nmodes)])

    U_k = np.stack([random_unitary(num_wann, rng) for _ in range(nk)], axis=-1)  # (num_wann,num_wann,nk)

    kmap = kq_index_map(klist_frac, qlist_frac)
    U_kq = np.zeros((num_wann, num_wann, nk, nq), dtype=complex)
    for ik in range(nk):
        for iq in range(nq):
            U_kq[:, :, ik, iq] = U_k[:, :, kmap[ik, iq]]

    g_qe = (rng.normal(size=(num_wann, num_wann, nk, nmodes, nq))
            + 1j * rng.normal(size=(num_wann, num_wann, nk, nmodes, nq)))

    g_smooth = egc.interpolate_fine(
        g_qe, U_k, U_kq, klist_frac, qlist_frac,
        irvec_k, ndegen_k, irvec_g, ndegen_g, iatm_of_mode,
        k_fine_frac=klist_frac, q_fine_frac=qlist_frac,
    )

    # Invert step 1: g_qe_reconstructed(k,q) = U(k+q) . g_smooth(k,q) . U(k)^dagger
    g_qe_reco = np.zeros_like(g_qe)
    for ik in range(nk):
        for iq in range(nq):
            Uk = U_k[:, :, ik]
            Ukq = U_kq[:, :, ik, iq]
            g_qe_reco[:, :, ik, :, iq] = np.einsum('ab,bcm,dc->adm', Ukq, g_smooth[:, :, ik, :, iq], Uk.conj())

    maxdiff = np.max(np.abs(g_qe_reco - g_qe))
    print('max abs diff (reconstructed vs original g_qe):', maxdiff)
    assert maxdiff < 1e-10, 'self-consistency check failed: max diff = {}'.format(maxdiff)
    print('PASS: elph_gauge_chain self-consistency (coarse-grid round trip)')


def main_stress():
    """Less trivial case: non-cubic lattice, 2 atoms, 3 Wannier centers with
    nonzero fractional positions, 2D 2x2 k/q grid (real degeneracy structure,
    nrr_k=7, nrr_g=5 -- not just the boundary-sharing 1D toy case)."""
    rng = np.random.default_rng(7)
    nc1, nc2, nc3 = 2, 2, 1
    nk = nq = nc1 * nc2 * nc3
    num_wann = 3
    nat = 2
    nmodes = 3 * nat

    klist_frac = np.array([[i / nc1, j / nc2, 0.0] for i in range(nc1) for j in range(nc2)])
    qlist_frac = klist_frac.copy()
    lat = np.array([[3.0, 0, 0], [-1.5, 2.6, 0], [0, 0, 15.0]])

    w_centers = rng.uniform(0, 1, size=(3, num_wann))
    w_centers[2, :] = 0.5
    tau = rng.uniform(0, 1, size=(3, nat))
    tau[2, :] = 0.5

    from elph_bse_gauge import wigner_seitz as ws
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nc1, nc2, nc3, w_centers, num_wann, lat)
    irvec_g, ndegen_g, _ = ws.wigner_seitz_g(nc1, nc2, nc3, w_centers, tau, num_wann, nat, lat)
    iatm_of_mode = np.array([m // 3 for m in range(nmodes)])

    U_k = np.stack([random_unitary(num_wann, rng) for _ in range(nk)], axis=-1)
    kmap = kq_index_map(klist_frac, qlist_frac)
    U_kq = np.zeros((num_wann, num_wann, nk, nq), dtype=complex)
    for ik in range(nk):
        for iq in range(nq):
            U_kq[:, :, ik, iq] = U_k[:, :, kmap[ik, iq]]

    g_qe = (rng.normal(size=(num_wann, num_wann, nk, nmodes, nq))
            + 1j * rng.normal(size=(num_wann, num_wann, nk, nmodes, nq)))

    g_smooth = egc.interpolate_fine(
        g_qe, U_k, U_kq, klist_frac, qlist_frac,
        irvec_k, ndegen_k, irvec_g, ndegen_g, iatm_of_mode,
        k_fine_frac=klist_frac, q_fine_frac=qlist_frac,
    )

    g_reco = np.zeros_like(g_qe)
    for ik in range(nk):
        for iq in range(nq):
            Uk = U_k[:, :, ik]
            Ukq = U_kq[:, :, ik, iq]
            g_reco[:, :, ik, :, iq] = np.einsum('ab,bcm,dc->adm', Ukq, g_smooth[:, :, ik, :, iq], Uk.conj())

    maxdiff = np.max(np.abs(g_reco - g_qe))
    print('stress case: max abs diff =', maxdiff, ' nrr_k =', irvec_k.shape[1], ' nrr_g =', irvec_g.shape[1])
    assert maxdiff < 1e-10
    print('PASS: elph_gauge_chain self-consistency (non-cubic, multi-atom stress case)')


if __name__ == '__main__':
    main()
    main_stress()
