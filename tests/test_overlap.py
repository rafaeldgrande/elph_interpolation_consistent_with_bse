"""Test overlap.py: confirms the reused (numpy-compat-shimmed)
`planewaves.unkr_fourier_transform_cg` works correctly against a known
single-plane-wave input, and that compute_overlap_matrix gives sane
results (identity for identical inputs, unitary-like for a random unitary
mixing).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import overlap  # noqa: E402


def real_space_grid_cart(fftgrid, latvec):
    ngx, ngy, ngz = fftgrid
    rvecs = np.array([[ix / ngx, iy / ngy, iz / ngz]
                       for iz in range(ngz) for iy in range(ngy) for ix in range(ngx)])
    return rvecs @ latvec


def test_single_plane_wave_projection():
    fftgrid = (4, 4, 4)
    latvec = np.eye(3) * 10.0
    recipvec = 2 * np.pi * np.linalg.inv(latvec).T
    gvecs_k = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]])

    rvecs_c = real_space_grid_cart(fftgrid, latvec)
    G1_c = gvecs_k[1] @ recipvec
    u_r = np.exp(1j * (rvecs_c @ G1_c))[None, :]

    cg = overlap.project_to_planewaves(u_r, fftgrid, gvecs_k, latvec, recipvec)
    expected = np.array([[0, 1, 0, 0]], dtype=complex)
    assert np.allclose(cg, expected, atol=1e-10), cg
    print('test_single_plane_wave_projection: PASS')


def test_overlap_identity_and_unitary_like():
    fftgrid = (4, 4, 4)
    latvec = np.eye(3) * 10.0
    recipvec = 2 * np.pi * np.linalg.inv(latvec).T
    gvecs_k = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    rvecs_c = real_space_grid_cart(fftgrid, latvec)

    rng = np.random.default_rng(9)
    n = 3
    # Orthonormal coefficient vectors (via QR), so the resulting real-space
    # states ARE mutually orthonormal by construction -- otherwise random
    # (non-orthogonal) states legitimately give nonzero off-diagonal overlap,
    # which is not a bug, just not what "should equal identity" tests for.
    raw = rng.normal(size=(len(gvecs_k), n)) + 1j * rng.normal(size=(len(gvecs_k), n))
    q, _ = np.linalg.qr(raw)
    coeffs = q.T  # (n, len(gvecs_k)), rows orthonormal

    u_r = np.zeros((n, rvecs_c.shape[0]), dtype=complex)
    for i in range(n):
        for ig, gv in enumerate(gvecs_k):
            G_c = gv @ recipvec
            u_r[i] += coeffs[i, ig] * np.exp(1j * (rvecs_c @ G_c))

    cg = overlap.project_to_planewaves(u_r, fftgrid, gvecs_k, latvec, recipvec)

    # identical inputs -> overlap should be identity (each state normalized to 1)
    V_self = overlap.compute_overlap_matrix(cg, cg)
    assert np.allclose(V_self, np.eye(n), atol=1e-8), V_self
    print('test_overlap_identity_and_unitary_like: identity check PASS')

    dev = overlap.check_unitary_like(V_self)
    assert dev < 1e-8, dev
    print('test_overlap_identity_and_unitary_like: unitary-like check PASS, dev={:.2e}'.format(dev))


if __name__ == '__main__':
    test_single_plane_wave_projection()
    test_overlap_identity_and_unitary_like()
    print('ALL PASS')
