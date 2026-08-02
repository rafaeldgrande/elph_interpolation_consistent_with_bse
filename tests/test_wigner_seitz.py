"""Unit tests for wigner_seitz.py.

1. A hand-derivable case: simple cubic lattice, single dummy pair (use_ws=False
   equivalent), nc=(2,1,1) -- a 2-point periodic chain along x. By hand: R=0
   has weight 1 (bulk point), R=+-1 are each exactly on a Wigner-Seitz
   boundary shared between two Born-von-Karman images, so each gets weight
   1/2 (ndegen=2). Sum of weights = 1 + 1/2 + 1/2 = 2 = nc1*nc2*nc3, matching
   the textbook Wigner-Seitz/BvK completeness identity.

2. wigner_seitz_g with more than one (Wannier-center, atom) pair, checking
   the completeness identity holds per-pair (enforced internally, this test
   just confirms no exception and sane shapes across a less trivial system).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import wigner_seitz as ws  # noqa: E402


def test_chain_dummy_pair():
    lat = np.eye(3)
    shift = ws.wigner_seitz_dummy_pair()  # (3,1), origin
    irvec, ndegen, wslen = ws.wigner_seitz_kq(2, 1, 1, shift, dims=1, lat=lat, sort=True)

    got = {}
    for i in range(irvec.shape[1]):
        rv = tuple(irvec[:, i])
        got[rv] = int(ndegen[i, 0, 0])

    expected = {(0, 0, 0): 1, (1, 0, 0): 2, (-1, 0, 0): 2}

    assert got == expected, 'got {} expected {}'.format(got, expected)
    print('test_chain_dummy_pair: PASS', got)


def test_wigner_seitz_g_shapes_and_completeness():
    # A small, arbitrary hexagonal-ish 2-atom system (loosely MoS2-scale lattice,
    # not physically exact -- only used to exercise the pair-specific code path
    # with dims>1, dims2>1 and a non-cubic metric).
    a = 3.0
    c = 15.0
    lat = np.array([
        [a, 0.0, 0.0],
        [-a / 2, a * np.sqrt(3) / 2, 0.0],
        [0.0, 0.0, c],
    ])
    nc1, nc2, nc3 = 3, 3, 1

    num_wann = 4
    natoms = 3
    rng = np.random.default_rng(0)
    w_centers = rng.uniform(0, 1, size=(3, num_wann))
    tau = rng.uniform(0, 1, size=(3, natoms))
    tau[2, :] = 0.5  # keep atoms near z=0.5 (monolayer-like, avoids huge z spread)
    w_centers[2, :] = 0.5

    irvec, ndegen, wslen = ws.wigner_seitz_g(nc1, nc2, nc3, w_centers, tau, num_wann, natoms, lat, sort=True)

    nrr = irvec.shape[1]
    assert ndegen.shape == (num_wann, nrr, natoms), ndegen.shape
    assert wslen.shape == (nrr,)

    # completeness identity, independently re-checked here (not just trusting
    # the internal assertion inside wigner_seitz_g):
    target = float(nc1 * nc2 * nc3)
    for iw in range(num_wann):
        for na in range(natoms):
            col = ndegen[iw, :, na]
            tot = np.sum(1.0 / col[col > 0])
            assert abs(tot - target) < 1e-8, (iw, na, tot, target)

    print('test_wigner_seitz_g_shapes_and_completeness: PASS, nrr={}'.format(nrr))


def test_wigner_seitz_k_matches_kq():
    lat = np.eye(3) * 2.0
    rng = np.random.default_rng(1)
    w_centers = rng.uniform(0, 1, size=(3, 3))

    irvec1, ndegen1, wslen1 = ws.wigner_seitz_kq(2, 2, 2, w_centers, dims=3, lat=lat)
    irvec2, ndegen2, wslen2 = ws.wigner_seitz_k(2, 2, 2, w_centers, num_wann=3, lat=lat)

    assert np.array_equal(irvec1, irvec2)
    assert np.array_equal(ndegen1, ndegen2)
    assert np.allclose(wslen1, wslen2)
    print('test_wigner_seitz_k_matches_kq: PASS')


if __name__ == '__main__':
    test_chain_dummy_pair()
    test_wigner_seitz_g_shapes_and_completeness()
    test_wigner_seitz_k_matches_kq()
    print('ALL PASS')
