"""Pair-specific Wigner-Seitz real-space grid construction, matching EPW's
own algorithm exactly (`EPW/src/wigner.f90`, `wigner_seitzkq` and
`wigner_seitzg`, verified line-by-line against source).

Convention: all "shift"/center arrays here are in CRYSTAL (fractional,
lattice-vector-multiple) coordinates directly -- unlike the Fortran, which
takes cartesian input and internally converts via `cryst_to_cart`, we skip
that round trip and just require crystal coordinates from the caller
(callers already have this from `chk_reader`'s `kpt_latt`-style outputs,
or via a simple `frac = cart @ inv(lat).T`-style conversion).

`lat` throughout is the direct-lattice matrix with ROWS = lattice vectors
a1, a2, a3 (matching `epb_reader.py`'s `lat` convention).
"""

import numpy as np

NSEARCH = 3
WS_DIST_TOL = 1.0e-6


def _adot(lat):
    """adot[i,j] = a_i . a_j, matching EPW's `adot(ipol,jpol) = at(:,ipol).at(:,jpol)`."""
    return lat @ lat.T


def _search_offsets():
    """All T = (i1, i2, i3) with i1,i2,i3 in [-NSEARCH, NSEARCH] (unscaled by nc)."""
    rng = range(-NSEARCH, NSEARCH + 1)
    return [(i1, i2, i3) for i1 in rng for i2 in rng for i3 in rng]


def _sort_key(irvec_cols):
    """Matches EPW's `irvec(1)*1e6 + irvec(2)*1e3 + irvec(3)` sort key."""
    return irvec_cols[0] * 1.0e6 + irvec_cols[1] * 1.0e3 + irvec_cols[2] * 1.0


def wigner_seitz_kq(nc1, nc2, nc3, shift_frac, dims, lat, sort=True):
    """Port of `wigner_seitzkq` (wigner.f90:247).

    `shift_frac`: (3, dims) array, crystal coordinates -- Wannier centers
    (electron case) or atomic positions (phonon/IFC case).

    Returns (irvec, ndegen, wslen):
      irvec  : (3, nrr) int, WS lattice vectors (crystal coordinates)
      ndegen : (nrr, dims, dims) int, ndegen[ir, iw, iw2]
      wslen  : (nrr,) float, WS length (same units^2 as adot, sqrt'd)
    """
    adot = _adot(lat)
    offsets = _search_offsets()
    n_off = len(offsets)

    nrr_tmp = np.zeros((dims, dims), dtype=int)
    irvec_tmp = [[[] for _ in range(dims)] for _ in range(dims)]
    ndegen_tmp = [[[] for _ in range(dims)] for _ in range(dims)]

    for iw in range(dims):
        for iw2 in range(dims):
            for n1 in range(nc1):
                for n2 in range(nc2):
                    for n3 in range(nc3):
                        dist = np.empty(n_off)
                        for i, (i1, i2, i3) in enumerate(offsets):
                            ndiff = np.array([
                                n1 + i1 * nc1 + shift_frac[0, iw2] - shift_frac[0, iw],
                                n2 + i2 * nc2 + shift_frac[1, iw2] - shift_frac[1, iw],
                                n3 + i3 * nc3 + shift_frac[2, iw2] - shift_frac[2, iw],
                            ])
                            dist[i] = ndiff @ adot @ ndiff

                        mindist = dist.min()
                        cnt = int(np.sum(dist < mindist + WS_DIST_TOL))

                        for i, (i1, i2, i3) in enumerate(offsets):
                            if dist[i] < mindist + WS_DIST_TOL:
                                nrr_tmp[iw, iw2] += 1
                                irvec_tmp[iw][iw2].append((n1 + i1 * nc1, n2 + i2 * nc2, n3 + i3 * nc3))
                                ndegen_tmp[iw][iw2].append(cnt)

    if sort:
        for iw in range(dims):
            for iw2 in range(dims):
                if not irvec_tmp[iw][iw2]:
                    continue
                arr = np.array(irvec_tmp[iw][iw2]).T  # (3, n)
                key = _sort_key(arr)
                order = np.argsort(key, kind='stable')
                irvec_tmp[iw][iw2] = [tuple(arr[:, o]) for o in order]
                ndegen_tmp[iw][iw2] = [ndegen_tmp[iw][iw2][o] for o in order]

    # Union of all distinct R vectors across all (iw, iw2) pairs.
    seen = {}
    irvec_list = []
    for iw in range(dims):
        for iw2 in range(dims):
            for rv in irvec_tmp[iw][iw2]:
                if rv not in seen:
                    seen[rv] = len(irvec_list)
                    irvec_list.append(rv)

    nrr = len(irvec_list)
    irvec = np.array(irvec_list, dtype=int).T  # (3, nrr)

    ndegen = np.zeros((nrr, dims, dims), dtype=int)
    for iw in range(dims):
        for iw2 in range(dims):
            for rv, deg in zip(irvec_tmp[iw][iw2], ndegen_tmp[iw][iw2]):
                ndegen[seen[rv], iw, iw2] = deg

    _validate_degeneracy_sum(ndegen, nc1, nc2, nc3, nrr_tmp, ndegen_tmp, dims, dims)

    wslen = np.array([irvec[:, i] @ adot @ irvec[:, i] for i in range(nrr)])
    wslen = np.sqrt(wslen)

    return irvec, ndegen, wslen


def wigner_seitz_g(nc1, nc2, nc3, w_centers_frac, tau_frac, dims, dims2, lat, sort=True):
    """Port of `wigner_seitzg` (wigner.f90:545), pair-specific
    (Wannier-center, atom) construction.

    `w_centers_frac`: (3, dims) crystal coords of Wannier centers.
    `tau_frac`: (3, dims2) crystal coords of atomic positions.

    Returns (irvec, ndegen, wslen) with `ndegen` ALREADY in the final,
    downstream (EPW `wigner_seitz_wrap`-level) convention
    ndegen[iw, ir, na] -- i.e. the (ir, na, iw) -> (iw, ir, na) permutation
    that EPW's own driver applies is done here, so callers never need to
    handle the raw (ir, na, iw) intermediate.
    """
    adot = _adot(lat)
    offsets = _search_offsets()
    n_off = len(offsets)

    nrr_tmp = np.zeros((dims2, dims), dtype=int)
    irvec_tmp = [[[] for _ in range(dims2)] for _ in range(dims)]
    ndegen_tmp = [[[] for _ in range(dims2)] for _ in range(dims)]

    for iw in range(dims):
        for na in range(dims2):
            for n1 in range(nc1):
                for n2 in range(nc2):
                    for n3 in range(nc3):
                        dist = np.empty(n_off)
                        for i, (i1, i2, i3) in enumerate(offsets):
                            ndiff = np.array([
                                n1 + i1 * nc1 + tau_frac[0, na] - w_centers_frac[0, iw],
                                n2 + i2 * nc2 + tau_frac[1, na] - w_centers_frac[1, iw],
                                n3 + i3 * nc3 + tau_frac[2, na] - w_centers_frac[2, iw],
                            ])
                            dist[i] = ndiff @ adot @ ndiff

                        mindist = dist.min()
                        cnt = int(np.sum(dist < mindist + WS_DIST_TOL))

                        for i, (i1, i2, i3) in enumerate(offsets):
                            if dist[i] < mindist + WS_DIST_TOL:
                                nrr_tmp[na, iw] += 1
                                irvec_tmp[iw][na].append((n1 + i1 * nc1, n2 + i2 * nc2, n3 + i3 * nc3))
                                ndegen_tmp[iw][na].append(cnt)

    if sort:
        for iw in range(dims):
            for na in range(dims2):
                if not irvec_tmp[iw][na]:
                    continue
                arr = np.array(irvec_tmp[iw][na]).T
                key = _sort_key(arr)
                order = np.argsort(key, kind='stable')
                irvec_tmp[iw][na] = [tuple(arr[:, o]) for o in order]
                ndegen_tmp[iw][na] = [ndegen_tmp[iw][na][o] for o in order]

    seen = {}
    irvec_list = []
    for iw in range(dims):
        for na in range(dims2):
            for rv in irvec_tmp[iw][na]:
                if rv not in seen:
                    seen[rv] = len(irvec_list)
                    irvec_list.append(rv)

    nrr = len(irvec_list)
    irvec = np.array(irvec_list, dtype=int).T  # (3, nrr)

    # Raw (ir, na, iw)-convention ndegen (matches wigner_seitzg's own output shape).
    ndegen_raw = np.zeros((nrr, dims2, dims), dtype=int)
    for iw in range(dims):
        for na in range(dims2):
            for rv, deg in zip(irvec_tmp[iw][na], ndegen_tmp[iw][na]):
                ndegen_raw[seen[rv], na, iw] = deg

    # Permute to the final (iw, ir, na) convention, matching wigner_seitz_wrap:
    # ndegen_g(:, ir, na) = ndegen_gg(ir, na, :)
    ndegen = np.transpose(ndegen_raw, (2, 0, 1))  # (dims, nrr, dims2) = (iw, ir, na)

    _validate_degeneracy_sum(ndegen_raw, nc1, nc2, nc3, nrr_tmp, ndegen_tmp, dims, dims2, transposed_input=True)

    wslen = np.array([irvec[:, i] @ adot @ irvec[:, i] for i in range(nrr)])
    wslen = np.sqrt(wslen)

    return irvec, ndegen, wslen


def _validate_degeneracy_sum(ndegen, nc1, nc2, nc3, nrr_tmp, ndegen_tmp, dim_a, dim_b, transposed_input=False):
    """Reproduces EPW's own sanity check: for every pair, the sum of 1/ndegen
    over nonzero entries must equal nc1*nc2*nc3 exactly (completeness
    identity of the WS-weighted Fourier interpolation), and must match the
    same sum computed from the pre-union local list.
    """
    target = float(nc1 * nc2 * nc3)
    for i in range(dim_a):
        for j in range(dim_b):
            if transposed_input:
                # ndegen has shape (nrr, dim_b, dim_a) = (ir, na=j-range? ...)
                # here ndegen is ndegen_raw with shape (nrr, dims2, dims) = (ir, na, iw)
                col = ndegen[:, j, i]
            else:
                col = ndegen[:, i, j]
            tot_global = np.sum(1.0 / col[col > 0])
            tot_local = np.sum(1.0 / np.array(ndegen_tmp[i][j])) if ndegen_tmp[i][j] else 0.0
            if abs(tot_global - target) > 1e-6:
                raise ValueError(
                    'Wigner-Seitz degeneracy weights do not sum to nc1*nc2*nc3 '
                    'for pair ({}, {}): got {}, expected {}'.format(i, j, tot_global, target))
            if abs(tot_global - tot_local) > 1e-6:
                raise ValueError(
                    'Wigner-Seitz degeneracy weights inconsistent between local and '
                    'global set for pair ({}, {})'.format(i, j))


def wigner_seitz_k(nc1, nc2, nc3, w_centers_frac, num_wann, lat, sort=True):
    """Electron real-space grid (`wigner_seitzk` in EPW's own naming --
    `wigner_seitzkq` called with shift=Wannier centers, dims=num_wann)."""
    return wigner_seitz_kq(nc1, nc2, nc3, w_centers_frac, num_wann, lat, sort=sort)


def wigner_seitz_dummy_pair():
    """`use_ws=.FALSE.` case: a single dummy pair at the origin, dims=dims2=1."""
    return np.zeros((3, 1))
