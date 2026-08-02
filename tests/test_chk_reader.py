"""Test chk_reader.py against a synthetic .chk written by write_fake_chk.f90,
using the exact same values/formulas as the Fortran generator, independently
recomputed here in Python.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader  # noqa: E402


def expected_values():
    num_bands, num_wann, num_kpts, nntot = 3, 2, 2, 4

    real_lattice = np.zeros((3, 3))
    recip_lattice = np.zeros((3, 3))
    for j in range(1, 4):
        for i in range(1, 4):
            real_lattice[i - 1, j - 1] = 10.0 * i + j
            recip_lattice[i - 1, j - 1] = 100.0 * i + j

    kpt_latt = np.zeros((3, num_kpts))
    for k in range(1, num_kpts + 1):
        for i in range(1, 4):
            kpt_latt[i - 1, k - 1] = 0.1 * i + k

    lwindow = np.zeros((num_bands, num_kpts), dtype=bool)
    # Internally consistent lwindow/ndimwin (exactly ndimwin(k) True entries
    # per k), matching real Wannier90's own convention -- see write_fake_chk.f90.
    ndimwin = np.array([2, 2])
    lwindow[0, 0] = True
    lwindow[1, 0] = True
    lwindow[1, 1] = True
    lwindow[2, 1] = True

    # Rows i > ndimwin(k) are zero (padding), matching real Wannier90 output.
    u_matrix_opt = np.zeros((num_bands, num_wann, num_kpts), dtype=complex)
    for k in range(1, num_kpts + 1):
        for j in range(1, num_wann + 1):
            for i in range(1, ndimwin[k - 1] + 1):
                u_matrix_opt[i - 1, j - 1, k - 1] = complex(1.0 * i + 10.0 * j, 0.5 * k)

    u_matrix = np.zeros((num_wann, num_wann, num_kpts), dtype=complex)
    for k in range(1, num_kpts + 1):
        for j in range(1, num_wann + 1):
            for i in range(1, num_wann + 1):
                u_matrix[i - 1, j - 1, k - 1] = complex(2.0 * i + 20.0 * j, 0.25 * k)

    m_matrix = np.zeros((num_wann, num_wann, nntot, num_kpts), dtype=complex)
    for l in range(1, num_kpts + 1):
        for k in range(1, nntot + 1):
            for j in range(1, num_wann + 1):
                for i in range(1, num_wann + 1):
                    m_matrix[i - 1, j - 1, k - 1, l - 1] = complex(1.0 * i, 1.0 * j + 0.1 * k + 0.01 * l)

    wannier_centres = np.zeros((3, num_wann))
    for j in range(1, num_wann + 1):
        for i in range(1, 4):
            wannier_centres[i - 1, j - 1] = 7.0 * i + j

    wannier_spreads = np.array([1.5 * i for i in range(1, num_wann + 1)])

    return dict(
        num_bands=num_bands, num_wann=num_wann, num_kpts=num_kpts, nntot=nntot,
        real_lattice=real_lattice, recip_lattice=recip_lattice, kpt_latt=kpt_latt,
        mp_grid=np.array([2, 2, 1]), lwindow=lwindow, ndimwin=ndimwin,
        u_matrix_opt=u_matrix_opt, u_matrix=u_matrix, m_matrix=m_matrix,
        wannier_centres=wannier_centres, wannier_spreads=wannier_spreads,
        omega_invariant=3.14159, num_exclude_bands=0,
    )


def main():
    path = os.path.join(os.path.dirname(__file__), 'fake.chk')
    data = chk_reader.read_chk(path)
    exp = expected_values()

    checks = []

    def check(name, got, want, is_str=False):
        if is_str:
            ok = (got == want)
        else:
            ok = np.allclose(got, want, atol=1e-10)
        checks.append((name, ok))
        if not ok:
            print('MISMATCH:', name)
            print('  got: ', got)
            print('  want:', want)

    check('num_bands', data['num_bands'], exp['num_bands'])
    check('num_wann', data['num_wann'], exp['num_wann'])
    check('num_kpts', data['num_kpts'], exp['num_kpts'])
    check('nntot', data['nntot'], exp['nntot'])
    check('num_exclude_bands', data['num_exclude_bands'], exp['num_exclude_bands'])
    check('mp_grid', data['mp_grid'], exp['mp_grid'])
    check('real_lattice', data['real_lattice'], exp['real_lattice'])
    check('recip_lattice', data['recip_lattice'], exp['recip_lattice'])
    check('kpt_latt', data['kpt_latt'], exp['kpt_latt'])
    check('have_disentangled', data['have_disentangled'], True, is_str=True)
    check('omega_invariant', data['omega_invariant'], exp['omega_invariant'])
    check('lwindow', data['lwindow'], exp['lwindow'])
    check('ndimwin', data['ndimwin'], exp['ndimwin'])
    check('u_matrix_opt', data['u_matrix_opt'], exp['u_matrix_opt'])
    check('u_matrix', data['u_matrix'], exp['u_matrix'])
    check('m_matrix', data['m_matrix'], exp['m_matrix'])
    check('wannier_centres', data['wannier_centres'], exp['wannier_centres'])
    check('wannier_spreads', data['wannier_spreads'], exp['wannier_spreads'])
    check('chkpt', data['chkpt'], '1to2', is_str=True)

    u_full = chk_reader.get_u_matrix_full(data)
    # Expected value uses the SAME lwindow-based compacted-row remapping
    # get_u_matrix_full applies -- NOT a naive full-matrix product, since
    # u_matrix_opt's row index is the compacted in-window position, not the
    # global band index (verified against a real LiF .chk).
    u_full_expected = np.zeros((exp['num_bands'], exp['num_wann'], exp['num_kpts']), dtype=complex)
    for k in range(exp['num_kpts']):
        global_idx = np.where(exp['lwindow'][:, k])[0]
        u_opt_compact = exp['u_matrix_opt'][:exp['ndimwin'][k], :, k]
        u_full_expected[global_idx, :, k] = u_opt_compact @ exp['u_matrix'][:, :, k]
    check('u_matrix_full', u_full, u_full_expected)

    n_fail = sum(1 for _, ok in checks if not ok)
    print('{}/{} checks passed'.format(len(checks) - n_fail, len(checks)))
    if n_fail:
        raise SystemExit(1)
    print('ALL PASS')


if __name__ == '__main__':
    main()
