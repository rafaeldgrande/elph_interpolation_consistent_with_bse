"""Reader for Wannier90 `.chk` checkpoint files.

Record order and field shapes follow `param_write_chkpt` exactly, as written
in `parameters.F90` (qe-7.5/external/wannier90/src/parameters.F90:3759-3819).
Each Fortran `write(chk_unit) ...` statement is a separate unformatted
record; they are read here in the same order, one `FortranFile` read call
per record.
"""

import numpy as np
from scipy.io import FortranFile


def _read_string_record(f, length):
    rec = f.read_record('S{}'.format(length))
    return bytes(rec[0]).decode('ascii', errors='replace').rstrip()


def _read_logical_record(f, shape=None):
    arr = f.read_record('i4').astype(bool)
    if shape is not None:
        arr = arr.reshape(shape, order='F')
    return arr


def _read_record_reshape(f, dtype, shape=None):
    arr = f.read_record(dtype)
    if shape is not None:
        arr = arr.reshape(shape, order='F')
    return arr


def read_chk(path):
    """Parse a Wannier90 `.chk` file.

    Returns a dict with all fields written by `param_write_chkpt`, using
    1-based Fortran quantities converted to plain numpy arrays (still
    1-based band/kpoint/mode counts as scalars, but 0-based numpy indexing
    for the arrays themselves).
    """
    with FortranFile(path, 'r') as f:
        header = _read_string_record(f, 33)
        num_bands = int(f.read_ints('i4')[0])
        num_exclude_bands = int(f.read_ints('i4')[0])
        exclude_bands = f.read_record('i4')  # length num_exclude_bands (may be empty)

        real_lattice = _read_record_reshape(f, 'f8', (3, 3))
        recip_lattice = _read_record_reshape(f, 'f8', (3, 3))

        num_kpts = int(f.read_ints('i4')[0])
        mp_grid = f.read_ints('i4')  # length 3
        kpt_latt = _read_record_reshape(f, 'f8', (3, num_kpts))

        nntot = int(f.read_ints('i4')[0])
        num_wann = int(f.read_ints('i4')[0])
        chkpt = _read_string_record(f, 20)
        have_disentangled = bool(f.read_ints('i4')[0])

        omega_invariant = None
        lwindow = None
        ndimwin = None
        u_matrix_opt = None
        if have_disentangled:
            omega_invariant = float(f.read_reals('f8')[0])
            lwindow = _read_logical_record(f, (num_bands, num_kpts))
            ndimwin = f.read_ints('i4')  # length num_kpts
            u_matrix_opt = _read_record_reshape(f, 'c16', (num_bands, num_wann, num_kpts))

        u_matrix = _read_record_reshape(f, 'c16', (num_wann, num_wann, num_kpts))
        m_matrix = _read_record_reshape(f, 'c16', (num_wann, num_wann, nntot, num_kpts))
        wannier_centres = _read_record_reshape(f, 'f8', (3, num_wann))
        wannier_spreads = f.read_reals('f8')  # length num_wann

    return {
        'header': header,
        'num_bands': num_bands,
        'num_exclude_bands': num_exclude_bands,
        'exclude_bands': exclude_bands,
        'real_lattice': real_lattice,
        'recip_lattice': recip_lattice,
        'num_kpts': num_kpts,
        'mp_grid': mp_grid,
        'kpt_latt': kpt_latt,
        'nntot': nntot,
        'num_wann': num_wann,
        'chkpt': chkpt,
        'have_disentangled': have_disentangled,
        'omega_invariant': omega_invariant,
        'lwindow': lwindow,
        'ndimwin': ndimwin,
        'u_matrix_opt': u_matrix_opt,
        'u_matrix': u_matrix,
        'm_matrix': m_matrix,
        'wannier_centres': wannier_centres,
        'wannier_spreads': wannier_spreads,
    }


def get_u_matrix_full(chk_data):
    """Compose the full QE-band -> Wannier-gauge rotation U(k).

    If disentanglement was performed, U(k) = u_matrix_opt(k) @ u_matrix(k),
    shape (num_bands, num_wann, num_kpts).

    IMPORTANT (verified empirically against a real .chk, not assumed):
    `u_matrix_opt`'s row index is NOT the global QE band index. Wannier90
    writes it COMPACTED: row i (for i < ndimwin(k)) holds the data for the
    i-th band that is actually inside the disentanglement window at k (in
    ascending global-band-index order, i.e. the i-th True entry of
    lwindow(:,k)); rows i >= ndimwin(k) are unused padding (observed to be
    exactly zero in practice, but their position does not correspond to any
    particular global band and must not be used directly). Confirmed by
    inspecting a real LiF .chk: at a k-point with `lwindow(:,k)` True only
    at global bands [2,3,4,5] (ndimwin=4), `u_matrix_opt[i,:,k]` for
    i=0,1,2,3 had unit row-norm and i>=4 were exactly zero -- i.e. row i
    maps to global band `np.where(lwindow[:,k])[0][i]`, not global band i.
    Naively using u_matrix_opt's row index as the global band index (as an
    earlier version of this function did) silently produces a U(k) with
    weight on the WRONG bands.

    If not disentangled, U(k) = u_matrix(k) directly, shape
    (num_wann, num_wann, num_kpts) (num_bands == num_wann in that case).
    """
    num_kpts = chk_data['num_kpts']
    num_wann = chk_data['num_wann']

    if chk_data['have_disentangled']:
        num_bands = chk_data['num_bands']
        lwindow = chk_data['lwindow']       # (num_bands, num_kpts)
        ndimwin = chk_data['ndimwin']       # (num_kpts,)
        u_full = np.zeros((num_bands, num_wann, num_kpts), dtype=np.complex128)
        for ik in range(num_kpts):
            global_indices = np.where(lwindow[:, ik])[0]
            assert len(global_indices) == ndimwin[ik], (
                'lwindow/ndimwin mismatch at k={}: {} vs {}'.format(ik, len(global_indices), ndimwin[ik]))
            u_opt_compact = chk_data['u_matrix_opt'][:ndimwin[ik], :, ik]
            u_dis = u_opt_compact @ chk_data['u_matrix'][:, :, ik]
            u_full[global_indices, :, ik] = u_dis
        return u_full

    return chk_data['u_matrix'].copy()
