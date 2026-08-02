"""Orchestrator: ties together all Option F modules to produce an `eph.h5`
file schema-compatible with `xctph`'s `write_eph_h5.py` output (same
`gkq_header`/`gkq_mappings`/`gkq_data` groups, same `g_nu` shape/dtype/
index-order/1/sqrt(2*omega) normalization), so it drops directly into
`compute_xctph.py` unmodified -- but with the electron-phonon coupling
correctly rotated into the SAME gauge as the fine-grid QE wavefunctions
(via Option F: coarse-to-Wannier-gauge rotation + real-space Fourier
interpolation + overlap-based rotation back to the QE gauge), rather than
EPW's own arbitrary-diagonalizer fine-grid gauge.

Every individual step here (`epb_reader`, `chk_reader`, `wigner_seitz`,
`elph_gauge_chain`, `realspace_wannier`, `overlap`, `phonon_mode_rotation`)
is independently validated against real LiF cluster data -- see
`tests/test_*_real_data.py` and the project log
(`work_notes/Wannier EPW Exciton-Phonon.md`, 2026-07-30 entries) for what
was checked and how.

STATUS (2026-07-30): electron-side pipeline complete and real-data
validated end-to-end (self-consistency + independent-gauge overlap check).
Phonon-side fine-q interpolation is NOT yet wired up here -- fine-q
dynamical matrices must be supplied externally (e.g. from QE's own
`matdyn.x`, reusing its standard IFC Fourier interpolation rather than
reimplementing it, per the original plan). This orchestrator has been
smoke-tested (runs, produces correctly-shaped output) on the coarse grid
using the real LiF data in `tests/data/LiF_coarse/`, but a full rigorous
gauge-invariant numerical validation of the ORCHESTRATOR's own glue code
(as opposed to the already-validated individual modules it calls) has not
been done -- flagged as the next concrete step, not silently skipped.
"""

import numpy as np

from . import chk_reader, elph_gauge_chain as egc, epb_reader, overlap, phonon_mode_rotation, realspace_wannier as rw
from . import wigner_seitz as ws


def kq_index_map(klist_frac, qlist_frac, tol=1e-6):
    """For each (ik, iq), find the index of (k_ik + q_iq) mod 1 in klist_frac."""
    nk, nq = klist_frac.shape[0], qlist_frac.shape[0]
    m = np.zeros((nk, nq), dtype=int)
    kw = np.mod(klist_frac, 1.0)
    for ik in range(nk):
        for iq in range(nq):
            target = np.mod(klist_frac[ik] + qlist_frac[iq], 1.0)
            d = np.linalg.norm(np.mod(kw - target + 0.5, 1.0) - 0.5, axis=1)
            j = int(np.argmin(d))
            assert d[j] < tol, 'k+q not found in klist: ik={} iq={} min_dist={}'.format(ik, iq, d[j])
            m[ik, iq] = j
    return m


def build_gauge_consistent_g(
    dirname_epw, prefix, nq_coarse, nc, nv,
    chk_path,
    unk_dirname,
    wfn_fine_gvecs, wfn_fine_coeffs, wfn_fine_ngk, wfn_fine_latvec, wfn_fine_recipvec,
    k_fine_frac, q_fine_frac,
    dynmat_fine, masses, typlist_num, nat,
    exclude_bands_lo=0, exclude_bands_hi=0, nq_grid=None,
):
    """Full Option F pipeline: real coarse .epb/.chk -> gauge-consistent,
    mode-basis g at an arbitrary fine k/q grid.

    dirname_epw, prefix, nq_coarse, nc, nv : passed to `epb_reader.read_epb`.
    chk_path : path to the standalone (unpatched) Wannier90 `.chk`.
    unk_dirname : directory containing the coarse-grid `UNK` files (ASCII,
        `wvfn_formatted=.true.`).
    wfn_fine_* : the fine-grid QE WFN data (e.g. read from a BerkeleyGW
        WFN.h5 as in `tests/test_overlap_real_data.py`): concatenated
        G-vectors (wfns/gvecs), plane-wave coefficients (wfns/coeffs,
        already converted to complex), per-k G-vector counts (ngk), and
        the real/reciprocal lattice vectors (bohr, with the 2*pi factor
        on recipvec).
    k_fine_frac, q_fine_frac : (n,3) crystal coords of the target fine grid.
    dynmat_fine : (nmodes, nmodes, n_qfine) complex, atomic-basis dynamical
        matrix at the fine q-points -- NOT computed here, must be supplied
        (see `matdyn_reader.py` for how to get these from QE's own
        `matdyn.x`).
    masses, typlist_num, nat : passed to `phonon_mode_rotation.atomic_to_mode`.
    exclude_bands_lo, exclude_bands_hi : passed to `epb_reader.read_epb` --
        needed whenever the coarse `.epb` was written with EPW's
        `bands_skipped = 'exclude_bands = ...'` option (e.g. MoS2's
        semicore-band exclusion; see `epb_reader.py`'s docstring for the
        underlying `.epb` format subtlety). Default 0 matches the original
        LiF-only behavior exactly.
    nq_grid : (nq1, nq2, nq3) coarse PHONON q-mesh dimensions, for
        `wigner_seitz_g`'s electron-phonon pair grid (`R_p`). Defaults to
        `chk['mp_grid']` (the ELECTRON k-mesh) if not given, matching the
        original behavior -- only correct when nk == nq (as for LiF's
        2x2x2/2x2x2 setup). MUST be passed explicitly whenever the electron
        and phonon coarse meshes differ (e.g. MoS2's 6x6x1 k / 2x2x1 q) --
        see `test_mos2_real_data_self_consistency.py`'s docstring for the
        full diagnosis of this k-grid-vs-q-grid distinction.

    Returns dict with the same keys as `epb_reader.read_epb`'s core arrays,
    plus `g_nu_fine` (mode-basis, QE-gauge, fine k/q, zero-point normalized)
    and `frequencies_fine`.
    """
    epb = epb_reader.read_epb(
        dirname_epw, prefix, nq_coarse, nc, nv,
        exclude_bands_lo=exclude_bands_lo, exclude_bands_hi=exclude_bands_hi)
    chk = chk_reader.read_chk(chk_path)

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    if U_full.shape[0] == nbnd_end - nbnd_begin:
        # .chk's band axis is ALREADY the epb window (e.g. MoS2, where band
        # 21 was excluded at the Wannier90 level via `exclude_bands`) --
        # slicing further would be wrong/out-of-bounds.
        U_win = U_full
    else:
        U_win = U_full[nbnd_begin:nbnd_end, :, :]

    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    tau_frac = epb['pos_frac'].T
    nkc1, nkc2, nkc3 = chk['mp_grid']
    nq1, nq2, nq3 = (nkc1, nkc2, nkc3) if nq_grid is None else nq_grid

    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nkc1, nkc2, nkc3, w_centers_frac, chk['num_wann'], lat)
    irvec_g, ndegen_g, _ = ws.wigner_seitz_g(
        nq1, nq2, nq3, w_centers_frac, tau_frac, chk['num_wann'], nat, lat)
    iatm_of_mode = np.array([m // 3 for m in range(epb['nmodes'])])

    kmap = kq_index_map(epb['kpts'], epb['qpts'])
    nbnd_red = U_win.shape[0]
    num_wann = chk['num_wann']
    U_kq_coarse = np.zeros((nbnd_red, num_wann, epb['nk'], epb['nq']), dtype=complex)
    for ik in range(epb['nk']):
        for iq in range(epb['nq']):
            U_kq_coarse[:, :, ik, iq] = U_win[:, :, kmap[ik, iq]]

    # Steps 1-7: smooth Wannier gauge, atomic basis, fine k & q.
    g_smooth = egc.interpolate_fine(
        epb['gqk_ia'], U_win, U_kq_coarse, epb['kpts'], epb['qpts'],
        irvec_k, ndegen_k, irvec_g, ndegen_g, iatm_of_mode,
        k_fine_frac=k_fine_frac, q_fine_frac=q_fine_frac,
    )

    # Overlap step: smooth Wannier gauge -> real fine-grid QE gauge.
    unk_coarse, fftgrid = rw.load_unk_coarse(unk_dirname, chk['num_kpts'])
    klist_frac_coarse = chk['kpt_latt'].T
    w_r, Rlist = rw.build_realspace_wannier(unk_coarse, U_full, klist_frac_coarse, nkc1, nkc2, nkc3, fftgrid)

    # V(k) from compute_overlap_matrix naturally spans ALL QE bands in the
    # fine WFN: shape (num_wann, nbnd_qe_fine), row=Wannier index, col=QE
    # band -- i.e. V has the SAME index convention as U^dagger(k), not U(k)
    # itself (see `overlap.py`'s docstring: "V[j,n] = <w_j|psi^QE_n>").
    # Restrict to the fixed [nbnd_begin, nbnd_end) window .epb's g_qe uses
    # (same restriction U_win needed above); this is only a valid (isometric)
    # rotation if that window is tight enough that no disentanglement/QE-band
    # weight leaks outside it (see `chk_reader.get_u_matrix_full`'s
    # docstring and the project log, 2026-07-30, for how this was diagnosed
    # and fixed for the coarse U(k) case -- the SAME check applies to V(k)).
    # V_fine is genuinely RECTANGULAR (num_wann, nbnd_red) whenever
    # num_wann != nbnd_red (e.g. MoS2, num_wann=15 < nbnd_red=20) -- do NOT
    # assume square, unlike LiF where the two happen to coincide.
    n_kfine = k_fine_frac.shape[0]
    V_fine = np.zeros((num_wann, nbnd_red, n_kfine), dtype=complex)
    for ikf in range(n_kfine):
        start = sum(wfn_fine_ngk[:ikf])
        end = start + wfn_fine_ngk[ikf]
        gvecs_k = wfn_fine_gvecs[start:end]
        cg_qe_k = wfn_fine_coeffs[:, start:end]

        u_wannier_r = rw.bloch_sum_fine_k(w_r, Rlist, k_fine_frac[ikf], fftgrid, periodic_part=True)
        cg_wannier = overlap.project_to_planewaves(u_wannier_r, fftgrid, gvecs_k, wfn_fine_latvec, wfn_fine_recipvec)
        V_full = overlap.compute_overlap_matrix(cg_wannier, cg_qe_k)  # (num_wann, nbnd_qe_fine)
        V_fine[:, :, ikf] = V_full[:, nbnd_begin:nbnd_end]

    for ikf in range(n_kfine):
        dev = overlap.check_unitary_like(V_fine[:, :, ikf])
        if dev > 1e-2:
            raise ValueError(
                'V(k) restricted to the [nbnd_begin, nbnd_end) window is not unitary at fine k index {} '
                '(deviation {:.3e}). This means the fine QE WFN band window/ecut does not cleanly '
                'isolate the same subspace as the coarse .chk/.epb window -- the rotation would silently '
                'be wrong. Check the fine-grid nscf setup before trusting this result.'.format(ikf, dev))

    # Inverting g^W(k,q) = U^dagger(k+q) g^QE(k,q) U(k) [Eq. 1] for g^QE
    # gives g^QE(k,q) = U(k+q) g^W(k,q) U^dagger(k) (used for U in the
    # coarse self-consistency tests). Since V plays the role of U^dagger
    # (not U), the same substitution here is
    # g^QE_fine = V^dagger(k+q) . g_smooth . V(k), i.e. swapping which side
    # gets daggered relative to the U-based formula.
    kmap_fine = kq_index_map(k_fine_frac, q_fine_frac)
    n_qfine = q_fine_frac.shape[0]
    g_qe_fine = np.zeros((nbnd_red, nbnd_red, n_kfine, epb['nmodes'], n_qfine), dtype=complex)
    for ikf in range(n_kfine):
        for iqf in range(n_qfine):
            ikqf = kmap_fine[ikf, iqf]
            Vk = V_fine[:, :, ikf]
            Vkq = V_fine[:, :, ikqf]
            g_qe_fine[:, :, ikf, :, iqf] = np.einsum(
                'ja,jlm,ld->adm', Vkq.conj(), g_smooth[:, :, ikf, :, iqf], Vk)

    g_nu_fine, frequencies_fine = phonon_mode_rotation.atomic_to_mode(
        g_qe_fine, dynmat_fine, nat, masses, typlist_num)

    return {
        'g_nu_fine': g_nu_fine,
        'frequencies_fine': frequencies_fine,
        'k_fine_frac': k_fine_frac,
        'q_fine_frac': q_fine_frac,
        'nbnd_red': epb['nbnd_red'],
        'nmodes': epb['nmodes'],
    }


def write_eph_h5(fname_out, result, energies_fine, recip_lat, nbndskip, nocc):
    """Write the final `eph.h5`, matching `write_eph_h5.py`'s exact schema."""
    import h5py

    kmap_fine = kq_index_map(result['k_fine_frac'], result['q_fine_frac'])

    f = h5py.File(fname_out, 'w')
    f.create_group('gkq_header')
    f.create_group('gkq_data')

    sorting_dict = {
        'gkq_header/ns': 1,
        'gkq_header/nbndskip': nbndskip,
        'gkq_header/nbnd': result['nbnd_red'],
        'gkq_header/nocc': nocc,
        'gkq_header/nmode': result['nmodes'],
        'gkq_header/nk': result['k_fine_frac'].shape[0],
        'gkq_header/nq': result['q_fine_frac'].shape[0],
        'gkq_header/kpts': result['k_fine_frac'],
        'gkq_header/qpts': result['q_fine_frac'],
        'gkq_header/recip_lat': recip_lat,
        'gkq_mappings/k_plus_q_map': kmap_fine,
        'gkq_data/energies': energies_fine,
        'gkq_data/frequencies': result['frequencies_fine'],
        'gkq_data/g_nu': result['g_nu_fine'],
    }
    for name, data in sorting_dict.items():
        f.create_dataset(name, data=data)
    f.close()
