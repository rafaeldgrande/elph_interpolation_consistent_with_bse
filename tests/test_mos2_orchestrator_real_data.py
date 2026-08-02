"""End-to-end real-data test of write_eph_h5_gauge_consistent.py for MoS2 --
the orchestrator tying together every Option F module, including genuine
matdyn.x fine-q phonon interpolation (matdyn_reader.py), not yet exercised
by the LiF orchestrator test (test_orchestrator_real_data.py), which reuses
.epb's own coarse dynmat directly.

Setup: k_fine = the 36-point coarse k-mesh (reuses the already-downloaded,
already-validated .chk/epb/UNK/WFN.h5 data -- no new Pinnacles WFN compute
needed, mirrors how the LiF orchestrator test was scoped). q_fine = the 4
original coarse (2x2x1) q-points PLUS 3 q-points genuinely off that
coarse q-mesh but commensurate with the FIXED 6x6x1 k_fine mesh (multiples
of 1/6, not of 1/2) -- this is a real, structural requirement of the
k+q bookkeeping (`kq_index_map`/`gkq_mappings/k_plus_q_map`), not an
arbitrary restriction: k_fine+q_fine must land back on k_fine's own list
for the eph.h5 schema to make sense, so q_fine can only be as fine as
k_fine allows. All 7 dynamical matrices come from a single q2r.x/matdyn.x
run (asr='simple', matching EPW's own convention -- see
test_matdyn_reader_real_data.py's docstring for why that matters).

Validation methodology went through two real, documented corrections
before landing on the right comparison (kept here since both are genuine
findings that will recur in future real-data tests, not speculation):

  CORRECTION 1 -- the reference must be U-projected, not raw .epb data.
  MoS2 has num_wann=15 < nbnd_red=20 (the BSE window), so U(k) is a
  non-square isometry, and rotating .epb's g_qe into the Wannier gauge
  (Eq. 1 of the theory) is an inherently LOSSY projection (same reason as
  test_mos2_real_data_self_consistency.py). The orchestrator's g_nu_fine
  is built from THAT lossy-projected g_smooth, so it can only ever match
  "the U-projected part" of .epb's coupling -- comparing against raw
  .epb['gqk_ia'] compares two different physical quantities (confirmed:
  median ~0.84 relative deviation, uniform across all 36 k, i.e. a
  systematic methodology bug, not the k-dependent near-degeneracy pattern
  that was the first (wrong) guess). Fix: build a "U-projected reference"
  (`build_U_projected_reference` below) that applies the SAME lossy
  U-rotation, then reconstructs back via U (not V) -- verified against a
  minimal single-(k,q) local reproduction to 1.08e-8 relative before
  trusting it for the full test.

  CORRECTION 2 -- the phonon MODE index is not gauge-invariant across two
  independently diagonalized dynamical matrices, even when those matrices
  are numerically near-identical. After fixing the reference above, a
  residual, non-uniform deviation remained (median ~0.30, max ~1.8) that
  looked exactly like the KNOWN, ALREADY-ACCEPTED per-k near-degeneracy
  limitation from test_mos2_overlap_real_data.py -- but a direct check
  (comparing mode rotation of the IDENTICAL coupling g_qe_viaU, using
  ONLY epb['dynmat'] vs matdyn's dynmat_matdyn[:,:,:4] -- which agree to
  8.5e-9, see test_matdyn_reader_real_data.py -- with NO electron-side V
  or overlap involved at all) showed the SAME large per-mode deviation
  (median 0.78!), proving the electron side was never the problem: two
  independent `np.linalg.eigh` diagonalizations of near-identical
  dynamical matrices can assign DIFFERENT MODE INDICES to near-degenerate
  phonon branches (exactly the phonon-degeneracy sensitivity already
  documented for LiF's `write_eph_h5.py` reference comparison, much
  earlier in this project) -- summing sum|g_nu|^2 PER MODE compares
  potentially-mismatched mode labels. Fix: sum over the mode axis too
  (leaving only k,q, both unambiguous) -- confirmed this removes the
  residual completely: median 5.6e-9, MAX 1.5e-8 (not just median),
  across the identical g_qe_viaU/dynmat comparison above.

  (a) At the 4 coarse q-points: gauge-invariant sum_{m,n,nu}|g_nu|^2 (summed
      over BAND indices, matching gauge invariance under any V/U choice,
      AND over the MODE index, matching invariance under independent
      near-degenerate-branch diagonalization -- leaving only (k,q), which
      are unambiguous) from the orchestrator (matdyn's interpolated
      dynmat + V-based electron rotation) compared against the
      U-projected reference (SAME lossy g_smooth, reconstructed via U
      instead of V, using .epb's own dynmat -- no matdyn involved on that
      side, so this ALSO independently validates matdyn's phonon-side
      contribution).
  (b) At the 3 fine, off-mesh q-points: no independent ground truth exists,
      so only sanity checks are applied (positive real frequencies, and
      coupling magnitude the same order as neighboring coarse points).
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import (  # noqa: E402
    chk_reader, elph_gauge_chain as egc, epb_reader, matdyn_reader as mr,
    phonon_mode_rotation as pmr, wigner_seitz as ws, write_eph_h5_gauge_consistent as orch,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'MoS2_coarse')


def build_U_projected_reference(epb, chk):
    """The correct ground truth for MoS2's lossy (num_wann < window) case:
    apply the SAME U-based Wannier-gauge projection the orchestrator's
    g_smooth is built from, then reconstruct back to a QE-like gauge via
    U (not V) -- i.e. the coarse-grid round trip already used/understood in
    test_mos2_real_data_self_consistency.py, evaluated at k_fine=k_coarse,
    q_fine=q_coarse. This is what the orchestrator's V-based result should
    match (both are rotations of the SAME lossy-projected g_smooth), NOT
    .epb's raw, unprojected g_qe (see module docstring).
    """
    U_full = chk_reader.get_u_matrix_full(chk)
    U_win = U_full  # already the 20-band window, band 21 excluded at the Wannier90 level
    nbnd_red = U_win.shape[0]

    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    tau_frac = epb['pos_frac'].T
    nkc1, nkc2, nkc3 = chk['mp_grid']

    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nkc1, nkc2, nkc3, w_centers_frac, chk['num_wann'], lat)
    irvec_g, ndegen_g, _ = ws.wigner_seitz_g(2, 2, 1, w_centers_frac, tau_frac, chk['num_wann'], epb['nat'], lat)
    iatm_of_mode = np.array([m // 3 for m in range(epb['nmodes'])])

    nk, nq = epb['nk'], epb['nq']
    kw = np.mod(epb['kpts'], 1.0)
    kmap = np.zeros((nk, nq), dtype=int)
    for ik in range(nk):
        for iq in range(nq):
            target = np.mod(epb['kpts'][ik] + epb['qpts'][iq], 1.0)
            d = np.linalg.norm(np.mod(kw - target + 0.5, 1.0) - 0.5, axis=1)
            kmap[ik, iq] = int(np.argmin(d))

    num_wann = chk['num_wann']
    U_kq = np.zeros((nbnd_red, num_wann, nk, nq), dtype=complex)
    for ik in range(nk):
        for iq in range(nq):
            U_kq[:, :, ik, iq] = U_win[:, :, kmap[ik, iq]]

    g_smooth = egc.interpolate_fine(
        epb['gqk_ia'], U_win, U_kq, epb['kpts'], epb['qpts'],
        irvec_k, ndegen_k, irvec_g, ndegen_g, iatm_of_mode,
        k_fine_frac=epb['kpts'], q_fine_frac=epb['qpts'])

    g_qe_viaU = np.zeros_like(epb['gqk_ia'])
    for ik in range(nk):
        for iq in range(nq):
            ikq = kmap[ik, iq]
            Uk, Ukq = U_win[:, :, ik], U_win[:, :, ikq]
            g_qe_viaU[:, :, ik, :, iq] = np.einsum('ab,bcm,dc->adm', Ukq, g_smooth[:, :, ik, :, iq], Uk.conj())

    return g_qe_viaU


def main():
    epb = epb_reader.read_epb(
        DATA_DIR, 'mos2', nq=4, nc=11, nv=9, exclude_bands_lo=4, exclude_bands_hi=1)
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'mos2.chk'))

    f = h5py.File(os.path.join(DATA_DIR, 'WFN.h5'), 'r')
    ngk = f['mf_header/kpoints/ngk'][()]
    gvecs_wfn = f['wfns/gvecs'][()]
    coeffs_raw = f['wfns/coeffs'][()]
    coeffs = coeffs_raw[:, 0, :, 0] + 1j * coeffs_raw[:, 0, :, 1]
    latvec_bohr = f['mf_header/crystal/avec'][()] * f['mf_header/crystal/alat'][()]
    recipvec = f['mf_header/crystal/bvec'][()] * f['mf_header/crystal/blat'][()]

    # matdyn.x output: 4 coarse q's (in the SAME order as epb['qpts'], since
    # that's exactly what was requested) + 3 q's off the coarse q-mesh but
    # commensurate with the fixed k_fine mesh, all from one run.
    qpts_cart, dynmat_matdyn = mr.read_fldyn(os.path.join(DATA_DIR, 'mos2_orch_fine2.dyn'), nat=epb['nat'])
    qpts_cryst = qpts_cart @ (epb['lat'] / epb['alat']).T
    n_coarse_q = epb['qpts'].shape[0]
    for iq in range(n_coarse_q):
        d = np.linalg.norm(np.mod(qpts_cryst[iq] - epb['qpts'][iq] + 0.5, 1.0) - 0.5)
        assert d < 1e-4, 'matdyn q-point {} does not match epb qpts order (dist {})'.format(iq, d)

    result = orch.build_gauge_consistent_g(
        dirname_epw=DATA_DIR, prefix='mos2', nq_coarse=4, nc=11, nv=9,
        chk_path=os.path.join(DATA_DIR, 'mos2.chk'), unk_dirname=os.path.join(DATA_DIR, 'unk'),
        wfn_fine_gvecs=gvecs_wfn, wfn_fine_coeffs=coeffs, wfn_fine_ngk=ngk,
        wfn_fine_latvec=latvec_bohr, wfn_fine_recipvec=recipvec,
        k_fine_frac=epb['kpts'], q_fine_frac=qpts_cryst,
        dynmat_fine=dynmat_matdyn, masses=epb['masses'], typlist_num=epb['typlist_num'], nat=epb['nat'],
        exclude_bands_lo=4, exclude_bands_hi=1, nq_grid=(2, 2, 1),
    )

    out_path = '/tmp/test_mos2_orchestrator_eph.h5'
    orch.write_eph_h5(out_path, result, epb['energies'], epb['recip_lat'], epb['nbnd_begin'], epb['nocc'])
    with h5py.File(out_path, 'r') as fout:
        assert fout['gkq_data/g_nu'].shape == result['g_nu_fine'].shape
    print('eph.h5 written and re-read successfully:', out_path)

    # (a) Coarse-q check: gauge-invariant sum|g|^2, orchestrator (matdyn dynmat,
    # V-based electron gauge rotation) vs. the U-projected reference (SAME
    # lossy g_smooth, U-based reconstruction, .epb's own dynmat -- see
    # module docstring for why this, not raw .epb data, is the correct
    # ground truth for MoS2's num_wann < window case).
    g_qe_viaU = build_U_projected_reference(epb, chk)
    g_nu_orig, freq_orig = pmr.atomic_to_mode(
        g_qe_viaU, epb['dynmat'], epb['nat'], epb['masses'], epb['typlist_num'])

    # Sum over BAND indices (0,1, gauge-invariant under any U/V choice) AND
    # the MODE index (3, not meaningful to compare directly across two
    # independently diagonalized near-degenerate dynamical matrices -- see
    # module docstring Correction 2) -- leaves shape (n_kfine/nk, n_qfine/nq),
    # comparable index-for-index since k,q are unambiguous.
    sum2_orch = np.sum(np.abs(result['g_nu_fine']) ** 2, axis=(0, 1, 3))  # (n_kfine, n_qfine)
    sum2_orig = np.sum(np.abs(g_nu_orig) ** 2, axis=(0, 1, 3))  # (nk_coarse, nq_coarse)

    diff = np.abs(sum2_orch[:, :n_coarse_q] - sum2_orig)
    relmax_per_k = np.max(np.divide(diff, sum2_orig, out=np.zeros_like(diff), where=sum2_orig > 1e-12), axis=1)
    print('[coarse-q] per-k relative deviation: median={:.2e}  max={:.2e}'.format(
        np.median(relmax_per_k), np.max(relmax_per_k)))

    maxdiff = np.max(diff)
    relmax = maxdiff / np.max(sum2_orig)
    freqdiff = np.max(np.abs(result['frequencies_fine'][:, :n_coarse_q] - freq_orig))
    print('[coarse-q] gauge-invariant sum|g|^2 max abs diff:', maxdiff, ' relative:', relmax)
    print('[coarse-q] frequency diff:', freqdiff)
    assert relmax < 1e-4, 'MoS2 orchestrator coarse-q gauge-invariant check failed: relative diff = {}'.format(relmax)
    assert freqdiff < 1e-6, 'MoS2 orchestrator coarse-q frequency check failed: diff = {}'.format(freqdiff)

    # (b) Fine, off-mesh q sanity checks (no independent ground truth).
    freq_fine = result['frequencies_fine'][:, n_coarse_q:]
    sum2_fine = sum2_orch[:, n_coarse_q:]
    print('[fine-q] frequencies (Ry):')
    print(freq_fine)
    print('[fine-q] sum|g_nu|^2 range:', sum2_fine.min(), sum2_fine.max())
    print('[coarse-q] sum|g_nu|^2 range (for comparison):', sum2_orig.min(), sum2_orig.max())
    assert np.all(freq_fine >= -1e-8), 'negative (unstable) fine-q frequency found'
    assert np.all(np.isfinite(sum2_fine))
    coarse_scale = sum2_orig[sum2_orig > 1e-12].max()
    assert np.all(sum2_fine < 1e3 * coarse_scale), 'fine-q coupling magnitude wildly larger than coarse neighbors'

    print('PASS: MoS2 orchestrator end-to-end (real data, matdyn.x fine-q phonons + overlap-based electron gauge)')


if __name__ == '__main__':
    main()
