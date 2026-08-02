# elph_bse_gauge — Option F

Rotates EPW's Wannier-interpolated electron-phonon coupling $g_{mn\nu}(\mathbf{k},\mathbf{q})$
into the same gauge as BerkeleyGW's BSE exciton wavefunctions, so the two can
be combined via `xctph`'s `compute_xctph.py` (exciton-phonon matrix elements
for excited-state forces and resonant Raman) without a silent gauge mismatch.

**The problem**: EPW's own fine-grid $g$ is expressed in the eigenbasis of an
independently diagonalized, Wannier-interpolated Hamiltonian $H^W(\mathbf{k})$
— an arbitrary gauge with no reason to agree with the QE gauge BerkeleyGW's
BSE coefficients $A^{S\mathbf{Q}}_{cv\mathbf{k}}$ are defined in. This is
invisible in gauge-insensitive observables (e.g. $\mathbf{Q}=0$ excited-state
forces) but corrupts anything that's a coherent sum over off-diagonal
band/exciton indices (resonant Raman, finite-$\mathbf{Q}$ self-energies).

**The fix ("Option F")**: rather than forcing the BSE itself into the Wannier
gauge (Option A, `wannier2bgw.py` — requires a source-patched, custom-rebuilt
Wannier90 and trusting two independently diagonalized codes agree on a
convention), rotate $g$ into the BSE's *own* QE gauge via explicit
wavefunction overlaps $\langle w_j(\mathbf{k})|\psi^{QE}_{n\mathbf{k}}\rangle$.
Every step is a deterministic linear-algebra or Fourier operation on
matrices EPW/Wannier90/QE already produce — **no source patches to EPW,
Wannier90, or Quantum ESPRESSO anywhere in this pipeline.**

Full theory (equations, EPW source line-by-line provenance), workflow, and
real-data validation results are written up as a standalone supplemental
document at
`/Users/rdelgrande/work/work_notes/wannier_epw_exciton_phonon/option_f_supplemental.tex`.
Design/derivation notes: `/Users/rdelgrande/work/work_notes/wannier_epw_exciton_phonon/wannier-gauge-exph-plan.md`
(§9) and `/Users/rdelgrande/work/work_notes/Wannier EPW Exciton-Phonon.md`
(full dated session log — read this for the *why* behind every gotcha below).
Implementation plan: `/Users/rdelgrande/.claude/plans/synchronous-mapping-wilkinson.md`.

## Workflow

Real example inputs for every step below, for both validated systems (LiF,
MoS2), are in [`examples/`](examples/) — see `examples/README.md`.

```
pw.x (scf)  ─┬─►  ph.x  ────────────────────────────► q2r.x ─► matdyn.x ─► fldyn (fine-q C(q))
             │                                                                  │
             ├─►  pw2wannier90.x ─► wannier90.x ─► .chk, UNK                    │
             │         (standalone, unpatched — decoupled from epw.in)         │
             │                                                                  │
             └─►  epw.x (epbwrite=.true.) ─► .epb (coarse g^QE, plain QE gauge) │
                                                                                  │
        bands.x (2nd, independent) ─► pw2bgw.x/wfn2hdf.x ─► WFN.h5              │
                                                                                  │
        elph_bse_gauge.write_eph_h5_gauge_consistent  ◄─────────────────────────┘
                          │
                          ▼
                    eph.h5  ──►  xctph's compute_xctph.py
```

### Step by step

1. **Coarse scf + phonon** (`0-coarse-scf/scf.in`, `1-coarse-ph/ph.in`) — standard
   Quantum ESPRESSO `pw.x` + `ph.x` on a coarse $\mathbf{k}$/$\mathbf{q}$ mesh.
   **Do not set `nosym`/`noinv`** — this crashes EPW's coarse-grid unfolding
   (`ep_coarse_unfolding`) later, since EPW independently detects crystal
   symmetries regardless of what `nosym` did to the wavefunctions (confirmed
   for both LiF and MoS2, a segfault right after "Symmetries of crystal: N").

2. **Standalone Wannierization** (`2-wannier90/pw2wan.in`, `*.win`) —
   `pw2wannier90.x` then `wannier90.x`, **run yourself, separately from
   EPW's own `wannierize=.true.`** convenience flag. EPW's `wannierize` mode
   never writes a `.chk` (`param_write_chkpt` is never called from that code
   path — confirmed by source grep) and keeps $U(\mathbf{k})$ purely in
   memory; `.epb` doesn't care about Wannierization at all (written straight
   from DFPT), so this decoupling is clean and free. Use
   `wvfn_formatted = .true.` in `pw2wan.in` so the coarse `UNK` files are
   ASCII (needed by `realspace_wannier.py`'s reader, which reuses
   `wannier2bgw.py`'s `wannier.load_u_file`, expects text not binary).

3. **EPW coarse checkpoint** (`3-epw/epw.in`) — `epw.x` with
   `epbwrite=.true.` (and `epwwrite=.true.`, EPW requires at least one of
   the two). This writes `.epb`: the coarse $g^{QE}(\mathbf{k},\mathbf{q})$
   in the plain QE Bloch gauge, atomic (Cartesian-displacement) basis,
   independent of Wannierization. **`npool` must match whatever the
   preceding `scf`'s own XML recorded** (`parallel_info/npool`), not
   whatever `-npool` flag `epw.x` itself is run with — mismatches break
   `.epb`'s internal Fortran record layout. Easiest fix: run `epw.x` with no
   `-npool` flag (defaults to 1) if the scf also used npool=1.

4. **A second, independent fine-grid WFN** (`4-fine-wfn/wfn_bands.in`,
   `pw2bgw.in`) — a *separate* `bands.x` calculation (reads the existing
   charge density) at your target fine $\mathbf{k}$ grid, converted to
   BerkeleyGW's `WFN.h5` via `pw2bgw.x`+`wfn2hdf.x`. This is deliberately a
   different diagonalization instance from whatever produced `.chk`'s own
   $U(\mathbf{k})$ — the overlap module (step 6) needs a genuinely
   independent gauge to rotate into, not the same numbers re-read.

5. **Fine-$\mathbf{q}$ phonons** (`5-matdyn/q2r.in`, `matdyn.in`) — `q2r.x`
   Fourier-transforms the coarse `ph.x` dynamical matrices into a real-space
   IFC file; `matdyn.x` reads that plus an explicit fine-$\mathbf{q}$ list
   (`q_in_cryst_coord=.true.`) and, with `fldyn=<file>` set, writes the
   interpolated dynamical matrix itself (not just frequencies) in the exact
   same unnormalized, atomic-basis text format as `ph.x`'s own `.dyn` files
   — parsed by `elph_bse_gauge/matdyn_reader.py`. **Use `asr='simple'`
   (both `q2r.x`'s `zasr` and `matdyn.x`'s `asr`), not `'no'`** — EPW
   applies exactly this acoustic-sum-rule correction to the $\Gamma$-point
   dynamical matrix internally before writing `.epb`
   (`EPW/src/io/io.f90::dynmat_asr`), so `'no'` gives a real ~7–10%
   mismatch against `.epb`'s own `dynmat`, isolated to the diagonal
   (same-atom) blocks.

6. **Gauge rotation + interpolation** — everything above feeds into
   `elph_bse_gauge.write_eph_h5_gauge_consistent.build_gauge_consistent_g`:

   ```python
   from elph_bse_gauge import write_eph_h5_gauge_consistent as orch

   result = orch.build_gauge_consistent_g(
       dirname_epw='3-epw', prefix='mos2', nq_coarse=4, nc=11, nv=9,
       chk_path='2-wannier90/mos2.chk', unk_dirname='2-wannier90/',
       wfn_fine_gvecs=..., wfn_fine_coeffs=..., wfn_fine_ngk=...,   # from WFN.h5 (step 4)
       wfn_fine_latvec=..., wfn_fine_recipvec=...,
       k_fine_frac=..., q_fine_frac=...,                            # target fine grid
       dynmat_fine=...,                                             # from matdyn_reader.read_fldyn (step 5)
       masses=..., typlist_num=..., nat=...,
       exclude_bands_lo=4, exclude_bands_hi=1,                      # only if epw.in used bands_skipped
       nq_grid=(2, 2, 1),                                           # coarse PHONON mesh, NOT chk['mp_grid']
   )
   orch.write_eph_h5('eph.h5', result, energies_fine, recip_lat, nbndskip, nocc)
   ```

   `eph.h5` is schema-identical to `xctph`'s own `write_eph_h5.py` output
   (`gkq_header/*`, `gkq_mappings/k_plus_q_map`, `gkq_data/*`), so it drops
   directly into `compute_xctph.py` unmodified.

## Modules

- `chk_reader.py` — parse Wannier90 `.chk` files (`get_u_matrix_full` handles the `lwindow`/`ndimwin` compacted-index remapping for disentangled runs).
- `epb_reader.py` — parse EPW `.epb` coarse checkpoints (QE-gauge, atomic basis); `exclude_bands_lo`/`exclude_bands_hi` handle EPW's `bands_skipped` format quirk (see Gotchas).
- `wigner_seitz.py` — pair-specific Wigner-Seitz real-space grid construction, matching EPW's own `wigner_seitzkq`/`wigner_seitzg` algorithm.
- `elph_gauge_chain.py` — coarse-to-fine electron-phonon interpolation, stopping deliberately before EPW's own final (arbitrary) eigenbasis rotation.
- `hamiltonian_gauge_chain.py` — same real-space machinery applied to $H(\mathbf{k})$ instead of $g$, for band-structure validation.
- `realspace_wannier.py` — real-space MLWFs and Bloch sums at arbitrary fine $\mathbf{k}$, from unpatched Wannier90 `UNK` output.
- `overlap.py` — plane-wave overlap $V(\mathbf{k})$ between the smooth Wannier gauge and the actual QE fine-grid wavefunctions.
- `phonon_mode_rotation.py` — atomic-to-mode-basis rotation of the fine-grid coupling (mass reduction, diagonalize, $1/\sqrt{2\omega}$ normalize).
- `matdyn_reader.py` — parse `matdyn.x`'s `fldyn` output; build `q2r.in`/`matdyn.in`.
- `write_eph_h5_gauge_consistent.py` — orchestrator; ties every module together, writes `eph.h5`.

## Gotchas (found the hard way — real bugs/format subtleties, not guesses)

- **`nosym`/`noinv`** in the coarse `scf`/`ph` run crashes EPW's coarse-grid unfolding. Never set them.
- **`.epb`'s `npool`** must match the preceding `scf`'s own XML-recorded `npool`, not `epw.x`'s own `-npool` flag.
- **`bands_skipped`/`exclude_bands`** in `epw.in`: `.epb`'s coupling block is written with the *reduced* band count, but the eigenvalue block still spans the *full*, unreduced count — pass `exclude_bands_lo`/`exclude_bands_hi` to `epb_reader.read_epb` whenever this option is used.
- **`wigner_seitz_g`'s real-space grid** must use the coarse **phonon** ($\mathbf{q}$) mesh dimensions, not the coarse **electron** ($\mathbf{k}$) mesh's — these coincide for LiF (2x2x2 both) but differ for any system with a denser electron than phonon mesh (e.g. MoS2, 6x6x1 electron / 2x2x1 phonon). Pass `nq_grid` explicitly to the orchestrator whenever they differ.
- **Editing a Wannier90 `.win`'s `exclude_bands`** requires rerunning the *entire* chain in order — `wannier90.x -pp` → `pw2wannier90.x` → `wannier90.x` (full) → `epw.x`. `pw2wannier90.x` reads `exclude_bands` from `.nnkp` (written by `-pp`), not from `.win` directly; skipping `-pp` after an edit gives a silent `mos2.eig` mismatch.
- **`matdyn.x` needs `asr='simple'`**, not `'no'`, to match EPW's own internal ASR correction on the coarse dynamical matrix — see step 5 above.
- **The "round-trip back to the original QE gauge" self-consistency check is only valid when `num_wann` exactly equals the BSE band window** (i.e. $U(\mathbf{k})$ is square/unitary, as it happens to be for LiF). Whenever `num_wann < window` (the general case — MoS2, and most real production systems), $U(\mathbf{k})$ is a genuine, non-invertible isometry, and rotating into the Wannier gauge is an inherently lossy projection: round-tripping back to the *original* QE gauge will NOT reproduce the original data, by design, not by bug. Validate self-consistency by staying in the Wannier gauge throughout instead (compare the direct rotation against the full real-space round trip).
- **The overlap module's `V(\mathbf{k})` and `U(\mathbf{k})` are not interchangeable in rotation formulas** — `V` (from `overlap.compute_overlap_matrix`) carries `U^\dagger`'s index convention (`V[j,n] = ⟨w_j|ψ_n⟩`, row=Wannier/col=QE-band), not `U`'s. Substituting `V` for `U` in a formula derived for `U` silently flips which side gets the dagger.
- **The phonon mode index is not a valid comparison axis across two independently diagonalized dynamical matrices**, even when the matrices agree to $\sim 10^{-9}$ — near-degenerate phonon branches make `eigh`'s mode-to-index assignment numerically unstable between runs. Any comparison (e.g. validating a new fine-$\mathbf{q}$ phonon source against `.epb`) must sum $|g_\nu|^2$ over the mode index too, not just band indices.

## Validation

All 8 core modules are validated against real Quantum ESPRESSO/EPW/Wannier90
output (Pinnacles cluster) for both LiF and MoS2 — see
`tests/test_*_real_data.py` and the results table in
`option_f_supplemental.tex`. Coarse self-consistency, fine-$\mathbf{k}$ bands
vs. Wannier90's own interpolation, the overlap module against an
independently diagonalized WFN, and the full orchestrator (including real
`matdyn.x` fine-$\mathbf{q}$ phonons) all agree to $10^{-8}$–$10^{-14}$
depending on the check.

## Environment

Conda env `py311env`. Depends on `numpy`, `scipy`, `h5py`, `xmltodict`, and
reuses (imports directly, no copies) `xctph` and `MeanField/wannier90`
(`planewaves.py`, `wannier.py`) from a local BerkeleyGW-4.0 checkout.
Package locations are read from the `XCTPH_PKG_DIR`/`WANNIER2BGW_DIR`
environment variables (default to the author's laptop paths under
`~/work/packages/BerkeleyGW-4.0/` — set these explicitly on any other
machine, e.g. Pinnacles).
