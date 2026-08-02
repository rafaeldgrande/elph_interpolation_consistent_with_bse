# Example inputs

Real Quantum ESPRESSO / Wannier90 / EPW input files used to validate this
package, for both systems in the test suite (`tests/data/LiF_coarse/`,
`tests/data/MoS2_coarse/`). These are the actual files run on Pinnacles to
produce that data — not synthetic examples. See the top-level `README.md`
for what each stage produces and how it feeds into `elph_bse_gauge/`.

```
LiF/    2x2x2 coarse k/q mesh (rock-salt, matches arXiv:2502.05144)
MoS2/   6x6x1 electron mesh, 2x2x1 phonon mesh, ecutwfc=35 Ry (validation-scale, not production density)
  0-coarse-scf/   pw.x scf.in
  1-coarse-ph/    ph.x ph.in
  2-wannier90/    pw2wannier90.x pw2wan.in + wannier90.x *.win (standalone, unpatched -- decoupled from epw.in's own `wannierize`)
  3-epw/          epw.x epw.in (writes the coarse .epb checkpoint)
  4-fine-wfn/     a SEPARATE, independently diagonalized bands.x + pw2bgw.x/wfn2hdf.x run, producing the fine-grid WFN.h5 the overlap module rotates into
  5-matdyn/       q2r.x + matdyn.x fine-q phonon interpolation (MoS2 only -- not exercised for LiF in this project, see README.md)
```

Notes:
- Pseudopotentials, `.save`/`.chk`/`.epb`/`WFN.h5` output, and job scripts are not included here (large binary/generated files) — only the small text inputs. The corresponding parsed output lives in `tests/data/{LiF,MoS2}_coarse/`.
- `5-matdyn/matdyn.in` requests the same q-points already in `.epb` (asr='simple', 4 points) plus 3 genuinely fine, off-coarse-mesh q-points — see `tests/test_matdyn_reader_real_data.py` and `tests/test_mos2_orchestrator_real_data.py` for why `asr='simple'` matters and how these were chosen (commensurate with the fixed 6x6x1 electron mesh).
- MoS2's `mos2.win`/`epw.in` reflect the final, validated configuration (`exclude_bands = 1-4,25`, excluding both semicore bands and a band that crosses the BSE window's top band throughout the BZ) — see the main README and `work_notes/Wannier EPW Exciton-Phonon.md` for the diagnosis.
