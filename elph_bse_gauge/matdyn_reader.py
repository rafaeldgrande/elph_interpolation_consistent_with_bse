"""Reader for QE `matdyn.x`'s `fldyn` output, plus small `q2r.in`/`matdyn.in`
input-file builders.

`matdyn.x` (via `q2r.x`'s real-space interatomic force constants) is reused
directly, unmodified, for genuine fine-q phonon Fourier interpolation --
see the module docstring in `phonon_mode_rotation.py`, which already
anticipates this exact source/convention.

Verified directly against QE 7.5 source (not guessed):
`PHonon/PH/matdyn.f90:686-688` calls `write_dyn_on_file` on the
interpolated dynamical matrix `dyn` BEFORE `dyndiag`'s mass-reduction/
diagonalization (`matdyn.f90:692`) -- so `fldyn` contains the raw,
non-mass-reduced C(q) per requested q-point, in exactly the same
unnormalized, atomic-basis convention as EPW's `.epb` `dynmat`. The text
format itself (`PHonon/PH/io_dyn_mat_old.f90::write_dyn_on_file`) is:

    (blank line)
         Dynamical  Matrix in cartesian axes

         q = (      qx      qy      qz  )

       1   1
    <3 lines of "re1 im1 re2 im2 re3 im3">
       1   2
    <3 lines>
       ...
       nat nat
    <3 lines>

repeated once per requested q-point, with no header (species/masses/cell)
repeated per block -- `matdyn.x` only writes the matrix data. At q=0, QE
may additionally append a "Dielectric Tensor:"/"Effective Charges E-U:"
block (`write_epsilon_and_zeu`) between this block and the next; the
parser below never searches for that content, it only reads the fixed
`nat*nat` sub-blocks it already knows to expect, so that extra text (or
its absence, e.g. when `epsil=.false.` was used in the original `ph.x`
run, as for the MoS2 system here) is irrelevant.

`q` is written in the SAME cartesian-2*pi/a convention QE always uses for
k/q-points passed via `epb_reader.py`'s `cart2crys`; callers should reuse
that exact transform (`q_frac = q_cart_2piba @ (lat/alat).T`, `lat`/`alat`
from the same system) rather than re-deriving it here, to guarantee
consistency with `epb_reader.py`'s own q-point convention.

IMPORTANT: always request `asr='simple'` in `matdyn.x` (and matching
`zasr='simple'` in `q2r.x`) to stay consistent with `.epb`'s own
`dynmat` -- EPW applies exactly this acoustic-sum-rule correction to the
Gamma-point dynamical matrix internally before writing `.epb`
(`EPW/src/io/io.f90::dynmat_asr`, called from `ep_coarse_unfolding.f90`).
Using `asr='no'` (nominally "unmodified") instead produces a real,
~7-10% discrepancy isolated to the dynamical matrix's diagonal
(same-atom) blocks -- confirmed empirically and traced to this EPW-side
ASR application; see `tests/test_matdyn_reader_real_data.py`'s docstring
for the full diagnosis.
"""

import re

import numpy as np

_Q_BLOCK_RE = re.compile(
    r'Dynamical\s+Matrix in cartesian axes\s*\n\s*\n\s*q\s*=\s*\(\s*'
    r'([-\d.eEdD+]+)\s+([-\d.eEdD+]+)\s+([-\d.eEdD+]+)\s*\)'
)


def read_fldyn(path, nat):
    """Parse a `matdyn.x` `fldyn` output file.

    path : path to the `fldyn` file.
    nat  : number of atoms (needed to know how many `na nb` sub-blocks
           follow each q-point header).

    Returns (qpts_cart_2piba, dynmat):
      qpts_cart_2piba : (nq, 3) float, cartesian coordinates, 2*pi/a units
                         (a = alat), exactly as written by matdyn.x.
      dynmat          : (nmodes, nmodes, nq) complex, atomic-basis,
                         unnormalized force-constant convention -- same
                         shape/dtype/convention as `epb_reader.py`'s
                         `dynmat`.
    """
    nmodes = 3 * nat
    text = open(path).read()

    matches = list(_Q_BLOCK_RE.finditer(text))
    if not matches:
        raise ValueError('No "Dynamical Matrix in cartesian axes" blocks found in {}'.format(path))

    nq = len(matches)
    qpts = np.zeros((nq, 3), dtype=np.float64)
    dynmat = np.zeros((nmodes, nmodes, nq), dtype=np.complex128)

    for iq, m in enumerate(matches):
        qpts[iq, :] = [float(m.group(i)) for i in (1, 2, 3)]

        body = text[m.end():]
        lines = body.split('\n')

        line_idx = 0
        for _ in range(nat * nat):
            # Skip blank lines until the "na nb" index line.
            while lines[line_idx].strip() == '':
                line_idx += 1
            na, nb = (int(x) for x in lines[line_idx].split())
            line_idx += 1

            block = np.zeros((3, 3), dtype=np.complex128)
            for icar in range(3):
                nums = [float(x) for x in lines[line_idx].split()]
                line_idx += 1
                for jcar in range(3):
                    block[icar, jcar] = nums[2 * jcar] + 1j * nums[2 * jcar + 1]

            dynmat[3 * (na - 1):3 * na, 3 * (nb - 1):3 * nb, iq] = block

    return qpts, dynmat


def write_q2r_input(fildyn, flfrc, nr1, nr2, nr3, zasr='no'):
    """Build a `q2r.x` input file (`&INPUT` namelist form, `fildyn` present
    on disk -- reads the q-grid straight from `fildyn`0, per q2r.x's own
    fallback rules)."""
    return (
        "&INPUT\n"
        "  fildyn = '{}'\n"
        "  flfrc = '{}'\n"
        "  zasr = '{}'\n"
        "/\n"
    ).format(fildyn, flfrc, zasr)


def write_matdyn_input(flfrc, fldyn, qpts_cryst, asr='no'):
    """Build a `matdyn.x` input file requesting `fldyn` output (raw C(q),
    see module docstring) at an explicit list of q-points in crystal
    coordinates (`q_in_cryst_coord=.true.`).

    qpts_cryst : (nq, 3) crystal coordinates of the target q-points.
    """
    lines = [
        "&INPUT",
        "  flfrc = '{}'".format(flfrc),
        "  fldyn = '{}'".format(fldyn),
        "  asr = '{}'".format(asr),
        "  q_in_cryst_coord = .true.",
        "/",
        str(len(qpts_cryst)),
    ]
    for q in qpts_cryst:
        lines.append('  {:.10f}  {:.10f}  {:.10f}'.format(q[0], q[1], q[2]))
    return '\n'.join(lines) + '\n'
