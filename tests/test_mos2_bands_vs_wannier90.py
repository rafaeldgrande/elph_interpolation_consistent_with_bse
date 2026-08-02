"""Compare our own H^W(k_fine) interpolation against Wannier90's own
`bands_plot` output for MoS2, at genuinely fine (off the 6x6x1 coarse
mesh) k-points along a full G-K-M-G path. Plan doc §9 validation
strategy (b), MoS2 counterpart of `test_bands_vs_wannier90.py`.

Unlike `test_mos2_hamiltonian_chain_real_data.py` (which compares against
the ORIGINAL, unreduced 20-band QE energies -- invalid here since
num_wann=15 < window=20 makes that comparison a lossy projection, not an
identity), this test compares two computations of the SAME reduced
15-band H^W(k): ours (independent reimplementation of the real-space
Wannier interpolation) vs. Wannier90's own. Both sides are the reduced
object, so this comparison is meaningful regardless of U(k)'s rank -- it
is the correct physical validation of the real-space Hamiltonian chain
for MoS2.

Data: `mos2_band.dat`/`mos2_band.kpt`, produced by rerunning `wannier90.x`
on the real MoS2 `.chk` with `bands_plot=.true.` and a G-K-M-G path added
to `mos2.win` (same `num_bands=20`/`exclude_bands=1-4,25` window as the
rest of the MoS2 validation).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, epb_reader, wigner_seitz as ws, hamiltonian_gauge_chain as hgc  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'MoS2_coarse')
BANDS_DIR = os.path.join(DATA_DIR, 'bands_plot')
RYD2EV = 13.605698066


def parse_band_kpt(path):
    lines = open(path).read().strip().split('\n')
    nk = int(lines[0])
    kpts = np.array([[float(x) for x in line.split()[:3]] for line in lines[1:1 + nk]])
    return kpts


def parse_band_dat(path, nk):
    """Blocks are one per band, separated by a whitespace-only line."""
    lines = open(path).readlines()
    blocks, cur = [], []
    for line in lines:
        if line.strip() == '':
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append(cur)

    energies_eV = np.zeros((len(blocks), nk))
    for ib, block in enumerate(blocks):
        assert len(block) == nk, (ib, len(block), nk)
        for ik, line in enumerate(block):
            energies_eV[ib, ik] = float(line.split()[1])
    return energies_eV


def main():
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'mos2.chk'))
    epb = epb_reader.read_epb(
        DATA_DIR, 'mos2', nq=4, nc=11, nv=9, exclude_bands_lo=4, exclude_bands_hi=1)

    path_kpts = parse_band_kpt(os.path.join(BANDS_DIR, 'mos2_band.kpt'))
    w90_energies_eV = parse_band_dat(os.path.join(BANDS_DIR, 'mos2_band.dat'), path_kpts.shape[0])
    w90_energies_ry = w90_energies_eV / RYD2EV

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    assert U_full.shape[0] == nbnd_end - nbnd_begin
    U_win = U_full  # (20, 15, nk) -- band 21 fully excluded, see test_mos2_real_data_self_consistency.py

    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    nkc1, nkc2, nkc3 = chk['mp_grid']
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nkc1, nkc2, nkc3, w_centers_frac, chk['num_wann'], lat)

    eigvals_ours, _ = hgc.full_chain(epb['energies'], U_win, epb['kpts'], irvec_k, ndegen_k, k_fine_frac=path_kpts)

    maxdiff_ry = np.max(np.abs(np.sort(eigvals_ours, axis=0) - np.sort(w90_energies_ry, axis=0)))
    print('max abs diff: {:.2e} Ry ({:.2e} eV)'.format(maxdiff_ry, maxdiff_ry * RYD2EV))
    # Wannier90's own .dat file only prints ~6 significant figures, so this
    # is limited by output precision, not by our own interpolation.
    assert maxdiff_ry * RYD2EV < 1e-4, 'MoS2 band comparison failed: {} eV'.format(maxdiff_ry * RYD2EV)
    print('PASS: MoS2 fine-k band structure matches Wannier90\'s own bands_plot interpolation')


if __name__ == '__main__':
    main()
