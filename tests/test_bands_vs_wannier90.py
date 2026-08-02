"""Compare our own H^W(k_fine) interpolation against Wannier90's own
`bands_plot` output, at genuinely fine (off the original 2x2x2 mesh)
k-points along a full path -- not just the coarse-grid round-trip
(`test_hamiltonian_chain_real_data.py`). Plan doc §9 validation
strategy (b).

Data: `LiF_band.dat`/`LiF_band.kpt`, produced by rerunning `wannier90.x`
on the real LiF `.chk` with `bands_plot=.true.` and a G-X-M-G path added
to `LiF.win` (`dis_win_max=15.5`, same tightened window as the coupling
self-consistency check).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from elph_bse_gauge import chk_reader, epb_reader, wigner_seitz as ws, hamiltonian_gauge_chain as hgc  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'LiF_coarse')
RYD2EV = 13.605698066


def parse_band_kpt(path):
    lines = open(path).read().strip().split('\n')
    nk = int(lines[0])
    kpts = np.array([[float(x) for x in line.split()[:3]] for line in lines[1:1 + nk]])
    return kpts


def parse_band_dat(path, nk):
    """Blocks are one per band, separated by a whitespace-only line (not a
    truly empty line) -- must split on `line.strip() == ''`, not `\\n\\n`."""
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
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'LiF.chk'))
    epb = epb_reader.read_epb(DATA_DIR, 'LiF', nq=8, nc=1, nv=3)

    path_kpts = parse_band_kpt(os.path.join(DATA_DIR, 'LiF_band.kpt'))
    w90_energies_eV = parse_band_dat(os.path.join(DATA_DIR, 'LiF_band.dat'), path_kpts.shape[0])
    w90_energies_ry = w90_energies_eV / RYD2EV

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    U_win = U_full[nbnd_begin:nbnd_end, :, :]
    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    nc1, nc2, nc3 = chk['mp_grid']
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nc1, nc2, nc3, w_centers_frac, chk['num_wann'], lat)

    eigvals_ours, _ = hgc.full_chain(epb['energies'], U_win, epb['kpts'], irvec_k, ndegen_k, k_fine_frac=path_kpts)

    maxdiff_ry = np.max(np.abs(np.sort(eigvals_ours, axis=0) - np.sort(w90_energies_ry, axis=0)))
    print('max abs diff: {:.2e} Ry ({:.2e} eV)'.format(maxdiff_ry, maxdiff_ry * RYD2EV))
    # Wannier90's own .dat file only prints ~6 significant figures, so this
    # is limited by output precision, not by our own interpolation.
    assert maxdiff_ry * RYD2EV < 1e-4, 'band comparison failed: {} eV'.format(maxdiff_ry * RYD2EV)
    print('PASS: fine-k band structure matches Wannier90\'s own bands_plot interpolation')


if __name__ == '__main__':
    main()
