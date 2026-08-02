"""Generate the MoS2 band-structure comparison figure for the Option F
supplemental material (work_notes/wannier_epw_exciton_phonon/): our own
hamiltonian_gauge_chain.py interpolation vs. Wannier90's own bands_plot
output, along the G-K-M-G path, using the exact same real data validated
in tests/test_mos2_bands_vs_wannier90.py (max diff 4.65e-5 eV).
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
from elph_bse_gauge import chk_reader, epb_reader, wigner_seitz as ws, hamiltonian_gauge_chain as hgc  # noqa: E402

plt.style.use('/Users/rdelgrande/work/Codes/utilities/presentation.mplstyle')

DATA_DIR = os.path.join(REPO_DIR, 'tests', 'data', 'MoS2_coarse')
BANDS_DIR = os.path.join(DATA_DIR, 'bands_plot')
OUT_DIR = '/Users/rdelgrande/work/work_notes/wannier_epw_exciton_phonon'
RYD2EV = 13.605698066


def parse_band_kpt(path):
    lines = open(path).read().strip().split('\n')
    nk = int(lines[0])
    kpts = np.array([[float(x) for x in line.split()[:3]] for line in lines[1:1 + nk]])
    return kpts


def parse_band_dat(path, nk):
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
        for ik, line in enumerate(block):
            energies_eV[ib, ik] = float(line.split()[1])
    return energies_eV


def main():
    chk = chk_reader.read_chk(os.path.join(DATA_DIR, 'mos2.chk'))
    epb = epb_reader.read_epb(
        DATA_DIR, 'mos2', nq=4, nc=11, nv=9, exclude_bands_lo=4, exclude_bands_hi=1)

    path_kpts = parse_band_kpt(os.path.join(BANDS_DIR, 'mos2_band.kpt'))
    w90_energies_eV = parse_band_dat(os.path.join(BANDS_DIR, 'mos2_band.dat'), path_kpts.shape[0])

    nbnd_begin, nbnd_end = epb['nbnd_begin'], epb['nbnd_end']
    U_full = chk_reader.get_u_matrix_full(chk)
    U_win = U_full

    lat_ang = chk['real_lattice']
    lat = epb['lat']
    w_centers_frac = np.linalg.inv(lat_ang).T @ chk['wannier_centres']
    nkc1, nkc2, nkc3 = chk['mp_grid']
    irvec_k, ndegen_k, _ = ws.wigner_seitz_k(nkc1, nkc2, nkc3, w_centers_frac, chk['num_wann'], lat)

    eigvals_ours_ry, _ = hgc.full_chain(epb['energies'], U_win, epb['kpts'], irvec_k, ndegen_k, k_fine_frac=path_kpts)
    eigvals_ours_eV = np.sort(eigvals_ours_ry, axis=0) * RYD2EV

    # x-axis: cumulative path length in crystal-coordinate distance (arbitrary
    # units, consistent between both curves since both use the same path_kpts).
    dk = np.diff(path_kpts, axis=0)
    seglen = np.linalg.norm(dk, axis=1)
    xpath = np.concatenate([[0.0], np.cumsum(seglen)])

    # High-symmetry labels from mos2_band.labelinfo.dat (G, K, M, G).
    label_path = os.path.join(BANDS_DIR, 'mos2_band.labelinfo.dat')
    label_names, label_x = [], []
    name_map = {'G': r'$\Gamma$', 'K': r'$K$', 'M': r'$M$'}
    for line in open(label_path):
        parts = line.split()
        name = name_map.get(parts[0], parts[0])
        idx = int(parts[1]) - 1
        label_names.append(name)
        label_x.append(xpath[idx])

    fig, ax = plt.subplots(figsize=(7, 6))

    nbnd_plot = w90_energies_eV.shape[0]
    for ib in range(nbnd_plot):
        ax.plot(xpath, w90_energies_eV[ib], color='0.6', lw=5, alpha=0.6,
                label=r'Wannier90 \texttt{bands\_plot}' if ib == 0 else None, zorder=1)
        ax.plot(xpath, eigvals_ours_eV[ib], color='C3', lw=1.5, ls='--',
                label=r'This work (Option~F, coarse~$\to$~fine)' if ib == 0 else None, zorder=2)

    for xl in label_x:
        ax.axvline(xl, color='0.85', lw=1, zorder=0)
    ax.set_xticks(label_x)
    ax.set_xticklabels(label_names)
    ax.set_xlim(xpath[0], xpath[-1])
    ax.set_ylabel(r'Energy (eV)')
    ax.set_title(r'MoS$_2$ interpolated bands: 20-band window')
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.28 * (ymax - ymin))
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)

    fig.savefig(os.path.join(OUT_DIR, 'mos2_bands_comparison.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT_DIR, 'mos2_bands_comparison.png'), bbox_inches='tight', dpi=200)
    maxdiff_eV = np.max(np.abs(eigvals_ours_eV - w90_energies_eV))
    print('saved figure; max abs diff = {:.2e} eV'.format(maxdiff_eV))


if __name__ == '__main__':
    main()
