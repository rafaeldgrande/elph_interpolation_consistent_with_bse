"""Reader for EPW `.epb` coarse-grid checkpoints.

Parsing logic (QE nscf XML + `.epb` FortranFile record layout) matches
`xctph/xctph/write_eph_h5.py::main` exactly, up to and including reading
`gqk_ia` (atomic/Cartesian-displacement-basis electron-phonon coupling in
the plain QE Bloch gauge) and `dynmat`. Unlike `write_eph_h5.py`, this
stops there and does NOT perform the atomic-to-mode-basis rotation --
that happens later (see `phonon_mode_rotation.py`), after the electron-side
gauge rotation and fine-grid interpolation, since the two operations
commute and act on independent array axes.
"""

import os
import sys

import numpy as np
import scipy.io
import xmltodict

XCTPH_PKG_DIR = os.environ.get('XCTPH_PKG_DIR', '/Users/rdelgrande/work/packages/BerkeleyGW-4.0/xctph')
if XCTPH_PKG_DIR not in sys.path:
    sys.path.insert(0, XCTPH_PKG_DIR)

from xctph.units import har2ryd  # noqa: E402


def _to_array(string):
    return np.genfromtxt(string.split())


def read_epb(dirname_epw, prefix, nq, nc, nv, exclude_bands_lo=0, exclude_bands_hi=0):
    """Parse `{prefix}.xml` + `{prefix}.epb*` in `dirname_epw`.

    Returns a dict with the coarse-grid electron-phonon coupling in the
    atomic (Cartesian-displacement) basis, plain QE Bloch gauge -- i.e.
    exactly what `.epb` stores, band-windowed to [nocc-nv, nocc+nc).

    exclude_bands_lo, exclude_bands_hi : number of bands excluded from the
        BOTTOM / TOP of the band list via EPW's
        `bands_skipped = 'exclude_bands = 1-N, M-nbnd'`
        (N = exclude_bands_lo, nbnd-M+1 = exclude_bands_hi). Only relevant if
        that option was used in the
        `epw.in` that produced this `.epb` -- default 0 (not used) matches
        the original `write_eph_h5.py` behavior exactly (verified against
        the LiF reference, which never sets `bands_skipped`).

        REAL FORMAT DIFFERENCE, found empirically (not documented anywhere,
        and NOT handled by `write_eph_h5.py` itself, which always assumes
        exclude_bands_lo=0): when `bands_skipped` excludes bands, `.epb`'s
        `epmatq` block is written using only the REDUCED band count
        (`nbnd - exclude_bands_lo`), while `et` (eigenvalues) still spans
        the FULL, unreduced `nbnd` from the XML. Confirmed by matching a
        real MoS2 `.epb`'s exact byte size (9,157,348) computed this way,
        cross-checked against EPW's own log ("Number of bands is (21)"
        vs "Number of total bands is (25)" for exclude_bands_lo=4).
        `nbnd_begin`/`nbnd_end` (computed from `nocc` in the FULL,
        unreduced indexing, to stay consistent with `energies`/`nocc`
        elsewhere) are shifted down by exclude_bands_lo only when indexing
        into the reduced-width `epmatq` array.
    """
    with open(dirname_epw + '/' + prefix + '.xml') as foo:
        data = xmltodict.parse(foo.read())

        npool = int(data[u'qes:espresso']['parallel_info']['npool'])
        prefix = data[u'qes:espresso']['input']['control_variables']['prefix']

        f = data[u'qes:espresso']['input']

        nat = int(f['atomic_structure']['@nat'])
        alat = float(f['atomic_structure']['@alat'])
        ntyp = int(f['atomic_species']['@ntyp'])

        lat = np.zeros((3, 3), 'f8')
        pos = np.zeros((nat, 3), 'f8')
        species = dict()
        typlist = list()
        masses = np.zeros(ntyp, 'f8')

        f_cell = f['atomic_structure']['cell']
        for i in range(3):
            lat[i, :] = _to_array(f_cell['a{}'.format(i + 1)])

        recip_lat = 2 * np.pi * np.linalg.inv(lat)

        if ntyp == 1:
            species[str(f['atomic_species']['species']['@name'])] = 0
            masses[0] = float(f['atomic_species']['species']['mass'])
        else:
            f_species = f['atomic_species']['species']
            for i in range(ntyp):
                species[str(f_species[i]['@name'])] = i
                masses[i] = float(f_species[i]['mass'])

        f_atom = f['atomic_structure']['atomic_positions']['atom']
        if nat == 1:
            typlist.append(f_atom['@name'])
            pos[0, :] = _to_array(f_atom['#text'])
        else:
            for i in range(nat):
                typlist.append(f_atom[i]['@name'])
                pos[i, :] = _to_array(f_atom[i]['#text'])

        typlist_num = [species[typ] for typ in typlist]

        f = data[u'qes:espresso']['output']['band_structure']

        if f['lsda'] == 2:
            raise NotImplementedError('Spinor capability not yet implemented.')

        nbnd = int(f['nbnd'])
        nocc = int(float(f['nelec']) / 2.0)
        nk = int(f['nks'])

        f = f['ks_energies']

        kpts_cart = np.zeros((nk, 3), 'f8')
        energies = np.zeros((nbnd, nk), 'f8')

        for ik in range(nk):
            kpts_cart[ik, :] = _to_array(f[ik]['k_point']['#text'])
            energies[:, ik] = _to_array(f[ik]['eigenvalues']['#text']) * har2ryd

    def cart2crys(kk):
        return np.dot(kk, (lat / alat).T)

    kpts = cart2crys(kpts_cart)

    nmodes = 3 * nat
    nk_per_pool = int(nk / npool)

    nbnd_begin = nocc - nv
    nbnd_end = nocc + nc
    nbnd_red = nc + nv

    if nbnd_begin > nbnd_end:
        raise ValueError('nbnd_begin cannot be greater than nbnd_end.')
    if nbnd_end > nbnd:
        raise ValueError('nbnd_end cannot be greater than nbnd in QE.')
    if nbnd_begin < 0:
        raise ValueError('nbnd_begin cannot be less than 0.')

    nbnd_epmatq = nbnd - exclude_bands_lo - exclude_bands_hi
    nbnd_begin_r = nbnd_begin - exclude_bands_lo
    nbnd_end_r = nbnd_end - exclude_bands_lo
    if nbnd_begin_r < 0:
        raise ValueError(
            'nbnd_begin ({}) falls within the excluded-bands range (exclude_bands_lo={}) -- '
            'the requested nv/nc window overlaps bands EPW excluded before writing .epb.'.format(
                nbnd_begin, exclude_bands_lo))
    if nbnd_end_r > nbnd_epmatq:
        raise ValueError(
            'nbnd_end ({}) falls within the excluded-bands range (exclude_bands_hi={}) -- '
            'the requested nv/nc window overlaps bands EPW excluded before writing .epb.'.format(
                nbnd_end, exclude_bands_hi))

    gqk_ia = np.zeros((nbnd_red, nbnd_red, nk, nmodes, nq), 'c16')
    dynmat = np.zeros((nmodes, nmodes, nq), 'c16')
    qpts = None

    ikk = 0
    for ipool in range(npool):
        f_in = '{}/{}.epb{}'.format(dirname_epw, prefix, ipool + 1)
        fh = scipy.io.FortranFile(f_in, mode='r')

        nqc_dim = 'i4'
        xqc_dim = '{}f8'.format(3 * nq)
        et_dim = '{}f8'.format(nbnd * nk_per_pool)
        dynq_dim = '{}c16'.format(nmodes * nmodes * nq)
        epmatq_dim = '{}c16'.format(nbnd_epmatq * nbnd_epmatq * nmodes * nk_per_pool * nq)
        zstar_dim = '{}f8'.format(3 * nmodes)
        epsi_dim = '{}f8'.format(3 * 3)

        record = fh.read_record(nqc_dim, xqc_dim, et_dim, dynq_dim, epmatq_dim, zstar_dim, epsi_dim)

        if ipool == 0:
            nq_readin = record[0][0]
            qpts_cart = record[1].reshape(3, nq, order='F').T
            dynmat = record[3].reshape(nmodes, nmodes, nq, order='F')
            qpts = cart2crys(qpts_cart)
            assert nq_readin == nq

        gqk_readin = record[4].reshape(nbnd_epmatq, nbnd_epmatq, nk_per_pool, nmodes, nq, order='F')
        gqk_ia[:, :, ikk:ikk + nk_per_pool, :, :] = gqk_readin[nbnd_begin_r:nbnd_end_r, nbnd_begin_r:nbnd_end_r, ...]

        ikk = (ipool + 1) * nk_per_pool

    return {
        'nat': nat,
        'alat': alat,
        'lat': lat,
        'recip_lat': recip_lat,
        'masses': masses,
        'typlist_num': typlist_num,
        'nbnd': nbnd,
        'nocc': nocc,
        'nk': nk,
        'nq': nq,
        'nmodes': nmodes,
        'nbnd_begin': nbnd_begin,
        'nbnd_end': nbnd_end,
        'nbnd_red': nbnd_red,
        'kpts': kpts,
        'qpts': qpts,
        'energies': energies[nbnd_begin:nbnd_end],
        'gqk_ia': gqk_ia,       # (nbnd_red, nbnd_red, nk, nmodes, nq), atomic basis, QE gauge
        'dynmat': dynmat,       # (nmodes, nmodes, nq), atomic basis
        # Real-space atomic positions. `pos` is cartesian (bohr, same units as
        # `lat`); `pos_frac` is fractional/crystal coordinates. NOTE: this is
        # a DIFFERENT transform from `cart2crys` above (which is specific to
        # k-vectors in tpiba units) -- for real-space positions the correct
        # transform is pos_frac = pos_cart @ inv(lat), not (lat/alat).T.
        'pos': pos,
        'pos_frac': pos @ np.linalg.inv(lat),
    }
