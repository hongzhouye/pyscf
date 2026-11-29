#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

'''Shell-pair screening and three-center integrals of sparse RSDF (SRSDF).

The AO shell pairs are screened in real space and folded into the Born-von
Karman (BvK) supercell. The short-range integrals are computed in real space,
the long-range integrals in reciprocal space.
'''

import operator
import ctypes
import numpy as np

from pyscf import gto, lib
from pyscf.pbc.df import rsdf_helper, ft_ao
from pyscf.scf import _vhf
from pyscf.gto import ft_ao as mol_ft_ao
from pyscf.pbc import tools
from pyscf.pbc.df.rsdf_builder import estimate_ke_cutoff_for_omega


class SparseMap:
    '''A sparse relation with inputs as rows and outputs as columns.

    Note:
        ``indices`` and ``indptr`` are read-only, contiguous np.intp arrays.
        Row i contains indices[indptr[i]:indptr[i+1]]. Every stored entry is
        implicitly True, so no numerical data array is needed. Treat shape
        and the CSR arrays as read-only attributes.
    '''

    def __init__(self, adj_list, shape):
        '''Initialize a map from input-to-output adjacency lists.

        Args:
            adj_list : sequence of one-dimensional integer sequences
                Output indices for each input; duplicates are removed.
            shape : pair of int
                Numbers of inputs and outputs, including unused indices.

        Returns:
            None.
        '''
        shape = _as_index_array(shape)
        self.shape = tuple(int(n) for n in shape)
        ninput, noutput = self.shape

        rows = []
        self.indptr = np.empty(ninput+1, dtype=np.intp)
        self.indptr[0] = 0
        for i, row in enumerate(adj_list):
            row = _as_index_array(row)
            row = np.unique(row)
            rows.append(row)
            self.indptr[i+1] = self.indptr[i] + row.size
        self.indices = (np.concatenate(rows) if rows else
                        np.empty(0, dtype=np.intp))
        self.indptr.flags.writeable = False
        self.indices.flags.writeable = False

    def to_hdf5(self, group):
        '''Write the map's CSR arrays to an open HDF5 group.

        Args:
            group : h5py.Group
                Destination group.
        '''
        for name in ('shape', 'indices', 'indptr'):
            group[name] = getattr(self, name)

    @classmethod
    def from_hdf5(cls, group):
        '''Construct a map from CSR arrays in an open HDF5 group.

        Args:
            group : h5py.File or h5py.Group
                Group written by ``to_hdf5``; its handle remains open.

        Returns:
            SparseMap
                Map owning read-only, contiguous ``np.intp`` CSR arrays.
        '''
        shape = group['shape'][()]
        indices = group['indices'][:]
        indptr = group['indptr'][:]
        return cls([indices[p0:p1] for p0, p1 in zip(indptr[:-1], indptr[1:])], shape)

    def __len__(self):
        '''Return the number of inputs.

        Args:
            None.

        Returns:
            Number of rows in the map.
        '''
        return self.shape[0]

    def __getitem__(self, i):
        '''Return the output indices connected to one input.

        Args:
            i : int
                Input index; negative indices follow Python conventions.

        Returns:
            Read-only one-dimensional view of the sorted output indices.
        '''
        i = operator.index(i)
        if i < 0:
            i += len(self)
        return self.indices[self.indptr[i]:self.indptr[i+1]]

    @property
    def nnz(self):
        '''Return the number of stored connections.

        Args:
            None.

        Returns:
            Number of entries in indices.
        '''
        return self.indices.size


def _as_index_array(values):
    '''Copy nonnegative integer indices into a contiguous np.intp array.

    Args:
        values : one-dimensional integer array_like
            Indices or dimensions representable by np.intp.
        name : str
            Argument name used in validation errors.

    Returns:
        New one-dimensional np.intp array.
    '''
    values = np.asarray(values)
    return np.array(values, dtype=np.intp, copy=True)


class LatticeShellPairs:
    '''Symmetry-unique isolated shell pairs with integer lattice translations.

    Attrs:
        nbas : int
            Number of shells in the primitive cell
        translations : 2D np.ndarray
            Integer array of shape ``(nR, 3)``, where ``nR`` is the number of stored
            lattice translation vectors, including the retained translations,
            their negatives and zero in lexicographic order.
        pair_map : SparseMap
            A SparseMap of shape ``(nbas, nR * nbas)`` for ``(ish, R, jsh)`` mapping
            input shell ``ish`` to output shell ``jsh`` in cell ``R``, i.e.,
                ``ish -> translation_id * nbas + jsh``
            where ``translation_id`` indexes a row of ``translations``.
        precision : float or None
            Requested screening tolerance before auxiliary-norm or other
            precision factors, if known.
        extra_precision : float or None
            Multiplier of ``precision`` used for the cutoffs, if known.

    Methods:
        iter_pairs: loop over the shell pairs
        fold: fold the retained pairs into a given BvK supercell

    Note:
        The shell-pairs have the following symmetry:
            ``(ish, R, jsh) <=> (jsh, -R, ish)``
        Only symmetry-unique shell-pairs are stored, i.e.,
            1. ``ish <= jsh`` at ``R = (0, 0, 0)``, and
            2. all ordered shell pairs at translations whose first nonzero component
            is positive.
    '''

    def __init__(self, nbas, pairs, precision=None, extra_precision=None):
        '''Initialize symmetry-unique isolated shell-pair data.

        Args:
            nbas : int
                Number of shells in the primitive cell.
            pairs : iterable of tuple
                Retained shell pairs ``(ish, jsh, R)``, with ``ish`` in the
                reference cell and ``jsh`` translated by the integer lattice
                vector ``R``. Either symmetry-related orientation is accepted.
            precision, extra_precision : float or None
                Requested screening tolerance and its multiplier, if known.
        '''
        self.nbas = operator.index(nbas)
        self.precision = precision
        self.extra_precision = extra_precision
        retained = set()
        for ish, jsh, R in pairs:
            ish, jsh = operator.index(ish), operator.index(jsh)
            R = tuple(_integer_vector(R))
            if R < (0, 0, 0) or (R == (0, 0, 0) and ish > jsh):
                ish, jsh, R = jsh, ish, tuple(-n for n in R)
            retained.add((ish, jsh, R))

        translations = {(0, 0, 0)}
        for _, _, R in retained:
            translations.add(R)
            translations.add(tuple(-n for n in R))
        self.translations = np.array(sorted(translations), dtype=np.intp)
        self.translations.flags.writeable = False
        translation_ids = {tuple(R): t for t, R in enumerate(self.translations)}
        rows = [[] for _ in range(self.nbas)]
        for ish, jsh, R in retained:
            rows[ish].append(translation_ids[R] * self.nbas + jsh)
        self.pair_map = SparseMap(rows, (self.nbas,
                                        len(translations)*self.nbas))

    def iter_pairs(self, compact=True):
        '''Loop over isolated shell pairs.

        Args:
            compact : bool
                Whether to return only symmetry-unique shell pairs.

        Returns:
            Iterator of ``(p, ish, R, jsh)``, where ``ish`` is in the reference
            cell and ``jsh`` is in lattice cell ``R``. ``p`` indexes the stored
            representative in ``pair_map.indices``.

        Note:
            Symmetry partners share ``p`` when ``compact=False``. A pair that
            maps to itself under reversal is returned only once.
        '''
        for ish, row in enumerate(self.pair_map):
            for p, output in enumerate(row, int(self.pair_map.indptr[ish])):
                t, jsh = divmod(int(output), self.nbas)
                R = self.translations[t]
                yield p, ish, R, jsh
                if not compact and (ish != jsh or np.any(R)):
                    yield p, jsh, -R, ish

    def fold(self, kmesh):
        '''Fold the retained shell pairs into a given BvK supercell.

        Args:
            kmesh : sequence of three positive int
                Uniform k-mesh dimensions, equal to the numbers of primitive
                cells along the three lattice directions of the supercell.

        Returns:
            SupercellShellPairs
                Folded shell-pair data and contributing physical images.
        '''
        return get_supercell_shlpr(self, kmesh)


class SupercellShellPairs:
    '''Supercell shell pairs and their contributing physical images.

    Attrs:
        nbas : int
            Number of shells in the primitive cell.
        kmesh : 1D np.ndarray
            Three uniform k-mesh dimensions, giving the numbers of primitive
            cells along the lattice directions of the BvK supercell, with
            ``Nk = prod(kmesh)`` primitive cells in total.
        translations : 2D np.ndarray
            Integer array of shape ``(nR, 3)`` containing ``nR`` physical lattice
            translation vectors ``R``.
        pair_map : SparseMap
            A ``SparseMap`` of shape ``(nbas, Nk * nbas)`` for ``(ish, m, jsh)``,
            mapping reference-cell shell ``ish`` to shell ``jsh`` in cell ``m``
            inside the BvK supercell. Here ``m`` is an integer vector of
            shape ``(3,)`` satisfying ``0 <= m < kmesh``. The mapping is
                ``ish -> cell_id * nbas + jsh``
            where ``cell_id`` is the C-order flattening of ``m`` in ``kmesh``.
            Its entries define the directed shell-pair IDs.
        image_map : SparseMap
            A ``SparseMap`` of shape ``(npair, nR)`` mapping each directed
            shell pair to its contributing translation IDs, which index rows
            of ``translations``.
        pair_ish, pair_jsh, pair_cell : 1D np.ndarray
            Shells ``ish`` and ``jsh`` and the cell ID of each directed pair.
        conjugate_ids : 1D np.ndarray
            Directed IDs of the reversal partners. For shell pair
            ``(ish, m, jsh)`` with directed ID ``p``, ``conjugate_ids[p]``
            is the directed ID of ``(jsh, -m % kmesh, ish)``.
        compact_ids : 1D np.ndarray
            Directed IDs of the stored representatives, in increasing order.
            Position in this array is the compact shell-pair ID. The smaller
            directed ID of each reversal pair is retained, including a
            self-reversing shell pair once.
        lattice_pairs : LatticeShellPairs
            Isolated shell pairs folded into this supercell.
        precision, extra_precision : float or None
            Screening tolerance and its multiplier inherited from
            ``lattice_pairs``, if known.

    Note:
        ``pair_map`` and ``image_map`` include all symmetry-related orientations.
        Every physical image ``R`` contributing to cell ``m`` satisfies
        ``R % kmesh == m``. Methods taking ``compact=True`` select the
        representatives in ``compact_ids``; AO blocks remain full rectangles.
    '''

    def __init__(self, lattice_pairs, kmesh):
        '''Build folded shell-pair and image maps without evaluating integrals.

        Args:
            lattice_pairs : LatticeShellPairs
                Screened, mesh-independent physical shell pairs.
            kmesh : sequence of three positive int
                Uniform k-mesh dimensions defining the BvK supercell.
        '''
        self.kmesh = _integer_vector(kmesh)
        self.kmesh.flags.writeable = False
        self.nbas = lattice_pairs.nbas
        self.precision = lattice_pairs.precision
        self.extra_precision = lattice_pairs.extra_precision
        self.translations = lattice_pairs.translations
        self._lattice_pairs = lattice_pairs
        nk = int(np.prod(self.kmesh))

        translation_ids = {tuple(R): t for t, R in enumerate(self.translations)}
        # groups[ish] maps an output (m, jsh) to its lattice image IDs
        groups = [{} for _ in range(self.nbas)]
        for _, ish, R, jsh in lattice_pairs.iter_pairs(compact=False):
            cell_id = int(np.ravel_multi_index(tuple(R % self.kmesh),
                                               tuple(self.kmesh)))
            output = cell_id * self.nbas + jsh
            groups[ish].setdefault(output, []).append(translation_ids[tuple(R)])
        self.pair_map = SparseMap([sorted(row) for row in groups],
                                  (self.nbas, nk*self.nbas))
        images = [groups[ish][int(output)]
                  for ish, row in enumerate(self.pair_map) for output in row]
        self.image_map = SparseMap(images, (self.pair_map.nnz,
                                            len(self.translations)))
        self._build_index()

    def _build_index(self):
        '''Tabulate the directed pairs, their reversal partners and the
        compact representatives.'''
        pair_map = self.pair_map
        self.pair_ish = np.repeat(np.arange(self.nbas, dtype=np.intp),
                                  np.diff(pair_map.indptr))
        self.pair_cell, self.pair_jsh = np.divmod(pair_map.indices, max(self.nbas, 1))
        cells = np.asarray(np.unravel_index(self.pair_cell, tuple(self.kmesh)))
        conj_cell = np.ravel_multi_index(-cells % self.kmesh[:,None], tuple(self.kmesh))
        # Directed IDs are sorted by (ish, cell, jsh), so the partners can be
        # located by a sorted search on the same key.
        nk = int(np.prod(self.kmesh))
        key = (self.pair_ish * nk + self.pair_cell) * self.nbas + self.pair_jsh
        conj_key = (self.pair_jsh * nk + conj_cell) * self.nbas + self.pair_ish
        self.conjugate_ids = np.searchsorted(key, conj_key)
        self.compact_ids = np.flatnonzero(np.arange(len(key)) <= self.conjugate_ids)
        for x in (self.pair_ish, self.pair_cell, self.pair_jsh,
                  self.conjugate_ids, self.compact_ids):
            x.flags.writeable = False
        self._unpack_index = {}

    @property
    def lattice_pairs(self):
        '''Isolated shell pairs folded into this supercell.'''
        if self._lattice_pairs is None:
            data = [(ish, jsh, R) for _, _, ish, R, jsh in self.iter_images()]
            self._lattice_pairs = LatticeShellPairs(self.nbas, data, self.precision,
                                                    self.extra_precision)
        return self._lattice_pairs

    @property
    def npair(self):
        '''Number of directed shell pairs.'''
        return self.pair_map.nnz

    def to_hdf5(self, group):
        '''Write folded shell pairs and their physical images to a new HDF5 group.'''
        group['kmesh'] = self.kmesh
        group['translations'] = self.translations
        _save_precision(group, self)
        self.pair_map.to_hdf5(group.create_group('pair_map'))
        self.image_map.to_hdf5(group.create_group('image_map'))

    @classmethod
    def from_hdf5(cls, group):
        '''Load folded shell pairs written by ``to_hdf5``.'''
        pairs = cls.__new__(cls)
        pairs.kmesh = _integer_vector(group['kmesh'][:])
        pairs.kmesh.flags.writeable = False
        pairs.translations = np.array(group['translations'][:], dtype=np.intp, order='C')
        pairs.translations.flags.writeable = False
        pairs.pair_map = SparseMap.from_hdf5(group['pair_map'])
        pairs.image_map = SparseMap.from_hdf5(group['image_map'])
        pairs.nbas = pairs.pair_map.shape[0]
        pairs.precision, pairs.extra_precision = _load_precision(group)
        pairs._lattice_pairs = None
        pairs._build_index()
        return pairs

    def get_pair_ids(self, compact=False, shlpr_slice=None):
        '''Select a contiguous slice of directed or compact shell pairs.

        Args:
            compact : bool
                Whether to select the representatives in ``compact_ids``.
            shlpr_slice : tuple of two int or None
                Half-open interval ``(p0, p1)`` in the compact ordering when
                ``compact=True`` and in the directed ordering otherwise;
                defaults to all shell pairs.

        Returns:
            1D np.ndarray
                Directed shell-pair IDs in the selected order. A position
                in this array is the batch-local shell-pair ID.
        '''
        npair = len(self.compact_ids) if compact else self.npair
        if shlpr_slice is None:
            p0, p1 = 0, npair
        else:
            p0, p1 = shlpr_slice
        if compact:
            return self.compact_ids[p0:p1]
        return np.arange(p0, p1, dtype=np.intp)

    def get_pair_loc(self, ao_loc, compact=False, shlpr_slice=None):
        '''Locate rectangular AO blocks in a selected shell-pair slice.

        Args:
            ao_loc : 1D integer array
                Primitive-cell shell-to-AO offsets, ``cell.ao_loc_nr()``.
            compact, shlpr_slice :
                Shell-pair selection, as in ``get_pair_ids``.

        Returns:
            1D np.ndarray
                AO-entry offsets starting at zero, with one more entry than
                the number of selected shell pairs. Block ``p`` occupies
                ``pair_loc[p]:pair_loc[p+1]``, with the AO of the second
                shell varying fastest.
        '''
        dims = np.diff(ao_loc)
        ids = self.get_pair_ids(compact, shlpr_slice)
        sizes = dims[self.pair_ish[ids]] * dims[self.pair_jsh[ids]]
        return np.append(0, np.cumsum(sizes, dtype=np.intp))

    def get_cells(self, pair_ids=None):
        '''Integer BvK cell coordinates ``m`` of the selected directed pairs.'''
        if pair_ids is None:
            pair_ids = slice(None)
        cells = np.unravel_index(self.pair_cell[pair_ids], tuple(self.kmesh))
        return np.asarray(cells, dtype=np.intp).T.reshape(-1, 3)

    def iter_pairs(self, compact=False, shlpr_slice=None):
        '''Loop over a contiguous slice of supercell shell pairs.

        Args:
            compact, shlpr_slice :
                Shell-pair selection, as in ``get_pair_ids``.

        Returns:
            Iterator of ``(p, ish, m, jsh)``, with ``ish`` in the reference
            cell and ``jsh`` translated by integer cell coordinate ``m``
            inside the BvK supercell. ``p`` is the directed ID, indexing
            ``pair_map.indices`` and the rows of ``image_map``. Directed
            pairs are ordered by ``(ish, cell_id, jsh)``.
        '''
        ids = self.get_pair_ids(compact, shlpr_slice)
        for p, m in zip(ids, self.get_cells(ids)):
            yield int(p), int(self.pair_ish[p]), m, int(self.pair_jsh[p])

    def iter_images(self, pair_ids=None):
        '''Loop over physical shell pairs contributing to selected outputs.

        Args:
            pair_ids : 1D integer array or None
                Distinct directed shell-pair IDs in the desired output order;
                defaults to all directed shell pairs. For a compact slice,
                pass the IDs returned by ``get_pair_ids(compact=True)``.

        Returns:
            Iterator of ``(p, p1, ish, R, jsh)``. The isolated shell pair
            has ``ish`` in the reference cell and ``jsh`` translated by the
            integer lattice vector ``R``. ``p`` is its batch-local output
            ID. ``p1`` is the batch-local ID of its reversal partner, or
            ``-1`` if that output is absent or the physical pair reverses
            to itself. Each physical reversal pair is evaluated once.
        '''
        if pair_ids is None:
            pair_ids = self.get_pair_ids()
        local_ids = {int(p): n for n, p in enumerate(pair_ids)}
        for p, global_id in enumerate(pair_ids):
            partner = int(self.conjugate_ids[global_id])
            p1 = local_ids.get(partner, -1)
            if 0 <= p1 < p:
                continue
            ish = int(self.pair_ish[global_id])
            jsh = int(self.pair_jsh[global_id])
            for R in self.images(global_id):
                if partner == global_id and tuple(R) < (0, 0, 0):
                    continue
                reverse = p1 if ish != jsh or np.any(R) else -1
                yield p, reverse, ish, R, jsh

    def images(self, p):
        '''Integer translations ``R`` of shape ``(nimages, 3)`` contributing
        to the directed pair ``p``. Each satisfies ``R % kmesh == m``.'''
        return self.translations[self.image_map[p]]

    def group_pairs(self, ao_loc, compact=True):
        '''Group shell pairs by their primitive-cell shells ``(ish, jsh)``.

        Args:
            ao_loc : 1D integer array
                Primitive-cell shell-to-AO offsets, ``cell.ao_loc_nr()``.
            compact : bool
                Whether to group the compact representatives or all directed
                pairs; defaults to ``True``.

        Returns:
            list of tuple
                ``(shls, columns, cells, reverse)`` for each group. ``shls``
                are the AO bounds ``(i0, i1, j0, j1)``. ``columns`` of shape
                ``(ncell, nij)`` locate each pair's AO block in the
                compact or directed AO-pair axis, with
                ``nij = (i1-i0)*(j1-j0)``. ``cells`` of shape ``(ncell, 3)``
                are the integer BvK cells ``m``. ``reverse`` marks pairs
                whose reversal partner is not stored, which is always false
                for directed groups.
        '''
        ids = self.get_pair_ids(compact)
        pair_loc = self.get_pair_loc(ao_loc, compact)
        ish = self.pair_ish[ids]
        jsh = self.pair_jsh[ids]
        cells = self.get_cells(ids)
        reverse = np.zeros(len(ids), dtype=bool)
        if compact:
            reverse = self.conjugate_ids[ids] != ids
        order = np.argsort(ish * self.nbas + jsh, kind='stable')
        bounds = np.flatnonzero(np.diff(ish[order] * self.nbas + jsh[order])) + 1
        groups = []
        for idx in np.split(order, bounds) if len(order) else []:
            i, j = ish[idx[0]], jsh[idx[0]]
            i0, i1 = ao_loc[i:i+2]
            j0, j1 = ao_loc[j:j+2]
            columns = pair_loc[idx,None] + np.arange((i1-i0)*(j1-j0))
            groups.append(((i0, i1, j0, j1), columns, cells[idx], reverse[idx]))
        return groups

    def get_unpack_index(self, ao_loc):
        '''Locate the directed AO-pair entries in the compact storage.

        Args:
            ao_loc : 1D integer array
                Primitive-cell shell-to-AO offsets, ``cell.ao_loc_nr()``.

        Returns:
            columns : 1D np.ndarray
                Compact AO-pair column of each directed AO-pair entry.
            reverse : 1D np.ndarray
                Whether an entry is the AO transpose of its compact
                representative, rather than the representative itself.
            cells : 2D np.ndarray
                Integer BvK cell ``m`` of the compact representative of each
                reversed entry, and zero for the other entries.

        Note:
            The result is cached for each ``ao_loc``. Recovering the directed
            factors also requires the conjugation and phase factors of the
            symmetry relation, which depend on the momentum transfer and
            the k-mesh shift.
        '''
        key = np.asarray(ao_loc).tobytes()
        if key in self._unpack_index:
            return self._unpack_index[key]
        dims = np.diff(ao_loc)
        compact_loc = self.get_pair_loc(ao_loc, compact=True)
        direct_loc = self.get_pair_loc(ao_loc)
        size = int(direct_loc[-1])
        columns = np.empty(size, dtype=np.intp)
        reverse = np.zeros(size, dtype=bool)
        cells = np.zeros((size, 3), dtype=np.intp)
        compact_cells = self.get_cells(self.compact_ids)
        for u, p in enumerate(self.compact_ids):
            cols = np.arange(compact_loc[u], compact_loc[u+1])
            columns[direct_loc[p]:direct_loc[p+1]] = cols
            p1 = self.conjugate_ids[p]
            if p1 != p:
                d0, d1 = direct_loc[p1:p1+2]
                i, j = self.pair_ish[p], self.pair_jsh[p]
                columns[d0:d1] = cols.reshape(dims[i], dims[j]).T.ravel()
                reverse[d0:d1] = True
                cells[d0:d1] = compact_cells[u]
        for x in (columns, reverse, cells):
            x.flags.writeable = False
        self._unpack_index[key] = columns, reverse, cells
        return columns, reverse, cells


def _save_precision(group, pairs):
    for name in ('precision', 'extra_precision'):
        if getattr(pairs, name) is not None:
            group[name] = getattr(pairs, name)

def _load_precision(group):
    return tuple(group[name][()] if name in group else None
                 for name in ('precision', 'extra_precision'))

def _integer_vector(values):
    '''Copy three integer lattice coordinates into a `numpy.intp` array.

    Args:
        values : sequence of three int
            Coordinates whose positive and negative values fit in `numpy.intp`.
        name : str
            Argument name used in validation errors.

    Returns:
        1D np.ndarray
            Contiguous `numpy.intp` array of shape `(3,)`.
    '''
    values = np.asarray(values)
    return np.array(values, dtype=np.intp, copy=True)


def _pair_mol(cell):
    '''Build two copies of the molecular basis for shell-pair overlap integrals.

    Args:
        cell : pyscf.pbc.gto.Cell
            Primitive-cell geometry and basis.

    Returns:
        pyscf.gto.Mole
            Two copies of the cell's molecular basis.
    '''
    return gto.conc_mol(cell.to_mol(), cell.to_mol())


def get_qaux_max(auxcell, omega=0.):
    '''Calculate the largest isolated auxiliary-shell Coulomb norm.

    Args:
        auxcell : pyscf.pbc.gto.Cell
            Primitive-cell auxiliary basis.
        omega : float
            Range-separation parameter in inverse Bohr, following PySCF's
            convention: zero for bare Coulomb, positive for LR, and negative
            for SR. Defaults to zero.

    Returns:
        float
            Largest square root of a shell self-interaction block Frobenius
            norm. Returns zero for an empty basis. Use
            ``1/max(1, get_qaux_max(auxcell))`` as an AO-pair precision factor.

    Note:
        Identical shell bases share one integral evaluation. The bare-Coulomb
        default gives an auxiliary scale independent of range separation for
        an AO-pair list shared by the SR and LR calculations.
    '''
    mol = auxcell.to_mol()
    norms = {}
    with mol.with_range_coulomb(omega):
        for ksh in range(mol.nbas):
            coeff = mol._libcint_ctr_coeff(ksh)
            key = (mol.bas_angular(ksh), tuple(mol.bas_exp(ksh)),
                   coeff.shape, tuple(coeff.ravel()))
            if key not in norms:
                block = mol.intor_by_shell('int2c2e', (ksh, ksh))
                norms[key] = np.linalg.norm(block)**.5
    return max(norms.values(), default=0.)


def _bisect(fcheck, lo, hi, tol):
    '''Bisect a bracket and return the endpoint satisfying a cutoff condition.

    Args:
        fcheck : callable
            Increasing Boolean condition, false at ``lo`` and true at ``hi``.
        lo, hi : float
            Lower and upper endpoints of the cutoff bracket.
        tol : float
            Positive tolerance for the bracket width.

    Returns:
        float
            Upper endpoint of the final bracket, whose width is at most ``tol``.
    '''
    while hi-lo > tol:
        mid = (lo+hi) * .5
        if fcheck(mid):
            hi = mid
        else:
            lo = mid
    return hi


def get_shlpr_rcut(cell, precision=None, tol_rcut=0.01, extra_precision=1.):
    '''Estimate shell-pair distance cutoffs from tail-corrected overlap norms.

    Args:
        cell : pyscf.pbc.gto.Cell
            Primitive-cell geometry and basis.
        precision : float or None
            Target tolerance for the estimated overlap lattice tail;
            defaults to ``cell.precision``.
        tol_rcut : float
            Bisection tolerance for the cutoff distance in Bohr.
        extra_precision : float
            Positive multiplier of ``precision``; defaults to one. Values
            below one tighten screening accuracy by retaining more pairs.

    Returns:
        2D np.ndarray
            Symmetric cutoff matrix in Bohr, of shape
        ``(cell.nbas, cell.nbas)``, indexed by primitive-cell shell pairs.

    Note:
        Solve ``(1 + 2*pi*R/(cell.vol*eta)) * S(R) = precision*extra_precision``
        at the outer crossing, where ``R`` is the shell-center separation in
        Bohr, ``S(R)`` is the overlap-block Frobenius norm along the x axis, and
        ``eta = ei*ej/(ei+ej)`` uses the minimum shell exponents ``ei`` and
        ``ej``. The prefactor estimates the three-dimensional Gaussian lattice
        tail. Results are reused for identical shell bases.
    '''
    if precision is None: precision = cell.precision

    mol = _pair_mol(cell)
    exps = np.array([cell.bas_exp(i).min() for i in range(cell.nbas)])
    keys = [(cell.bas_angular(i), tuple(cell.bas_exp(i)),
             tuple(cell.bas_ctr_coeff(i).ravel())) for i in range(cell.nbas)]
    cache = {}
    rcut_shlpr = np.empty((cell.nbas, cell.nbas))
    eps = precision * extra_precision
    for ishl in range(cell.nbas):
        for jshl in range(ishl+1):
            key = (keys[ishl], keys[jshl])
            if key not in cache:
                eta = exps[ishl]*exps[jshl] / (exps[ishl]+exps[jshl])
                tail_factor = 2*np.pi / (cell.vol*eta)
                ia = cell.bas_atom(ishl)
                ja = cell.bas_atom(jshl) + cell.natm
                ip = mol._atm[ia, gto.PTR_COORD]
                jp = mol._atm[ja, gto.PTR_COORD]
                mol._env[ip:ip+3] = 0
                mol._env[jp:jp+3] = 0

                def get_ovlp_metric(R):
                    '''Evaluate the tail-corrected overlap norm at a trial separation.

                    Args:
                        R : float
                            Separation along the x axis in Bohr.

                    Returns:
                        Tail-corrected Frobenius norm of the molecular overlap block.
                    '''
                    mol._env[jp] = R
                    sij = mol.intor_by_shell('int1e_ovlp',
                                             (ishl, jshl+cell.nbas))
                    return (1 + tail_factor*R) * np.linalg.norm(sij)

                hi = max(cell.rcut, 1.)
                while get_ovlp_metric(hi) > eps:
                    hi *= 2
                # Search inward first: unlike s-s overlap, s-p overlap is zero at R=0.
                lo = hi * .8
                while get_ovlp_metric(lo) < eps and lo > tol_rcut:
                    hi, lo = lo, lo * .8
                rcut = _bisect(lambda R: get_ovlp_metric(R) <= eps,
                               lo, hi, tol_rcut)
                cache[key] = cache[key[::-1]] = rcut
            rcut_shlpr[ishl,jshl] = rcut_shlpr[jshl,ishl] = cache[key]
    return rcut_shlpr


def get_lattice_shlpr(cell, rcut_shlpr=None, precision=None, extra_precision=1.):
    '''Retain symmetry-unique isolated shell pairs within their distance cutoffs.

    Args:
        cell : pyscf.pbc.gto.Cell
            Primitive-cell geometry, lattice, and basis.
        rcut_shlpr : array_like or None
            Symmetric shell-pair cutoff matrix in Bohr, of shape
            ``(cell.nbas, cell.nbas)``. Estimated by ``get_shlpr_rcut`` if omitted.
        precision : float or None
            Requested overlap-tail tolerance; defaults to ``cell.precision``.
            Recorded in the returned data before applying ``extra_precision``.
        extra_precision : float
            Positive multiplier passed to ``get_shlpr_rcut`` when estimating
            cutoffs; defaults to one. Supplied cutoffs are used directly.

    Returns:
        LatticeShellPairs
            Symmetry-unique isolated shell pairs within their distance cutoffs,
            independent of the k-mesh.

    Note:
        The cutoff applies to the physical shell-center separation between
        reference shell ``ish`` and shell ``jsh`` translated by ``R.a``, where
        ``R`` contains integer lattice coordinates and the rows of ``a`` are
        primitive lattice vectors. All pairs inside the cutoff are retained;
        no integrals are evaluated when ``rcut_shlpr`` is supplied.
    '''
    if precision is None: precision = cell.precision
    if rcut_shlpr is None:
        rcut_shlpr = get_shlpr_rcut(cell, precision, extra_precision=extra_precision)
    else:
        # Supplied cutoffs are not derived from extra_precision
        extra_precision = None
    rcut_shlpr = np.asarray(rcut_shlpr, dtype=float)
    if cell.nbas == 0:
        return LatticeShellPairs(0, [], precision, extra_precision)

    coords = cell.atom_coords()
    a = cell.lattice_vectors()
    span = np.linalg.norm(coords[:,None,:]-coords, axis=2).max()
    nimgs = cell.get_bounding_sphere(rcut_shlpr.max()+span)
    translations = lib.cartesian_prod([np.arange(-n,n+1) for n in nimgs])
    translations = translations[[tuple(R) >= (0, 0, 0) for R in translations]]
    Ls = translations.dot(a)
    shlpr_data = []
    for ishl in range(cell.nbas):
        for jshl in range(cell.nbas):
            ia, ja = cell.bas_atom(ishl), cell.bas_atom(jshl)
            dr = coords[ja] - coords[ia] + Ls
            dist = np.linalg.norm(dr, axis=1)
            keep = dist <= rcut_shlpr[ishl,jshl]
            if ishl > jshl:
                keep &= np.any(translations != 0, axis=1)
            for R in translations[keep]:
                shlpr_data.append((ishl, jshl, R))
    return LatticeShellPairs(cell.nbas, shlpr_data, precision, extra_precision)


def get_supercell_shlpr(lattice_pairs, kmesh):
    '''Fold screened physical shell pairs into a specified BvK supercell.

    Args:
        lattice_pairs : LatticeShellPairs
            Reusable output of `get_lattice_shlpr`.
        kmesh : sequence of three positive int
            Uniform k-mesh dimensions defining the BvK supercell.

    Returns:
        SupercellShellPairs
            Folded shell pairs and all contributing physical images.

    Note:
        The folded cell coordinate is `m = R % kmesh`, where `R` is an
        integer physical lattice translation. All screened images of each
        folded pair are retained without further integral evaluations.
    '''
    return SupercellShellPairs(lattice_pairs, kmesh)


def is_shifted_kmesh(cell, kmesh, kshift):
    '''Check whether an electronic k-mesh shift changes the sampled k-points.

    Args:
        cell : pyscf.pbc.gto.Cell
            Primitive-cell reciprocal lattice.
        kmesh : sequence of three int
            Uniform electronic k-mesh dimensions.
        kshift : array_like
            Cartesian electronic k-mesh shift of shape ``(3,)`` in inverse Bohr.

    Returns:
        bool
            Whether the shift differs from an unshifted k-mesh vector.
            Adding a vector of the unshifted k-mesh only permutes k-points.

    Note:
        An unshifted k-mesh satisfies
        ``cell.get_scaled_kpts(kshift) * kmesh == integer``. This also covers
        a reordered unshifted k-point list when its first k-point is used
        as ``kshift``.
    '''
    kshift = np.asarray(kshift, dtype=float)
    scaled = cell.get_scaled_kpts(kshift) * kmesh
    return not np.allclose(scaled, np.rint(scaled), atol=1e-9, rtol=0)


def _unique_shells(mol):
    '''Collect distinct radial shell bases and map the original shells to them.

    Args:
        mol : pyscf.gto.Mole
            Molecular geometry and basis, possibly a periodic cell.

    Returns:
        unique : pyscf.gto.Mole
            Shallow molecular copy with one representative of each shell type.
        shell_map : 1D np.ndarray
            Integer type IDs for the original shells. Types distinguish angular
            momentum, primitive exponents, and all contraction coefficients.
    '''
    types = {}
    representatives = []
    shell_map = np.empty(mol.nbas, dtype=np.int32)
    for ish in range(mol.nbas):
        coeff = mol._libcint_ctr_coeff(ish)
        key = (mol.bas_angular(ish), tuple(mol.bas_exp(ish)),
               coeff.shape, tuple(coeff.ravel()))
        if key not in types:
            types[key] = len(representatives)
            representatives.append(ish)
        shell_map[ish] = types[key]
    unique = mol.to_mol() if hasattr(mol, 'to_mol') else mol.copy(deep=False)
    unique._bas = np.asarray(mol._bas[representatives], order='C')
    return unique, shell_map


def estimate_sr_rcut(mol, auxmol, ish, jsh, d, omega, precision, tol_rcut):
    '''Estimate auxiliary distance cutoffs using the RSDF multipole estimator.

    Args:
        mol : pyscf.gto.Mole
            Representative AO shell types.
        auxmol : pyscf.gto.Mole
            Representative auxiliary shell types.
        ish, jsh : int
            AO shell indices in ``mol``.
        d : float
            AO shell-center separation in Bohr.
        omega : float
            Positive range-separation parameter in inverse Bohr.
        precision : float
            Target tolerance in the estimated SR lattice tail.
        tol_rcut : float
            Cutoff search tolerance in Bohr.

    Returns:
        1D np.ndarray
            Cutoffs in Bohr, one for each shell in ``auxmol``. Distances are
            measured from the Gaussian product center formed with the most
            diffuse primitive exponent of each AO shell.

    Note:
        Reuse the ME estimator and the ``eta_correct`` and ``R_correct`` tail
        corrections of ``rsdf_helper``. Its positive multipole terms decay
        radially; the search retains a near-field floor of 5 Bohr.
    '''
    return rsdf_helper._get_3c2e_Rcuts_for_d(
        mol, auxmol, ish, jsh, d, omega, precision, 'ME', 0.,
        Rprec=tol_rcut, eta_correct=True, R_correct=True)


def get_sr_rcut(cell, auxcell, pairs, omega, precision=None, dstep=1.,
                tol_rcut=.1, extra_precision=.1):
    '''Tabulate auxiliary cutoffs at the lower edges of AO-separation bins.

    Args:
        cell : pyscf.pbc.gto.Cell
            Primitive-cell geometry and AO basis.
        auxcell : pyscf.pbc.gto.Cell
            Primitive-cell auxiliary basis.
        pairs : SupercellShellPairs
            Retained isolated AO pairs and their BvK folding.
        omega : float
            Positive range-separation parameter in inverse Bohr.
        precision : float or None
            Estimated SR lattice-tail tolerance; defaults to ``cell.precision``.
        dstep : float
            Width of AO-separation bins in Bohr; defaults to 1 Bohr.
        tol_rcut : float
            Cutoff search tolerance in Bohr.
        extra_precision : float
            Positive multiplier of ``precision`` passed to
            ``estimate_sr_rcut``. Defaults to ``0.1`` as an empirical safety factor.

    Returns:
        rcut : 2D np.ndarray
            Cutoffs in Bohr, of shape ``(nbin, naux_type)``, where ``nbin``
            is the total number of separation bins and ``naux_type`` is the
            number of unique auxiliary shell types. Rows contain consecutive
            separation bins for each unordered AO shell-type pair.
        dloc : 1D np.ndarray
            Offsets of length ``ntype*(ntype+1)//2 + 1`` into ``rcut``.
            Here ``ntype`` is the number of unique AO shell types. Shell-type
            pair ``a >= b`` has ID ``pair_id = a*(a+1)//2+b``. Its bin
            ``ibin = floor(d/dstep)`` is at row ``dloc[pair_id]+ibin``, where
            ``d`` is the AO shell-center separation in Bohr.
        shell_map, aux_map : 1D np.ndarray
            Type IDs for the primitive AO and auxiliary shells, respectively.

    Note:
        A separation ``d`` uses the cutoff at ``floor(d/dstep)*dstep``.
        The lower-edge bins and molecular tail models are screening estimates,
        rather than rigorous error bounds. Only bins needed by the retained
        isolated AO pairs are constructed; no additional AO-pair test is made.
    '''
    if precision is None: precision = cell.precision
    mol, shell_map = _unique_shells(cell)
    auxmol, aux_map = _unique_shells(auxcell)
    precision *= extra_precision
    ntype = mol.nbas
    nbins = np.zeros(ntype*(ntype+1)//2, dtype=np.intp)
    coords = cell.atom_coords()[cell._bas[:,gto.ATOM_OF]]
    a = cell.lattice_vectors()
    for _, _, ish, R, jsh in pairs.iter_images():
        i, j = sorted((int(shell_map[ish]), int(shell_map[jsh])), reverse=True)
        ij = i*(i+1)//2+j
        d = np.linalg.norm(coords[jsh]+R.dot(a)-coords[ish])
        nbins[ij] = max(nbins[ij], int(d/dstep)+1)
    dloc = np.append(0, np.cumsum(nbins, dtype=np.intp))
    rcut = np.empty((int(dloc[-1]), auxmol.nbas))
    for i in range(ntype):
        for j in range(i+1):
            ij = i*(i+1)//2+j
            for ibin in range(nbins[ij]):
                rcut[dloc[ij]+ibin] = estimate_sr_rcut(
                    mol, auxmol, i, j, ibin*dstep, omega, precision, tol_rcut)
    return rcut, dloc, shell_map, aux_map


def get_sr_j3c(cell, auxcell, pairs, omega, kshift=None, precision=None,
               shlpr_slice=None, compact=False, q0_only=False,
               rcut_data=None, dstep=1., tol_rcut=.1, extra_precision=.1):
    '''Calculate screened SR three-center integrals in sparse supercell storage.

    Args:
        cell : pyscf.pbc.gto.Cell
            Three-dimensional primitive cell and AO basis.
        auxcell : pyscf.pbc.gto.Cell
            Auxiliary basis on the same lattice, with the same Cartesian or
            spherical representation as ``cell``.
        pairs : SupercellShellPairs
            Retained isolated AO pairs and their BvK folding, shared with the
            LR calculation. No further AO-pair screening is performed.
        omega : float
            Positive parameter defining ``erfc(omega*r)/r``, in inverse Bohr.
        kshift : array_like or None
            Cartesian electronic k-mesh shift of shape ``(3,)`` in inverse
            Bohr; defaults to zero.
        precision : float or None
            Estimated SR lattice-tail tolerance; defaults to ``cell.precision``.
        shlpr_slice : tuple of two int or None
            Half-open shell-pair interval ``(p0, p1)``; defaults to all.
            The interval indexes ``pairs.compact_ids`` when ``compact=True``
            and ``pairs.pair_map.indices`` otherwise.
        compact : bool
            Whether to return only shell-pair representatives; defaults to
            ``False``. Every retained AO shell-pair block is rectangular,
            including diagonal shell-pair blocks.
        q0_only : bool
            Whether to sum auxiliary images directly into momentum transfer
            ``q = 0``, returning one auxiliary block instead of all auxiliary
            cells. Defaults to ``False``.
        rcut_data : tuple or None
            Precomputed ``(rcut, dloc, shell_map, aux_map)`` from
            ``get_sr_rcut``; defaults to computing the tables here. Reuse
            the same tables across shell-pair batches. They must match the
            cells, retained physical images, ``omega``, and ``dstep``;
            the cutoff-estimation arguments do not rebuild supplied tables.

    Args with recommended default:
        dstep : float
            AO-separation bin width in Bohr; defaults to 1 Bohr.
        tol_rcut : float
            Cutoff search tolerance in Bohr; defaults to 0.1 Bohr.
        extra_precision : float
            Positive multiplier of ``precision`` applied once inside
            ``get_sr_rcut``. Defaults to ``0.1`` as an empirical safety factor;
            the input AO shell-pair list is used unchanged.

    Returns:
        j3c : 3D np.ndarray
            SR integrals of shape ``(Nk, naux, npair)``, with the same
            AO-pair ordering as ``get_lr_j3c``. Here ``Nk = prod(pairs.kmesh)``,
            ``naux`` is the number of primitive auxiliary AOs, and ``npair``
            is the number of selected AO entries. The first axis labels auxiliary
            cells ``t`` with ``0 <= t < kmesh``, flattened in C order.
            With ``q0_only=True``, the shape is ``(1, naux, npair)`` and
            the first axis contains the unnormalized sum over all auxiliary
            cells, equal to the zero component of their forward FFT.
            The output is float64 for an unshifted electronic k-mesh and
            complex128 otherwise.
        pair_loc : 1D np.ndarray
            Batch-local shell-pair offsets in the final axis, starting at
            zero, with the AO on the second shell varying fastest. Block
            order follows ``pairs.get_pair_ids(compact, shlpr_slice)``.

    Note:
        For each isolated AO shell pair ``(ish, R, jsh)``, the first shell is in
        the reference cell and the second is translated by ``R.a``, where
        ``R`` is an integer vector and the rows of ``a`` are primitive lattice
        vectors. An auxiliary shell translated by the integer vector ``L``
        contributes to cells ``m = R % kmesh`` and ``t = L % kmesh``, with
        twist phase ``exp(+i*kshift.((R-m).a))``. Auxiliary images carry no
        twist phase.
        Each physical reversal pair needed by the slice is evaluated once;
        its reversal uses AO transposition and auxiliary translation ``L-R``.
        No background correction or fitting metric is included.
    '''
    if kshift is None: kshift = np.zeros(3)
    kshift = np.asarray(kshift, dtype=float)
    shifted = is_shifted_kmesh(cell, pairs.kmesh, kshift)
    log = lib.logger.new_logger(cell, cell.verbose-1)
    cput0 = (lib.logger.process_clock(), lib.logger.perf_counter())
    pair_ids = pairs.get_pair_ids(compact, shlpr_slice)
    pair_loc = pairs.get_pair_loc(cell.ao_loc_nr(), compact, shlpr_slice)
    nk = 1 if q0_only else int(np.prod(pairs.kmesh))
    shape = (nk, auxcell.nao_nr(), int(pair_loc[-1]))
    j3c = np.zeros(shape, dtype=np.complex128 if shifted else np.float64)
    if j3c.size == 0:
        return j3c, pair_loc
    if rcut_data is None:
        rcut_data = get_sr_rcut(cell, auxcell, pairs, omega, precision,
                                dstep, tol_rcut, extra_precision)
    rcut, dloc, shell_map, aux_map = rcut_data

    a = np.asarray(cell.lattice_vectors(), order='C')
    b = np.asarray(np.linalg.inv(a), order='C')
    coords = cell.atom_coords()[cell._bas[:,gto.ATOM_OF]]
    groups = {}
    for p, p1, ish, R, jsh in pairs.iter_images(pair_ids):
        m = R % pairs.kmesh
        phase1 = 1.
        if p1 >= 0:
            m1 = -R % pairs.kmesh
            phase1 = np.exp(1j*kshift.dot((-R-m1).dot(a)))
        phase = np.exp(1j*kshift.dot((R-m).dot(a)))
        i, j = sorted((int(shell_map[ish]), int(shell_map[jsh])), reverse=True)
        d = np.linalg.norm(coords[jsh]+R.dot(a)-coords[ish])
        row = dloc[i*(i+1)//2+j] + int(d/dstep)
        owner = p if p1 < 0 else min(p, p1)
        groups.setdefault(owner, []).append((ish, cell.nbas+jsh, R, p, p1,
                                             phase, phase1, row))
    task_loc = np.append(0, np.cumsum([len(g) for g in groups.values()], dtype=np.intp))
    tasks = [t for group in groups.values() for t in group]
    shls = np.asarray([t[:2] for t in tasks], dtype=np.int32)
    translations = np.asarray([t[2] for t in tasks], dtype=np.intp)
    pair_ids = np.asarray([t[3:5] for t in tasks], dtype=np.intp)
    phases = np.asarray([t[5:7] for t in tasks], dtype=np.complex128)
    rows = np.asarray([t[7] for t in tasks], dtype=np.intp)
    exps = np.array([cell.bas_exp(i).min() for i in range(cell.nbas)])
    mol = gto.conc_mol(gto.conc_mol(cell.to_mol(), cell.to_mol()), auxcell.to_mol())
    mol._env[gto.PTR_RANGE_OMEGA] = -omega
    mol._env[gto.PTR_EXPCUTOFF] = -np.log(cell.precision*1e-4)
    ao_loc = mol.ao_loc_nr()
    intor = cell._add_suffix('int3c2e')
    libpbc = rsdf_helper.libpbc
    cintopt = _vhf.make_cintopt(mol._atm, mol._bas, mol._env, intor)
    libpbc.CINTdel_pairdata_optimizer(cintopt)
    phase_ptr = lib.c_null_ptr()
    if np.iscomplexobj(j3c):
        if not shifted: phases[:] = 1.
        phase_ptr = phases.ctypes.data_as(ctypes.c_void_p)
    # A one-cell auxiliary folding accumulates q = 0 without an Nk-sized buffer.
    aux_kmesh = np.ones(3, dtype=np.intp) if q0_only else pairs.kmesh
    cput0 = log.timer_debug1('sr_j3c - prep', *cput0)
    error = libpbc.PBCsrsdf_sr3c_drv(
        getattr(libpbc, intor), j3c.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_size_t(j3c.shape[2]), ctypes.c_int(j3c.shape[1]),
        pair_loc.ctypes.data_as(ctypes.c_void_p),
        task_loc.ctypes.data_as(ctypes.c_void_p),
        pair_ids.ctypes.data_as(ctypes.c_void_p),
        shls.ctypes.data_as(ctypes.c_void_p),
        translations.ctypes.data_as(ctypes.c_void_p), phase_ptr,
        rows.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(len(groups)),
        aux_kmesh.ctypes.data_as(ctypes.c_void_p),
        a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p),
        exps.ctypes.data_as(ctypes.c_void_p),
        rcut.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(rcut.shape[1]),
        aux_map.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(cell.nbas*2), ctypes.c_int(auxcell.nbas),
        ao_loc.ctypes.data_as(ctypes.c_void_p), cintopt,
        mol._atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.natm),
        mol._bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.nbas),
        mol._env.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(len(mol._env)))
    if error:
        raise MemoryError('Could not allocate sparse SR scratch space')
    log.timer_debug1('sr_j3c - ints', *cput0)
    return j3c, pair_loc


# Default maximum plane waves per LR contraction block.
G_BLOCKSIZE = 256


def get_qpts(cell, kmesh):
    '''Momentum transfers (Nk, 3) of the unshifted k-mesh. Reshaping the
    first axis to kmesh gives the order of ``numpy.fft.fftn``.'''
    return cell.make_kpts(kmesh, wrap_around=True)


def omega_to_mesh(cell, omega):
    '''Plane-wave mesh converging the LR Coulomb kernel erf(omega r)/r to
    cell.precision.'''
    return cell.cutoff_to_mesh(estimate_ke_cutoff_for_omega(cell, omega))


def gen_ft_kernel(cell, pairs, kshift=None, pair_ids=None):
    '''Generate a compiled sparse FT kernel for folded AO products.

    Args:
        cell : pyscf.pbc.gto.Cell
            Primitive-cell geometry and AO basis.
        pairs : SupercellShellPairs
            Retained folded shell pairs and their contributing physical images.
        kshift : array_like or None
            Cartesian electronic k-mesh shift of shape ``(3,)`` in inverse Bohr.
            Defaults to zero.
        pair_ids : 1D integer array or None
            Distinct directed shell-pair IDs in the desired output order;
            defaults to all directed shell pairs. Pass a selection from
            ``pairs.get_pair_ids`` to evaluate only those shell pairs.

    Returns:
        callable
            ``kernel(Gv, q=None, out=None)`` returns complex AO-product FTs of
            shape ``(len(Gv), npair)``, where ``npair`` counts the AO entries
            in the selected full rectangular shell-pair blocks. ``Gv`` contains
            primitive reciprocal vectors and ``q`` is a Cartesian momentum
            transfer, both in inverse Bohr. ``out`` is an optional complex128
            output buffer.

    Note:
        One C call evaluates the selected physical images once per reversal pair.
        Folded pairs and their reversal partners are grouped together for
        independent writes by OpenMP workers. Shifted electronic k-meshes
        supply precomputed image phases to the same driver.
    '''
    if pair_ids is None: pair_ids = pairs.get_pair_ids()
    images = list(pairs.iter_images(pair_ids))
    sizes = np.diff(pairs.get_pair_loc(cell.ao_loc_nr()))[pair_ids]
    pair_loc = np.append(0, np.cumsum(sizes, dtype=np.intp))
    if kshift is None: kshift = np.zeros(3)
    kshift = np.asarray(kshift, dtype=float)
    shifted = is_shifted_kmesh(cell, pairs.kmesh, kshift)
    a = cell.lattice_vectors()
    mol = gto.conc_mol(cell.to_mol(), cell.to_mol())
    mol._env[gto.PTR_EXPCUTOFF] = -np.log(cell.precision*1e-4)
    ao_loc = mol.ao_loc_nr()
    groups = {}
    for p, p1, ish, R, jsh in images:
        m = R % pairs.kmesh
        phase1 = 1.
        if p1 >= 0:
            m1 = -R % pairs.kmesh
            phase1 = np.exp(1j*kshift.dot((-R-m1).dot(a)))
        phase = np.exp(1j*kshift.dot((R-m).dot(a)))
        owner = p if p1 < 0 else min(p, p1)
        groups.setdefault(owner, []).append(
            (ish, cell.nbas+jsh, R.dot(a), p, p1, phase, phase1))
    task_loc = np.append(0, np.cumsum([len(g) for g in groups.values()], dtype=np.intp))
    tasks = [t for group in groups.values() for t in group]
    shls = np.asarray([t[:2] for t in tasks], dtype=np.int32).reshape(-1, 2)
    Ls = np.asarray([t[2] for t in tasks], dtype=float).reshape(-1, 3)
    pair_ids = np.asarray([t[3:5] for t in tasks], dtype=np.intp).reshape(-1, 2)
    phases = np.asarray([t[5:] for t in tasks], dtype=np.complex128).reshape(-1, 2)
    if not shifted: phases = None
    ngroups = len(groups)
    libpbc = ft_ao.libpbc
    intor = getattr(libpbc, cell._add_suffix('GTO_ft_ovlp'))
    eval_gz = libpbc.GTO_Gv_general
    drv = libpbc.PBCsrsdf_ft_drv

    def kernel(Gv, q=None, out=None):
        '''Evaluate retained AO-product FTs with the compiled sparse driver.

        Args:
            Gv : 2D np.ndarray
                Primitive reciprocal vectors of shape ``(nG, 3)`` in inverse Bohr.
            q : array_like or None
                Cartesian momentum transfer of shape ``(3,)``; defaults to zero.
            out : np.ndarray or None
                Optional complex128 buffer with at least ``nG * npair`` elements,
                where ``npair = pair_loc[-1]``.

        Returns:
            2D np.ndarray
                Complex FTs at ``Gv + q``, of shape ``(nG, npair)``, in the packed
                selected shell-pair ordering, with the second AO varying fastest.
        '''
        Gv = np.asarray(Gv, dtype=float)
        if q is None: q = np.zeros(3)
        q = np.asarray(q, dtype=float)
        shape = (len(Gv), int(pair_loc[-1]))
        if out is None:
            out = np.zeros(shape, dtype=np.complex128)
        else:
            out = np.ndarray(shape, dtype=np.complex128, buffer=out)
            out[:] = 0
        if ngroups == 0 or len(Gv) == 0:
            return out
        kGv = np.asarray((Gv+q).T, order='C')
        phase_ptr = lib.c_null_ptr()
        if phases is not None:
            phase_ptr = phases.ctypes.data_as(ctypes.c_void_p)
        error = drv(intor, eval_gz,
                    out.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(shape[1]),
                    pair_loc.ctypes.data_as(ctypes.c_void_p),
                    task_loc.ctypes.data_as(ctypes.c_void_p),
                    pair_ids.ctypes.data_as(ctypes.c_void_p),
                    shls.ctypes.data_as(ctypes.c_void_p),
                    Ls.ctypes.data_as(ctypes.c_void_p), phase_ptr,
                    ctypes.c_int(ngroups), ao_loc.ctypes.data_as(ctypes.c_void_p),
                    kGv.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(len(Gv)),
                    mol._atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.natm),
                    mol._bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.nbas),
                    mol._env.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(len(mol._env)))
        if error:
            raise MemoryError('Could not allocate sparse FT scratch space')
        return out

    return kernel


def get_lr_j3c(cell, auxcell, pairs, omega, mesh=None, kshift=None,
               shlpr_slice=None, compact=False, q0_only=False,
               out=None, Gaux=None, blksize=G_BLOCKSIZE):
    '''Calculate screened LR three-center integrals with a dense auxiliary index.

    Args:
        cell : pyscf.pbc.gto.Cell
            Three-dimensional primitive cell and AO basis.
        auxcell : pyscf.pbc.gto.Cell
            Auxiliary basis on the same primitive lattice.
        pairs : SupercellShellPairs
            Screened directed shell pairs, defining both the BvK k-mesh and
            the isolated AO products retained in the lattice sum.
        omega : float
            Positive range-separation parameter in inverse Bohr. The default
            potential is ``erf(omega*r)/r`` with its zero reciprocal mode omitted,
            as in the explicit RSDF LR contribution.
        mesh : sequence of three int or None
            Primitive-cell plane-wave mesh. Estimated with the RSDF helper
            and ``cell.precision`` if omitted.
        kshift : array_like or None
            Cartesian shift of the electronic k-mesh, of shape ``(3,)`` in
            inverse Bohr. Defaults to zero.
        shlpr_slice : tuple of two int or None
            Half-open shell-pair interval ``(p0, p1)``; defaults to all.
            The interval indexes ``pairs.compact_ids`` when ``compact=True``
            and ``pairs.pair_map.indices`` otherwise.
        compact : bool
            Whether to return only shell-pair representatives; defaults to
            ``False``. Every retained AO shell-pair block is rectangular,
            including diagonal shell-pair blocks.
        q0_only : bool
            Whether to evaluate only momentum transfer ``q = 0``; defaults
            to ``False``.
        out : 3D np.ndarray or None
            Optional writable C-contiguous output array of the returned
            shape. LR integrals are added to its existing contents. Accepts
            float64 for q-zero-only evaluation on an unshifted electronic
            k-mesh; otherwise requires complex128. Defaults to a new zero-initialized array.
        Gaux : 3D array or None
            Optional precomputed auxiliary Fourier integrals of shape
            ``(nq, nG, naux)``, without conjugation, Coulomb kernel, or
            reciprocal integration weights. Here ``nq = prod(pairs.kmesh)``,
            ``nG = prod(mesh)``, and ``naux = auxcell.nao_nr()``. The first
            axis follows ``get_qpts(cell, pairs.kmesh)`` and the second follows
            ``cell.get_Gv_weights(mesh)[0]``. With ``q0_only=True``, accepts
            either a full-q array or just its first row. Defaults to computing
            auxiliary Fourier integrals in each shell-pair batch.

    Args with recommended default:
        blksize : int
            Maximum number of plane waves evaluated together; defaults to 256.

    Returns:
        j3c : 3D np.ndarray
            LR integrals of shape ``(Nk, naux, npair)``, where ``Nk`` is
            the number of BvK cells, ``naux`` is the number of primitive-cell
            auxiliary AOs, and ``npair`` is the number of selected AO entries.
            With ``q0_only=True``, the shape is ``(1, naux, npair)``.
            The first index labels momentum transfers returned by
            ``get_qpts(cell, pairs.kmesh)``.
            The AO pair has its first AO in the reference cell and its second
            in cell ``m``, where ``(p, ish, m, jsh)`` is returned by
            ``pairs.iter_pairs(compact, shlpr_slice)``.
            A new output array has dtype complex128.
            When ``out`` is supplied, return that array with its existing
            contents plus the LR integrals.
        pair_loc : 1D np.ndarray
            Batch-local offsets locating the selected shell-pair blocks in
            the final axis of ``j3c``, starting at zero, as returned by
            ``pairs.get_pair_loc(cell.ao_loc_nr(), compact, shlpr_slice)``.

    Note:
        Reciprocal integration weights include ``1/cell.vol``.
        No SR background correction or fitting metric is included.

        For a shifted electronic k-mesh, q-conjugate reconstruction can need
        reversal partners outside the selected shell-pair slice. These are
        evaluated in a batch-local directed buffer and omitted from the
        returned array. The buffer contains only the selected shell pairs
        and their reversal partners. A fused C kernel selects columns and
        accumulates both q-points without temporary conjugate matrices.

        Let ``H(q)`` denote the three-center integrals in the auxiliary
        momentum-transfer representation. For an unshifted electronic
        k-mesh, ``H(-q) = H(q).conj()``. For a shifted electronic k-mesh,
        recover the AO block ``(mu, m, nu)`` at ``-q``
        from ``(nu, m1, mu)`` at ``q``,
        with conjugation, AO transposition, and phase
        ``exp(+i*q.r_m - i*kshift.(r_m+r_m1))``. Here
        ``m1 = -m % pairs.kmesh``, ``r_m = m.a``, and the rows of ``a`` are
        primitive lattice vectors.
    '''
    blksize = operator.index(blksize)

    logger = lib.logger
    log = logger.new_logger(cell, cell.verbose-1)
    cput0 = (logger.process_clock(), logger.perf_counter())

    pair_ids = pairs.get_pair_ids(compact, shlpr_slice)
    pair_loc = pairs.get_pair_loc(cell.ao_loc_nr(), compact, shlpr_slice)
    if kshift is None: kshift = np.zeros(3)
    kshift = np.asarray(kshift, dtype=float)
    shifted = is_shifted_kmesh(cell, pairs.kmesh, kshift)
    # Close only this batch under reversal for shifted q-conjugate recovery.
    work_ids = pair_ids
    if shifted and not q0_only:
        work_ids = np.union1d(pair_ids, pairs.conjugate_ids[pair_ids])
    work_loc = np.append(0, np.cumsum(
        np.diff(pairs.get_pair_loc(cell.ao_loc_nr()))[work_ids], dtype=np.intp))
    ft_kernel = gen_ft_kernel(cell, pairs, kshift, work_ids)
    qpts = np.zeros((1, 3)) if q0_only else get_qpts(cell, pairs.kmesh)
    if mesh is None:
        mesh = omega_to_mesh(cell, omega)
    mesh = np.asarray(mesh)
    Gv, _, kws = cell.get_Gv_weights(mesh)
    naux = auxcell.nao_nr()
    shape = (len(qpts), naux, int(pair_loc[-1]))
    if out is not None:
        j3c = out
    else:
        j3c = np.zeros(shape, dtype=np.complex128)
    if j3c.size == 0:
        return j3c, pair_loc

    columns = None
    if not np.array_equal(work_ids, pair_ids):
        lookup = {int(p): n for n, p in enumerate(work_ids)}
        columns = np.concatenate([np.arange(work_loc[lookup[int(p)]],
                                            work_loc[lookup[int(p)]+1])
                                  for p in pair_ids])

    qconj = np.arange(len(qpts))
    if not q0_only:
        qidx = np.indices(pairs.kmesh).reshape(3, -1)
        qconj = np.ravel_multi_index(-qidx % pairs.kmesh[:,None], pairs.kmesh)
        if shifted:
            dims = np.diff(cell.ao_loc_nr())
            a = cell.lattice_vectors()
            lookup = {int(p): n for n, p in enumerate(work_ids)}
            reverse_idx = np.empty(int(work_loc[-1]), dtype=np.intp)
            pair_coords = np.empty((len(work_ids), 3))
            wrap_phase = np.empty(len(work_ids), dtype=np.complex128)
            for p, global_id in enumerate(work_ids):
                i = pairs.pair_ish[global_id]
                j = pairs.pair_jsh[global_id]
                m = pairs.get_cells([global_id])[0]
                m1 = -m % pairs.kmesh
                p1 = lookup[int(pairs.conjugate_ids[global_id])]
                indices = np.arange(work_loc[p1], work_loc[p1+1])
                reverse_idx[work_loc[p]:work_loc[p+1]] = indices.reshape(dims[j], dims[i]).T.ravel()
                pair_coords[p] = m.dot(a)
                wrap_phase[p] = np.exp(-1j*kshift.dot((m+m1).dot(a)))
            pair_sizes = np.diff(work_loc)

    scatter = ft_ao.libpbc.PBCsrsdf_ft_scatter
    columns_ptr = lib.c_null_ptr()
    if columns is not None:
        columns_ptr = columns.ctypes.data_as(ctypes.c_void_p)
    reverse_ptr = lib.c_null_ptr()
    if shifted and not q0_only:
        reverse_ptr = reverse_idx.ctypes.data_as(ctypes.c_void_p)
    cput0 = log.timer_debug1('lr_j3c - prep', *cput0)

    tspans = np.zeros((4,2))
    tnames = ['ft_ao', 'ft_kn', 'G-dot', 'scatter']

    buf = np.empty(min(blksize, len(Gv))*int(work_loc[-1]), dtype=np.complex128)
    block = np.empty((naux, int(work_loc[-1])), dtype=np.complex128)
    for iq, q in enumerate(qpts):
        jq = qconj[iq]
        if iq > jq:
            continue
        block[:] = 0
        wcoulG = tools.get_coulG(cell, q, mesh=mesh, Gv=Gv, omega=omega)*kws
        for p0, p1 in lib.prange(0, len(Gv), blksize):
            tick = np.asarray((logger.process_clock(), logger.perf_counter()))
            if Gaux is None:
                aux_ft = ft_ao.ft_ao(auxcell, Gv[p0:p1], kpt=q).conj()
            else:
                aux_ft = np.asarray(Gaux[iq,p0:p1], dtype=np.complex128).conj()
            aux_ft *= wcoulG[p0:p1,None]
            tock = np.asarray((logger.process_clock(), logger.perf_counter()))
            tspans[0] += tock - tick
            Gpair = ft_kernel(Gv[p0:p1], q, out=buf)
            tick = np.asarray((logger.process_clock(), logger.perf_counter()))
            tspans[1] += tick - tock
            block += aux_ft.T.dot(Gpair)
            tock = np.asarray((logger.process_clock(), logger.perf_counter()))
            tspans[2] += tock - tick

        phase_ptr = lib.c_null_ptr()
        phase = None
        if iq != jq and shifted:
            phase = np.repeat(np.exp(1j*pair_coords.dot(q))*wrap_phase, pair_sizes)
            phase_ptr = phase.ctypes.data_as(ctypes.c_void_p)
        partner_ptr = lib.c_null_ptr()
        if iq != jq:
            partner_ptr = j3c[jq].ctypes.data_as(ctypes.c_void_p)
        real_block = iq == jq and not shifted
        scatter(j3c[iq].ctypes.data_as(ctypes.c_void_p), partner_ptr,
                block.ctypes.data_as(ctypes.c_void_p), columns_ptr, reverse_ptr,
                phase_ptr, ctypes.c_size_t(naux), ctypes.c_size_t(work_loc[-1]),
                ctypes.c_size_t(pair_loc[-1]), ctypes.c_int(j3c.dtype == np.float64),
                ctypes.c_int(int(real_block)))
        tick = np.asarray((logger.process_clock(), logger.perf_counter()))
        tspans[3] += tick - tock

    for tname,tspan in zip(tnames,tspans):
        log.debug1('    CPU time for %s %9.2f sec, wall time %9.2f sec', f'lr_j3c - {tname}', *tspan)

    cput0 = log.timer_debug1('lr_j3c - ints', *cput0)

    if out is None:
        j3c = np.ascontiguousarray(j3c)
    return j3c, pair_loc
