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

'''Sparse range-separated density fitting (SRSDF) in auxiliary
momentum-transfer space.
'''

import os
import operator
import sys
import ctypes
import numpy as np
import scipy.fft
import scipy.linalg

from pyscf import lib
from pyscf.lib import logger
from pyscf.ao2mo.outcore import balance_partition
from pyscf.pbc.df import df, ft_ao, rsdf
from pyscf.pbc.df.df import GDF, _hstack_datasets
from pyscf.pbc.df.fft_ao2mo import _format_kpts
from pyscf.pbc.lib.kpts_helper import gamma_point, is_zero
from pyscf.pbc.tools import k2gamma
from pyscf.pbc.df.ft_ao import libpbc
from pyscf.pbc.df.srsdf_builder import (G_BLOCKSIZE, get_qpts, gen_ft_kernel, get_lr_j3c,
                                        omega_to_mesh, get_sr_rcut, get_sr_j3c, SupercellShellPairs,
                                        get_qaux_max, get_lattice_shlpr, is_shifted_kmesh)


class SRSDF(GDF):
    '''Range-separated Gaussian density fitting with real-space shell-pair
    sparsity.

    The DF factors are stored for every auxiliary momentum transfer ``q`` and
    every screened AO pair ``(mu, nu+m)`` with ``nu`` in cell ``m`` of the
    BvK supercell. Only one member of each AO-pair reversal partner is stored.

    Attributes:
        omega : float
            Range-separation parameter for the 3c integrals. If not given, it
            is estimated in :meth:`build` from a cost model.
        mesh : (3,) array
            Plane-wave mesh for the long-range 3c integrals. If not given, it
            is determined by ``omega`` and ``cell.precision``.
        omega_j2c : float
            Range-separation parameter for the Coulomb metric.
        mesh_j2c : (3,) array
            Plane-wave mesh for the long-range part of the Coulomb metric. If
            not given, it is determined by ``omega_j2c``.
        pairs : :class:`srsdf_builder.SupercellShellPairs`
            Screened AO shell pairs in the BvK supercell. It is generated in
            :meth:`build`, or restored from a saved DF file.
        j2c_eig_always : bool
            Decompose the Coulomb metric by eigendecomposition instead of
            Cholesky decomposition. The eigendecomposition is also used when
            the Cholesky decomposition fails. Eigenvectors with eigenvalues
            below ``linear_dep_threshold`` are dropped.

    The DF factors are accessed by momentum transfer, with :meth:`loop_q` or
    the reader of :meth:`cderi_array`. The GDF interfaces that load one
    k-point pair at a time (``sr_loop``, ``loop``, ``get_eri``, ``ao2mo``) are
    not available.
    '''

    j2c_eig_always = False

    _keys = {'omega', 'omega_j2c', 'mesh_j2c', 'pairs', 'j2c_eig_always', 'dry_run'}

    def __init__(self, cell, kpts=None):
        if cell.dimension < 3:
            raise NotImplementedError('SRSDF for low-dimensional systems is not '
                                      'available. Use cell.dimension=3 with large vacuum.')
        self.omega = None
        self.omega_j2c = 0.4
        self.mesh_j2c = None
        GDF.__init__(self, cell, kpts=kpts)
        self.kpts = np.reshape(self.kpts, (-1,3))
        self.pairs = None
        self._naux = None
        self._pair_ft = None
        # Skip writing DF factors to disk, for timing only.
        self.dry_run = False

    @GDF.auxbasis.setter
    def auxbasis(self, value):
        if self._auxbasis != value:
            self.pairs = None
            self._naux = None
        GDF.auxbasis.fset(self, value)

    @property
    def mesh(self):
        if self._mesh is None and self.omega is not None:
            return omega_to_mesh(self.cell, self.omega)
        return self._mesh
    @mesh.setter
    def mesh(self, value):
        self._mesh = value

    @property
    def mesh_j2c(self):
        if self._mesh_j2c is None:
            auxcell = self.auxcell
            if auxcell is None:
                auxcell = self.make_auxcell()
            return omega_to_mesh(auxcell, self.omega_j2c)
        return self._mesh_j2c
    @mesh_j2c.setter
    def mesh_j2c(self, value):
        self._mesh_j2c = value

    @property
    def kmesh(self):
        '''Dimensions of the BvK supercell'''
        if self.pairs is not None:
            return self.pairs.kmesh
        return get_kmesh(self.cell, self.kpts)

    @property
    def kshift(self):
        '''Shift of the k-mesh, chosen as the first k-point'''
        return self.kpts[0]

    @property
    def shifted(self):
        '''Whether the k-mesh excludes the Gamma point'''
        return is_shifted_kmesh(self.cell, self.kmesh, self.kshift)

    @property
    def qpts(self):
        '''Momentum transfers in the order of ``numpy.fft``'''
        return get_qpts(self.cell, self.kmesh)

    def check_kpts(self, kpts):
        '''Integer mesh coordinates of kpts, which must cover the k-mesh.'''
        return kpts_to_mesh(self.cell.lattice_vectors(), kpts, self.kmesh, self.kshift,
                            complete=True)

    def dump_flags(self, verbose=None):
        GDF.dump_flags(self, verbose)
        log = logger.new_logger(self, verbose)
        if log.verbose < logger.INFO:
            return self
        cell = self.cell
        log.info('cell nbas = %d  nao = %d', cell.nbas, cell.nao_nr())
        if self.auxcell is not None:
            log.info('auxcell nbas = %d  nao = %d', self.auxcell.nbas, self.auxcell.nao_nr())
        log.info('omega = %s', self.omega)
        log.info('mesh = %s', self.mesh)
        log.info('omega_j2c = %s', self.omega_j2c)
        log.info('mesh_j2c = %s', self.mesh_j2c)
        log.info('j2c_eig_always = %s', self.j2c_eig_always)
        log.info('linear_dep_threshold = %s', self.linear_dep_threshold)
        log.info('j_only = %s', self._j_only)
        if self.dry_run:
            log.info('dry_run = True. DF factors are not saved.')
        pairs = self.pairs
        if pairs is not None:
            ao_loc = cell.ao_loc_nr()
            nk = int(np.prod(pairs.kmesh))
            nshlpr = nk * cell.nbas**2
            log.info('directed shell pairs: %d of %d (%.2f%%)',
                     pairs.npair, nshlpr, pairs.npair/max(1, nshlpr)*100)
            naopair = nk * int(ao_loc[-1])**2
            naopair_kept = pairs.get_pair_loc(ao_loc)[-1]
            log.info('directed AO pairs: %d of %d (%.2f%%)',
                     naopair_kept, naopair, naopair_kept/max(1, naopair)*100)
            if self.auxcell is not None:
                naux = self.auxcell.nao_nr()
                ncol = int(pairs.get_pair_loc(ao_loc, compact=True)[-1])
                real_ids, complex_ids = _aux_ids(pairs.kmesh, self.shifted, self._j_only)
                storage = naux*ncol*(8*len(real_ids) + 16*len(complex_ids))/1e6
                log.info('estimated DF-factor storage = %.2f MB', storage)
        return self

    def reset(self, cell=None):
        GDF.reset(self, cell)
        self.pairs = None
        self._naux = None
        self._pair_ft = None
        return self

    def get_pair_ft(self):
        ''':class:`PairFT` of the AO pairs of ``self.pairs``, cached.'''
        if self.pairs is None:
            self._check_built()
        kshift = self.kshift.tobytes()
        cached = self._pair_ft
        if cached is None or cached[0] is not self.pairs or cached[1] != kshift:
            cell = self.cell
            ft = PairFT(self.pairs, cell.ao_loc_nr(), cell.lattice_vectors(),
                        self.kshift, self.shifted)
            self._pair_ft = cached = (self.pairs, kshift, ft)
        return cached[2]

    def build(self, j_only=None, with_j3c=True, kpts_band=None):
        if kpts_band is not None or self.kpts_band is not None:
            raise NotImplementedError('kpts_band is not supported by SRSDF')
        if j_only is not None:
            self._j_only = j_only
        cell = self.cell
        if cell.dimension != 3 or cell.omega != 0:
            raise NotImplementedError('SRSDF requires 3D full-Coulomb integrals')
        self.check_sanity()
        kmesh = get_kmesh(cell, self.kpts)
        kpts_to_mesh(cell.lattice_vectors(), self.kpts, kmesh, self.kpts[0], complete=True)

        self.auxcell = self.make_auxcell()
        if not self._pairs_match(kmesh):
            t1 = (logger.process_clock(), logger.perf_counter())
            self.pairs = self.make_pairs()
            logger.timer_debug1(self, 'shell-pair screening', *t1)
        if self.omega is None:
            t1 = (logger.process_clock(), logger.perf_counter())
            self.omega = estimate_omega(cell, self.auxcell, self.pairs,
                                        mesh=self._mesh, j_only=self._j_only,
                                        shifted=self.shifted)
            logger.timer_debug1(self, 'omega estimation', *t1)
        self.dump_flags()

        if with_j3c and self._cderi_to_save is not None:
            if isinstance(self._cderi_to_save, (str, os.PathLike)):
                cderi = os.fspath(self._cderi_to_save)
            else:
                cderi = self._cderi_to_save.name
            if isinstance(self._cderi, str):
                if self._cderi == cderi and os.path.isfile(cderi):
                    logger.warn(self, 'File %s (specified by ._cderi) is '
                                'overwritten by GDF initialization.', cderi)
                    # On Windows, close the handle before os.remove to avoid
                    # permission error.
                    if sys.platform == 'win32':
                        self._cderi_to_save.close()
                    os.remove(cderi)
                else:
                    logger.warn(self, 'Value of ._cderi is ignored. '
                                'DF integrals will be saved in file %s .', cderi)
            self._cderi = cderi
            t1 = (logger.process_clock(), logger.perf_counter())
            self._make_j3c(cderi)
            logger.timer_debug1(self, 'j3c', *t1)
        return self

    def make_auxcell(self):
        return make_auxcell(self.cell, self.auxbasis, self.exp_to_discard)

    def make_pairs(self):
        '''Screen the AO shell pairs and fold them into the BvK supercell.

        The overlap-tail tolerance is ``cell.precision`` scaled by
        ``1/max(1, Q)``, where ``Q`` is the largest auxiliary Coulomb norm.
        '''
        auxcell = self.auxcell
        if auxcell is None:
            auxcell = self.make_auxcell()
        lattice_pairs = get_lattice_shlpr(
            self.cell, extra_precision=_pair_precision_factor(auxcell))
        return lattice_pairs.fold(get_kmesh(self.cell, self.kpts))

    def _pairs_match(self, kmesh):
        '''Whether self.pairs can be reused for the current settings.'''
        pairs = self.pairs
        if (pairs is None or pairs.nbas != self.cell.nbas or
            not np.array_equal(pairs.kmesh, kmesh)):
            return False
        if pairs.precision is None or pairs.extra_precision is None:
            # Shell pairs not generated by make_pairs are kept as given.
            return True
        return (pairs.precision == self.cell.precision and
                np.isclose(pairs.extra_precision, _pair_precision_factor(self.auxcell),
                           rtol=1e-12, atol=0))

    def _check_built(self):
        if self.auxcell is None or self.pairs is None or self.omega is None:
            self.build(with_j3c=False)

    def _check_cderi(self, j_only=None):
        '''Build the DF factors, or restore the state of the file in _cderi.'''
        if self._cderi is None:
            self.build(j_only=self._j_only if j_only is None else j_only)
        elif self._naux is None:
            self.load_cderi(self._cderi)

    def _make_j3c(self, cderi_file):
        '''Build the DF factors in batches of compact shell pairs.

        Each batch is stored as a 2D dataset whose rows are ordered by
        (momentum transfer, auxiliary AO). Real rows (self-conjugate q of an
        unshifted mesh) and complex rows are stored under ``j3c/real`` and
        ``j3c/complex``. For an unshifted mesh, only one q of each conjugate
        pair is stored. J-only builds store only ``q = 0``.
        '''
        cell, auxcell, pairs = self.cell, self.auxcell, self.pairs
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())
        kmesh = pairs.kmesh
        q0_only = bool(self._j_only)
        qpts = self.qpts[:1] if q0_only else self.qpts

        ao_loc = cell.ao_loc_nr()
        pair_loc = pairs.get_pair_loc(ao_loc, compact=True)
        naux = auxcell.nao_nr()
        real_ids, complex_ids = _aux_ids(kmesh, self.shifted, q0_only)

        cput1 = cput0
        j2c = self.decompose_j2c(self.get_j2c(qpts))
        log.debug('j2c decomposition %s', ''.join(tag[0] for _, tag in j2c))
        cput1 = log.timer_debug1('SRSDF metric', *cput1)
        rcut_data = None
        if pair_loc[-1]:
            rcut_data = get_sr_rcut(cell, auxcell, pairs, self.omega)
            rcut = rcut_data[0]
            if rcut.size:
                log.debug('SR cutoff (Bohr): min %.2f  max %.2f  mean %.2f',
                          rcut.min(), rcut.max(), rcut.mean())
        cput1 = log.timer_debug1('SRSDF SR screening', *cput1)

        available = max(0., self.max_memory-lib.current_memory()[0])*1e6
        cache_bytes = 16 * len(qpts) * int(np.prod(self.mesh)) * naux
        Gaux = None
        if pair_loc[-1] and cache_bytes <= .1*available:
            Gaux = self._get_aux_ft(qpts)
        log.debug1('Gaux is %s (full cache %.1f MB)',
                   'cached' if Gaux is not None else 'evaluated per batch',
                   cache_bytes*1e-6)
        log.timer_debug1('SRSDF Gaux', *cput1)

        ranges = self._pair_ranges(pair_loc, len(qpts), naux)
        metadata = {'kpts': self.kpts,
                    'lattice_vectors': cell.lattice_vectors(),
                    'aosym': 'sparse', 'j_only': q0_only,
                    'naux': naux, 'ao_loc': ao_loc}
        tspans = np.zeros((3, 2))
        def clock():
            return np.asarray((logger.process_clock(), logger.perf_counter()))
        with lib.H5FileWrap(cderi_file, 'a') as feri:
            _write_sparse_metadata(feri, metadata, pairs, self._dataname)
            for ib, (p0, p1, ncol) in enumerate(ranges):
                log.debug1('shell-pair batch %d/%d, shells [%d:%d], AO pairs %d',
                           ib+1, len(ranges), p0, p1, ncol)
                t0 = clock()
                work = self.get_j3c((p0, p1), compact=True, q0_only=q0_only,
                                    rcut_data=rcut_data, Gaux=Gaux)
                t1 = clock()
                # Only the stored q are fitted, one of each conjugate pair for
                # an unshifted mesh. The real rows have a real metric, and only
                # their real part is stored.
                for iq in real_ids:
                    work[iq] = self.solve_j2c(j2c[iq], work[iq].real)
                for iq in complex_ids:
                    work[iq] = self.solve_j2c(j2c[iq], work[iq])
                t2 = clock()
                for kind, selected in (('real', real_ids), ('complex', complex_ids)):
                    if len(selected):
                        data = work[selected].reshape(len(selected)*naux, ncol)
                        if kind == 'real':
                            data = data.real
                        if not self.dry_run:
                            feri['%s/%s/%d' % (self._dataname, kind, ib)] = data
                work = data = None
                tspans += np.asarray((t1-t0, t2-t1, clock()-t2))
        self._cderi = cderi_file
        self._naux = naux
        for name, span in zip(('integrals', 'fitting', 'storage'), tspans):
            log.debug('    CPU time for SRSDF %s %9.2f sec, wall time %9.2f sec', name, *span)
        log.timer('SRSDF j3c', *cput0)

    def _pair_ranges(self, pair_loc, nq, naux):
        '''Partition the compact shell pairs into batches that fit in memory.

        The estimate covers the complex fitting tensor and its storage copy
        (2*nq*naux), the LR accumulation buffers (4*naux) and the AO-product
        Fourier block (2*G_BLOCKSIZE) per AO pair. 20% of the available
        memory is reserved for the remaining workspace.
        '''
        if pair_loc[-1] == 0:
            return []
        available = max(0., self.max_memory-lib.current_memory()[0])
        buflen = max(1, int(available*.8e6/_work_bytes(nq, naux)))
        return balance_partition(pair_loc, buflen)

    def _get_aux_ft(self, qpts):
        '''Fourier transforms of the auxiliary basis, (nq, nG, naux), without
        conjugation, Coulomb kernel, or integration weights. Only the q-points
        evaluated by the LR integrals are populated.'''
        auxcell = self.auxcell
        Gv = self.cell.get_Gv_weights(self.mesh)[0]
        cache = np.zeros((len(qpts), len(Gv), auxcell.nao_nr()), dtype=np.complex128)
        qconj = _conjugate_cells(self.kmesh) if len(qpts) > 1 else [0]
        for iq, q in enumerate(qpts):
            if iq > qconj[iq]:
                continue
            for g0, g1 in lib.prange(0, len(Gv), G_BLOCKSIZE):
                cache[iq,g0:g1] = ft_ao.ft_ao(auxcell, Gv[g0:g1], kpt=q)
        return cache

    def get_j2c(self, qpts=None):
        '''Coulomb metric (nq, naux, naux) at the momentum transfers qpts,
        which default to all of ``self.qpts``.'''
        self._check_built()
        if qpts is None:
            qpts = self.qpts
        builder = rsdf._RSGDFBuilder(self.cell, self.auxcell, self.kpts)
        builder.omega_j2c = self.omega_j2c
        builder.mesh_j2c = self.mesh_j2c
        return builder.get_2c2e(qpts)

    def decompose_j2c(self, j2c):
        '''Decompose the Coulomb metric of every momentum transfer.

        ``j2c`` holds either all q-points of the k-mesh, in the order of
        ``self.qpts``, or only ``q = 0``. Conjugate q-points use the
        conjugate factor, and self-conjugate q-points the real metric.

        Returns:
            A list of ``(factor, tag)``, one per q-point, for
            :meth:`solve_j2c`. For ``tag = 'CD'``, factor is the
            lower-triangular Cholesky factor L of ``j2c = L L^H``. For
            ``tag = 'ED'``, factor is ``w**-.5 v^H`` for the eigenpairs
            ``(w, v)`` of j2c with ``w > linear_dep_threshold``.
        '''
        nq = len(j2c)
        if nq == 1:
            qconj = np.zeros(1, dtype=np.intp)
        else:
            qconj = _conjugate_cells(self.kmesh)
        factors = []
        for iq, jq in enumerate(qconj):
            if iq > jq:
                factor, tag = factors[jq]
                factors.append((factor.conj(), tag))
            else:
                metric = j2c[iq].real if iq == jq else j2c[iq]
                factors.append(self._decompose_metric(metric, iq))
        return factors

    def _decompose_metric(self, j2c, iq):
        if not self.j2c_eig_always:
            try:
                return scipy.linalg.cholesky(j2c, lower=True), 'CD'
            except scipy.linalg.LinAlgError:
                logger.debug(self, 'Cholesky decomposition of j2c failed at q-point %d. '
                             'Switch to eigendecomposition.', iq)
        w, v = scipy.linalg.eigh(j2c)
        mask = w > self.linear_dep_threshold
        logger.debug(self, 'j2c of q-point %d: eigenvalues %.4g .. %.4g, drop %d of %d',
                     iq, w[0], w[-1], w.size-np.count_nonzero(mask), w.size)
        factor = v[:,mask].conj().T
        factor /= np.sqrt(w[mask,None])
        return factor, 'ED'

    def solve_j2c(self, j2c, j3c):
        '''Fit the 3c integrals j3c (naux, npair) with a decomposed metric.

        ``j2c`` is a ``(factor, tag)`` of :meth:`decompose_j2c`. For
        ``'CD'``, it solves ``L X = j3c``, overwriting j3c when it is a
        writable C-contiguous array of the result dtype. For ``'ED'``, the
        rows of the dropped eigenvectors are zero, so the result always has
        naux rows.
        '''
        factor, tag = j2c
        dtype = np.result_type(factor, j3c, np.float64)
        if tag == 'ED':
            out = np.zeros(j3c.shape, dtype=dtype)
            if out.size:
                out[:len(factor)] = factor.dot(j3c)
            return out
        metric = np.asarray(factor, dtype=dtype, order='F')
        work = np.require(j3c, dtype=dtype, requirements=['C', 'A', 'W'])
        if work.size == 0:
            return work
        # Note: `trsm` is found to perform better than `scipy.linalg.triangular_solve`
        # in terms of both prefactor and CPU-core scaling.
        trsm = scipy.linalg.get_blas_funcs('trsm', (metric, work))
        # X.T L.T = B.T uses the C-order RHS without transposing data.
        return trsm(1., metric, work.T, side=1, lower=1,
                    trans_a=1, overwrite_b=True).T

    def get_j3c(self, shlpr_slice=None, compact=True, q0_only=False,
                rcut_data=None, Gaux=None):
        '''3c integrals (nq, naux, npair) in the auxiliary momentum-transfer
        representation, without the fitting metric.

        Kwargs:
            shlpr_slice : (2,) int
                Range of shell pairs, as in ``pairs.get_pair_ids``.
            compact : bool
                Whether to select the compact shell-pair representatives.
            q0_only : bool
                Whether to evaluate only ``q = 0``.
            rcut_data, Gaux :
                Reusable SR cutoff tables of ``srsdf_builder.get_sr_rcut`` and auxiliary
                Fourier transforms of :meth:`_get_aux_ft`.

        The AO pairs are located by
        ``pairs.get_pair_loc(cell.ao_loc_nr(), compact, shlpr_slice)``. The SR
        background of ``q = 0`` is subtracted.
        '''
        self._check_built()
        cell, auxcell, pairs = self.cell, self.auxcell, self.pairs
        log = logger.new_logger(self)
        cput1 = (logger.process_clock(), logger.perf_counter())
        work = self.get_sr_j3c(shlpr_slice, compact, q0_only, rcut_data=rcut_data)
        work = np.asarray(work, dtype=np.complex128, order='C')
        if not q0_only and np.prod(pairs.kmesh) > 1:
            shape = (*pairs.kmesh, *work.shape[1:])
            # Note: scipy fft is found to scale better than numpy fft. PySCF's lib.fft is
            # not used because it requires additional transposing for the layout of `work`.
            work = scipy.fft.fftn(work.reshape(shape), axes=(0,1,2),
                                  workers=lib.num_threads(), overwrite_x=True)
            work = np.ascontiguousarray(work.reshape(-1, *shape[3:]))
        cput1 = log.timer_debug1('SRSDF SR j3c', *cput1)
        self.get_lr_j3c(shlpr_slice, compact, q0_only, out=work, Gaux=Gaux)
        cput1 = log.timer_debug1('SRSDF LR j3c', *cput1)
        vbar = np.pi / (self.omega**2 * cell.vol) * rsdf.get_aux_chg(auxcell)
        ids = pairs.get_pair_ids(compact, shlpr_slice)
        overlap = gen_ft_kernel(cell, pairs, self.kshift, ids)(np.zeros((1, 3)))[0]
        work[0] -= vbar[:,None] * overlap
        return work

    def get_sr_j3c(self, shlpr_slice=None, compact=True, q0_only=False,
                   rcut_data=None):
        '''SR 3c integrals (nk, naux, npair) with the auxiliary basis in
        real-space cells, or only their sum over cells for ``q0_only``.
        See ``srsdf_builder.get_sr_j3c``.'''
        self._check_built()
        return get_sr_j3c(self.cell, self.auxcell, self.pairs, self.omega,
                          kshift=self.kshift, shlpr_slice=shlpr_slice,
                          compact=compact, q0_only=q0_only,
                          rcut_data=rcut_data)[0]

    def get_lr_j3c(self, shlpr_slice=None, compact=True, q0_only=False,
                   out=None, Gaux=None):
        '''LR 3c integrals (nq, naux, npair) in the auxiliary momentum-transfer
        representation. See ``srsdf_builder.get_lr_j3c``.'''
        self._check_built()
        return get_lr_j3c(self.cell, self.auxcell, self.pairs, self.omega,
                          mesh=self.mesh, kshift=self.kshift,
                          shlpr_slice=shlpr_slice, compact=compact,
                          q0_only=q0_only, out=out, Gaux=Gaux)[0]

    def load_cderi(self, filename):
        '''Restore the shell pairs and DF dimensions of a saved DF file.

        The file must be generated for the same cell and k-mesh. The order of
        the k-points may differ from ``self.kpts``.
        '''
        filename = os.fspath(filename)
        with lib.H5FileWrap(filename, 'r') as feri:
            if feri['aosym'][()] != b'sparse':
                raise ValueError('%s is not an SRSDF file' % filename)
            if not np.array_equal(feri['ao_loc'][:], self.cell.ao_loc_nr()):
                raise ValueError('AO basis of %s does not match the cell' % filename)
            if not np.allclose(feri['lattice_vectors'][:], self.cell.lattice_vectors(),
                               atol=1e-9, rtol=0):
                raise ValueError('Lattice of %s does not match the cell' % filename)
            pairs = SupercellShellPairs.from_hdf5(feri['pairs'])
            kpts_to_mesh(self.cell.lattice_vectors(), self.kpts, pairs.kmesh,
                         feri['kpts'][0], complete=True)
            j_only = bool(feri['j_only'][()])
            naux = int(feri['naux'][()])
        if pairs.precision is not None and pairs.precision != self.cell.precision:
            logger.warn(self, 'Shell pairs in %s were screened with precision %g '
                        'while cell.precision is %g', filename, pairs.precision,
                        self.cell.precision)
        self._cderi = filename
        self.pairs = pairs
        self._j_only = j_only
        self._naux = naux
        self.auxcell = None
        return self

    def cderi_array(self, label=None):
        '''Reader of the DF factors in the file of ``_cderi``.'''
        self._check_cderi()
        if label is None:
            label = self._dataname
        return SparseCDERI(self._cderi, label)

    def load(self, q_id=0, aux_slice=None, compact=True):
        '''DF factors (nQ, npair) of the momentum transfer ``qpts[q_id]``.
        See :meth:`SparseCDERI.load`.'''
        with self.cderi_array() as data:
            return data.load(q_id, aux_slice, compact)

    def loop_q(self, q_id=0, blksize=None, compact=True, aux_slice=None):
        '''Iterate over batches of auxiliary AOs of the DF factors of the
        momentum transfer ``qpts[q_id]``. See :meth:`SparseCDERI.load`.'''
        with self.cderi_array() as data:
            p0, p1 = _aux_slice(aux_slice, data.shape[1])
            if blksize is None:
                npair = self.pairs.get_pair_loc(self.cell.ao_loc_nr(), compact)[-1]
                available = max(0., self.max_memory-lib.current_memory()[0])
                # Include symmetry scratch and both prefetch output buffers.
                blksize = min(self.blockdim, max(1, int(available*1e6/64/max(1, npair))))

            def load(interval):
                return data.load(q_id, interval, compact)

            for block in lib.map_with_prefetch(load, lib.prange(p0, p1, blksize)):
                yield block

    def get_kpairs(self, kpts=None, unique=False):
        '''k-point pairs (ki, kj) of every momentum transfer, with
        ``kpts[ki] = kpts[kj] - qpts[q_id]`` as in :meth:`loop_kspace`.

        Kwargs:
            kpts : (nkpts, 3) array
                k-points covering the k-mesh, in any order. Default is
                ``self.kpts``.
            unique : bool
                Whether to keep only one q of each conjugate pair, and only
                the pairs with ``ki <= kj`` for a self-conjugate q. The
                factors of a dropped pair (kj, ki) of -q are ``Y[Q]^H`` for
                the factors Y of the kept pair (ki, kj) of q.

        Returns:
            q_ids : list of int
            ki, kj : lists of 1D arrays, the indices of kpts for each q_id.
        '''
        if kpts is None:
            kpts = self.kpts
        kmesh = self.kmesh
        kidx = self.check_kpts(kpts)
        nkpts = len(kidx)
        inverse = np.empty(nkpts, dtype=np.intp)
        inverse[np.ravel_multi_index(kidx.T, kmesh)] = np.arange(nkpts)
        qconj = _conjugate_cells(kmesh)
        q_ids = [iq for iq in range(len(qconj)) if not unique or iq <= qconj[iq]]
        kis = []
        kjs = []
        for iq in q_ids:
            qidx = np.asarray(np.unravel_index(iq, kmesh))
            ki = inverse[np.ravel_multi_index(((kidx-qidx) % kmesh).T, kmesh)]
            kj = np.arange(nkpts)
            if unique and iq == qconj[iq]:
                mask = ki <= kj
                ki, kj = ki[mask], kj[mask]
            kis.append(ki)
            kjs.append(kj)
        return q_ids, kis, kjs

    def loop_kspace(self, q_ids=None, kpts=None, blksize=None, kblksize=None):
        '''Iterate over the dense DF factors of the k-point pairs of a sequence
        of momentum transfers. See :meth:`SparseCDERI.loop_kspace`.

        q_ids default to all momentum transfers and kpts to ``self.kpts``.
        The default blksize and kblksize are determined by ``max_memory``.
        '''
        self._check_cderi()
        if q_ids is None:
            q_ids = range(len(self.qpts))
        q_ids = [int(q_id) for q_id in q_ids]
        if self._j_only and any(q_ids):
            self.build(j_only=False)
        if kpts is None:
            kpts = self.kpts
        if blksize is None or kblksize is None:
            nkpts = max(len(k) for k in _kpts_of_q(kpts, len(q_ids)))
            ao_loc = self.cell.ao_loc_nr()
            npair = self.pairs.get_pair_loc(ao_loc)[-1]
            ncompact = self.pairs.get_pair_loc(ao_loc, compact=True)[-1]
            nao = self.cell.nao_nr()
            available = max(0., self.max_memory-lib.current_memory()[0])*1e6
            # Two prefetched reads (with the opposite q of a shifted mesh),
            # the packed factors, and the reused output buffer.
            size = 64*ncompact + 16*npair
            ksize = 16*nao**2
            if blksize is None:
                blksize = int(available*.8/max(1, size+nkpts*ksize))
                blksize = min(self.blockdim, self.get_naoaux(), max(1, blksize))
            if kblksize is None:
                kblksize = int((available*.8/blksize-size)/max(1, ksize))
                kblksize = min(nkpts, max(1, kblksize))
        with self.cderi_array() as data:
            for out in data.loop_kspace(q_ids, kpts, blksize, kblksize,
                                        verbose=logger.new_logger(self)):
                yield out

    def loop_ao2mo_kspace(self, mo_coeffs, q_ids=None, kpts=None, unique=False,
                          blksize=None, kblksize=None, kj_ids=None):
        '''Iterate over the MO-transformed DF factors of the k-point pairs of
        a sequence of momentum transfers.

        For each q_id and each pair (ki, kj) of :meth:`get_kpairs`, the
        factors are

            L[Q,p,r] = sum_{mu,nu} C1[ki][mu,p]^* Y[Q,mu,nu] C2[kj][nu,r]

        where Y are the AO-basis factors returned by :meth:`loop_kspace`.

        Args:
            mo_coeffs : tuple of two (nkpts, nao, nmo) arrays
                MO coefficients C1 and C2 at the k-points kpts.

        Kwargs:
            q_ids : sequence of int
                Momentum transfers ``qpts[q_id]``, in the order of the loop.
                Default is all those of :meth:`get_kpairs`.
            kpts : (nkpts, 3) array
                k-points of mo_coeffs, covering the k-mesh in any order.
                Default is ``self.kpts``.
            unique : bool
                Whether to transform only the symmetry-unique k-point pairs.
                See :meth:`get_kpairs`.
            blksize, kblksize : int
                Numbers of auxiliary AOs and k-point pairs per block. See
                :meth:`loop_kspace`.
            kj_ids : sequence of 1D arrays
                Source k-points kj to transform, one array of indices of
                kpts per q_id. Default is all those of :meth:`get_kpairs`.

        Yields:
            ``(q_id, (p0, p1), (ki, kj), Lpr)``. Lpr of shape
            (len(kj), p1-p0, nmo1, nmo2) holds the factors of the auxiliary
            AOs p0:p1 of the k-point pairs ``(ki[n], kj[n])``.
        '''
        if kpts is None:
            kpts = self.kpts
        kpts = np.asarray(kpts).reshape(-1, 3)
        mo1, mo2 = [np.asarray(mo) for mo in mo_coeffs]
        nao = self.cell.nao_nr()
        if mo1.shape[:2] != (len(kpts), nao) or mo2.shape[:2] != (len(kpts), nao):
            raise ValueError('mo_coeffs must have the shape (nkpts, nao, nmo)')
        all_q_ids, kis, kjs = self.get_kpairs(kpts, unique)
        pairs = dict(zip(all_q_ids, zip(kis, kjs)))
        if q_ids is None:
            q_ids = all_q_ids
        q_ids = [int(q_id) for q_id in q_ids]
        if kj_ids is not None:
            if len(kj_ids) != len(q_ids) or len(set(q_ids)) != len(q_ids):
                raise ValueError('kj_ids must have one array per distinct q_id')
            for q_id, kj_sel in zip(q_ids, kj_ids):
                ki, kj = pairs[q_id]
                lookup = np.full(len(kpts), -1, dtype=np.intp)
                lookup[kj] = np.arange(len(kj))
                idx = lookup[np.asarray(kj_sel, dtype=np.intp)]
                if np.any(idx < 0):
                    raise ValueError('kj_ids contain k-points that are not transformed')
                pairs[q_id] = (ki[idx], kj[idx])
        for q_id, aux_slice, (k0, k1), blocks in self.loop_kspace(
                q_ids, [kpts[pairs[q_id][1]] for q_id in q_ids], blksize, kblksize):
            ki, kj = [k[k0:k1] for k in pairs[q_id]]
            yield q_id, aux_slice, (ki, kj), _ao2mo_kpairs(blocks, mo1[ki], mo2[kj])

    def sr_loop(self, kpti_kptj=np.zeros((2,3)), max_memory=2000,
                compact=True, blksize=None, aux_slice=None):
        '''Not available. SRSDF stores the DF factors by momentum transfer.
        Use :meth:`loop_q`, or :meth:`SparseCDERI.load_kspace` for the dense
        factors of all k-point pairs of one momentum transfer.'''
        raise NotImplementedError(
            'SRSDF does not support sr_loop. The DF factors are stored by momentum '
            'transfer and are accessed with loop_q or cderi_array().load_kspace.')

    def loop(self, blksize=None):
        raise NotImplementedError('SRSDF does not support loop. Use loop_q.')

    def get_eri(self, kpts=None, compact=True):
        '''AO 2e integrals of a single k-point, as :func:`df_ao2mo.get_eri`.
        At the Gamma point, they are real and, with compact, have 4-fold
        symmetry. Integrals of different k-points are not available.'''
        kptijkl = _format_kpts(kpts)
        if not is_zero(kptijkl - kptijkl[0]):
            raise NotImplementedError('SRSDF.get_eri for different k-points')
        self._check_cderi(j_only=True)
        nao = self.cell.nao_nr()
        with self.cderi_array() as data:
            Lpq = data.load_kspace(0, kptijkl[0])[0]
        if gamma_point(kptijkl[0]):
            Lpq = Lpq.real
            if compact:
                Lpq = lib.pack_tril(Lpq)
        Lpq = Lpq.reshape(len(Lpq), -1)
        return lib.dot(Lpq.T, Lpq)
    get_ao_eri = get_eri

    def ao2mo(self, mo_coeffs, kpts=None, compact=True):
        raise NotImplementedError('SRSDF.ao2mo')
    get_mo_eri = ao2mo

    def ao2mo_7d(self, mo_coeff_kpts, kpts=None, factor=1, out=None):
        raise NotImplementedError('SRSDF.ao2mo_7d')

    def get_naoaux(self):
        '''The number of auxiliary AOs in the primitive cell'''
        self._check_cderi()
        return self._naux

    def get_jk(self, dm, hermi=1, kpts=None, kpts_band=None,
               with_j=True, with_k=True, omega=None, exxdiv=None):
        from pyscf.pbc.df.srsdf_jk import get_j_kpts, get_k_kpts
        if omega is not None and omega != 0:
            raise NotImplementedError('SRSDF J/K-build for range-separated Coulomb')
        if kpts_band is not None:
            raise NotImplementedError('kpts_band is not supported by SRSDF')
        # K is built first since it requires DF factors for all momentum transfers.
        vk = get_k_kpts(self, dm, hermi, kpts, exxdiv=exxdiv) if with_k else None
        vj = get_j_kpts(self, dm, hermi, kpts) if with_j else None
        return vj, vk


class SparseCDERI:
    '''Reader of the DF factors in an SRSDF file.

    ``cderi[q_id]`` or ``cderi[q_id, p0:p1]`` returns the stored factors
    (nQ, npair) of the momentum transfer ``qpts[q_id]``, as :meth:`load`.
    :meth:`load_kspace` gives the dense factors (nk, nQ, nao, nao).

    Attributes:
        kpts : (nkpts, 3) array
            k-points of the DF factors.
        kmesh : (3,) array
            Dimensions of the BvK supercell.
        pairs : :class:`srsdf_builder.SupercellShellPairs`
            Screened shell pairs of the DF factors.
        shape : tuple
            ``(nq, naux, npair)`` of the stored factors. ``nq`` is 1 for a
            J-only file and ``prod(kmesh)`` otherwise. ``npair`` is the
            number of compact AO pairs.
    '''

    def __init__(self, cderi, label='j3c'):
        self._feri = feri = lib.H5FileWrap(cderi, 'r')
        if feri['aosym'][()] != b'sparse':
            raise ValueError('%s is not an SRSDF file' % cderi)
        self.kpts = feri['kpts'][:]
        self.lattice_vectors = feri['lattice_vectors'][:]
        self.ao_loc = feri['ao_loc'][:]
        self.j_only = bool(feri['j_only'][()])
        self.pairs = pairs = SupercellShellPairs.from_hdf5(feri['pairs'])
        self.kmesh = pairs.kmesh
        self.kshift = self.kpts[0]
        a = self.lattice_vectors
        scaled = a.dot(self.kshift) / (2*np.pi) * self.kmesh
        self.shifted = not np.allclose(scaled, np.rint(scaled), atol=1e-9, rtol=0)
        scaled_q = lib.cartesian_prod([np.fft.fftfreq(n) for n in self.kmesh])
        self.qpts = scaled_q.dot(2*np.pi*np.linalg.inv(a).T)
        self.nao = int(self.ao_loc[-1])
        nq = 1 if self.j_only else int(np.prod(self.kmesh))
        npair = int(pairs.get_pair_loc(self.ao_loc, compact=True)[-1])
        self.shape = (nq, int(feri['naux'][()]), npair)
        self._qconj = _conjugate_cells(self.kmesh)

        self._rows = {}
        self._datasets = {}
        real_ids, complex_ids = _aux_ids(self.kmesh, self.shifted, self.j_only)
        for kind, ids in (('real', real_ids), ('complex', complex_ids)):
            for row, q_id in enumerate(ids):
                self._rows[int(q_id)] = kind, row
            group = feri[label][kind]
            self._datasets[kind] = [group[str(i)] for i in range(len(group))]
        self._ft = None

    @property
    def ft(self):
        ''':class:`PairFT` of the AO pairs of the file.'''
        if self._ft is None:
            self._ft = PairFT(self.pairs, self.ao_loc, self.lattice_vectors,
                              self.kshift, self.shifted)
        return self._ft

    def close(self):
        if getattr(self, '_feri', None) is not None:
            self._feri.close()
            self._feri = None
            self._datasets = {}

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __getitem__(self, item):
        if isinstance(item, tuple):
            q_id, aux_slice = item
            p0, p1, step = aux_slice.indices(self.shape[1])
            if step != 1:
                raise ValueError('Auxiliary slices must have unit step')
            return self.load(q_id, (p0, p1))
        return self.load(item)

    def read(self, q_id, aux_slice=None):
        '''Stored factors of one momentum transfer, and of the opposite one
        when it is needed to recover the directed AO pairs.'''
        if not 0 <= q_id < self.shape[0]:
            raise IndexError('Momentum transfer %d is not stored%s' %
                             (q_id, ' in a J-only file' if self.j_only else ''))
        aux_slice = _aux_slice(aux_slice, self.shape[1])
        data = self._read_rows(q_id, aux_slice)
        back = None
        if self.shifted and self.ft.has_reverse:
            opposite = int(self._qconj[q_id])
            back = data if opposite == q_id else self._read_rows(opposite, aux_slice)
        return data, back

    def _read_rows(self, q_id, aux_slice):
        conjugate = q_id not in self._rows
        kind, row = self._rows[int(self._qconj[q_id]) if conjugate else q_id]
        p0, p1 = aux_slice
        naux = self.shape[1]
        datasets = self._datasets[kind]
        if datasets:
            data = _hstack_datasets(datasets, slice(row*naux+p0, row*naux+p1))
        else:
            data = np.empty((p1-p0, 0), dtype=np.float64 if kind == 'real' else np.complex128)
        return data.conj() if conjugate else data

    def load(self, q_id=0, aux_slice=None, compact=True):
        '''DF factors (nQ, npair) of the momentum transfer ``qpts[q_id]``.

        With ``compact=False``, all directed AO pairs are recovered. The AO
        pairs are located by ``pairs.get_pair_loc(ao_loc, compact)``.
        '''
        data, back = self.read(q_id, aux_slice)
        if compact:
            return data
        return self.ft.unpack(data, back, self.ft.get_phase(self.qpts[q_id]))

    def load_kspace(self, q_id, kpts, aux_slice=None):
        '''Dense DF factors (nk, nQ, nao, nao) of the k-point pairs
        ``(kj-qpts[q_id], kj)`` for every ``kj`` in kpts.'''
        kpts = np.asarray(kpts).reshape(-1, 3)
        kpts_to_mesh(self.lattice_vectors, kpts, self.kmesh, self.kshift)
        data, back = self.read(q_id, aux_slice)
        back, phase = self._symmetry(q_id, data, back)
        return self.ft.to_kspace(data, kpts, back, phase)

    def loop_kspace(self, q_ids, kpts=None, blksize=None, kblksize=None, verbose=None):
        '''Iterate over the dense DF factors of the k-point pairs of a
        sequence of momentum transfers.

        For each ``q_id`` and every source k-point ``kj``, the factors of the
        pair ``(kj-qpts[q_id], kj)`` are transformed from the stored AO pairs.
        The loop runs over the momentum transfers, then the auxiliary blocks,
        then the k-point blocks, so the stored factors are read once.

        Args:
            q_ids : sequence of int
                Momentum transfers ``qpts[q_id]``, in the order of the loop.

        Kwargs:
            kpts : (nk, 3) array, or a list of them
                Source k-points kj, for all q_ids, or one array per q_id.
                Default is ``self.kpts``.
            blksize : int
                Number of auxiliary AOs per read. Default is all.
            kblksize : int
                Number of source k-points per output block. Default is all.

        Yields:
            ``(q_id, (p0, p1), (k0, k1), Lpq)``. Lpq of shape
            (k1-k0, p1-p0, nao, nao) holds the factors of the auxiliary AOs
            p0:p1 for the source k-points ``kpts[k0:k1]`` of q_id. Lpq is a
            buffer overwritten in the next iteration. It must not be modified.

        The stored factors of the next read are loaded in the background. The
        times of the exposed read waits and the transforms are logged at the
        debug1 level at the end of the loop.
        '''
        log = logger.new_logger(None, logger.NOTE if verbose is None else verbose)
        q_ids = [int(q_id) for q_id in q_ids]
        kpts = _kpts_of_q(self.kpts if kpts is None else kpts, len(q_ids))
        for k in kpts:
            kpts_to_mesh(self.lattice_vectors, k, self.kmesh, self.kshift)
        naux = self.shape[1]
        blksize = naux if blksize is None else max(1, int(blksize))
        tasks = [(i, (p0, p1)) for i in range(len(q_ids))
                 for p0, p1 in lib.prange(0, naux, blksize)]

        def read(task):
            i, aux_slice = task
            return i, aux_slice, self.read(q_ids[i], aux_slice)

        buffers = {}
        def get_buffer(dtype, shape):
            # to_kspace writes the same entries of each (nao, nao) matrix, and
            # never those of screened shell pairs. They stay zero whatever the
            # shape the buffer is reused with.
            size = int(np.prod(shape))
            buf = buffers.get(dtype)
            if buf is None or buf.size < size:
                buf = buffers[dtype] = np.zeros(size, dtype=dtype)
            return buf[:size].reshape(shape)

        def clock():
            return np.asarray((logger.process_clock(), logger.perf_counter()))
        timings = np.zeros((2, 2))
        t0 = clock()
        for i, (p0, p1), (data, back) in lib.map_with_prefetch(read, tasks):
            timings[0] += clock() - t0
            q_id = q_ids[i]
            if p1 > p0:
                back, phase = self._symmetry(q_id, data, back)
                nk = len(kpts[i])
                for k0, k1 in lib.prange(0, nk, kblksize or nk):
                    t1 = clock()
                    kptj = kpts[i][k0:k1]
                    real = not np.iscomplexobj(data) and len(kptj) == 1 and gamma_point(kptj)
                    out = get_buffer(np.float64 if real else np.complex128,
                                     (k1-k0, p1-p0, self.nao, self.nao))
                    out = self.ft.to_kspace(data, kptj, back, phase, out)
                    timings[1] += clock() - t1
                    yield q_id, (p0, p1), (k0, k1), out
                out = None
            data = back = None
            t0 = clock()
        for name, tspan in zip(('read wait', 'transform'), timings):
            log.debug1('    CPU time for k-space factor %s %9.2f sec, wall time %9.2f sec',
                       name, *tspan)

    def _symmetry(self, q_id, data, back=None):
        '''back and phase of :meth:`PairFT.to_kspace` for the stored factors
        of ``qpts[q_id]``.'''
        ft = self.ft
        if back is None and self.shifted and ft.has_reverse:
            if self._qconj[q_id] != q_id:
                raise ValueError('Factors of the opposite momentum transfer are required')
            back = data
        return back, ft.get_phase(self.qpts[q_id])


def _ao2mo_kpairs(blocks, mo1, mo2):
    '''MO transform (nk, naux, nmo1, nmo2) of the dense factors blocks (nk,
    naux, nao, nao) with mo1[k] on the bra and mo2[k] on the ket. The smaller
    MO space is transformed first.'''
    nk, naux, nao = blocks.shape[:3]
    nmo1, nmo2 = mo1.shape[2], mo2.shape[2]
    out = np.empty((nk, naux, nmo1, nmo2), dtype=np.result_type(blocks, mo1, mo2))
    for k in range(nk):
        if nmo2 <= nmo1:
            tmp = np.dot(blocks[k].reshape(-1, nao), mo2[k]).reshape(naux, nao, nmo2)
            out[k] = lib.einsum('pi,Qpa->Qia', mo1[k].conj(), tmp)
        else:
            tmp = lib.einsum('pi,Qpq->Qiq', mo1[k].conj(), blocks[k])
            out[k] = np.dot(tmp.reshape(-1, nao), mo2[k]).reshape(naux, nmo1, nmo2)
    return out


def _work_bytes(nq, naux):
    '''Estimate working bytes per selected AO entry.

    Args:
        nq : int
            Number of auxiliary momentum transfers.
        naux : int
            Primitive-cell auxiliary AO count.

    Returns:
        int
            Allowance for complex tensors, contraction buffers, and plane waves.
    '''
    return 16 * (2*nq*naux + 4*naux + 2*G_BLOCKSIZE)


def _aux_ids(kmesh, shifted, q0_only):
    '''Determine the real and complex auxiliary blocks stored in a sparse DF file.

    Args:
        kmesh : sequence of three int
            Uniform electronic k-mesh dimensions.
        shifted : bool
            Whether the electronic k-mesh has a nonzero twist.
        q0_only : bool
            Whether only the auxiliary momentum transfer ``q = 0`` is stored.

    Returns:
        real_ids, complex_ids : 1D np.ndarray
            Auxiliary-block IDs in the stored row order of each dataset group.
    '''
    ids = np.arange(1 if q0_only else np.prod(kmesh), dtype=np.intp)
    empty = np.empty(0, dtype=np.intp)
    if shifted:
        return empty, ids
    if not q0_only:
        qconj = _conjugate_cells(kmesh)
        return ids[ids == qconj], ids[ids < qconj]
    return ids, empty


def _write_sparse_metadata(feri, metadata, pairs, label):
    '''Write the sparse DF indexing record and replace existing DF datasets.

    Args:
        feri : h5py.File
            Output DF-factor file.
        metadata : dict
            Scalar and array indexing metadata for the current calculation.
        pairs : srsdf_builder.SupercellShellPairs
            Folded shell pairs and their contributing physical images.
        label : str
            DF-factor dataset group.

    Returns:
        None.
    '''
    for name in (*metadata, 'pairs', label):
        if name in feri:
            del feri[name]
    for name, value in metadata.items():
        feri[name] = value
    pairs.to_hdf5(feri.create_group('pairs'))
    for kind in ('real', 'complex'):
        feri.create_group(label+'/'+kind)


def _conjugate_cells(kmesh):
    '''Map C-order cell or momentum-transfer IDs to their negative partners.

    Args:
        kmesh : sequence of three int
            BvK supercell dimensions.

    Returns:
        1D np.ndarray
            Conjugate IDs for every point of the unshifted k-mesh.
    '''
    grid = np.indices(kmesh).reshape(3, -1)
    return np.ravel_multi_index(-grid % np.asarray(kmesh)[:,None], kmesh)


def _kpts_of_q(kpts, nq):
    '''Source k-points (nk, 3) of each momentum transfer.'''
    if (isinstance(kpts, (list, tuple)) and len(kpts) == nq
        and all(np.ndim(k) == 2 for k in kpts)):
        return [np.asarray(k, dtype=float).reshape(-1, 3) for k in kpts]
    kpts = np.asarray(kpts, dtype=float).reshape(-1, 3)
    return [kpts] * nq

def _aux_slice(interval, naux):
    '''Validate a half-open auxiliary AO interval.

    Args:
        interval : tuple of two int or None
            Requested auxiliary AO range, or all auxiliary AOs.
        naux : int
            Number of primitive-cell auxiliary AOs.

    Returns:
        tuple of two int
            Validated auxiliary AO interval.
    '''
    p0, p1 = (0, naux) if interval is None else map(operator.index, interval)
    if not 0 <= p0 <= p1 <= naux:
        raise ValueError('aux_slice must satisfy 0 <= p0 <= p1 <= naux')
    return p0, p1


def estimate_omega(cell, auxcell, pairs, mesh=None, j_only=False, shifted=False,
                    omega_range=(.01, 1.), lambda_sr=1.4e4, lambda_lr=1.3e3):
    '''Estimate range separation from SR and LR work at plane-wave mesh boundaries.

    Args:
        cell, auxcell : pyscf.pbc.gto.Cell
            Built AO and auxiliary cells on the same three-dimensional lattice.
        pairs : srsdf_builder.SupercellShellPairs
            Final screened shell pairs and their isolated physical images.
        mesh : sequence of three int or None
            Fixed LR plane-wave mesh. With ``None``, select a mesh by minimizing
            the cost model; otherwise select the largest supported ``omega``.
        j_only : bool
            Whether only the zero momentum transfer is evaluated; defaults to
            ``False``.
        shifted : bool
            Whether the electronic k-mesh has a nonzero twist; defaults to
            ``False``. Shifted full-q builds contract both pair orientations.
        omega_range : tuple of two float
            Positive search limits in inverse Bohr; defaults to ``(0.01, 1.0)``.
        lambda_sr, lambda_lr : float
            Dimensionless SR and AO-product FT costs relative to PW contraction;
            defaults to ``1.4e4`` and ``1.3e3``, respectively.

    Returns:
        float
            Recommended ``omega`` in inverse Bohr, at the upper end of its
            plane-wave mesh plateau within ``omega_range``. Mesh boundaries
            are located to an absolute tolerance of ``1e-6`` inverse Bohr.

    Note:
        Minimize the sum of SR and LR costs, where
            SR cost = ``lambda_sr*saux*B*(-log(precision))**1.5/(cell.vol*omega**3)``
            LR cost = ``nq*prod(mesh)*(lambda_lr*B+naux*S)``
        Here ``B`` counts symmetry-unique isolated-image shell-pair blocks,
        ``saux`` and ``naux`` count auxiliary shells and AOs, and ``S`` counts
        folded AO entries contracted by the LR kernel. Unshifted and J-only
        builds use compact pairs; shifted full-q builds use both orientations.
        ``nq`` counts momentum transfers evaluated after conjugate symmetry.
        ``precision`` is ``cell.precision``; pair counts come from ``pairs``,
        and the PW mesh is estimated at the current precision.

        Default values of lambda_{sr,lr} were fitted to CPU timings for diamond,
        AlN, and benzene crystal with cc-pVDZ and cc-pVTZ at precision ``1e-8``,
        using eight OpenMP threads and one BLAS thread. The final ``omega`` is
        the maximum value within a PW mesh plateau to the stated tolerance.
    '''
    omega_lo, omega_hi = map(float, omega_range)
    fixed_mesh = mesh is not None
    pw_mesh = omega_to_mesh(cell, omega_lo)
    mesh_hi = omega_to_mesh(cell, omega_hi)
    if fixed_mesh:
        mesh = np.asarray(mesh)
        if np.any(pw_mesh > mesh):
            raise ValueError('mesh cannot support the minimum omega in omega_range')
        pw_mesh = mesh
    else:
        ao_loc = cell.ao_loc_nr()
        saux = auxcell.nbas
        naux = auxcell.nao_nr()
        nimage = sum(1 for _ in pairs.iter_images(pairs.compact_ids))
        if nimage == 0 or naux == 0:
            return omega_hi
        ncol = int(pairs.get_pair_loc(ao_loc, compact=not shifted or j_only)[-1])
        nk = int(np.prod(pairs.kmesh))
        nself = int(np.prod(1+(pairs.kmesh % 2 == 0)))
        nq = 1 if j_only else (nk+nself)//2
        sr_cost = lambda_sr*saux*nimage*(-np.log(cell.precision))**1.5/cell.vol
        lr_cost = nq*(lambda_lr*nimage+naux*ncol)

    best_omega, best_cost = omega_lo, np.inf
    while True:
        lo, hi = omega_lo, omega_hi
        if np.all(mesh_hi <= pw_mesh):
            lo = hi
        else:
            while hi-lo > 1e-6:
                mid = (lo+hi)*.5
                if mid == lo or mid == hi:
                    break
                if np.all(omega_to_mesh(cell, mid) <= pw_mesh):
                    lo = mid
                else:
                    hi = mid
        if fixed_mesh:
            return lo
        cost = sr_cost/lo**3 + lr_cost*float(np.prod(pw_mesh))
        if cost <= best_cost:
            best_omega, best_cost = lo, cost
        if lo == omega_hi:
            return best_omega
        omega_lo = hi
        pw_mesh = omega_to_mesh(cell, omega_lo)


def make_auxcell(cell, auxbasis=None, drop_eta=None):
    '''Auxiliary cell with its precision tightened for the Coulomb metric.'''
    auxcell = df.make_auxcell(cell, auxbasis, drop_eta, normalize_multipoles=False)
    auxcell.precision = min(cell.precision, 1e-14)
    auxcell.rcut = max([auxcell.bas_rcut(ib, auxcell.precision)
                        for ib in range(auxcell.nbas)])
    return auxcell


def get_kmesh(cell, kpts):
    '''Dimensions of the uniform, possibly shifted, k-mesh containing kpts.'''
    kpts = np.asarray(kpts).reshape(-1, 3)
    kmesh = k2gamma.kpts_to_kmesh(cell, kpts-kpts[0], bound_by_supmol=False)
    return np.asarray(kmesh, dtype=np.intp)


def kpts_to_mesh(lattice_vectors, kpts, kmesh, kshift, complete=False):
    '''Integer coordinates (nkpts, 3) of kpts on the k-mesh shifted by kshift.

    With ``complete=True``, kpts must contain every k-point of the mesh once,
    in any order.
    '''
    kpts = np.asarray(kpts).reshape(-1, 3)
    scaled = (kpts-kshift).dot(np.asarray(lattice_vectors).T) / (2*np.pi) * kmesh
    idx = np.rint(scaled).astype(np.intp)
    if np.max(abs(scaled-idx), initial=0) > 1e-6:
        raise ValueError('kpts are not on the uniform k-mesh')
    idx %= np.asarray(kmesh)
    if complete and (len(kpts) != np.prod(kmesh) or
                     len(np.unique(np.ravel_multi_index(idx.T, kmesh))) != len(kpts)):
        raise ValueError('kpts do not cover the uniform k-mesh')
    return idx


def _pair_precision_factor(auxcell):
    '''Overlap-tail tolerance factor accounting for the auxiliary norm.'''
    return 1. / max(1., get_qaux_max(auxcell))


class PairFT:
    '''Fourier transforms of the AO pairs of the BvK supercell.

    A quantity X of the directed AO pairs ``(mu, nu+m)``, with ``nu`` in cell
    ``m`` of the BvK supercell, is transformed to the k-space matrices

        Y(k)[mu, nu] = sum_m exp(1j k.T_m) X[(mu, nu+m)]

    where ``T_m`` is the translation of cell m. Only one AO pair of each
    reversal partner, the compact AO pair, is stored. The reversed AO pair
    ``(nu, mu-m)`` of a compact pair ``(mu, nu+m)`` is the AO transpose of the
    compact one, or of the conjugate of a second array (back), times a phase
    that depends on the momentum transfer q, see :meth:`get_phase`.

    For each shell pair, :meth:`to_kspace` sums over its cells with one GEMM
    of the phases exp(1j k.T_m).

    Args:
        pairs : :class:`srsdf_builder.SupercellShellPairs`
        ao_loc : 1D array
            AO offsets of the shells, ``cell.ao_loc_nr()``.
        lattice_vectors : (3, 3) array
        kshift : (3,) array
            A k-point of the k-mesh.
        shifted : bool
            Whether the k-mesh is shifted from the Gamma point.
    '''
    def __init__(self, pairs, ao_loc, lattice_vectors, kshift, shifted):
        a = np.asarray(lattice_vectors)
        kmesh = pairs.kmesh
        self.nao = int(ao_loc[-1])
        self.ncompact = int(pairs.get_pair_loc(ao_loc, compact=True)[-1])

        # Directed AO pairs in the order of pairs.get_pair_loc(ao_loc)
        columns, reverse, cells = pairs.get_unpack_index(ao_loc)
        self.has_reverse = bool(reverse.any())
        self._columns = (columns, columns + reverse * self.ncompact)
        self._translations = cells.dot(a)
        self._boundary = None
        if shifted:
            # BvK boundary phase of the reversed AO pairs
            self._boundary = -(cells + (-cells % kmesh)).dot(a).dot(kshift)

        # Directed AO pairs grouped by shell pair, for the transforms. The
        # entries of each shell pair are ordered by (cell, AO pair).
        groups = pairs.group_pairs(ao_loc, compact=False)
        order = [g[1].ravel() for g in groups]
        cell_ids = [np.ravel_multi_index(g[2].T, kmesh) for g in groups]
        self.shls = np.asarray([g[0] for g in groups], dtype=np.int32).reshape(-1,4)
        self.nij = np.asarray([(i1-i0)*(j1-j0) for i0, i1, j0, j1 in self.shls],
                              dtype=np.int32)
        self.loc = np.append(0, np.cumsum([len(c) for c in order], dtype=np.intp))
        order = np.concatenate(order) if order else np.empty(0, dtype=np.intp)
        self._order = order
        self._grouped_columns = tuple(np.asarray(c[order], order='C') for c in self._columns)
        self._grouped_reverse = np.asarray(reverse[order], dtype=np.int8)
        self._cell_loc = np.append(0, np.cumsum([len(c) for c in cell_ids], dtype=np.intp))
        self._cell_ids = np.asarray(np.concatenate(cell_ids) if cell_ids else [],
                                    dtype=np.int32)
        self._cell_translations = lib.cartesian_prod([np.arange(n) for n in kmesh]).dot(a)
        self._phase = (None, None, None)
        self._kphase = (None, None)

    @property
    def npair(self):
        '''Number of directed AO pairs'''
        return len(self._order)

    def get_phase(self, q):
        '''Symmetry phases (npair,) of the directed AO pairs at the momentum
        transfer q, or None when they are all 1.

        The reversed AO pair of a compact pair in cell m gains exp(1j q.T_m),
        and on a shifted k-mesh the BvK boundary phase.
        '''
        q = np.asarray(q, dtype=float)
        if self._boundary is None and is_zero(q):
            return None
        key = q.tobytes()
        if self._phase[0] != key:
            theta = self._translations.dot(q)
            if self._boundary is not None:
                theta = theta + self._boundary
            self._phase = (key, np.exp(1j*theta), None)
        return self._phase[1]

    def _grouped_phase(self, phase):
        if phase is None:
            return None
        if phase is self._phase[1]:
            if self._phase[2] is None:
                self._phase = self._phase[:2] + (np.asarray(phase[self._order], order='C'),)
            return self._phase[2]
        return np.asarray(phase[self._order], dtype=np.complex128, order='C')

    def unpack(self, data, back=None, phase=None):
        '''Directed AO pairs (nrow, npair) from the compact ones (nrow,
        ncompact), in the order of ``pairs.get_pair_loc(ao_loc)``.

        The reversed AO pairs are the AO transpose of data, or of the
        conjugate of back when back is given, times phase.
        '''
        columns = self._columns[back is not None]
        out = np.empty((len(data), len(columns)), dtype=data.dtype)
        loc = np.asarray([0, len(columns)], dtype=np.uintp)
        nij = np.asarray([len(columns)], dtype=np.int32)
        _pack_sparse(out, data, back, columns, phase, loc, nij)
        return out

    def _get_kphase(self, kpts):
        '''exp(1j k.T_m) (nk, nmesh) for every cell m of the BvK supercell.'''
        key = kpts.tobytes()
        if self._kphase[0] != key:
            kphase = np.exp(1j*kpts.dot(self._cell_translations.T))
            self._kphase = (key, np.asarray(kphase, order='C'))
        return self._kphase[1]

    def to_kspace(self, data, kpts, back=None, phase=None, out=None):
        '''Transform compact AO pairs (nrow, ncompact) to the k-space
        matrices (nk, nrow, nao, nao) at kpts.

        The directed AO pairs are recovered as in :meth:`unpack`. The blocks
        of screened shell pairs in ``out`` are not written. They must be zero.
        '''
        kpts = np.asarray(kpts, dtype=float).reshape(-1, 3)
        nrow = len(data)
        dtype = np.complex128 if np.iscomplexobj(data) else np.float64
        data = np.asarray(data, dtype=dtype, order='C')
        if back is not None:
            back = np.asarray(back, dtype=dtype, order='C')
        is_gamma = len(kpts) == 1 and gamma_point(kpts)
        real = dtype == np.float64 and is_gamma
        shape = (len(kpts), nrow, self.nao, self.nao)
        if out is None:
            out = np.zeros(shape, dtype=np.float64 if real else np.complex128)
        else:
            assert out.shape == shape and out.flags.c_contiguous
            assert out.dtype == (np.float64 if real else np.complex128)
        kphase = None
        if not is_gamma:
            kphase = self._get_kphase(kpts)
        phase = self._grouped_phase(phase)
        libpbc.PBCsrsdf_pair_ft(
            out.ctypes.data_as(ctypes.c_void_p), data.ctypes.data_as(ctypes.c_void_p),
            None if back is None else back.ctypes.data_as(ctypes.c_void_p),
            self._grouped_columns[back is not None].ctypes.data_as(ctypes.c_void_p),
            None if phase is None else phase.ctypes.data_as(ctypes.c_void_p),
            self.loc.ctypes.data_as(ctypes.c_void_p), self.nij.ctypes.data_as(ctypes.c_void_p),
            self.shls.ctypes.data_as(ctypes.c_void_p),
            self._cell_ids.ctypes.data_as(ctypes.c_void_p),
            self._cell_loc.ctypes.data_as(ctypes.c_void_p),
            None if kphase is None else kphase.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(len(kpts)), ctypes.c_int(len(self._cell_translations)),
            ctypes.c_int(nrow), ctypes.c_int(self.ncompact), ctypes.c_int(self.nao),
            ctypes.c_int(len(self.nij)), ctypes.c_int(int(dtype == np.float64)),
            ctypes.c_int(int(real)))
        return out

    def to_real(self, dense, kpts, phase=None):
        '''Adjoint of :meth:`to_kspace`, apart from the conjugation of back.

        For the k-space matrices dense (nk, nrow, nao, nao) at kpts, returns
        (forward, reverse), both (nrow, ncompact): the directed AO pairs
        ``sum_k exp(-1j k.T_m) dense[k]`` times ``phase.conj()``, of the
        compact AO pairs and of their reversed AO pairs.
        '''
        kpts = np.asarray(kpts, dtype=float).reshape(-1, 3)
        nk, nrow = dense.shape[:2]
        is_gamma = nk == 1 and gamma_point(kpts)
        if is_gamma and not np.iscomplexobj(dense):
            dense = np.asarray(dense, dtype=np.float64, order='C')
        else:
            dense = np.asarray(dense, dtype=np.complex128, order='C')
        real_input = dense.dtype == np.float64
        real = real_input and phase is None
        dtype = np.float64 if real else np.complex128
        forward = np.zeros((nrow, self.ncompact), dtype=dtype)
        reverse = np.zeros((nrow, self.ncompact), dtype=dtype)
        kphase = None if is_gamma else self._get_kphase(kpts)
        phase = self._grouped_phase(phase)
        libpbc.PBCsrsdf_pair_ift(
            forward.ctypes.data_as(ctypes.c_void_p), reverse.ctypes.data_as(ctypes.c_void_p),
            dense.ctypes.data_as(ctypes.c_void_p),
            self._grouped_columns[0].ctypes.data_as(ctypes.c_void_p),
            self._grouped_reverse.ctypes.data_as(ctypes.c_void_p),
            None if phase is None else phase.ctypes.data_as(ctypes.c_void_p),
            self.loc.ctypes.data_as(ctypes.c_void_p), self.nij.ctypes.data_as(ctypes.c_void_p),
            self.shls.ctypes.data_as(ctypes.c_void_p),
            self._cell_ids.ctypes.data_as(ctypes.c_void_p),
            self._cell_loc.ctypes.data_as(ctypes.c_void_p),
            None if kphase is None else kphase.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(nk), ctypes.c_int(len(self._cell_translations)),
            ctypes.c_int(nrow), ctypes.c_int(self.ncompact), ctypes.c_int(self.nao),
            ctypes.c_int(len(self.nij)), ctypes.c_int(int(real_input)), ctypes.c_int(int(real)))
        return forward, reverse


def _pack_sparse(out, data, back, columns, phase, loc, nij):
    '''Recover the directed AO pairs and pack them by shell group.

    Args:
        out : np.ndarray
            Contiguous destination.
        data, back : 2D np.ndarray
            Compact AO pairs (nrow, ncompact). The source columns beyond
            ncompact select the conjugate of back.
        columns, phase : np.ndarray
            Source column and optional phase of each packed entry.
        loc, nij : np.ndarray
            Packed offsets of the shell groups per row, and their AO-pair
            counts.
    '''
    dtype = np.complex128 if np.iscomplexobj(data) else np.float64
    data = np.asarray(data, dtype=dtype, order='C')
    if back is not None:
        back = np.asarray(back, dtype=dtype, order='C')
    libpbc.PBCsrsdf_pack(
        out.ctypes.data_as(ctypes.c_void_p), data.ctypes.data_as(ctypes.c_void_p),
        None if back is None else back.ctypes.data_as(ctypes.c_void_p),
        columns.ctypes.data_as(ctypes.c_void_p),
        None if phase is None else phase.ctypes.data_as(ctypes.c_void_p),
        loc.ctypes.data_as(ctypes.c_void_p), nij.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_size_t(len(nij)), ctypes.c_size_t(len(data)),
        ctypes.c_size_t(data.shape[1]),
        ctypes.c_int(dtype == np.float64), ctypes.c_int(not np.iscomplexobj(out)))
