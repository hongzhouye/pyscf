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

'''Coulomb and exchange matrices with sparse RSDF (SRSDF) factors.'''

import ctypes
import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.df.aft import _check_kpts
from pyscf.pbc.df.ft_ao import libpbc
from pyscf.pbc.df.df_jk import (_format_dms, _format_jks, _format_mo, _mo_from_dm,
                                _ewald_exxdiv_for_G0)
from pyscf.pbc.lib.kpts_helper import gamma_point
from pyscf.pbc.df.srsdf import _conjugate_cells


def get_j_kpts(mydf, dm_kpts, hermi=1, kpts=None, kpts_band=None):
    '''Build k-point Coulomb matrices using sparse ``q = 0`` DF factors.

    Args:
        mydf : srsdf.SRSDF
            Sparse DF object; missing DF factors are built with ``j_only=True``.
        dm_kpts : np.ndarray
            Density matrices of shape ``(nkpts, nao, nao)`` or
            ``(nset, nkpts, nao, nao)``. A single k-point also accepts
            ``(nao, nao)`` or ``(nset, nao, nao)``.
        hermi : int
            Whether the density matrices are Hermitian (``1``) or general
            (``0``); defaults to ``1``.
        kpts : 2D np.ndarray or None
            Cartesian electronic k-points in inverse Bohr; defaults to
            ``mydf.kpts``. Must cover the stored uniform k-mesh, in any order.
        kpts_band : None
            Unsupported; a non-None value raises ``NotImplementedError``.

    Returns:
        np.ndarray
            Coulomb matrices with the same shape as ``dm_kpts``.

    Note:
        Only compact DF factors are loaded. The density and Coulomb matrix
        transforms use the retained shell pairs, including the contribution
        of each omitted reverse shell pair. The contraction timer includes
        array operations; its CPU time may include concurrent prefetch work.
    '''
    if kpts_band is not None:
        raise NotImplementedError('kpts_band is not supported by sparse RSDF')
    log = logger.new_logger(mydf)
    t0 = (logger.process_clock(), logger.perf_counter())
    kpts, _ = _check_kpts(mydf, kpts)
    dm_kpts = lib.asarray(dm_kpts, order='C')
    if np.iscomplexobj(dm_kpts) and dm_kpts.dtype != np.complex128:
        dm_kpts = np.asarray(dm_kpts, dtype=np.complex128)
    dms = _format_dms(dm_kpts, kpts)
    mydf._check_cderi(j_only=True)
    t1 = log.timer_debug1('vj - init', *t0)

    mydf.check_kpts(kpts)
    if dms.shape[-1] != mydf.cell.nao_nr():
        raise ValueError('Density matrix and stored AO dimensions do not match')
    nset, nkpts = dms.shape[:2]
    ft = mydf.get_pair_ft()
    npair = ft.ncompact
    phase = ft.get_phase(np.zeros(3))
    # Density matrices of the compact AO pairs (dm) and of their reversed
    # AO pairs (dm_reverse), from the directed AO pairs in real space.
    dm, dm_reverse = ft.to_real(dms.transpose(1,0,2,3), kpts, phase)
    if nkpts > 1:
        dm *= 1./nkpts
        dm_reverse *= 1./nkpts
    if hermi == 1:
        dm += dm_reverse.conj()
        dm_reverse = None
    t1 = log.timer_debug1('vj - dm k2r', *t1)

    # All AO pairs are present in each auxiliary batch, so both
    # contractions can be completed with a single DF-factor read.
    dtype = np.float64 if hermi == 1 and not mydf.shifted else np.complex128
    vj = np.zeros(dm.shape, dtype=dtype)
    vj_reverse = None if hermi == 1 else np.zeros_like(vj)
    tspan_contraction = np.zeros(2)
    tick_loop = np.asarray((logger.process_clock(), logger.perf_counter()))
    if npair:
        for factors in mydf.loop_q(0):
            tick = np.asarray((logger.process_clock(), logger.perf_counter()))
            if hermi == 1 and not np.iscomplexobj(factors):
                rho = dm.real.dot(factors.T)
            else:
                rho = dm.dot(factors.conj().T)
                if hermi == 1:
                    rho = rho.real
                else:
                    rho += dm_reverse.dot(factors.T)
            vj += rho.dot(factors)
            if hermi != 1:
                vj_reverse += rho.dot(factors.conj())
            tock = np.asarray((logger.process_clock(), logger.perf_counter()))
            tspan_contraction += tock-tick
    t1 = np.asarray((logger.process_clock(), logger.perf_counter()))
    tspan_load = t1-tick_loop-tspan_contraction
    log.debug1('    CPU time for vj - cntr %9.2f sec, wall time %9.2f sec',
               *tspan_contraction)
    log.debug1('    CPU time for vj - load %9.2f sec, wall time %9.2f sec', *tspan_load)
    # The reversed AO pairs take the conjugate of back
    back = vj if hermi == 1 else vj_reverse.conj()
    vj_kpts = ft.to_kspace(vj, kpts, back, phase)
    vj_kpts = np.ascontiguousarray(vj_kpts.transpose(1,0,2,3))

    if (gamma_point(kpts) and not np.iscomplexobj(dms)
        and np.iscomplexobj(vj_kpts)):
        vj_kpts = vj_kpts.real.copy()
    log.timer_debug1('vj - vj r2k', *t1)
    log.timer('vj', *t0)
    return _format_jks(vj_kpts, dm_kpts, None, kpts)


def get_k_kpts(mydf, dm_kpts, hermi=1, kpts=None, kpts_band=None, exxdiv=None):
    '''Build exchange matrices by reconstructing dense k-space DF factors.

    Args:
        mydf : srsdf.SRSDF
            Sparse DF object; missing momentum transfers are built as needed.
        dm_kpts : np.ndarray
            Density matrices of shape ``(nkpts, nao, nao)`` or
            ``(nset, nkpts, nao, nao)``. A single k-point also accepts
            ``(nao, nao)`` or ``(nset, nao, nao)``. Occupation-weighted MOs
            are obtained from ``mo_coeff`` and ``mo_occ`` tags when present,
            or from positive-semidefinite Hermitian density matrices.
        hermi : int
            Whether the density matrices are Hermitian (``1``) or general
            (``0``); defaults to ``1``.
        kpts : 2D np.ndarray or None
            Cartesian electronic k-points in inverse Bohr; defaults to
            ``mydf.kpts``. Must cover the stored uniform k-mesh, in any order.
        kpts_band : None
            Unsupported; a non-None value raises ``NotImplementedError``.
        exxdiv : str or None
            Exchange-divergence treatment, ``'ewald'`` or ``None``.

    Returns:
        np.ndarray
            Exchange matrices with the same shape as ``dm_kpts``.

    Note:
        Dense factors are reconstructed in auxiliary and k-point batches.
        Each unordered k-point pair is transformed once and contributes to
        both exchange matrices; the reverse direction contracts the other AO
        index of the same factors. This does not assume time-reversal
        symmetry of the density. Factors are reused for all density sets.
        The contractions are threaded over k-points and auxiliary rows.
        Set ``mydf.force_dm_kbuild=True``
        to use density-matrix contractions even when MOs are available.
        General or indefinite densities use the density-matrix kernel.
        Factor reads are prefetched; read waits are exposed I/O time and
        CPU timers may include reader work.
    '''
    if kpts_band is not None:
        raise NotImplementedError('kpts_band is not supported by sparse RSDF')
    if exxdiv not in (None, 'ewald'):
        raise RuntimeError('Sparse RSDF does not support exxdiv %s' % exxdiv)
    log = logger.new_logger(mydf)
    t0 = (logger.process_clock(), logger.perf_counter())
    kpts, _ = _check_kpts(mydf, kpts)
    kidx = mydf.check_kpts(kpts)
    dm_input = dm_kpts
    dm_kpts = lib.asarray(dm_kpts, order='C')
    if np.iscomplexobj(dm_kpts) and dm_kpts.dtype != np.complex128:
        dm_kpts = np.asarray(dm_kpts, dtype=np.complex128)
    dms = _format_dms(dm_kpts, kpts)
    nset, nkpts, nao = dms.shape[:3]
    if nao != mydf.cell.nao_nr():
        raise ValueError('Density matrix and stored AO dimensions do not match')
    mos = _get_k_mo(mydf, dm_input, dms, hermi)
    mydf._check_cderi(j_only=False)
    if mydf._j_only and nkpts > 1:
        mydf.build(j_only=False)
    t1 = log.timer_debug1('vk - init', *t0)
    log.debug1('vk uses %s contractions', 'DM' if mos is None else 'MO')

    kmesh = mydf.kmesh
    qconj = _conjugate_cells(kmesh)
    inverse = np.empty(nkpts, dtype=np.intp)
    inverse[np.ravel_multi_index(kidx.T, kmesh)] = np.arange(nkpts)
    npair = int(mydf.pairs.get_pair_loc(mydf.cell.ao_loc_nr())[-1])
    real_output = gamma_point(kpts) and not np.iscomplexobj(dms)
    is_real = real_output
    if is_real and mos is not None:
        is_real = not any(np.iscomplexobj(mo) for mo in mos.flat)
    dtype = np.float64 if is_real else np.complex128
    # Contraction scratch per thread: two chunks of factors, each of at least
    # one (nao, nao) row, and two exchange matrices per density set
    scratch = lib.num_threads() * (2*max(_CHUNK, nao**2) + 2*nset*nao**2) * 16
    available = max(0., (mydf.max_memory-lib.current_memory()[0])*1e6
                    - dms.size*np.dtype(dtype).itemsize-128*npair - scratch)
    # Include two compact read buffers per auxiliary row
    size = 64*npair
    ksize = 32*nao**2
    blksize = min(mydf.blockdim, mydf.get_naoaux(),
                  max(1, int(available/max(1, size+nkpts*ksize))))
    kblksize = min(nkpts, max(1, int((available/blksize-size)/max(1, ksize))))
    log.debug1('vk blocks: auxiliary %d, k-points %d', blksize, kblksize)

    # One q of each conjugate pair. For self-conjugate q, each unordered
    # k-point pair is transformed once.
    q_ids = [iq for iq, opposite in enumerate(qconj) if iq <= opposite]
    targets = []
    sources = []
    for iq in q_ids:
        qidx = np.asarray(np.unravel_index(iq, kmesh))
        ki = inverse[np.ravel_multi_index(((kidx-qidx) % kmesh).T, kmesh)]
        kj = np.arange(nkpts)
        if iq == qconj[iq]:
            kj = kj[ki <= kj]
        targets.append(ki)
        sources.append(kj)
    q_index = {iq: i for i, iq in enumerate(q_ids)}

    vk = np.zeros(dms.shape, dtype=dtype)
    if mos is None:
        dens = np.asarray(dms, dtype=dtype, order='C')
    else:
        dens = [np.asarray(mo, dtype=dtype, order='C') for mo in mos.flat]
    tspan_contraction = np.zeros(2)
    if npair:
        for iq, _, (k0, k1), blocks in mydf.loop_kspace(
                q_ids, [kpts[kj] for kj in sources], blksize, kblksize):
            tick = np.asarray((logger.process_clock(), logger.perf_counter()))
            kj = sources[q_index[iq]][k0:k1]
            _contract_k(vk, blocks, kj, targets[q_index[iq]][kj], dens)
            tock = np.asarray((logger.process_clock(), logger.perf_counter()))
            tspan_contraction += tock-tick
    log.debug1('    CPU time for vk - cntr %9.2f sec, wall time %9.2f sec',
               *tspan_contraction)
    if real_output and not is_real:
        vk = vk.real.copy()
    vk *= 1./nkpts
    if exxdiv == 'ewald':
        _ewald_exxdiv_for_G0(mydf.cell, kpts, dms, vk)
    log.timer_debug1('vk - build', *t1)
    log.timer('vk', *t0)
    return _format_jks(vk, dm_kpts, None, kpts)


def _get_k_mo(mydf, dm_kpts, dms, hermi):
    '''Prepare MO factors for Hermitian positive-semidefinite densities.

    Args:
        mydf : srsdf.SRSDF
            Owner of the precision and ``force_dm_kbuild`` settings.
        dm_kpts : np.ndarray
            Original density matrices, including any MO tags.
        dms : 4D np.ndarray
            Formatted densities of shape ``(nset, nkpts, nao, nao)``.
        hermi : int
            Whether the densities are Hermitian (``1``) or general (``0``).

    Returns:
        2D object np.ndarray or None
            AO-by-occupied-MO matrices indexed by density set and k-point,
            or ``None`` when density-matrix contractions are needed.
    '''
    if mydf.force_dm_kbuild or hermi != 1:
        return None
    shape = dms.shape[:2]
    nao = dms.shape[-1]
    precision = mydf.cell.precision
    mo_coeff = getattr(dm_kpts, 'mo_coeff', None)
    mo_occ = getattr(dm_kpts, 'mo_occ', None)
    if mo_coeff is not None and mo_occ is not None:
        if isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 2:
            mo_coeff, mo_occ = [mo_coeff], [mo_occ]
        else:
            if isinstance(mo_coeff[0], (list, tuple)) or np.ndim(mo_coeff[0]) == 3:
                mo_coeff = [mo for spin in mo_coeff for mo in spin]
            if isinstance(mo_occ[0], (list, tuple)) or np.ndim(mo_occ[0]) == 2:
                mo_occ = [occ for spin in mo_occ for occ in spin]
        if (len(mo_coeff) != np.prod(shape) or len(mo_occ) != np.prod(shape)
            or any(np.shape(c) != (nao, len(f)) for c, f in zip(mo_coeff, mo_occ))):
            logger.warn(mydf, 'MO tags have wrong shape; obtaining MOs from density matrices')
            mo_coeff = None
    else:
        mo_coeff = None
    if mo_coeff is not None:
        if any(np.any(np.asarray(occ) < -precision*1e-2) for occ in mo_occ):
            return None
        moR, moI = _format_mo(mo_coeff, mo_occ, shape=shape, order='C',
                              precision=precision)
    else:
        moR, moI = _mo_from_dm(dms.reshape(-1,nao,nao), shape=shape, order='C',
                               precision=precision)
        if moR is None:
            return None
    mos = np.empty(shape, dtype=object)
    for idx in np.ndindex(*shape):
        mos[idx] = moR[idx]+1j*moI[idx] if np.any(moI[idx]) else moR[idx]
    return mos


# Factor chunk (numbers) per thread in PBCsrsdf_k_contract
_CHUNK = 131072

def _contract_k(vk, blocks, src, tgt, dens):
    '''Add the exchange contributions of one block of dense k-space factors.

    For the factors Y = blocks[k] from the source k-point s = src[k] to the
    target k-point t = tgt[k], and each density set i,

        vk[i,t] += sum_P Y[P] D[i,s] Y[P]^H
        vk[i,s] += sum_P Y[P]^H D[i,t] Y[P]      (t != s)

    Args:
        vk : 4D np.ndarray
            Exchange matrices (nset, nkpts, nao, nao), accumulated in place.
        blocks : 4D np.ndarray
            Factors (nk, naux, nao, nao).
        src, tgt : 1D np.ndarray
            Source and target k-point indices of the blocks.
        dens : np.ndarray or list
            Density matrices (nset, nkpts, nao, nao), or a list of the
            (nao, nocc) MO coefficients for each density set and k-point,
            with D = C C^H. Must have the dtype of vk.
    '''
    nset, nkpts, nao = vk.shape[:3]
    real = vk.dtype == np.float64
    blocks = np.asarray(blocks, dtype=vk.dtype, order='C')
    src = np.asarray(src, dtype=np.int32)
    tgt = np.asarray(tgt, dtype=np.int32)
    assert vk.flags.c_contiguous and blocks.shape[1:] == (blocks.shape[1], nao, nao)
    if isinstance(dens, np.ndarray):
        mos = nocc = None
        dms = dens.ctypes.data_as(ctypes.c_void_p)
    else:
        mos = (ctypes.c_void_p * len(dens))(*[mo.ctypes.data for mo in dens])
        nocc = np.asarray([mo.shape[1] for mo in dens], dtype=np.int32)
        dms = None
    libpbc.PBCsrsdf_k_contract(
        vk.ctypes.data_as(ctypes.c_void_p), blocks.ctypes.data_as(ctypes.c_void_p),
        src.ctypes.data_as(ctypes.c_void_p), tgt.ctypes.data_as(ctypes.c_void_p),
        mos, None if nocc is None else nocc.ctypes.data_as(ctypes.c_void_p), dms,
        ctypes.c_int(len(blocks)), ctypes.c_int(blocks.shape[1]), ctypes.c_int(nao),
        ctypes.c_int(nset), ctypes.c_int(nkpts), ctypes.c_int(int(real)))
