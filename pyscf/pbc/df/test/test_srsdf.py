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

import io
import tempfile
import unittest
import h5py
import numpy as np
from pyscf import gto, lib
from pyscf.pbc import gto as pgto
from pyscf.pbc import scf as pscf
from pyscf.pbc.df import srsdf_builder, srsdf_jk
from pyscf.pbc.df.df import GDF
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.df.srsdf import SRSDF, PairFT, kpts_to_mesh

# Reference values agree with pyscf.pbc.df.GDF (auxbasis='weigend') to 1e-9.

def setUpModule():
    global cell
    cell = pgto.Cell()
    cell.a = '''0.     1.7835 1.7835
                1.7835 0.     1.7835
                1.7835 1.7835 0.    '''
    cell.atom = 'C 0 0 0; C 0.89175 0.89175 0.89175'
    cell.basis = 'gth-szv'
    cell.pseudo = 'gth-pade'
    cell.precision = 1e-10
    cell.verbose = 0
    cell.build()

def tearDownModule():
    global cell
    del cell

def _get_jk(kmesh, scaled_center=None, with_k=True, max_memory=None):
    kpts = cell.make_kpts(kmesh, scaled_center=scaled_center)
    dm = pscf.KRHF(cell, kpts).get_init_guess(key='minao')
    mydf = SRSDF(cell, kpts)
    mydf.auxbasis = 'weigend'
    if max_memory is not None:
        mydf.max_memory = max_memory
    return mydf.get_jk(dm, kpts=kpts, with_k=with_k, exxdiv=None)


class KnownValues(unittest.TestCase):
    def test_pairs(self):
        lattice = srsdf_builder.get_lattice_shlpr(cell)
        pairs = lattice.fold([2,2,1])
        ao_loc = cell.ao_loc_nr()
        self.assertEqual(pairs.npair, 64)
        self.assertEqual(len(pairs.compact_ids), 40)
        self.assertEqual(pairs.get_pair_loc(ao_loc)[-1], 256)
        self.assertEqual(pairs.get_pair_loc(ao_loc, compact=True)[-1], 168)

        ids = np.arange(pairs.npair)
        conj = pairs.conjugate_ids
        self.assertTrue(np.array_equal(conj[conj], ids))
        self.assertTrue(np.array_equal(pairs.compact_ids, ids[ids <= conj]))
        m = pairs.get_cells()
        self.assertTrue(np.array_equal(pairs.pair_ish[conj], pairs.pair_jsh))
        self.assertTrue(np.array_equal(m[conj], -m % pairs.kmesh))

        columns = np.concatenate([g[1].ravel() for g in pairs.group_pairs(ao_loc)])
        self.assertTrue(np.array_equal(np.sort(columns), np.arange(168)))
        columns, reverse, cells = pairs.get_unpack_index(ao_loc)
        self.assertTrue(np.array_equal(np.unique(columns[~reverse]), np.arange(168)))
        self.assertEqual(np.count_nonzero(reverse), 256-168)
        self.assertFalse(np.any(cells[~reverse]))

        with h5py.File(io.BytesIO(), 'w') as f:
            pairs.to_hdf5(f)
            restored = srsdf_builder.SupercellShellPairs.from_hdf5(f)
        self.assertTrue(np.array_equal(restored.conjugate_ids, pairs.conjugate_ids))
        self.assertTrue(np.array_equal(restored.lattice_pairs.pair_map.indices,
                                       lattice.pair_map.indices))
        self.assertTrue(np.array_equal(restored.lattice_pairs.translations,
                                       lattice.translations))

    def test_pairft(self):
        rng = np.random.default_rng(3)
        ao_loc = cell.ao_loc_nr()
        nao = cell.nao_nr()
        a = cell.lattice_vectors()
        lattice = srsdf_builder.get_lattice_shlpr(cell)
        nrow = 3
        for kmesh, center in (([2,2,1], None), ([2,2,1], [.13, -.07, .11]),
                              ([3,2,2], [.13, -.07, .11])):
            pairs = lattice.fold(kmesh)
            groups = pairs.group_pairs(ao_loc, compact=False)
            kpts = cell.make_kpts(kmesh, scaled_center=center)
            ft = PairFT(pairs, ao_loc, a, kpts[0], center is not None)
            data = rng.random((nrow, ft.ncompact)) + rng.random((nrow, ft.ncompact))*1j
            back = rng.random((nrow, ft.ncompact)) + rng.random((nrow, ft.ncompact))*1j
            phase = ft.get_phase(kpts[1] - kpts[0])
            for b in (None, back):
                # Reference: sum_m exp(1j k.T_m) over the directed AO pairs
                directed = ft.unpack(data, b, phase)
                ref = np.zeros((len(kpts), nrow, nao, nao), dtype=complex)
                for (i0, i1, j0, j1), columns, cells, _ in groups:
                    kphase = np.exp(1j*kpts.dot(cells.dot(a).T))
                    block = directed[:,columns].reshape(nrow, len(cells), i1-i0, j1-j0)
                    ref[:,:,i0:i1,j0:j1] += lib.einsum('km,rmij->krij', kphase, block)
                out = ft.to_kspace(data, kpts, b, phase)
                self.assertAlmostEqual(abs(out - ref).max(), 0, 12)
                out = ft.to_kspace(data, kpts[[3,0]], b, phase)
                self.assertAlmostEqual(abs(out - ref[[3,0]]).max(), 0, 12)
                out = ft.to_kspace(data.real, kpts[2:3], None if b is None else back.real,
                                   None if phase is None else phase.real)
                ref = ft.to_kspace(data.real+0j, kpts[2:3], None if b is None else back.real+0j,
                                   None if phase is None else phase.real+0j)
                self.assertAlmostEqual(abs(out - ref).max(), 0, 12)

            # to_real is the adjoint of to_kspace, apart from the conjugation of back
            Y = rng.random((len(kpts), nrow, nao, nao)) + rng.random((len(kpts), nrow, nao, nao))*1j
            forward, reverse = ft.to_real(Y, kpts, phase)
            self.assertAlmostEqual(np.vdot(Y, ft.to_kspace(data, kpts, back, phase)),
                                   np.vdot(forward, data) + np.vdot(reverse, back.conj()), 10)

        # Gamma point
        pairs = srsdf_builder.get_lattice_shlpr(cell).fold([1,1,1])
        ft = PairFT(pairs, ao_loc, a, np.zeros(3), False)
        data = rng.random((nrow, ft.ncompact))
        out = ft.to_kspace(data, np.zeros((1,3)))
        self.assertEqual(out.dtype, np.double)
        Y = rng.random((1, nrow, nao, nao))
        forward, reverse = ft.to_real(Y, np.zeros((1,3)))
        self.assertEqual(forward.dtype, np.double)
        self.assertAlmostEqual(np.vdot(Y, out), np.vdot(forward, data) + np.vdot(reverse, data), 10)

    def test_contract_k(self):
        rng = np.random.default_rng(5)
        for real, nao, naux in ((False, 7, 5), (False, 40, 90), (True, 7, 5), (True, 40, 90)):
            nkpts, nset = (1, 2) if real else (4, 2)
            if real:
                rand = lambda *shape: rng.random(shape)
            else:
                rand = lambda *shape: rng.random(shape) + rng.random(shape)*1j
            src = np.arange(nkpts)
            tgt = np.array([0, 2, 3, 1])[:nkpts]
            blocks = rand(nkpts, naux, nao, nao)
            mos = [rand(nao, 2+i+k) for i in range(nset) for k in range(nkpts)]
            dm_mo = np.asarray([mo.dot(mo.conj().T) for mo in mos]).reshape(nset, nkpts, nao, nao)
            dm_general = rand(nset, nkpts, nao, nao)
            for dens, dms in ((mos, dm_mo), (dm_general, dm_general)):
                ref = np.zeros(dms.shape, dtype=blocks.dtype)
                for k, (s, t) in enumerate(zip(src, tgt)):
                    y = blocks[k]
                    ref[:,t] += lib.einsum('pmn,ins,pls->iml', y, dms[:,s], y.conj())
                    if t != s:
                        ref[:,s] += lib.einsum('pmn,iml,plk->ink', y.conj(), dms[:,t], y)
                vk = np.zeros_like(ref)
                srsdf_jk._contract_k(vk, blocks, src, tgt, dens)
                self.assertAlmostEqual(abs(vk - ref).max() / abs(ref).max(), 0, 13)

    def test_k_forms(self):
        kpts = cell.make_kpts([2,1,1], scaled_center=[.13, -.07, .11])
        dm = pscf.KRHF(cell, kpts).get_init_guess(key='minao')
        mydf = SRSDF(cell, kpts)
        mydf.auxbasis = 'weigend'
        vk_mo = mydf.get_jk(dm, kpts=kpts, with_j=False, exxdiv=None)[1]
        self.assertAlmostEqual(lib.fp(vk_mo), 0.1746268467198704-1.9998730323512426j, 8)
        mydf.force_dm_kbuild = True
        vk_dm = mydf.get_jk(dm, kpts=kpts, with_j=False, exxdiv=None)[1]
        self.assertAlmostEqual(abs(vk_dm - vk_mo).max(), 0, 10)
        dms = np.asarray([dm, dm*.5])
        mydf.force_dm_kbuild = False
        vk = mydf.get_jk(dms, kpts=kpts, with_j=False, exxdiv=None)[1]
        self.assertAlmostEqual(abs(vk[0] - vk_mo).max(), 0, 10)
        self.assertAlmostEqual(abs(vk[1] - vk_mo*.5).max(), 0, 10)

    def test_j_hermi(self):
        kpts = cell.make_kpts([2,1,1], scaled_center=[.13, -.07, .11])
        dm = pscf.KRHF(cell, kpts).get_init_guess(key='minao')
        mydf = SRSDF(cell, kpts)
        mydf.auxbasis = 'weigend'
        vj1 = mydf.get_jk(dm, hermi=1, kpts=kpts, with_k=False)[0]
        vj0 = mydf.get_jk(dm, hermi=0, kpts=kpts, with_k=False)[0]
        self.assertAlmostEqual(abs(vj0 - vj1).max(), 0, 11)
        self.assertAlmostEqual(lib.fp(vj1), 0.13871168591969052-0.09332019982193338j, 8)

    def test_jk_gamma(self):
        vj, vk = _get_jk([1,1,1])
        self.assertAlmostEqual(lib.fp(vj), 0.18556862611407943, 8)
        self.assertAlmostEqual(lib.fp(vk), 0.40093113447427303, 8)

    def test_jk_kpts(self):
        vj, vk = _get_jk([2,2,1])
        self.assertAlmostEqual(lib.fp(vj), 0.718957036503175, 8)
        self.assertAlmostEqual(lib.fp(vk), 4.344200740406942, 8)

    def test_jk_kpts_shifted(self):
        vj, vk = _get_jk([2,1,1], scaled_center=[.13, -.07, .11])
        self.assertAlmostEqual(lib.fp(vj), 0.13871168591969052-0.09332019982193338j, 8)
        self.assertAlmostEqual(lib.fp(vk), 0.1746268467198704-1.9998730323512426j, 8)

    def test_jk_kpts_odd(self):
        # q and -q are different momentum transfers on a 3x1x1 mesh
        vj, vk = _get_jk([3,1,1])
        self.assertAlmostEqual(lib.fp(vj), 0.263731275137601+0.06899160022133383j, 8)
        self.assertAlmostEqual(lib.fp(vk), 1.5135982412846758-0.3936670197726526j, 8)
        vj, vk = _get_jk([3,1,1], scaled_center=[.13, -.07, .11])
        self.assertAlmostEqual(lib.fp(vj), 0.05942459648822723-0.09319841284516006j, 8)
        self.assertAlmostEqual(lib.fp(vk), -0.2522491277086498-6.4866620026514905j, 8)

    def test_small_memory(self):
        # The DF factors are built for a few shell pairs at a time, and K
        # is built from a few auxiliary functions at a time.
        vj, vk = _get_jk([3,1,1], scaled_center=[.13, -.07, .11], max_memory=1)
        self.assertAlmostEqual(lib.fp(vj), 0.05942459648822723-0.09319841284516006j, 8)
        self.assertAlmostEqual(lib.fp(vk), -0.2522491277086498-6.4866620026514905j, 8)

    def test_kuhf(self):
        kpts = cell.make_kpts([2,1,1])
        mf = pscf.KUHF(cell, kpts)
        mf.with_df = SRSDF(cell, kpts)
        mf.with_df.auxbasis = 'weigend'
        self.assertAlmostEqual(mf.kernel(), -10.531040084167799, 8)

    def test_j_only(self):
        vj = _get_jk([2,2,1], with_k=False)[0]
        self.assertAlmostEqual(lib.fp(vj), 0.7189570371200906, 8)

    def test_cderi_reuse(self):
        kpts = cell.make_kpts([2,1,1])
        dm = pscf.KRHF(cell, kpts).get_init_guess(key='minao')
        mydf = SRSDF(cell, kpts)
        mydf.auxbasis = 'weigend'
        vj0, vk0 = mydf.get_jk(dm, kpts=kpts, exxdiv=None)
        # A saved file is restored when it is assigned to _cderi, for
        # k-points in a different order.
        mydf1 = SRSDF(cell, kpts[::-1])
        mydf1._cderi = mydf._cderi
        vj, vk = mydf1.get_jk(dm[::-1], kpts=kpts[::-1], exxdiv=None)
        self.assertAlmostEqual(abs(vj - vj0[::-1]).max(), 0, 12)
        self.assertAlmostEqual(abs(vk - vk0[::-1]).max(), 0, 12)
        self.assertIsNone(mydf1.auxcell)
        self.assertEqual(mydf1.get_naoaux(), mydf.get_naoaux())

    def test_cderi_file(self):
        kpts = cell.make_kpts([3,1,1], scaled_center=[.13, -.07, .11])
        dm = pscf.KRHF(cell, kpts).get_init_guess(key='minao')
        with tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR) as ftmp:
            mydf = SRSDF(cell, kpts)
            mydf.auxbasis = 'weigend'
            mydf.verbose = 5
            mydf.stdout = io.StringIO()
            mydf._cderi_to_save = ftmp.name
            mydf.build()
            self.assertIn('omega = %s' % mydf.omega, mydf.stdout.getvalue())
            mydf1 = SRSDF(cell, kpts)
            mydf1._cderi = ftmp.name
            vj, vk = mydf1.get_jk(dm, kpts=kpts, exxdiv=None)
        self.assertAlmostEqual(lib.fp(vj), 0.05942459648822723-0.09319841284516006j, 8)
        self.assertAlmostEqual(lib.fp(vk), -0.2522491277086498-6.4866620026514905j, 8)

    def test_pairs_update(self):
        cell1 = cell.copy()
        mydf = SRSDF(cell1, cell1.make_kpts([2,1,1]))
        mydf.auxbasis = 'weigend'
        mydf.build(with_j3c=False)
        pairs = mydf.pairs
        mydf.build(with_j3c=False)
        self.assertIs(mydf.pairs, pairs)
        cell1.precision = 1e-8
        mydf.build(with_j3c=False)
        self.assertIsNot(mydf.pairs, pairs)
        self.assertEqual(mydf.pairs.precision, 1e-8)
        pairs = mydf.pairs
        mydf.kpts = cell1.make_kpts([2,2,1])
        mydf.build(with_j3c=False)
        self.assertIsNot(mydf.pairs, pairs)
        self.assertTrue(np.array_equal(mydf.kmesh, [2,2,1]))

    def test_kpt_pair_interfaces(self):
        mydf = SRSDF(cell)
        with self.assertRaises(NotImplementedError):
            next(mydf.sr_loop())
        self.assertRaises(NotImplementedError, mydf.loop)
        kpts = cell.make_kpts([2,1,1])
        self.assertRaises(NotImplementedError, mydf.get_eri, kpts[[0,1,1,0]])
        self.assertRaises(NotImplementedError, mydf.ao2mo, np.eye(cell.nao_nr()))

    def test_get_eri(self):
        kpt = cell.make_kpts([1,1,1], scaled_center=[.13, -.07, .11])[0]
        for k in (np.zeros(3), kpt):
            mydf = SRSDF(cell, k)
            mydf.auxbasis = 'weigend'
            ref = GDF(cell, k)
            ref.auxbasis = 'weigend'
            for compact in (True, False):
                eri = mydf.get_eri(k, compact=compact)
                self.assertAlmostEqual(abs(eri - ref.get_eri(k, compact=compact)).max(), 0, 9)

    def test_loop_ao2mo_kspace(self):
        kpts = cell.make_kpts([3,1,1], scaled_center=[.13, -.07, .11])
        nkpts, nao = len(kpts), cell.nao_nr()
        rng = np.random.default_rng(3)
        mo_o = rng.random((nkpts, nao, 2)) + rng.random((nkpts, nao, 2))*1j
        mo_v = rng.random((nkpts, nao, 3)) + rng.random((nkpts, nao, 3))*1j
        mydf = SRSDF(cell, kpts)
        mydf.auxbasis = 'weigend'
        ref = GDF(cell, kpts)
        ref.auxbasis = 'weigend'
        Lov = {}
        for q_id, _, (ki, kj), Lpr in mydf.loop_ao2mo_kspace((mo_o, mo_v), blksize=7, kblksize=2):
            for n in range(len(kj)):
                Lov.setdefault((ki[n], kj[n]), []).append(Lpr[n])
        Lov = {key: np.concatenate(val) for key, val in Lov.items()}
        self.assertEqual(len(Lov), nkpts**2)
        kconserv = kpts_helper.get_kconserv(cell, kpts)
        for ki, ka, kj in np.ndindex(nkpts, nkpts, nkpts):
            kb = kconserv[ki,ka,kj]
            eri = ref.ao2mo((mo_o[ki], mo_v[ka], mo_o[kj], mo_v[kb]), kpts[[ki,ka,kj,kb]],
                            compact=False).reshape(2,3,2,3)
            # (ia|jb) = sum_Q L^q(ki,ka) L^{-q}(kj,kb)
            self.assertAlmostEqual(abs(lib.einsum('Qia,Qjb->iajb', Lov[ki,ka], Lov[kj,kb])
                                       - eri).max(), 0, 7)

        # A subset of the source k-points of each q
        q_ids = [1, 2]
        kj_ids = [[2, 0], [1]]
        for q_id, _, (ki, kj), Lpr in mydf.loop_ao2mo_kspace(
                (mo_o, mo_v), q_ids=q_ids, kj_ids=kj_ids):
            self.assertEqual(list(kj), kj_ids[q_ids.index(q_id)])
            for n in range(len(kj)):
                self.assertAlmostEqual(abs(Lpr[n] - Lov[ki[n],kj[n]]).max(), 0, 12)

        q_ids, ki, kj = mydf.get_kpairs(unique=True)
        pairs = [tuple(sorted(p)) for a, b in zip(ki, kj) for p in zip(a, b)]
        self.assertEqual(sorted(pairs), sorted(set(pairs)))
        self.assertEqual(len(pairs), nkpts*(nkpts+1)//2)

    def test_gamma_rhf(self):
        # Gamma-point SCF builds the AO integrals incore with get_ao_eri
        mf = pscf.RHF(cell)
        mf.with_df = SRSDF(cell)
        mf.with_df.auxbasis = 'weigend'
        self.assertAlmostEqual(mf.kernel(), -10.137216521513064, 8)

    def test_j2c_eig(self):
        kpts = cell.make_kpts([2,1,1], scaled_center=[.13, -.07, .11])
        dm = pscf.KRHF(cell, kpts).get_init_guess(key='minao')
        auxbasis = gto.load('weigend', 'C')
        # A duplicated shell makes the metric singular
        for auxbasis in ('weigend', {'C': auxbasis + auxbasis[3:4]}):
            mydf = SRSDF(cell, kpts)
            mydf.auxbasis = auxbasis
            mydf.j2c_eig_always = True
            vj, vk = mydf.get_jk(dm, kpts=kpts, exxdiv=None)
            self.assertAlmostEqual(lib.fp(vj), 0.13871168591969052-0.09332019982193338j, 8)
            self.assertAlmostEqual(lib.fp(vk), 0.1746268467198704-1.9998730323512426j, 8)
        # The fitted factors of the dropped eigenvectors are zero rows
        with mydf.cderi_array() as cderi:
            for q_id in range(cderi.shape[0]):
                Lpq = cderi.load(q_id)
                self.assertEqual(np.count_nonzero(abs(Lpq).max(axis=1) == 0), 2)

        # Eigendecomposition when the Cholesky decomposition fails
        mydf.j2c_eig_always = False
        j2c = np.asarray(mydf.get_j2c())
        j2c[:,0,0] = -1.
        j2c_cd = mydf.decompose_j2c(j2c)
        self.assertEqual([tag for _, tag in j2c_cd], ['ED', 'ED'])
        self.assertTrue(all(len(factor) < mydf.get_naoaux() for factor, _ in j2c_cd))

    def test_cderi_array(self):
        kpts = cell.make_kpts([2,1,1], scaled_center=[.13, -.07, .11])
        mydf = SRSDF(cell, kpts)
        mydf.auxbasis = 'weigend'
        with mydf.cderi_array() as cderi:
            nq, naux, npair = cderi.shape
            self.assertEqual(nq, 2)
            for q_id in range(nq):
                Lpq = cderi.load(q_id)
                self.assertEqual(Lpq.shape, (naux, npair))
                self.assertAlmostEqual(abs(cderi[q_id] - Lpq).max(), 0, 14)
                self.assertAlmostEqual(abs(cderi[q_id,2:5] - Lpq[2:5]).max(), 0, 14)

    def test_loop_kspace(self):
        # (k0 k1|k1 k0)[p,q,r,s] = sum_P L^{k0,k1}_{P,pq} conj(L^{k0,k1}_{P,sr}),
        # with the references of pyscf.pbc.df.GDF.get_eri(kpts[[0,1,1,0]])
        for center, ref in ((None, 4.994615301403917),
                            ([.13, -.07, .11], 0.1530108875617049+5.731870098159393j)):
            kpts = cell.make_kpts([2,1,1], scaled_center=center)
            mydf = SRSDF(cell, kpts)
            mydf.auxbasis = 'weigend'
            kidx = kpts_to_mesh(cell.lattice_vectors(), kpts, [2,1,1], kpts[0])
            q_id = np.ravel_multi_index((kidx[1]-kidx[0]) % 2, (2,1,1))
            Lpq = np.vstack([out[0].copy() for _, _, _, out in
                             mydf.loop_kspace([q_id], kpts[[1]], blksize=30)])
            eri = lib.einsum('Ppq,Psr->pqrs', Lpq, Lpq.conj())
            self.assertAlmostEqual(lib.fp(eri), ref, 8)

        # Batches of auxiliary AOs and k-points, and source k-points per q
        q_ids = [1, 0, 1]
        kpts_q = [kpts, kpts[[1]], kpts[[1,0]]]
        blocks = list(mydf.loop_kspace(q_ids, kpts_q, blksize=40, kblksize=1))
        self.assertEqual(len(blocks), 3*(2+1+2))
        self.assertEqual([b[1:3] for b in blocks[:3]],
                         [((0, 40), (0, 1)), ((0, 40), (1, 2)), ((40, 80), (0, 1))])
        with mydf.cderi_array() as cderi:
            for (q_id, (p0, p1), (k0, k1), out), i in zip(
                    mydf.loop_kspace(q_ids, kpts_q, blksize=40, kblksize=1),
                    [0]*6 + [1]*3 + [2]*6):
                self.assertEqual(q_id, q_ids[i])
                ref = cderi.load_kspace(q_id, kpts_q[i][k0:k1], (p0, p1))
                self.assertAlmostEqual(abs(out - ref).max(), 0, 14)

        kpts = cell.make_kpts([2,2,1])
        mf = pscf.KRHF(cell, kpts)
        mf.with_df = SRSDF(cell, kpts)
        mf.with_df.auxbasis = 'weigend'
        self.assertAlmostEqual(mf.kernel(), -10.7978039163808, 8)


if __name__ == '__main__':
    print('Full Tests for SRSDF')
    unittest.main()
