/* Copyright 2026 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Three-center integrals of sparse RSDF (SRSDF): short-range integrals in
 * real space and Fourier transformed long-range integrals of screened AO pairs
 */

#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <complex.h>
#include <math.h>
#include "config.h"
#include "cint.h"
#include "cint_funcs.h"
#include "gto/gto.h"
#include "gto/ft_ao.h"
#include "np_helper/np_helper.h"

/* Fold integer lattice coordinates to a C-order BvK cell ID. */
static size_t _cell_id(ptrdiff_t *L, ptrdiff_t *kmesh)
{
    int n;
    ptrdiff_t m;
    size_t id = 0;
    for (n = 0; n < 3; n++) {
        m = L[n] % kmesh[n];
        if (m < 0) {
            m += kmesh[n];
        }
        id = id * kmesh[n] + m;
    }
    return id;
}

/* The libcint block is Fortran ordered (di,dj,dk). The packed output is
 * C ordered (Nk,naux,npair), with j varying fastest within an AO block.
 * NULL phases select real output; otherwise the same scatter uses complex
 * output and independent twist phases for the forward and reversed pairs.
 */
static void _scatter(void *out, double *buf, size_t npair, int naux,
                     size_t cell, size_t cell1, ptrdiff_t p, ptrdiff_t p1,
                     ptrdiff_t *pair_loc, int k0, int di, int dj, int dk,
                     double complex *phases)
{
    int i, j, k;
    size_t off, off1;
    double value;
    if (phases == NULL) {
        double *eri = out;
        for (k = 0; k < dk; k++) {
            off = (cell*naux+k0+k)*npair + pair_loc[p];
            off1 = p1 < 0 ? 0 : (cell1*naux+k0+k)*npair + pair_loc[p1];
            for (j = 0; j < dj; j++) {
            for (i = 0; i < di; i++) {
                value = buf[(k*dj+j)*di+i];
                eri[off+i*dj+j] += value;
                if (p1 >= 0) {
                    eri[off1+j*di+i] += value;
                }
            } }
        }
    } else {
        double complex *eri = out;
        for (k = 0; k < dk; k++) {
            off = (cell*naux+k0+k)*npair + pair_loc[p];
            off1 = p1 < 0 ? 0 : (cell1*naux+k0+k)*npair + pair_loc[p1];
            for (j = 0; j < dj; j++) {
            for (i = 0; i < di; i++) {
                value = buf[(k*dj+j)*di+i];
                eri[off+i*dj+j] += phases[0] * value;
                if (p1 >= 0) {
                    eri[off1+j*di+i] += phases[1] * value;
                }
            } }
        }
    }
}

/* Each task is one unique physical pair (i[0],j[R]). shls selects i and j
 * in independent molecular copies. Integer translations R and lattice rows a
 * define the Cartesian translation R.a. rows selects its separation-bin row
 * in rcut, whose auxiliary-type index is supplied by aux_map.
 *
 * Auxiliary images k[L] are enumerated in a bounding box about the diffuse
 * Gaussian product center, then tested against the shell-specific sphere.
 * For the reversed pair (j[0],i[-R]), the same integral contributes at L-R
 * with the AO axes transposed. Distinct groups own disjoint folded reversal
 * orbits, so workers write without locks even for self-reversing BvK pairs.
 *
 * The caller zeroes out. Return zero on success, one on allocation failure.
 */
int PBCsrsdf_sr3c_drv(CINTIntegralFunction *intor, void *out, size_t npair, int naux,
                       ptrdiff_t *pair_loc, ptrdiff_t *task_loc,
                       ptrdiff_t *pair_ids, int *shls, ptrdiff_t *translations,
                       double complex *phases, ptrdiff_t *rows, int ngroups,
                       ptrdiff_t *kmesh, double *a, double *b, double *exps,
                       double *rcut, int naux_type, int *aux_map,
                       int aux_sh0, int naux_sh, int *ao_loc, CINTOpt *cintopt,
                       int *atm, int natm, int *bas, int nbas,
                       double *env, int nenv)
{
    if (ngroups == 0 || npair == 0 || naux == 0) {
        return 0;
    }
    int n, ish, dimax = 0, dkmax = 0;
    int ao_nbas = aux_sh0 / 2;
    for (ish = 0; ish < ao_nbas; ish++) {
        dimax = MAX(dimax, ao_loc[ish+1]-ao_loc[ish]);
    }
    for (ish = aux_sh0; ish < aux_sh0+naux_sh; ish++) {
        dkmax = MAX(dkmax, ao_loc[ish+1]-ao_loc[ish]);
    }
    int shls_slice[6] = {0, ao_nbas, ao_nbas, aux_sh0,
               aux_sh0, aux_sh0+naux_sh};
    size_t cache_size = GTOmax_cache_size(intor, shls_slice, 3,
                       atm, natm, bas, nbas, env);
    size_t buf_size = (size_t)dimax * dimax * dkmax;
    double bnorm[3];
    for (n = 0; n < 3; n++) {
        bnorm[n] = sqrt(b[n]*b[n] + b[3+n]*b[3+n] + b[6+n]*b[6+n]);
    }
    int error = 0;

#pragma omp parallel
{
    double *env_loc = malloc(sizeof(double) * nenv);
    double *buf = malloc(sizeof(double) * (buf_size + cache_size));
    int failed = env_loc == NULL || buf == NULL;
    if (failed) {
#pragma omp atomic write
        error = 1;
    } else {
        memcpy(env_loc, env, sizeof(double) * nenv);
    }
    double *cache = failed ? NULL : buf + buf_size;
    int group, task_shls[3];
    int ish, jsh, ksh, ia, ja, ka, ip, jp, kp;
    int di, dj, dk, k0, n, axis;
    ptrdiff_t task, p, p1, L[3], L1[3], lo[3], hi[3];
    ptrdiff_t *R;
    double P[3], shift[3], delta[3], frac, radius, r2, d2, eij;
    double *cuts;
    double complex *phase;
    size_t cell, cell1;

#pragma omp for schedule(dynamic)
    for (group = 0; group < ngroups; group++) {
        if (failed) {
            continue;
        }
        for (task = task_loc[group]; task < task_loc[group+1]; task++) {
            ish = shls[task*2];
            jsh = shls[task*2+1];
            ia = bas[ish*BAS_SLOTS+ATOM_OF];
            ja = bas[jsh*BAS_SLOTS+ATOM_OF];
            ip = atm[ia*ATM_SLOTS+PTR_COORD];
            jp = atm[ja*ATM_SLOTS+PTR_COORD];
            R = translations + task*3;
            eij = exps[ish] + exps[jsh-ao_nbas];
            for (n = 0; n < 3; n++) {
                shift[n] = R[0]*a[n] + R[1]*a[3+n] + R[2]*a[6+n];
                env_loc[jp+n] = env[jp+n] + shift[n];
                P[n] = (exps[ish]*env[ip+n]
                    + exps[jsh-ao_nbas]*env_loc[jp+n]) / eij;
            }
            task_shls[0] = ish;
            task_shls[1] = jsh;
            di = ao_loc[ish+1] - ao_loc[ish];
            dj = ao_loc[jsh+1] - ao_loc[jsh];
            p = pair_ids[task*2];
            p1 = pair_ids[task*2+1];
            phase = phases == NULL ? NULL : phases + task*2;
            cuts = rcut + rows[task]*naux_type;
            for (ksh = aux_sh0; ksh < aux_sh0+naux_sh; ksh++) {
                radius = cuts[aux_map[ksh-aux_sh0]];
                if (radius == 0) {
                    continue;
                }
                r2 = radius * radius;
                ka = bas[ksh*BAS_SLOTS+ATOM_OF];
                kp = atm[ka*ATM_SLOTS+PTR_COORD];
                for (n = 0; n < 3; n++) {
                    delta[n] = P[n] - env[kp+n];
                }
                for (axis = 0; axis < 3; axis++) {
                    frac = delta[0]*b[axis] + delta[1]*b[3+axis]
                       + delta[2]*b[6+axis];
                    lo[axis] = (ptrdiff_t)ceil(frac-radius*bnorm[axis]);
                    hi[axis] = (ptrdiff_t)floor(frac+radius*bnorm[axis]);
                }
                task_shls[2] = ksh;
                dk = ao_loc[ksh+1] - ao_loc[ksh];
                k0 = ao_loc[ksh] - ao_loc[aux_sh0];
                for (L[0] = lo[0]; L[0] <= hi[0]; L[0]++) {
                for (L[1] = lo[1]; L[1] <= hi[1]; L[1]++) {
                for (L[2] = lo[2]; L[2] <= hi[2]; L[2]++) {
                    d2 = 0;
                    for (n = 0; n < 3; n++) {
                        shift[n] = L[0]*a[n] + L[1]*a[3+n] + L[2]*a[6+n];
                        env_loc[kp+n] = env[kp+n] + shift[n];
                        d2 += (shift[n]-delta[n]) * (shift[n]-delta[n]);
                        L1[n] = L[n] - R[n];
                    }
                    if (d2 > r2) {
                        continue;
                    }
                    if (!(*intor)(buf, NULL, task_shls,
                        atm, natm, bas, nbas, env_loc,
                        cintopt, cache)) {
                        continue;
                    }
                    cell = _cell_id(L, kmesh);
                    cell1 = p1 < 0 ? 0 : _cell_id(L1, kmesh);
                    _scatter(out, buf, npair, naux, cell, cell1,
                         p, p1, pair_loc, k0, di, dj, dk, phase);
                } } }
            }
        }
    }
    free(buf);
    free(env_loc);
}
    return error;
}


#define BLOCK_SIZE      104

/* Accumulate a C-order LR block (naux,nwork) into selected output columns.
 * columns maps output columns to work columns, or NULL for the identity.
 * An optional conjugate output receives conj(block[:,reverse[columns]])
 * times phase[columns]. NULL reverse selects the original columns; NULL
 * phase selects unit phases. real_block discards forward imaginary parts at
 * self-conjugate unshifted q-points. real_output selects double outputs.
 * Each auxiliary row is independent, so no temporary matrices or locks are
 * needed. All outputs have C-order shape (naux,ncol).
 */
void PBCsrsdf_ft_scatter(void *out, void *out_conj,
                           const double complex *block,
                           const ptrdiff_t *columns, const ptrdiff_t *reverse,
                           const double complex *phase,
                           size_t naux, size_t nwork, size_t ncol,
                           int real_output, int real_block)
{
    if (naux == 0 || ncol == 0) {
        return;
    }
#pragma omp parallel for schedule(static)
    for (size_t a = 0; a < naux; a++) {
        const double complex *row = block + a*nwork;
        if (real_output) {
            double *forward = (double *)out + a*ncol;
            double *backward = out_conj == NULL ? NULL : (double *)out_conj + a*ncol;
            for (size_t c = 0; c < ncol; c++) {
                ptrdiff_t p = columns == NULL ? c : columns[c];
                forward[c] += creal(row[p]);
                if (backward != NULL) {
                    double complex value = conj(row[reverse == NULL ? p : reverse[p]]);
                    if (phase != NULL) {
                        value *= phase[p];
                    }
                    backward[c] += creal(value);
                }
            }
        } else {
            double complex *forward = (double complex *)out + a*ncol;
            double complex *backward = out_conj == NULL ? NULL : (double complex *)out_conj + a*ncol;
            for (size_t c = 0; c < ncol; c++) {
                ptrdiff_t p = columns == NULL ? c : columns[c];
                forward[c] += real_block ? creal(row[p]) : row[p];
                if (backward != NULL) {
                    double complex value = conj(row[reverse == NULL ? p : reverse[p]]);
                    if (phase != NULL) {
                        value *= phase[p];
                    }
                    backward[c] += value;
                }
            }
        }
    }
}

/* Scratch bound shared by all physical images in a reciprocal-vector block. */
static size_t _max_cache_size(FPtrIntor intor, FPtr_eval_gz eval_gz,
                              double *Gv, int nGv, int block_size,
                              int *atm, int natm, int *bas, int nbas, double *env)
{
        int gs[3] = {0, 0, 0};
        int shls[2];
        int ish;
        size_t cache_size, max_size = 0;
        for (ish = 0; ish < nbas; ish++) {
                shls[0] = ish;
                shls[1] = ish;
                cache_size = (*intor)(NULL, NULL, shls, NULL, eval_gz,
                                      1., Gv, NULL, NULL, gs, nGv, block_size,
                                      atm, natm, bas, nbas, env, NULL);
                max_size = MAX(max_size, cache_size);
        }
        return max_size * block_size;
}

/* Each task evaluates one symmetry-unique isolated shell pair (i, j, R).
 * shls stores i in the first molecular copy and j in the second copy.
 * Ls stores Cartesian translations of j, in Bohr. pair_ids gives the two
 * folded output connections, with -1 for an absent reversal (i == j, R == 0).
 * Tasks in [task_loc[g], task_loc[g+1]) share one folded reversal orbit.
 * Distinct groups own disjoint output blocks, including self-reversing pairs.
 *
 * Gv is the Cartesian (G+q) array in structure-of-arrays order. The packed
 * complex output has C-order shape (nGv, npair), with the AO on j varying
 * fastest in each shell block. The caller zeroes the output before entry.
 * phases[2*t:2*t+2] contains the image twist phases for the forward and
 * reversed products. NULL selects unit phases for an unshifted mesh.
 * Return zero on success and one if thread-local allocation fails.
 */
int PBCsrsdf_ft_drv(FPtrIntor intor, FPtr_eval_gz eval_gz,
                      double complex *out, size_t npair,
                      ptrdiff_t *pair_loc, ptrdiff_t *task_loc,
                      ptrdiff_t *pair_ids, int *shls, double *Ls,
                      double complex *phases, int ngroups, int *ao_loc,
                      double *Gv, int nGv, int *atm, int natm,
                      int *bas, int nbas, double *env, int nenv)
{
    if (ngroups == 0 || nGv == 0 || npair == 0) {
        return 0;
    }
    int block_size = MIN(BLOCK_SIZE, nGv);
    int ish, di, dimax = 0;
    for (ish = 0; ish < nbas; ish++) {
        di = ao_loc[ish+1] - ao_loc[ish];
        dimax = MAX(dimax, di);
    }
    size_t cache_size = _max_cache_size(intor, eval_gz, Gv, nGv, block_size,
                      atm, natm, bas, nbas, env);
    size_t buf_size = (size_t)dimax * dimax * block_size;
    int error = 0;

#pragma omp parallel
{
    double *env_loc = malloc(sizeof(double) * nenv);
    double *buf = malloc(sizeof(double) * (buf_size*2 + cache_size + block_size*2));
    int failed = env_loc == NULL || buf == NULL;
    if (failed) {
#pragma omp atomic write
        error = 1;
    } else {
        memcpy(env_loc, env, sizeof(double) * nenv);
    }
    double *bufR = buf;
    double *bufI = failed ? NULL : bufR + buf_size;
    double *cache = failed ? NULL : bufI + buf_size;
    double complex *phaseG = failed ? NULL : (double complex *)(cache + cache_size);
    int gs[3] = {0, 0, 0};
    int group, grid0, grid1, dg, task_shls[2];
    int i, j, n, ish, jsh, di, dj, ja, jp;
    ptrdiff_t t, p, p1;
    size_t off, off1;
    double *R;
    double angle;
    double complex phase, phase1, value;

#pragma omp for schedule(dynamic)
    for (group = 0; group < ngroups; group++) {
        if (failed) {
            continue;
        }
        for (grid0 = 0; grid0 < nGv; grid0 += block_size) {
            grid1 = MIN(grid0+block_size, nGv);
            dg = grid1 - grid0;
            for (t = task_loc[group]; t < task_loc[group+1]; t++) {
                ish = shls[t*2];
                jsh = shls[t*2+1];
                task_shls[0] = ish;
                task_shls[1] = jsh;
                di = ao_loc[ish+1] - ao_loc[ish];
                dj = ao_loc[jsh+1] - ao_loc[jsh];
                ja = bas[jsh*BAS_SLOTS+ATOM_OF];
                jp = atm[ja*ATM_SLOTS+PTR_COORD];
                R = Ls + t*3;
                for (n = 0; n < 3; n++) {
                    env_loc[jp+n] = env[jp+n] + R[n];
                }
                NPdset0(bufR, di*dj*dg);
                NPdset0(bufI, di*dj*dg);
                if (!(*intor)(bufR, bufI, task_shls, NULL, eval_gz,
                        1., Gv+grid0, NULL, NULL, gs, nGv, dg,
                        atm, natm, bas, nbas, env_loc, cache)) {
                    continue;
                }
                p = pair_ids[t*2];
                p1 = pair_ids[t*2+1];
                off = pair_loc[p];
                phase = phases == NULL ? 1. : phases[t*2];
                off1 = 0;
                if (p1 >= 0) {
                    off1 = pair_loc[p1];
                    phase1 = phases == NULL ? 1. : phases[t*2+1];
                    for (n = 0; n < dg; n++) {
                        angle = Gv[grid0+n] * R[0]
                            + Gv[nGv+grid0+n] * R[1]
                            + Gv[nGv*2+grid0+n] * R[2];
                        phaseG[n] = phase1 * (cos(angle) + sin(angle)*_Complex_I);
                    }
                }
                for (j = 0; j < dj; j++) {
                for (i = 0; i < di; i++) {
                    for (n = 0; n < dg; n++) {
                        value = bufR[(j*di+i)*dg+n]
                            + bufI[(j*di+i)*dg+n]*_Complex_I;
                        out[(grid0+n)*npair+off+i*dj+j] += phase * value;
                        if (p1 >= 0) {
                            out[(grid0+n)*npair+off1+j*di+i] += phaseG[n] * value;
                        }
                    }
                } }
            }
        }
    }
    free(buf);
    free(env_loc);
}
    return error;
}
