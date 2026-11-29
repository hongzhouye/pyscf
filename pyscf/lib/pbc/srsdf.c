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
 * Sparse RSDF (SRSDF) factors: packing, Fourier transform of AO pairs to and
 * from k-space, and exchange contractions of the k-space factors
 */

#include <stddef.h>
#include <stdlib.h>
#include <complex.h>
#include <string.h>
#include "config.h"
#include "vhf/fblas.h"

void zherk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double complex *a, const int *lda,
            const double *beta, double complex *c, const int *ldc);

/* Complex product without the C99 checks of infinities (__muldc3) */
static inline double complex _zmul(double complex a, double complex b)
{
        double ar = creal(a);
        double ai = cimag(a);
        double br = creal(b);
        double bi = cimag(b);
        return (ar * br - ai * bi) + (ar * bi + ai * br) * _Complex_I;
}

/* Reconstruct directed factors and pack them by shell group.
 *
 * Args:
 *     data, back: C-order compact arrays (naux,ncol). Columns >= ncol select
 *         conjugated values from back; other columns select data.
 *     columns, phase: Source columns and optional complex symmetry phases in
 *         group/cell/AO-pair order.
 *     loc: Offsets of the shell groups per auxiliary row.
 *     nij: AO-pair count per shell group.
 *     real_input, real_output: Select double rather than double complex.
 * Returns:
 *     Writes out, with each shell group stored as (ncell,naux,nij).
 */
void PBCsrsdf_pack(void *out, const void *data, const void *back,
                         const ptrdiff_t *columns, const double complex *phase,
                         const size_t *loc, const int *nij,
                         size_t ngroups, size_t naux, size_t ncol,
                         int real_input, int real_output)
{
#pragma omp parallel for collapse(2) schedule(static)
        for (size_t g = 0; g < ngroups; g++) {
                for (size_t a = 0; a < naux; a++) {
                        size_t start = loc[g];
                        size_t width = nij[g];
                        size_t base = loc[g]*naux;
                        for (size_t p0 = start, cell = 0; p0 < loc[g+1];
                             p0 += width, cell++) {
                                size_t dest0 = base + (cell*naux+a)*width;
                                for (size_t ij = 0; ij < width; ij++) {
                                        size_t p = p0+ij;
                                        size_t c = columns[p];
                                        const void *source = c < ncol ? data : back;
                                        int reverse = c >= ncol;
                                        if (reverse) c -= ncol;
                                        double complex value;
                                        if (real_input) {
                                                value = ((const double *)source)[a*ncol+c];
                                        } else {
                                                value = ((const double complex *)source)[a*ncol+c];
                                                if (reverse) value = conj(value);
                                        }
                                        if (phase != NULL) value = _zmul(value, phase[p]);
                                        if (real_output) {
                                                ((double *)out)[dest0+ij] = creal(value);
                                        } else {
                                                ((double complex *)out)[dest0+ij] = value;
                                        }
                                }
                        }
                }
        }
}

#define MBLK    2048

static inline double complex _source(const void *data, const void *back,
                                     ptrdiff_t c, size_t row, size_t ncompact,
                                     int real_input)
{
        if (real_input) {
                if (c < (ptrdiff_t)ncompact) {
                        return ((const double *)data)[row*ncompact+c];
                } else {
                        return ((const double *)back)[row*ncompact+c-ncompact];
                }
        } else {
                if (c < (ptrdiff_t)ncompact) {
                        return ((const double complex *)data)[row*ncompact+c];
                } else {
                        return conj(((const double complex *)back)[row*ncompact+c-ncompact]);
                }
        }
}

/* Tasks of (shell group, row block). Each block has at most MBLK entries. */
static size_t _make_tasks(int **ptask_g, int **ptask_r0, int **ptask_r1,
                          const int *nij, int ngroups, int nrow, int mblk)
{
        size_t ntasks = 0;
        int g, r0, rblk;
        for (g = 0; g < ngroups; g++) {
                rblk = mblk / nij[g];
                if (rblk < 1) rblk = 1;
                ntasks += (nrow + rblk - 1) / rblk;
        }
        int *task_g = malloc(sizeof(int) * (ntasks*3+1));
        int *task_r0 = task_g + ntasks;
        int *task_r1 = task_r0 + ntasks;
        size_t n = 0;
        for (g = 0; g < ngroups; g++) {
                rblk = mblk / nij[g];
                if (rblk < 1) rblk = 1;
                for (r0 = 0; r0 < nrow; r0 += rblk) {
                        task_g[n] = g;
                        task_r0[n] = r0;
                        task_r1[n] = r0 + rblk < nrow ? r0 + rblk : nrow;
                        n++;
                }
        }
        *ptask_g = task_g;
        *ptask_r0 = task_r0;
        *ptask_r1 = task_r1;
        return ntasks;
}

static void _max_sizes(int *nij_max, int *ncell_max, const int *nij,
                       const ptrdiff_t *cell_loc, int ngroups)
{
        int g, n;
        *nij_max = 1;
        *ncell_max = 1;
        for (g = 0; g < ngroups; g++) {
                if (nij[g] > *nij_max) *nij_max = nij[g];
                n = cell_loc[g+1] - cell_loc[g];
                if (n > *ncell_max) *ncell_max = n;
        }
}

/* PBCsrsdf_pair_ft at the Gamma point, where the transform has no phases:
 * the sum over cells, by explicit loops over the rows with all shell groups
 * of a row in cache. */
static void _pair_ft_gamma(void *out, const void *data, const void *back,
                           const ptrdiff_t *columns, const double complex *symphase,
                           const ptrdiff_t *loc, const int *nij, const int *shls,
                           const ptrdiff_t *cell_loc, int nrow, int ncompact, int nao,
                           int ngroups, int real_input, int real_output)
{
        size_t Nao = nao;
        size_t nao2 = Nao * Nao;
#pragma omp parallel
{
        int r, g, c, ij;
#pragma omp for schedule(dynamic, 1)
        for (r = 0; r < nrow; r++) {
        for (g = 0; g < ngroups; g++) {
                int dij = nij[g];
                int dj = shls[4*g+3] - shls[4*g+2];
                size_t i0 = shls[4*g];
                size_t j0 = shls[4*g+2];
                int ncell = cell_loc[g+1] - cell_loc[g];
                ptrdiff_t e0 = loc[g];
                for (ij = 0; ij < dij; ij++) {
                        size_t dest = r*nao2 + (i0+ij/dj)*Nao + j0+ij%dj;
                        if (real_output) {
                                double s = 0;
                                for (c = 0; c < ncell; c++) {
                                        ptrdiff_t e = e0 + c * dij + ij;
                                        double x = creal(_source(data, back, columns[e],
                                                                 r, ncompact, 1));
                                        if (symphase != NULL) x *= creal(symphase[e]);
                                        s += x;
                                }
                                ((double *)out)[dest] = s;
                        } else {
                                double complex s = 0;
                                for (c = 0; c < ncell; c++) {
                                        ptrdiff_t e = e0 + c * dij + ij;
                                        double complex x = _source(data, back, columns[e],
                                                                   r, ncompact, real_input);
                                        if (symphase != NULL) x = _zmul(x, symphase[e]);
                                        s += x;
                                }
                                ((double complex *)out)[dest] = s;
                        }
                }
        } }
}
}

/* Fourier transform compact AO-pair rows to dense k-space matrices
 *
 *     out[k,r,mu,nu] = sum_m kphase[k,m] X[r,(mu,nu+m)]
 *
 * Args:
 *     data, back: C-order compact arrays (nrow,ncompact). X of the packed
 *         entry e is data[r,columns[e]], or conj(back[r,columns[e]-ncompact])
 *         for columns[e] >= ncompact, times symphase[e] when symphase is
 *         given. symphase is real for real input.
 *     loc, nij, shls: The packed entries of shell group g are
 *         loc[g]:loc[g+1], ordered by (cell, ij), for the AO pairs
 *         (shls[4*g]:shls[4*g+1], shls[4*g+2]:shls[4*g+3]).
 *     cell_ids, cell_loc: BvK cells cell_ids[cell_loc[g]:cell_loc[g+1]] of
 *         group g, as indices of the C-order k-mesh.
 *     kphase: (nk,nmesh) phases exp(1j k.T_m), or NULL for the Gamma point,
 *         where nk = 1 and the cells are summed.
 *     real_input, real_output: Select double rather than double complex.
 *         real_output requires real_input and the Gamma point.
 * Returns:
 *     Writes the blocks of the shell groups in out (nk,nrow,nao,nao).
 */
void PBCsrsdf_pair_ft(void *out, const void *data, const void *back,
                       const ptrdiff_t *columns, const double complex *symphase,
                       const ptrdiff_t *loc, const int *nij, const int *shls,
                       const int *cell_ids, const ptrdiff_t *cell_loc,
                       const double complex *kphase, int nk, int nmesh,
                       int nrow, int ncompact, int nao, int ngroups,
                       int real_input, int real_output)
{
        if (ngroups == 0 || nrow == 0 || nk == 0) {
                return;
        }
        if (kphase == NULL) {
                _pair_ft_gamma(out, data, back, columns, symphase, loc, nij, shls,
                               cell_loc, nrow, ncompact, nao, ngroups, real_input,
                               real_output);
                return;
        }
        int mblk = MBLK;
        if (nmesh > 64) {
                // Smaller blocks bound the per-thread results of large k-meshes
                mblk = MBLK * 64 / nmesh;
                if (mblk < 256) mblk = 256;
        }
        int *task_g, *task_r0, *task_r1;
        size_t ntasks = _make_tasks(&task_g, &task_r0, &task_r1, nij, ngroups, nrow, mblk);
        int nij_max, ncell_max;
        _max_sizes(&nij_max, &ncell_max, nij, cell_loc, ngroups);
        size_t mmax = mblk > nij_max ? mblk : nij_max;
        size_t Nao = nao;
        size_t Nrow = nrow;

#pragma omp parallel
{
        double complex *buf = malloc(sizeof(double complex) * ncell_max * mmax);
        double complex *res = malloc(sizeof(double complex) * nk * mmax);
        double complex *pk = malloc(sizeof(double complex) * nk * ncell_max);
        const char TRANS_N = 'N';
        const double D0 = 0;
        const double D1 = 1;
        const double complex Z0 = 0;
        const double complex Z1 = 1;
        size_t t;
#pragma omp for schedule(dynamic, 4)
        for (t = 0; t < ntasks; t++) {
                int g = task_g[t];
                int r0 = task_r0[t];
                int nr = task_r1[t] - r0;
                int dij = nij[g];
                int dj = shls[4*g+3] - shls[4*g+2];
                size_t i0 = shls[4*g];
                size_t j0 = shls[4*g+2];
                int ncell = cell_loc[g+1] - cell_loc[g];
                const int *cells = cell_ids + cell_loc[g];
                ptrdiff_t e0 = loc[g];
                int m = nr * dij;
                int c, r, ij, k;
                size_t i, j, dest;

                if (real_input) {
                        // Real factors times complex phases: one dgemm on the
                        // stacked real and imaginary parts of the phases.
                        double *bufr = (double *)buf;
                        double *pkr = (double *)pk;
                        double *resr = (double *)res;
                        int nk2 = nk * 2;
                        for (c = 0; c < ncell; c++) {
                        for (r = 0; r < nr; r++) {
                        for (ij = 0; ij < dij; ij++) {
                                ptrdiff_t e = e0 + c * dij + ij;
                                double s = creal(_source(data, back, columns[e],
                                                         r0+r, ncompact, 1));
                                if (symphase != NULL) s *= creal(symphase[e]);
                                bufr[c*(size_t)m + r*dij + ij] = s;
                        } } }
                        for (k = 0; k < nk; k++) {
                        for (c = 0; c < ncell; c++) {
                                double complex p = kphase[k*(size_t)nmesh + cells[c]];
                                pkr[k*(size_t)ncell + c] = creal(p);
                                pkr[(k+nk)*(size_t)ncell + c] = cimag(p);
                        } }
                        dgemm_(&TRANS_N, &TRANS_N, &m, &nk2, &ncell,
                               &D1, bufr, &m, pkr, &ncell, &D0, resr, &m);
                        for (k = 0; k < nk; k++) {
                        for (r = 0; r < nr; r++) {
                        for (ij = 0; ij < dij; ij++) {
                                i = ij / dj;
                                j = ij % dj;
                                dest = (((size_t)k*Nrow + r0+r)*Nao + i0+i)*Nao + j0+j;
                                size_t src = k*(size_t)m + r*dij + ij;
                                ((double complex *)out)[dest] = resr[src]
                                        + resr[src+(size_t)nk*m] * _Complex_I;
                        } } }
                } else {
                        for (c = 0; c < ncell; c++) {
                        for (r = 0; r < nr; r++) {
                        for (ij = 0; ij < dij; ij++) {
                                ptrdiff_t e = e0 + c * dij + ij;
                                double complex s = _source(data, back, columns[e],
                                                           r0+r, ncompact, 0);
                                if (symphase != NULL) s = _zmul(s, symphase[e]);
                                buf[c*(size_t)m + r*dij + ij] = s;
                        } } }
                        for (k = 0; k < nk; k++) {
                        for (c = 0; c < ncell; c++) {
                                pk[k*(size_t)ncell + c] = kphase[k*(size_t)nmesh + cells[c]];
                        } }
                        zgemm_(&TRANS_N, &TRANS_N, &m, &nk, &ncell,
                               &Z1, buf, &m, pk, &ncell, &Z0, res, &m);
                        for (k = 0; k < nk; k++) {
                        for (r = 0; r < nr; r++) {
                        for (ij = 0; ij < dij; ij++) {
                                i = ij / dj;
                                j = ij % dj;
                                dest = (((size_t)k*Nrow + r0+r)*Nao + i0+i)*Nao + j0+j;
                                ((double complex *)out)[dest] = res[k*(size_t)m + r*dij + ij];
                        } } }
                }
        }
        free(buf);
        free(res);
        free(pk);
}
        free(task_g);
}

/* Adjoint of PBCsrsdf_pair_ft, without the conjugation of back
 *
 *     Y[r,e] = conj(symphase[e]) sum_k conj(kphase[k,m]) dense[k,r,mu,nu]
 *
 * for the packed entry e of the AO pair (mu,nu+m). Y of the entries with
 * reverse[e] are written to rev[r,columns[e]], the others to fwd.
 *
 * Args:
 *     dense: C-order array (nk,nrow,nao,nao), complex unless real_input.
 *     columns: Compact columns (< ncompact) of the packed entries.
 *     kphase: (nk,nmesh) phases, or NULL for the Gamma point.
 *     real_input, real_output: real_output requires real_input, the Gamma
 *         point and no symphase.
 *     See PBCsrsdf_pair_ft for the other arguments.
 * Returns:
 *     Writes fwd and rev (nrow,ncompact).
 */
void PBCsrsdf_pair_ift(void *fwd, void *rev, const void *dense,
                        const ptrdiff_t *columns, const char *reverse,
                        const double complex *symphase,
                        const ptrdiff_t *loc, const int *nij, const int *shls,
                        const int *cell_ids, const ptrdiff_t *cell_loc,
                        const double complex *kphase, int nk, int nmesh,
                        int nrow, int ncompact, int nao, int ngroups,
                        int real_input, int real_output)
{
        if (ngroups == 0 || nrow == 0 || nk == 0) {
                return;
        }
        int *task_g, *task_r0, *task_r1;
        size_t ntasks = _make_tasks(&task_g, &task_r0, &task_r1, nij, ngroups, nrow, MBLK);
        int nij_max, ncell_max;
        _max_sizes(&nij_max, &ncell_max, nij, cell_loc, ngroups);
        size_t mmax = MBLK > nij_max ? MBLK : nij_max;
        size_t Nao = nao;
        size_t Nrow = nrow;

#pragma omp parallel
{
        double complex *buf = NULL;
        double complex *res = NULL;
        double complex *pk = NULL;
        if (kphase != NULL) {
                buf = malloc(sizeof(double complex) * nk * mmax);
                res = malloc(sizeof(double complex) * ncell_max * mmax);
                pk = malloc(sizeof(double complex) * nk * ncell_max);
        }
        const char TRANS_N = 'N';
        const char TRANS_C = 'C';
        const double complex Z0 = 0;
        const double complex Z1 = 1;
        size_t t;
#pragma omp for schedule(dynamic, 4)
        for (t = 0; t < ntasks; t++) {
                int g = task_g[t];
                int r0 = task_r0[t];
                int nr = task_r1[t] - r0;
                int dij = nij[g];
                int dj = shls[4*g+3] - shls[4*g+2];
                size_t i0 = shls[4*g];
                size_t j0 = shls[4*g+2];
                int ncell = cell_loc[g+1] - cell_loc[g];
                const int *cells = cell_ids + cell_loc[g];
                ptrdiff_t e0 = loc[g];
                int m = nr * dij;
                int c, r, ij, k;
                size_t i, j;

                if (kphase != NULL) {
                        for (k = 0; k < nk; k++) {
                        for (r = 0; r < nr; r++) {
                        for (ij = 0; ij < dij; ij++) {
                                i = ij / dj;
                                j = ij % dj;
                                size_t src = (((size_t)k*Nrow + r0+r)*Nao + i0+i)*Nao + j0+j;
                                buf[k*(size_t)m + r*dij + ij] = ((const double complex *)dense)[src];
                        } } }
                        for (k = 0; k < nk; k++) {
                        for (c = 0; c < ncell; c++) {
                                pk[k*(size_t)ncell + c] = kphase[k*(size_t)nmesh + cells[c]];
                        } }
                        zgemm_(&TRANS_N, &TRANS_C, &m, &ncell, &nk,
                               &Z1, buf, &m, pk, &ncell, &Z0, res, &m);
                }
                for (c = 0; c < ncell; c++) {
                for (r = 0; r < nr; r++) {
                for (ij = 0; ij < dij; ij++) {
                        ptrdiff_t e = e0 + c * dij + ij;
                        size_t dest = (r0+r) * (size_t)ncompact + columns[e];
                        void *target = reverse[e] ? rev : fwd;
                        if (kphase == NULL) {
                                i = ij / dj;
                                j = ij % dj;
                                size_t src = ((r0+r)*Nao + i0+i)*Nao + j0+j;
                                if (real_output) {
                                        ((double *)target)[dest] = ((const double *)dense)[src];
                                        continue;
                                }
                                double complex v = real_input ? ((const double *)dense)[src]
                                        : ((const double complex *)dense)[src];
                                if (symphase != NULL) v = _zmul(v, conj(symphase[e]));
                                ((double complex *)target)[dest] = v;
                        } else {
                                double complex v = res[c*(size_t)m + r*dij + ij];
                                if (symphase != NULL) v = _zmul(v, conj(symphase[e]));
                                ((double complex *)target)[dest] = v;
                        }
                } } }
        }
        free(buf);
        free(res);
        free(pk);
}
        free(task_g);
}

// Rows of factors are copied to thread-local storage in chunks of at most
// CHUNK numbers
#define CHUNK   131072

/* vk += K, by atomic updates. With herm, K is column-major and only its upper
 * triangle is given (zherk/dsyrk output), and conjugate adds conj(K).
 * Otherwise K is row-major. */
static void _add_k(void *vk, const void *kbuf, int n, int herm, int conjugate, int real)
{
        size_t a, b;
        size_t N = n;
        if (real) {
                double *out = vk;
                const double *k = kbuf;
                double v;
                for (a = 0; a < N; a++) {
                for (b = 0; b < N; b++) {
                        if (!herm) {
                                v = k[a*N+b];
                        } else {
                                v = a <= b ? k[a+b*N] : k[b+a*N];
                        }
#pragma omp atomic
                        out[a*N+b] += v;
                } }
        } else {
                double *out = vk;
                const double complex *k = kbuf;
                double complex v;
                for (a = 0; a < N; a++) {
                for (b = 0; b < N; b++) {
                        if (!herm) {
                                v = k[a*N+b];
                        } else {
                                v = a <= b ? k[a+b*N] : conj(k[b+a*N]);
                                if (conjugate) v = conj(v);
                        }
                        double vr = creal(v);
                        double vi = cimag(v);
#pragma omp atomic
                        out[2*(a*N+b)  ] += vr;
#pragma omp atomic
                        out[2*(a*N+b)+1] += vi;
                } }
        }
}

/* Y'[mu,p,nu] = Y[p,mu,nu] for the np rows of a chunk */
static void _transpose_rows(void *dst, const void *src, int np, int nao, size_t esize)
{
        size_t N = nao;
        size_t P = np;
        size_t p, mu;
        for (mu = 0; mu < N; mu++) {
        for (p = 0; p < P; p++) {
                memcpy((char *)dst + (mu*P + p)*N*esize,
                       (const char *)src + (p*N + mu)*N*esize, N*esize);
        } }
}

/* Exchange contributions of the dense k-space factors of one block
 *
 * For the factors Y = blocks[k] (nrow,nao,nao) from the source k-point
 * s = src[k] to the target k-point t = tgt[k], and for each density set i,
 *
 *     vk[i,t] += sum_p Y[p] D[i,s] Y[p]^H
 *     vk[i,s] += sum_p Y[p]^H D[i,t] Y[p]          (only when t != s)
 *
 * With MOs, D = C C^H, and the contributions sum_p (Y[p] C) (Y[p] C)^H are
 * evaluated by one GEMM and one rank-k update.
 *
 * Args:
 *     vk: (nset,nkpts,nao,nao), accumulated.
 *     blocks: (nk,nrow,nao,nao) factors.
 *     src, tgt: (nk,) source and target k-point indices of vk and mos/dms.
 *     mos: (nset*nkpts,) pointers to the (nao,nocc) MO coefficients of the
 *         density sets and k-points, or NULL for density matrices.
 *     nocc: (nset*nkpts,) MO counts.
 *     dms: (nset,nkpts,nao,nao) density matrices, used when mos is NULL.
 *     real: double rather than double complex for vk, blocks and mos/dms.
 */
void PBCsrsdf_k_contract(void *vk, const void *blocks, const int *src, const int *tgt,
                          const void **mos, const int *nocc, const void *dms,
                          int nk, int nrow, int nao, int nset, int nkpts, int real)
{
        if (nk == 0 || nrow == 0 || nao == 0 || nset == 0) {
                return;
        }
        size_t Nao = nao;
        size_t nn = Nao * Nao;
        size_t esize = real ? sizeof(double) : sizeof(double complex);
        int pblk = CHUNK / nn;
        if (pblk < 1) pblk = 1;
        if (pblk > nrow) pblk = nrow;
        int nchunk = (nrow + pblk - 1) / pblk;
        int nocc_max = 0;
        int n;
        if (mos != NULL) {
                for (n = 0; n < nset*nkpts; n++) {
                        if (nocc[n] > nocc_max) nocc_max = nocc[n];
                }
        }

#pragma omp parallel
{
        // Rows of a k-point are split only when there are too few k-points
        // for the threads
        int nthreads = omp_get_num_threads();
        int nsplit = (2 * nthreads + nk - 1) / nk;
        if (nsplit > nchunk) nsplit = nchunk;
        int ntasks = nk * nsplit;
        size_t chunk = (size_t)pblk * nn;
        char *yt = malloc(chunk * esize);
        char *work = malloc((mos != NULL ? (size_t)pblk * Nao * nocc_max : chunk) * esize);
        char *kacc = malloc(nn * 2 * nset * esize);
        int *touched = malloc(sizeof(int) * 2 * nset);
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const char TRANS_C = 'C';
        const char UPLO = 'U';
        const double D0 = 0;
        const double D1 = 1;
        const double complex Z0 = 0;
        const double complex Z1 = 1;
        int t;
#pragma omp for schedule(dynamic)
        for (t = 0; t < ntasks; t++) {
                int k = t / nsplit;
                int c0 = (t % nsplit) * nchunk / nsplit;
                int c1 = (t % nsplit + 1) * nchunk / nsplit;
                int s = src[k];
                int g = tgt[k];
                int reverse = g != s;
                int c, i, no, r;
                memset(touched, 0, sizeof(int) * 2 * nset);
                for (c = c0; c < c1; c++) {
                int p0 = c * pblk;
                int np = nrow - p0 < pblk ? nrow - p0 : pblk;
                int m = np * nao;
                const char *y = (const char *)blocks + ((size_t)k * nrow + p0) * nn * esize;
                if (reverse || mos == NULL) {
                        _transpose_rows(yt, y, np, nao, esize);
                }
                for (i = 0; i < nset; i++) {
                        char *k1 = kacc + (size_t)(2*i) * nn * esize;
                        char *k2 = k1 + nn * esize;
                        double beta1 = touched[2*i] ? 1 : 0;
                        double beta2 = touched[2*i+1] ? 1 : 0;
                        double complex zbeta1 = beta1;
                        double complex zbeta2 = beta2;
                        if (mos != NULL) {
                                // W[o,p,mu] = sum_nu Y[p,mu,nu] C[nu,o]; K1 = W^T conj(W)
                                no = nocc[i*nkpts+s];
                                r = no * np;
                                if (no > 0) {
                                        if (real) {
                                                dgemm_(&TRANS_T, &TRANS_T, &m, &no, &nao, &D1,
                                                       (double *)y, &nao, (double *)mos[i*nkpts+s], &no,
                                                       &D0, (double *)work, &m);
                                                dsyrk_(&UPLO, &TRANS_N, &nao, &r, &D1, (double *)work,
                                                       &nao, &beta1, (double *)k1, &nao);
                                        } else {
                                                zgemm_(&TRANS_T, &TRANS_T, &m, &no, &nao, &Z1,
                                                       (double complex *)y, &nao,
                                                       (double complex *)mos[i*nkpts+s], &no, &Z0,
                                                       (double complex *)work, &m);
                                                zherk_(&UPLO, &TRANS_N, &nao, &r, &D1,
                                                       (double complex *)work, &nao, &beta1,
                                                       (double complex *)k1, &nao);
                                        }
                                        touched[2*i] = 1;
                                }
                                // Z[o,p,nu] = sum_mu conj(C[mu,o]) Y[p,mu,nu]; K2 = Z^H Z
                                no = nocc[i*nkpts+g];
                                r = no * np;
                                if (reverse && no > 0) {
                                        if (real) {
                                                dgemm_(&TRANS_N, &TRANS_T, &m, &no, &nao, &D1,
                                                       (double *)yt, &m, (double *)mos[i*nkpts+g], &no,
                                                       &D0, (double *)work, &m);
                                                dsyrk_(&UPLO, &TRANS_N, &nao, &r, &D1, (double *)work,
                                                       &nao, &beta2, (double *)k2, &nao);
                                        } else {
                                                zgemm_(&TRANS_N, &TRANS_C, &m, &no, &nao, &Z1,
                                                       (double complex *)yt, &m,
                                                       (double complex *)mos[i*nkpts+g], &no, &Z0,
                                                       (double complex *)work, &m);
                                                zherk_(&UPLO, &TRANS_N, &nao, &r, &D1,
                                                       (double complex *)work, &nao, &beta2,
                                                       (double complex *)k2, &nao);
                                        }
                                        touched[2*i+1] = 1;
                                }
                        } else {
                                // T[mu,p,sg] = sum_nu Y'[mu,p,nu] D[nu,sg]; K1 = T Y'^H
                                const char *d = (const char *)dms + ((size_t)i*nkpts+s)*nn*esize;
                                if (real) {
                                        dgemm_(&TRANS_N, &TRANS_N, &nao, &m, &nao, &D1, (double *)d,
                                               &nao, (double *)yt, &nao, &D0, (double *)work, &nao);
                                        dgemm_(&TRANS_T, &TRANS_N, &nao, &nao, &m, &D1, (double *)yt,
                                               &m, (double *)work, &m, &beta1, (double *)k1, &nao);
                                } else {
                                        zgemm_(&TRANS_N, &TRANS_N, &nao, &m, &nao, &Z1,
                                               (double complex *)d, &nao, (double complex *)yt, &nao,
                                               &Z0, (double complex *)work, &nao);
                                        zgemm_(&TRANS_C, &TRANS_N, &nao, &nao, &m, &Z1,
                                               (double complex *)yt, &m, (double complex *)work, &m,
                                               &zbeta1, (double complex *)k1, &nao);
                                }
                                touched[2*i] = 1;
                                if (reverse) {
                                        // U[mu,p,lm] = sum_rh D[mu,rh] Y'[rh,p,lm]; K2 = Y'^H U
                                        d = (const char *)dms + ((size_t)i*nkpts+g)*nn*esize;
                                        if (real) {
                                                dgemm_(&TRANS_N, &TRANS_N, &m, &nao, &nao, &D1,
                                                       (double *)yt, &m, (double *)d, &nao, &D0,
                                                       (double *)work, &m);
                                                dgemm_(&TRANS_N, &TRANS_T, &nao, &nao, &m, &D1,
                                                       (double *)work, &nao, (double *)yt, &nao,
                                                       &beta2, (double *)k2, &nao);
                                        } else {
                                                zgemm_(&TRANS_N, &TRANS_N, &m, &nao, &nao, &Z1,
                                                       (double complex *)yt, &m, (double complex *)d,
                                                       &nao, &Z0, (double complex *)work, &m);
                                                zgemm_(&TRANS_N, &TRANS_C, &nao, &nao, &m, &Z1,
                                                       (double complex *)work, &nao,
                                                       (double complex *)yt, &nao, &zbeta2,
                                                       (double complex *)k2, &nao);
                                        }
                                        touched[2*i+1] = 1;
                                }
                        }
                } }
                for (i = 0; i < nset; i++) {
                        char *k1 = kacc + (size_t)(2*i) * nn * esize;
                        int herm = mos != NULL;
                        if (touched[2*i]) {
                                _add_k((char *)vk + ((size_t)i*nkpts+g)*nn*esize, k1, nao,
                                       herm, 0, real);
                        }
                        if (touched[2*i+1]) {
                                _add_k((char *)vk + ((size_t)i*nkpts+s)*nn*esize, k1 + nn*esize,
                                       nao, herm, 1, real);
                        }
                }
        }
        free(yt);
        free(work);
        free(kacc);
        free(touched);
}
}
