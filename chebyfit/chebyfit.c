/* chebyfit.c */

/*
Copyright (c) 2008-2026, Christoph Gohlke
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/*
Any code or documentation derived from this source or its documentation,
including ports, translations, and reimplementations, whether produced by
humans or AI, MUST retain the above copyright notice and the license text.
*/

#define _DOC_ \
"Fit exponential and harmonic functions using Chebyshev polynomials.\n\
\n\
Chebyfit.c is a Python C extension module that provides low level\n\
implementations for the chebyfit package.\n\
\n\
Refer to the chebyfit.py module for a high level API, documentation,\n\
and tests.\n\
\n\
:Author: `Christoph Gohlke <https://www.cgohlke.com>`_\n\
:License: BSD-3-Clause\n\
:Version: 2026.12.6\n\
"

#define _VERSION_ "2026.12.6"

#define PY_SSIZE_T_CLEAN
#define WIN32_LEAN_AND_MEAN
#define NPY_NO_DEPRECATED_API NPY_2_1_API_VERSION

#include "Python.h"
#include <math.h>

/* Py_complex is not exposed in the limited API */
#ifdef Py_LIMITED_API
typedef struct {
    double real;
    double imag;
} Py_complex;
#endif

#include <float.h>
#include <string.h>
#include "numpy/arrayobject.h"

#define MAXCOEF 64  /* maximum number of polynomial coefficients */
#define MAXEXPS 8  /* maximum number of exponential components */
#define PIVOT_TOLERANCE 1.0e-14
#define LAGUERRE_TOLERANCE 1.0e-12
#define LAGUERRE_MAX_ITERATIONS 80
#define LAGUERRE_FRAC_INTERVAL 10

#define ERROR_ARGUMENT -1
#define ERROR_SINGULAR -2
#define ERROR_ROOTS -3
#define ERROR_RATE -4
#define TWOPI 6.283185307179586476925286766559
#ifndef M_PI
#define M_PI 3.1415926535897932384626433832795
#endif

/*****************************************************************************/
/* C functions */

/*
Find single root of complex polynomial using Laguerre's method.
Root is used as initial guess.
*/
static int laguerre(
    const Py_ssize_t numpoly,
    const Py_complex* coeff,
    Py_complex* root)
{
    /* fractional steps break limit cycles */
    static const double frac[] = {
        0.5, 0.25, 0.75, 0.13, 0.38, 0.62, 0.88, 1.0
    };
    Py_complex p, dp, ddp, gg, g, h, f, dx, gpf, gmf;
    Py_ssize_t i, j;
    Py_ssize_t n = numpoly - 1;
    double t, u, err, absx;

    for (i = 0; i < LAGUERRE_MAX_ITERATIONS; i++) {
        /* evaluate polynomial and estimate its rounding error */
        p.real = coeff[n].real;
        p.imag = coeff[n].imag;
        dp.real = dp.imag = ddp.real = ddp.imag = 0.0;
        err = sqrt(p.real * p.real + p.imag * p.imag);
        absx = sqrt(root->real * root->real + root->imag * root->imag);
        for (j = 1; j < numpoly; j++) {
            t = ddp.real;
            ddp.real = t * root->real - ddp.imag * root->imag + 2.0 * dp.real;
            ddp.imag = ddp.imag * root->real + t * root->imag + 2.0 * dp.imag;
            t = dp.real;
            dp.real = t * root->real - dp.imag * root->imag + p.real;
            dp.imag = dp.imag * root->real + t * root->imag + p.imag;
            t = p.real;
            p.real = t * root->real - p.imag * root->imag + coeff[n - j].real;
            p.imag = p.imag * root->real + t * root->imag + coeff[n - j].imag;
            err = sqrt(p.real * p.real + p.imag * p.imag) + absx * err;
        }

        t = p.real * p.real + p.imag * p.imag;
        if (sqrt(t) <= LAGUERRE_TOLERANCE * err) {
            return 0;
        }

        g.real = (dp.real * p.real + dp.imag * p.imag) / t;
        g.imag = (dp.imag * p.real - dp.real * p.imag) / t;

        gg.real = g.real * g.real - g.imag * g.imag;
        gg.imag = g.real * g.imag * 2.0;

        h.real = (n * (gg.real - (ddp.real * p.real + ddp.imag * p.imag) / t)
            - gg.real) * (n - 1);
        h.imag = (n * (gg.imag - (ddp.imag * p.real - ddp.real * p.imag) / t)
            - gg.imag) * (n - 1);

        t = sqrt(h.real * h.real + h.imag * h.imag);
        f.real = sqrt((t + h.real) / 2.0);
        f.imag = sqrt((t - h.real) / 2.0);
        if (h.imag < 0.0) {
            f.imag = -f.imag;
        }

        gpf.real = g.real + f.real;
        gpf.imag = g.imag + f.imag;
        t = gpf.real * gpf.real + gpf.imag * gpf.imag;

        gmf.real = g.real - f.real;
        gmf.imag = g.imag - f.imag;
        u = gmf.real * gmf.real + gmf.imag * gmf.imag;

        if (t > u) {
            if (t == 0.0) return ERROR_ROOTS;
            dx.real = (n * gpf.real) / t;
            dx.imag = (n * -gpf.imag) / t;
        }
        else {
            if (u == 0.0) return ERROR_ROOTS;
            dx.real = (n * gmf.real) / u;
            dx.imag = (n * -gmf.imag) / u;
        }

        if ((i + 1) % LAGUERRE_FRAC_INTERVAL == 0) {
            u = frac[((i + 1) / LAGUERRE_FRAC_INTERVAL - 1) % 8];
            dx.real *= u;
            dx.imag *= u;
        }

        root->real -= dx.real;
        root->imag -= dx.imag;

        t = sqrt(root->real * root->real + root->imag * root->imag);
        if (
            sqrt(dx.real * dx.real + dx.imag * dx.imag) <
            LAGUERRE_TOLERANCE * fmax(t, 1.0))
        {
            return 0;
        }
    }
    return ERROR_ROOTS;
}

/*
Find complex roots of complex polynomial using Laguerre's method.
Coefficients are ordered from smallest to largest power.
Work is a buffer of numpoly complex numbers.
*/
static int polyroots(
    const Py_ssize_t numpoly,
    const Py_complex* coeff,
    Py_complex* work,
    Py_complex* roots)
{
    Py_ssize_t i, j;
    Py_ssize_t n = numpoly;
    Py_complex tc, tt, deflated;
    Py_complex *root;

    memcpy(work, coeff, numpoly * sizeof(Py_complex));

    for (i = 0; i < numpoly - 1; i++) {
        root = &roots[i];

        /* find single root of deflated polynomial */
        root->real = 0.5;
        root->imag = 0.0;
        if (laguerre(n, work, root) != 0) {
            return ERROR_ROOTS;
        }

        /* deflate */
        n--;
        tc = work[n - 1];
        work[n - 1] = work[n];
        for (j = n - 2; j >= 0; j--) {
            tt = tc;
            tc = work[j];
            work[j].real = root->real * work[j + 1].real -
                root->imag * work[j + 1].imag +
                tt.real;
            work[j].imag = root->real * work[j + 1].imag +
                root->imag * work[j + 1].real +
                tt.imag;
        }
    }

    /* polish roots using original polynomial */
    for (i = 0; i < numpoly - 1; i++) {
        root = &roots[i];
        deflated = *root;
        if (laguerre(numpoly, coeff, root) != 0) {
            *root = deflated;
        }
        if (fabs(root->imag) < LAGUERRE_TOLERANCE) {
            root->imag = 0.0;
        }
    }

    return 0;
}

/*
Solve linear equation system A*x = b for x using Gaussian elimination
with pivoting.
Matrix A is of shape (size, size) and is altered.
Vector b is of shape (size) and will contain solution vector x.
*/
static int linsolve(
    const Py_ssize_t size,
    double *matrix,
    double *vector)
{
    double temp, tolerance;
    Py_ssize_t i, j, k, m, ks, ms, ksk, js;

    /* pivot tolerance relative to largest matrix element */
    tolerance = 0.0;
    for (i = 0; i < size * size; i++) {
        temp = fabs(matrix[i]);
        if (!(temp <= tolerance)) {
            tolerance = temp;
        }
    }
    tolerance *= PIVOT_TOLERANCE;

    /* forward solution */
    for (k = 0; k < size; k++) {
        ks = k * size;
        ksk = ks + k;

        /* find maximum coefficient in column */
        m = k;
        temp = fabs(matrix[ks + k]);
        for (i = k + 1; i < size; i++) {
            if (temp < fabs(matrix[i * size + k])) {
                temp = fabs(matrix[i * size + k]);
                m = i;
            }
        }

        /* permutate lines with index k and m */
        if (m != k) {
            ms = m * size;
            for (i = k; i < size; i++) {
                temp = matrix[ks + i];
                matrix[ks + i] = matrix[ms + i];
                matrix[ms + i] = temp;
            }
            temp = vector[k];
            vector[k] = vector[m];
            vector[m] = temp;
        }

        /* test for singular matrix, including NaN */
        if (!(fabs(matrix[ksk]) > tolerance)) {
            return ERROR_SINGULAR;
        }

        /* triangulation of matrix with coefficients */
        for (j = k + 1; j < size; j++) {
            js = j * size;
            temp = -matrix[js + k] / matrix[ksk];
            for (i = k; i < size; i++) {
                matrix[js + i] += temp * matrix[ks + i];
            }
            vector[j] += temp * vector[k];
        }
    }

    /* Backward substitution */
    for (k = size - 1; k >= 0; k--) {
        ks = k * size;
        for (i = k + 1; i < size; i++) {
            vector[k] -= matrix[ks + i] * vector[i];
        }
        vector[k] /= matrix[ks + k];
    }
    return 0;
}

/*
Chebyshev polynomials Tj(t) / Rj.
*/
static int chebypoly(
    const Py_ssize_t numdata,  /* size of data array t */
    const Py_ssize_t numcoef,  /* number of polynomial coefficients j */
    double *poly,  /* output array of polynomials of shape (numcoef,numdata) */
    const int norm)  /* normalize coefficients */
{
    double buffer[2 * MAXCOEF];
    double *ppoly;
    double *a;
    double nf, nm2t, aj, tj, tj1, tj2;
    Py_ssize_t t, j, ni;

    if (
        (numcoef < 1) || (numdata < 1) ||
        (numcoef > numdata) || (numcoef > MAXCOEF))
    {
        return ERROR_ARGUMENT;
    }

    ni = numdata - 1;
    nf = (ni > 0) ? 2.0 / (double)ni : 0.0;

    a = buffer;
    for (j = 2; j < numcoef; j++) {
        aj = (double)(j * (numdata - j));
        *a++ = (double)(2 * j - 1) / aj;
        *a++ = (double)((j - 1) * (ni + j)) / aj;
    }

    for (t = 0; t < numdata; t++) {
        nm2t = (double)(ni - 2 * t);
        ppoly = poly + t;
        *ppoly = tj2 = 1.0;
        if (numcoef < 2) {
            continue;
        }
        ppoly += numdata;
        *ppoly = tj1 = 1.0 - nf * (double)t;
        a = buffer;
        for (j = 2; j < numcoef; j++) {
            ppoly += numdata;
            *ppoly = tj = a[0] * tj1 * nm2t - a[1] * tj2;
            tj2 = tj1;
            tj1 = tj;
            a += 2;
        }
    }

    if (norm != 0) {
        ppoly = poly;
        nf = (double)numdata;
        for (j = 0; j < numcoef; j++) {
            for (t = 0; t < numdata; t++) {
                *ppoly++ /= nf;
            }
            if (j + 1 < numcoef) {
                t = 2 * j;
                nf *= (double)((ni + j + 2) * (t + 1)) /
                    (double)((t + 3) * (ni - j));
            }
        }
    }
    return 0;
}

/*
Chebyshev polynomial normalization factors Rj.
*/
static int chebynorm(
    const Py_ssize_t numdata,  /* size of data array */
    const Py_ssize_t numcoef,  /* number of polynomials */
    double *norm)  /* output array of shape (numcoef, ) */
{
    Py_ssize_t j, t, n;
    double f;

    if (
        (numcoef < 1) || (numdata < 1) ||
        (numcoef > numdata) || (numcoef > MAXCOEF))
    {
        return ERROR_ARGUMENT;
    }

    n = numdata - 1;
    *norm++ = f = (double)numdata;
    for (j = 0; j < numcoef - 1; j++) {
        t = 2 * j;
        f *= (double)((n + j + 2) * (t + 1)) / (double)((t + 3) * (n - j));
        *norm++ = f;
    }
    return 0;
}

/*
Forward Chebyshev transform dj.
*/
static int chebyfwd(
    const char *data,  /* array of doubles to be transformed */
    const Py_ssize_t data_stride,  /* byte stride of data array */
    const Py_ssize_t numdata,  /* size of data array */
    double *coef,  /* output array of polynomial coefficients */
    const Py_ssize_t numcoef)  /* number of polynomials used */
{
    double buffer[2 * MAXCOEF];
    double *a, *pcoef;
    double nf, nm2t, ft, aj, tj, tj1, tj2;
    Py_ssize_t t, j, ni;

    if (
        (numcoef < 1) || (numdata < 1) ||
        (numcoef > numdata) || (numcoef > MAXCOEF))
    {
        return ERROR_ARGUMENT;
    }

    ni = numdata - 1;
    nf = (ni > 0) ? 2.0 / (double)ni : 0.0;
    a = buffer;
    for (j = 2; j < numcoef; j++) {
        aj = (double)(j * (numdata - j));
        *a++ = (double)(2 * j - 1) / aj;
        *a++ = (double)((j - 1) * (ni + j)) / aj;
    }

    memset(coef, 0, numcoef * sizeof(double));
    for (t = 0; t < numdata; t++) {
        nm2t = (double)(ni - 2 * t);
        tj1 = 1.0 - nf * (double)t;
        tj2 = 1.0;
        ft = *((const double *)data);
        data += data_stride;
        pcoef = coef;
        *pcoef++ += ft;
        if (numcoef < 2) {
            continue;
        }
        *pcoef++ += ft * tj1;
        a = buffer;
        for (j = 2; j < numcoef; j++) {
            tj = a[0] * tj1 * nm2t - a[1] * tj2;
            *pcoef++ += ft * tj;
            tj2 = tj1;
            tj1 = tj;
            a += 2;
        }
    }

    ft = (double)numdata;
    pcoef = coef;
    *pcoef++ /= ft;
    for (j = 0; j < numcoef - 1; j++) {
        t = 2 * j;
        ft *= (double)((ni + j + 2) * (t + 1)) / (double)((t + 3) * (ni - j));
        *pcoef++ /= ft;
    }
    return 0;
}

/*
Inverse discrete Chebyshev transform.
*/
static int chebyinv(
    const double *coef,
    const Py_ssize_t numcoef,
    char *data,
    const Py_ssize_t data_stride,
    const Py_ssize_t numdata)
{
    double buffer[2 * MAXCOEF];
    double *a;
    const double *pcoef;
    double nf, nm2t, ft, aj, tj, tj1, tj2;
    Py_ssize_t t, j, ni;

    if (
        (numcoef < 1) || (numdata < 1) ||
        (numcoef > numdata) || (numcoef > MAXCOEF))
    {
        return ERROR_ARGUMENT;
    }

    ni = numdata - 1;
    nf = (ni > 0) ? 2.0 / (double)ni : 0.0;
    a = buffer;
    for (j = 2; j < numcoef; j++) {
        aj = (double)(j * (numdata - j));
        *a++ = (double)(2 * j - 1) / aj;
        *a++ = (double)((j - 1) * (ni + j)) / aj;
    }

    for (t = 0; t < numdata; t++) {
        nm2t = (double)(ni - 2 * t);
        tj1 = 1.0 - nf * (double)t;
        tj2 = 1.0;
        pcoef = coef;
        ft = *pcoef++;
        if (numcoef > 1) {
            ft += (*pcoef++) * tj1;
        }
        a = buffer;
        for (j = 2; j < numcoef; j++) {
            tj = a[0] * tj1 * nm2t - a[1] * tj2;
            ft += tj * (*pcoef++);
            tj2 = tj1;
            tj1 = tj;
            a += 2;
        }
        *(double*)data = ft;
        data += data_stride;
    }
    return 0;
}

/*
Fit multiple exponential function.

Strides are the number of bytes to move from array value to next.

*/
static int fitexps(
    const char *data,  /* data array of doubles */
    const Py_ssize_t data_stride,
    const Py_ssize_t numdata,  /* number of double values in data array */
    const double *poly,  /* precalc. normalized Chebyshev polynomial Tj(t) */
    double *coef,  /* buffer for dnj of shape (numexps+1, numcoef+1) */
    const Py_ssize_t numcoef,  /* number of coefficients */
    const Py_ssize_t numexps,  /* number of exponentials to fit */
    const double deltat,  /* duration between data points */
    const Py_ssize_t startcoef,  /* start coefficient. usually numexps+1 */
    double *buff,  /* working buffer of shape (numexps, numdata) */
    double *result,  /* buffer to receive fitted parameters
                        offset, amp[numexps], tau[numexps], frq[numexps] */
    char *fitt,  /* buffer to receive fitted data in double [numpoints] */
    const Py_ssize_t fitt_stride)
{
    Py_complex xroots[MAXEXPS];
    Py_complex xcoefs[MAXEXPS + 1];
    Py_complex xwork[MAXEXPS + 1];
    double matrix[MAXEXPS * MAXEXPS];
    double vector[MAXEXPS];
    double *pbuff;
    double *ppoly;
    double *pcoef;
    double *pmat;
    double *pvec;
    double *prow;
    double *pcol;
    double *pdn0;
    double *pdn1;
    double *off = result;
    double *amp = result + 1;
    double *rat = result + 1 + numexps;
    double *frq = result + 1 + numexps + numexps;
    double sum, temp, frqn, ratn;
    int error;
    Py_ssize_t j, t, n, N, row, col;
    const Py_ssize_t stride = numcoef + 1;

    /* discrete Chebyshev coefficients dj */
    ppoly = (double *)poly;
    pcoef = coef;
    if (data_stride == sizeof(double)) {
        double *pdata;
        for (j = 0; j < numcoef; j++) {
            pdata = (double *)data;
            sum = 0.0;
            for (t = 0; t < numdata; t++) {
                sum += (*pdata++) * (*ppoly++);
            }
            *pcoef++ = sum;
        }
    }
    else {
        char *pdata;
        for (j = 0; j < numcoef; j++) {
            pdata = (char *)data;
            sum = 0.0;
            for (t = 0; t < numdata; t++) {
                sum += (*((double *) pdata)) * (*ppoly++);
                pdata += data_stride;
            }
            *pcoef++ = sum;
        }
    }

    /* integral coefficients dnj */
    N = numdata - 1;
    pdn0 = coef;
    pdn1 = coef + stride;
    for (n = 0; n < numexps; n++) {
        pdn0[numcoef] = 0.0;
        pdn1[0] = 0.0;
        for (j = 1; j < numcoef; j++) {
            pdn1[j] = ((N + j + 2) * pdn0[j + 1] / (2 * j + 3) - pdn0[j] -
                (N - j + 1) * pdn0[j - 1] / (2 * j - 1)) / 2.0;
        }
        pdn0 += stride;
        pdn1 += stride;
    }

    /* regression matrix */
    pmat = matrix;
    pcol = coef;
    for (col = 0; col < numexps; col++) {
        pcol += stride;
        prow = coef;
        for (row = 0; row < numexps; row++) {
            prow += stride;
            sum = 0.0;
            for (j = startcoef; j < numcoef; j++) {
                sum += prow[j] * pcol[j];
            }
            *pmat++ = sum;
        }
    }

    /* regression vector */
    pvec = vector;
    pcoef = coef;
    for (row = 0; row < numexps; row++) {
        pcoef += stride;
        sum = 0.0;
        for (j = startcoef; j < numcoef; j++) {
            sum += coef[j] * pcoef[j];
        }
        *pvec++ = sum;
    }

    /* solve linear equation system */
    error = linsolve(numexps, matrix, vector);
    if (error != 0) {
        return error;
    }

    /* roots of polynomial */
    for (n = 0; n < numexps; n++) {
        xcoefs[n].real = -vector[numexps - n - 1];
        xcoefs[n].imag = 0.0;
    }
    xcoefs[numexps].real = 1.0;
    xcoefs[numexps].imag = 0.0;
    error = polyroots(numexps + 1, xcoefs, xwork, xroots);
    if (error != 0) {
        return error;
    }

    /* decay rate and frequency of harmonics */
    for (n = 0; n < numexps; n++) {
        temp = xroots[n].real + 1.0;
        rat[n] = -log(temp * temp + xroots[n].imag * xroots[n].imag) / 2.0;
        frq[n] = atan2(xroots[n].imag, temp);
    }

    /* fitting amplitudes */
    /* Chebyshev transform signal for each exponential component */
    pcoef = coef + (numcoef + 1);
    pbuff = buff;
    for (n = 0; n < numexps; n++) {
        frqn = frq[n];
        ratn = rat[n];
        if ((ratn == 0.0) || !isfinite(ratn) || !isfinite(frqn)) {
            return ERROR_RATE;
        }
        if (frqn == 0.0) {
            *pbuff++ = 1.0;
            for (t = 1; t < numdata; t++) {
                *pbuff++ = exp(-ratn * t);
            }
        }
        else if (frqn > 0) {
            *pbuff++ = 1.0;
            for (t = 1; t < numdata; t++) {
                *pbuff++ = exp(-ratn * t) * cos(frqn * t);
            }
        }
        else {
            *pbuff++ = 0.0;
            for (t = 1; t < numdata; t++) {
                *pbuff++ = -exp(-ratn * t) * sin(frqn * t);
            }
        }
        rat[n] = deltat / ratn;
        frq[n] /= deltat;

        /* forward Chebyshev transform */
        ppoly = (double *)poly;
        for (j = 0; j < numcoef; j++) {
            pbuff -= numdata;
            sum = 0.0;
            for (t = 0; t < numdata; t++) {
                sum += (*pbuff++) * (*ppoly++);
            }
            *pcoef++ = sum;
        }
        pcoef++;
    }

    /* regression matrix for fitting amplitudes */
    pmat = matrix;
    pcol = coef;
    for (col = 0; col < numexps; col++) {
        pcol += stride;
        prow = coef;
        for (row = 0; row < numexps; row++) {
            prow += stride;
            sum = 0.0;
            for (j = 1; j < numcoef; j++) {
                sum += prow[j] * pcol[j];
            }
            *pmat++ = sum;
        }
    }

    /* regression vector for fitting amplitudes */
    pvec = amp;
    pcoef = coef;
    for (row = 0; row < numexps; row++) {
        pcoef += stride;
        sum = 0.0;
        for (j = 1; j < numcoef; j++) {
            sum += coef[j] * pcoef[j];
        }
        *pvec++ = sum;
    }

    /* solve linear equation system for amplitudes */
    error = linsolve(numexps, matrix, amp);
    if (error != 0) {
        return error;
    }

    /* calculate offset from zero Chebyshev coefficients */
    pcoef = coef + stride;
    temp = *coef;
    for (n = 0; n < numexps; n++) {
        temp -= amp[n] * (*pcoef);
        pcoef += stride;
    }
    *off = temp;

    /* calculate fitted data */
    if (fitt != NULL) {
        if (fitt_stride == sizeof(double)) {
            double *pfitt = (double *)fitt;
            temp = *off;
            for (t = 0; t < numdata; t++) {
                *pfitt++ = temp;
            }
            pbuff = buff;
            for (n = 0; n < numexps; n++) {
                pfitt = (double *)fitt;
                temp = amp[n];
                for (t = 0; t < numdata; t++) {
                    *pfitt++ += temp * (*pbuff++);
                }
            }
        }
        else {
            char *pfitt = fitt;
            temp = *off;
            for (t = 0; t < numdata; t++) {
                *(double *)pfitt = temp;
                pfitt += fitt_stride;
            }
            pbuff = buff;
            for (n = 0; n < numexps; n++) {
                pfitt = fitt;
                temp = amp[n];
                for (t = 0; t < numdata; t++) {
                    *(double *)pfitt += temp * (*pbuff++);
                    pfitt += fitt_stride;
                }
            }
        }
    }
    return 0;
}

/*
Fit frequency-domain data with photobleaching.

Strides are the number of bytes to move from array value to next.

*/
static int fitexpsin(
    const char *data,  /* data array of doubles */
    const Py_ssize_t data_stride,
    const Py_ssize_t numdata,  /* number of double values in data array */
    const double *poly,  /* precalc. normalized Chebyshev polynomial Tj(t) */
    double *coef,  /* buffer for dnj of shape (4, numcoef+1) */
    const Py_ssize_t numcoef,  /* number of coefficients */
    const double deltat,  /* duration between data points */
    const Py_ssize_t startcoef,  /* start coefficient. usually 4 */
    double *buff,  /* working buffer of max(3*numdata, 4*numcoef) */
    double *result,  /* buffer to receive fitted parameters
                        offset, tau, amp[3] */
    char *fitt,  /* buffer to receive fitted data in double[numpoints] */
    const Py_ssize_t fitt_stride)
{
    Py_complex xroots[5];
    Py_complex xcoefs[6];
    Py_complex xwork[6];
    double matrix[3 * 3];
    double *pbuff;
    double *ppoly;
    double *pcoef;
    double *pmat;
    double *pvec;
    double *prow;
    double *pcol;
    double *pdn0;
    double *pdn1;
    double *off = result;
    double *rat = result + 1;
    double *amp = result + 2;
    double sum, temp, ratn, frqn;
    double cosw, cos2w, t0, t1, t2, t3, t4, t5, t6;
    int error;
    Py_ssize_t i, j, k, t, n, N, row, col;
    const Py_ssize_t stride = numcoef + 1;

    /* discrete Chebyshev coefficients dj */
    ppoly = (double *)poly;
    pcoef = coef;
    if (data_stride == sizeof(double)) {
        double *pdata;
        for (j = 0; j < numcoef; j++) {
            pdata = (double *)data;
            sum = 0.0;
            for (t = 0; t < numdata; t++) {
                sum += (*pdata++) * (*ppoly++);
            }
            *pcoef++ = sum;
        }
    }
    else {
        char *pdata;
        for (j = 0; j < numcoef; j++) {
            pdata = (char *)data;
            sum = 0.0;
            for (t = 0; t < numdata; t++) {
                sum += (*((double *)pdata)) * (*ppoly++);
                pdata += data_stride;
            }
            *pcoef++ = sum;
        }
    }

    /* integral coefficients dnj */
    N = numdata - 1;
    pdn0 = coef;
    pdn1 = coef + stride;
    for (n = 0; n < 3; n++) {
        pdn0[numcoef] = 0.0;
        pdn1[0] = 0.0;
        for (j = 1; j < numcoef; j++) {
            pdn1[j] = ((N + j + 2) * pdn0[j + 1] / (2 * j + 3) - pdn0[j] -
                (N - j + 1) * pdn0[j - 1] / (2 * j - 1)) / 2.0;
        }
        pdn0 += stride;
        pdn1 += stride;
    }

    /* cubic polynomial coefficients a + bx + cx^2 + dx^3 */
    frqn = TWOPI / numdata;
    cosw = cos(frqn);
    cos2w = cos(frqn * 2.0);
    t0 = 1.0 / (1.0 + 2.0 * cosw);
    t1 = t0 * t0 * t0;
    t2 = 9.0 * t0 - 3.0;
    t3 = (16.0 * cosw - 4.0 * cosw * cosw + 8.0 * cos2w - 8.0 * cosw * cos2w -
        12.0) * t1;
    t4 = 2.0 - 6.0 * t0;
    t5 = (14.0 - 14.0 * cosw - 8.0 * cos2w + 4.0 * cosw * cosw + 4.0 * cosw *
        cos2w) * t1;
    t6 = (4.0 * cosw + 2.0 * cos2w - 6.0) * t1;
    pbuff = buff;
    for (j = startcoef; j < (numcoef - 3); j++) {
        *pbuff++ = coef[j] + coef[j + stride * 2] * t2 + coef[j + stride * 3] *
            t3;
        *pbuff++ = coef[j + stride] + coef[j + stride * 2] * t4 +
            coef[j + stride * 3] * t5;
        *pbuff++ = coef[j + stride * 2] * t0 + coef[j + stride * 3] * t6;
        *pbuff++ = coef[j + stride * 3] * t1;
    }

    /* regression coefficients */
    /* quintic polynomial (a + bx + cx^2 + dx^3)*(b + 2cx + 3dx^2) */
    memset(xcoefs, 0, 6 * sizeof(Py_complex));
    pbuff = buff;
    for (j = startcoef; j < (numcoef - 3); j++) {
        xcoefs[0].real += pbuff[0] * pbuff[1];
        xcoefs[1].real += pbuff[0] * pbuff[2] * 2.0 + pbuff[1] * pbuff[1];
        xcoefs[2].real += pbuff[1] * pbuff[2] * 3.0 + pbuff[0] * pbuff[3] *
            3.0;
        xcoefs[3].real += pbuff[2] * pbuff[2] * 2.0 + pbuff[1] * pbuff[3] *
            4.0;
        xcoefs[4].real += pbuff[2] * pbuff[3] * 5.0;
        xcoefs[5].real += pbuff[3] * pbuff[3] * 3.0;
        pbuff += 4;
    }

    /* roots of quintic polynomial */
    error = polyroots(6, xcoefs, xwork, xroots);
    if (error != 0) {
        return error;
    }

    /* decay rate and frequency of harmonics */
    /* find smallest chi-square */
    k = 0;
    t0 = DBL_MAX;
    for (i = 0; i < 5; i++) {
        pbuff = buff;
        t1 = xroots[i].real;
        t2 = t1 * t1;
        t3 = t1 * t1 * t1;
        sum = 0.0;
        for (j = 0; j < (numcoef - startcoef - 3); j++) {
            temp = pbuff[0] + t1 * pbuff[1] + t2 * pbuff[2] + t3 * pbuff[3];
            sum += temp * temp;
            pbuff += 4;
        }
        if (sum < t0) {
            t0 = sum;
            k = i;
        }
    }

    *rat = ratn = log((3.0 - xroots[k].real) / (2.0 * cosw + 1.0));
    if ((ratn == 0.0) || !isfinite(ratn)) {
        return ERROR_RATE;
    }

    /* fitting amplitudes */
    /* Chebyshev transform signal for each exponential component */
    pcoef = coef + stride;

    /* decay component */
    buff[0] = 1.0;
    for (t = 1; t < numdata; t++) {
        buff[t] = exp(ratn * (double)t);
    }
    ppoly = (double *)poly;
    for (j = 0; j < numcoef; j++) {
        sum = 0.0;
        for (t = 0; t < numdata; t++) {
            sum += buff[t] * (*ppoly++);
        }
        *pcoef++ = sum;
    }
    pcoef++;

    /* sine component */
    pbuff = buff + numdata;
    pbuff[0] = 0.0;
    for (t = 1; t < numdata; t++) {
        pbuff[t] = -buff[t] * sin(frqn * (double)t);
    }
    ppoly = (double *)poly;
    for (j = 0; j < numcoef; j++) {
        sum = 0.0;
        for (t = 0; t < numdata; t++) {
            sum += pbuff[t] * (*ppoly++);
        }
        *pcoef++ = sum;
    }
    pcoef++;

    /* cosine component */
    pbuff += numdata;
    pbuff[0] = 1.0;
    for (t = 1; t < numdata; t++) {
        pbuff[t] = buff[t] * cos(frqn * (double)t);
    }
    ppoly = (double *)poly;
    for (j = 0; j < numcoef; j++) {
        sum = 0.0;
        for (t = 0; t < numdata; t++) {
            sum += pbuff[t] * (*ppoly++);
        }
        *pcoef++ = sum;
    }
    pcoef++;

    *rat = -deltat / *rat;

    /* regression matrix for fitting amplitudes */
    pmat = matrix;
    pcol = coef;
    for (col = 0; col < 3; col++) {
        pcol += stride;
        prow = coef;
        for (row = 0; row < 3; row++) {
            prow += stride;
            sum = 0.0;
            for (j = 1; j < numcoef; j++) {
                sum += prow[j] * pcol[j];
            }
            *pmat++ = sum;
        }
    }

    /* regression vector for fitting amplitudes */
    pvec = amp;
    pcoef = coef;
    for (row = 0; row < 3; row++) {
        pcoef += stride;
        sum = 0.0;
        for (j = 1; j < numcoef; j++) {
            sum += coef[j] * pcoef[j];
        }
        *pvec++ = sum;
    }

    /* solve linear equation system for amplitudes */
    error = linsolve(3, matrix, amp);
    if (error != 0) {
        return error;
    }

    /* calculate offset from zero Chebyshev coefficients */
    pcoef = coef + stride;
    temp = *coef;
    for (n = 0; n < 3; n++) {
        temp -= amp[n] * (*pcoef);
        pcoef += stride;
    }
    *off = temp;

    /* calculate fitted data */
    if (fitt != NULL) {
        if (fitt_stride == sizeof(double)) {
            double *pfitt = (double *)fitt;
            temp = *off;
            for (t = 0; t < numdata; t++) {
                *pfitt++ = temp;
            }
            pbuff = buff;
            for (n = 0; n < 3; n++) {
                pfitt = (double *)fitt;
                temp = amp[n];
                for (t = 0; t < numdata; t++) {
                    *pfitt++ += temp * (*pbuff++);
                }
            }
        }
        else {
            char *pfitt = fitt;
            temp = *off;
            for (t = 0; t < numdata; t++) {
                *(double *)pfitt = temp;
                pfitt += fitt_stride;
            }
            pbuff = buff;
            for (n = 0; n < 3; n++) {
                pfitt = fitt;
                temp = amp[n];
                for (t = 0; t < numdata; t++) {
                    *(double *)pfitt += temp * (*pbuff++);
                    pfitt += fitt_stride;
                }
            }
        }
    }

    return 0;
}

/*****************************************************************************/
/* Python functions */

/*
Numpy array converters for use with PyArg_Parse functions.
Converted arrays are released if parsing of subsequent arguments fails.
*/
static int
convert_array(
    PyObject *object,
    PyObject **address,
    int type,
    int flags)
{
    if (object == NULL) {
        Py_CLEAR(*address);
        return NPY_SUCCEED;
    }
    *address = PyArray_FROM_OTF(object, type, flags | NPY_ARRAY_NOTSWAPPED);
    if (*address == NULL) {
        return NPY_FAIL;
    }
    return Py_CLEANUP_SUPPORTED;
}

/* Aligned, native byte order double array of any layout. */
static int
PyConverter_AnyDoubleArray(
    PyObject *object,
    PyObject **address)
{
    return convert_array(object, address, NPY_DOUBLE, NPY_ARRAY_ALIGNED);
}

/* C-contiguous, aligned, native byte order double array. */
static int
PyConverter_ContiguousDoubleArray(
    PyObject *object,
    PyObject **address)
{
    return convert_array(object, address, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
}

/* C-contiguous, aligned, native byte order complex128 array. */
static int
PyConverter_ContiguousComplexArray(
    PyObject *object,
    PyObject **address)
{
    return convert_array(object, address, NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
}

static const char*
error_message(
    int error)
{
    switch (error)
    {
        case ERROR_ARGUMENT:
            return "invalid argument";
        case ERROR_SINGULAR:
            return "singular matrix";
        case ERROR_ROOTS:
            return "polynomial root finding did not converge";
        case ERROR_RATE:
            return "invalid decay rate";
        default:
            return "unknown error";
    }
}

/*
Python wrapper for fitexps().
*/
static const char py_fitexps_doc[] =
    "Return fitted parameters and data for multi-exponential function.";

static PyObject* py_fitexps(
    PyObject *obj,
    PyObject *args,
    PyObject *kwds)
{
    PyArrayObject *data = NULL;
    PyArrayObject *fitt = NULL;
    PyArrayObject *rslt = NULL;
    PyArrayIterObject *data_it = NULL;
    PyArrayIterObject *fitt_it = NULL;
    PyArrayIterObject *rslt_it = NULL;
    double *poly = NULL;
    double *coef = NULL;
    double *buff = NULL;
    Py_ssize_t newshape[NPY_MAXDIMS];
    Py_ssize_t numexps, numdata;
    Py_ssize_t startcoef;
    Py_ssize_t numcoef = MAXCOEF;
    int error = 0;
    int lastaxis, i, j;
    int axis = -1;
    double deltat = 1.0;
    static char *kwlist[] = { "data", "numexps", "numcoef", "deltat", "axis",
                              NULL };

    if (
        !PyArg_ParseTupleAndKeywords(
        args,
        kwds,
        "O&n|ndO&",
        kwlist,
        PyConverter_AnyDoubleArray,
        &data,
        &numexps,
        &numcoef,
        &deltat,
        PyArray_AxisConverter,
        &axis
    ))
    {
        return NULL;
    }

    if (axis < 0) {
        axis += PyArray_NDIM(data);
    }
    if ((axis < 0) || (axis >= PyArray_NDIM(data))) {
        PyErr_SetString(PyExc_ValueError, "invalid axis");
        goto _fail;
    }
    lastaxis = PyArray_NDIM(data) - 1;

    if ((numexps < 1) || (numexps > MAXEXPS)) {
        PyErr_SetString(PyExc_ValueError, "numexps out of bounds");
        goto _fail;
    }

    if ((numcoef < 1) || (numcoef > MAXCOEF)) {
        PyErr_SetString(PyExc_ValueError, "numcoef out of bounds");
        goto _fail;
    }

    /* start regression away from zero coefficients */
    startcoef = numexps + 1;

    numdata = PyArray_DIM(data, axis);
    if (numcoef > numdata) {
        numcoef = numdata;
    }

    if ((numcoef - startcoef - 1) < numexps) {
        PyErr_Format(
            PyExc_ValueError,
            "number of coefficients insufficient to fit data"
        );
        goto _fail;
    }

    /* fitted data */
    fitt = (PyArrayObject *)PyArray_SimpleNew(
        PyArray_NDIM(data),
        PyArray_DIMS(data),
        NPY_DOUBLE
    );
    if (fitt == NULL) {
        goto _fail;
    }

    /* fitted parameters */
    j = 0;
    for (i = 0; i < PyArray_NDIM(data); i++) {
        if (i != axis) {
            newshape[j++] = PyArray_DIM(data, i);
        }
    }
    newshape[j] = 1 + 3 * numexps;
    rslt = (PyArrayObject *)PyArray_SimpleNew(
        PyArray_NDIM(data),
        newshape,
        NPY_DOUBLE
    );
    if (rslt == NULL) {
        goto _fail;
    }

    /* working buffer */
    buff = (double *)PyMem_Malloc(numexps * numdata * sizeof(double));
    if (buff == NULL) {
        PyErr_NoMemory();
        goto _fail;
    }

    /* buffer for differential coefficients */
    coef = (double *)PyMem_Malloc(
        (numexps + 1) * (numcoef + 1) *
        sizeof(double)
    );
    if (coef == NULL) {
        PyErr_NoMemory();
        goto _fail;
    }

    /* precalculate normalized Chebyshev polynomial */
    poly = (double *)PyMem_Malloc(numdata * numcoef * sizeof(double));
    if (poly == NULL) {
        PyErr_NoMemory();
        goto _fail;
    }

    error = chebypoly(numdata, numcoef, poly, 1);
    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "chebypoly() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    /* iterate over all but specified axis */
    data_it = (PyArrayIterObject *)PyArray_IterAllButAxis(
        (PyObject *)data,
        &axis
    );
    fitt_it = (PyArrayIterObject *)PyArray_IterAllButAxis(
        (PyObject *)fitt,
        &axis
    );
    rslt_it = (PyArrayIterObject *)PyArray_IterAllButAxis(
        (PyObject *)rslt,
        &lastaxis
    );
    if (data_it == NULL || fitt_it == NULL || rslt_it == NULL) {
        goto _fail;
    }

    Py_BEGIN_ALLOW_THREADS
    while (data_it->index < data_it->size) {
        error = fitexps(
            (char *)data_it->dataptr,
            PyArray_STRIDE(data, axis),
            numdata,
            poly,
            coef,
            numcoef,
            numexps,
            deltat,
            startcoef,
            buff,
            (double *)rslt_it->dataptr,
            (char *)fitt_it->dataptr,
            PyArray_STRIDE(fitt, axis)
        );
        if (error != 0) {
            break;
        }
        PyArray_ITER_NEXT(data_it);
        PyArray_ITER_NEXT(fitt_it);
        PyArray_ITER_NEXT(rslt_it);
    }
    Py_END_ALLOW_THREADS

    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "fitexps() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    Py_XDECREF((PyObject *)data_it);
    Py_XDECREF((PyObject *)fitt_it);
    Py_XDECREF((PyObject *)rslt_it);
    Py_XDECREF((PyObject *)data);
    PyMem_Free(poly);
    PyMem_Free(coef);
    PyMem_Free(buff);

    return Py_BuildValue("(N, N)", rslt, fitt);

_fail:
    Py_XDECREF((PyObject *)data_it);
    Py_XDECREF((PyObject *)fitt_it);
    Py_XDECREF((PyObject *)rslt_it);
    Py_XDECREF((PyObject *)data);
    Py_XDECREF((PyObject *)fitt);
    Py_XDECREF((PyObject *)rslt);
    PyMem_Free(poly);
    PyMem_Free(coef);
    PyMem_Free(buff);

    return NULL;
}

/*
Python wrapper for fitexpsin().
*/
static const char py_fitexpsin_doc[] =
    "Return fit parameters and data of frequency-domain data"
    " with photobleaching.";

static PyObject* py_fitexpsin(
    PyObject *obj,
    PyObject *args,
    PyObject *kwds)
{
    PyArrayObject *data = NULL;
    PyArrayObject *fitt = NULL;
    PyArrayObject *rslt = NULL;
    PyArrayIterObject *data_it = NULL;
    PyArrayIterObject *fitt_it = NULL;
    PyArrayIterObject *rslt_it = NULL;
    Py_ssize_t newshape[NPY_MAXDIMS];
    double *poly = NULL;
    double *coef = NULL;
    double *buff = NULL;
    Py_ssize_t numdata, buffsize;
    Py_ssize_t startcoef;
    Py_ssize_t numcoef = MAXCOEF;
    int error = 0;
    int lastaxis, i, j;
    int axis = -1;
    double deltat = 1.0;
    static char *kwlist[] = { "data", "numcoef", "deltat", "axis", NULL };

    if (
        !PyArg_ParseTupleAndKeywords(
        args,
        kwds,
        "O&|ndO&",
        kwlist,
        PyConverter_AnyDoubleArray,
        &data,
        &numcoef,
        &deltat,
        PyArray_AxisConverter,
        &axis
    ))
    {
        return NULL;
    }

    if (axis < 0) {
        axis += PyArray_NDIM(data);
    }
    if ((axis < 0) || (axis >= PyArray_NDIM(data))) {
        PyErr_SetString(PyExc_ValueError, "invalid axis");
        goto _fail;
    }
    lastaxis = PyArray_NDIM(data) - 1;

    if ((numcoef < 1) || (numcoef > MAXCOEF)) {
        PyErr_SetString(PyExc_ValueError, "numcoef out of bounds");
        goto _fail;
    }

    /* start regression away from zero coefficients */
    startcoef = 4;

    numdata = PyArray_DIM(data, axis);
    if (numcoef > numdata) {
        numcoef = numdata;
    }

    if ((numcoef - startcoef - 1) < 3) {
        PyErr_SetString(
            PyExc_ValueError,
            "number of coefficients insufficient to fit data"
        );
        goto _fail;
    }

    /* fitted data */
    fitt = (PyArrayObject *)PyArray_SimpleNew(
        PyArray_NDIM(data),
        PyArray_DIMS(data),
        NPY_DOUBLE
    );
    if (fitt == NULL) {
        goto _fail;
    }

    /* fitted parameters */
    j = 0;
    for (i = 0; i < PyArray_NDIM(data); i++) {
        if (i != axis) {
            newshape[j++] = PyArray_DIM(data, i);
        }
    }
    newshape[j] = 5;
    rslt = (PyArrayObject *)PyArray_SimpleNew(
        PyArray_NDIM(data),
        newshape,
        NPY_DOUBLE
    );
    if (rslt == NULL) {
        goto _fail;
    }

    /* working buffer for three components and cubic polynomial coefficients */
    buffsize = 3 * numdata;
    if (buffsize < 4 * numcoef) {
        buffsize = 4 * numcoef;
    }
    buff = (double *)PyMem_Malloc(buffsize * sizeof(double));
    if (buff == NULL) {
        PyErr_NoMemory();
        goto _fail;
    }

    /* buffer for differential coefficients */
    coef = (double *)PyMem_Malloc((3 + 1) * (numcoef + 1) * sizeof(double));
    if (coef == NULL) {
        PyErr_NoMemory();
        goto _fail;
    }

    /* precalculate normalized Chebyshev polynomial */
    poly = (double *)PyMem_Malloc(numdata * numcoef * sizeof(double));
    if (poly == NULL) {
        PyErr_NoMemory();
        goto _fail;
    }

    error = chebypoly(numdata, numcoef, poly, 1);
    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "chebypoly() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    /* iterate over all but specified axis */
    data_it = (PyArrayIterObject *)PyArray_IterAllButAxis(
        (PyObject *)data,
        &axis
    );
    fitt_it = (PyArrayIterObject *)PyArray_IterAllButAxis(
        (PyObject *)fitt,
        &axis
    );
    rslt_it = (PyArrayIterObject *)PyArray_IterAllButAxis(
        (PyObject *)rslt,
        &lastaxis
    );
    if (data_it == NULL || fitt_it == NULL || rslt_it == NULL) {
        goto _fail;
    }

    Py_BEGIN_ALLOW_THREADS
    while (data_it->index < data_it->size) {
        error = fitexpsin(
            (char *)data_it->dataptr,
            PyArray_STRIDE(data, axis),
            numdata,
            poly,
            coef,
            numcoef,
            deltat,
            startcoef,
            buff,
            (double *)rslt_it->dataptr,
            (char *)fitt_it->dataptr,
            PyArray_STRIDE(fitt, axis)
        );
        if (error != 0) {
            break;
        }
        PyArray_ITER_NEXT(data_it);
        PyArray_ITER_NEXT(fitt_it);
        PyArray_ITER_NEXT(rslt_it);
    }
    Py_END_ALLOW_THREADS

    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "fitexpsin() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    Py_XDECREF((PyObject *)data_it);
    Py_XDECREF((PyObject *)fitt_it);
    Py_XDECREF((PyObject *)rslt_it);
    Py_XDECREF((PyObject *)data);
    PyMem_Free(poly);
    PyMem_Free(coef);
    PyMem_Free(buff);

    return Py_BuildValue("(N, N)", rslt, fitt);

_fail:
    Py_XDECREF((PyObject *)data_it);
    Py_XDECREF((PyObject *)fitt_it);
    Py_XDECREF((PyObject *)rslt_it);
    Py_XDECREF((PyObject *)data);
    Py_XDECREF((PyObject *)fitt);
    Py_XDECREF((PyObject *)rslt);
    PyMem_Free(poly);
    PyMem_Free(coef);
    PyMem_Free(buff);

    return NULL;
}

/*
Python wrapper for chebyfwd().
*/
static const char py_chebyfwd_doc[] =
    "Return coefficients dj of forward Chebyshev transform from data.";

static PyObject* py_chebyfwd(
    PyObject *obj,
    PyObject *args,
    PyObject *kwds)
{
    PyArrayObject *data = NULL;
    PyArrayObject *coef = NULL;
    Py_ssize_t numdata;
    Py_ssize_t numcoef = MAXCOEF;
    Py_ssize_t t;
    int error;
    static char *kwlist[] = { "data", "numcoef", NULL };

    if (
        !PyArg_ParseTupleAndKeywords(
        args,
        kwds,
        "O&|n",
        kwlist,
        PyConverter_AnyDoubleArray,
        &data,
        &numcoef
    ))
    {
        return NULL;
    }

    if (PyArray_NDIM(data) != 1) {
        PyErr_SetString(PyExc_ValueError, "not a one dimensional array");
        goto _fail;
    }

    numdata = PyArray_DIM(data, 0);
    if (numdata < 1) {
        PyErr_SetString(PyExc_ValueError, "data size out of range");
        goto _fail;
    }

    if (numcoef < 1) {
        PyErr_SetString(PyExc_ValueError, "numcoef out of range");
        goto _fail;
    }
    if (numcoef > numdata) {
        numcoef = numdata;
    }
    if (numcoef > MAXCOEF) {
        numcoef = MAXCOEF;
    }

    t = numcoef;
    coef = (PyArrayObject *)PyArray_SimpleNew(1, &t, NPY_DOUBLE);
    if (coef == NULL) {
        goto _fail;
    }

    error = chebyfwd(
        (const char *)PyArray_DATA(data),
        PyArray_STRIDE(data, 0),
        numdata,
        (double *)PyArray_DATA(coef),
        numcoef
    );

    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "chebyfwd() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    Py_DECREF((PyObject *)data);
    return PyArray_Return(coef);

_fail:
    Py_XDECREF((PyObject *)data);
    Py_XDECREF((PyObject *)coef);
    return NULL;
}

/*
Python wrapper for chebyinv().
*/
static const char py_chebyinv_doc[] =
    "Return reconstructed data from Chebyshev coefficients dj.";

static PyObject* py_chebyinv(
    PyObject *obj,
    PyObject *args,
    PyObject *kwds)
{
    PyArrayObject *data = NULL;
    PyArrayObject *coef = NULL;
    Py_ssize_t numcoef;
    Py_ssize_t numdata = -1;
    Py_ssize_t t;
    int error;
    static char *kwlist[] = { "coef", "numdata", NULL };

    if (
        !PyArg_ParseTupleAndKeywords(
        args,
        kwds,
        "O&n",
        kwlist,
        PyConverter_ContiguousDoubleArray,
        &coef,
        &numdata
    ))
    {
        return NULL;
    }

    if (PyArray_NDIM(coef) != 1) {
        PyErr_SetString(PyExc_ValueError, "not a one dimensional array");
        goto _fail;
    }

    numcoef = PyArray_DIM(coef, 0);
    if ((numcoef < 1) || (numcoef > MAXCOEF)) {
        PyErr_SetString(PyExc_ValueError, "numcoef out of range");
        goto _fail;
    }

    if (numdata < numcoef) {
        PyErr_SetString(
            PyExc_ValueError,
            "numdata must be at least the number of coefficients"
        );
        goto _fail;
    }
    t = numdata;
    data = (PyArrayObject *)PyArray_SimpleNew(1, &t, NPY_DOUBLE);
    if (data == NULL) {
        goto _fail;
    }

    error = chebyinv(
        (const double *)PyArray_DATA(coef),
        numcoef,
        PyArray_DATA(data),
        PyArray_STRIDE(data, 0),
        numdata
    );

    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "chebyinv() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    Py_DECREF((PyObject *)coef);
    return PyArray_Return(data);

_fail:
    Py_XDECREF((PyObject *)data);
    Py_XDECREF((PyObject *)coef);
    return NULL;
}

/*
Python wrapper for chebypoly().
*/
static const char py_chebypoly_doc[] =
    "Return Chebyshev polynomials Tj(t), optionally divided by Rj.";

static PyObject* py_chebypoly(
    PyObject *obj,
    PyObject *args,
    PyObject *kwds)
{
    PyObject *boolobj = NULL;
    PyArrayObject *poly = NULL;
    Py_ssize_t numcoef, numdata;
    int error;
    int norm = 0;
    Py_ssize_t shape[2];
    static char *kwlist[] = { "numdata", "numcoef", "norm", NULL };

    if (
        !PyArg_ParseTupleAndKeywords(
        args,
        kwds,
        "nn|O",
        kwlist,
        &numdata,
        &numcoef,
        &boolobj
    ))
    {
        return NULL;
    }

    if (boolobj != NULL) {
        norm = PyObject_IsTrue(boolobj);
        if (norm == -1) {
            goto _fail;
        }
    }

    if ((numcoef < 1) || (numcoef > MAXCOEF)) {
        PyErr_Format(PyExc_ValueError, "numcoef out of range");
        goto _fail;
    }

    if (numdata < 1) {
        PyErr_Format(PyExc_ValueError, "data size out of range");
        goto _fail;
    }

    if (numcoef > numdata) {
        PyErr_Format(PyExc_ValueError, "numdata < numcoef");
        goto _fail;
    }

    shape[0] = numcoef;
    shape[1] = numdata;
    poly = (PyArrayObject *)PyArray_SimpleNew(2, shape, NPY_DOUBLE);
    if (poly == NULL) {
        goto _fail;
    }

    error = chebypoly(numdata, numcoef, (double *)PyArray_DATA(poly), norm);

    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "chebypoly() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    return PyArray_Return(poly);

_fail:
    Py_XDECREF((PyObject *)poly);
    return NULL;
}

/*
Python wrapper for chebynorm().
*/
static const char py_chebynorm_doc[] =
    "Return Chebyshev polynomial normalization factors Rj.";

static PyObject* py_chebynorm(
    PyObject *obj,
    PyObject *args,
    PyObject *kwds)
{
    PyArrayObject *norm = NULL;
    Py_ssize_t numcoef, numdata, t;
    int error;
    static char *kwlist[] = { "numdata", "numcoef", NULL };

    if (
        !PyArg_ParseTupleAndKeywords(
        args,
        kwds,
        "nn",
        kwlist,
        &numdata,
        &numcoef
    ))
    {
        return NULL;
    }

    if ((numcoef < 1) || (numcoef > MAXCOEF)) {
        PyErr_Format(PyExc_ValueError, "numcoef out of range");
        goto _fail;
    }

    if (numdata < 1) {
        PyErr_Format(PyExc_ValueError, "data size out of range");
        goto _fail;
    }

    if (numcoef > numdata) {
        PyErr_Format(PyExc_ValueError, "numcoef > numdata");
        goto _fail;
    }

    t = numcoef;
    norm = (PyArrayObject *)PyArray_SimpleNew(1, &t, NPY_DOUBLE);
    if (norm == NULL) {
        goto _fail;
    }

    error = chebynorm(numdata, numcoef, (double *)PyArray_DATA(norm));

    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "chebynorm() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    return PyArray_Return(norm);

_fail:
    Py_XDECREF((PyObject *)norm);
    return NULL;
}

/*
Python wrapper for polyroot().
*/
static const char py_polyroots_doc[] =
    "Return complex roots of complex polynomial using Laguerre's method.";

static PyObject* py_polyroots(
    PyObject *obj,
    PyObject *args,
    PyObject *kwds)
{
    PyArrayObject *coeffs = NULL;
    PyArrayObject *result = NULL;
    Py_complex *work = NULL;
    Py_ssize_t dims;
    int error;
    static char *kwlist[] = { "coeffs", NULL };

    if (
        !PyArg_ParseTupleAndKeywords(
        args,
        kwds,
        "O&",
        kwlist,
        PyConverter_ContiguousComplexArray,
        &coeffs
    ))
    {
        return NULL;
    }

    if ((PyArray_NDIM(coeffs) != 1) || (PyArray_DIM(coeffs, 0) < 1)) {
        PyErr_SetString(PyExc_ValueError, "invalid coefficients");
        goto _fail;
    }

    dims = PyArray_DIM(coeffs, 0) - 1;
    result = (PyArrayObject *)PyArray_SimpleNew(1, &dims, NPY_COMPLEX128);
    if (result == NULL) {
        goto _fail;
    }

    work = (Py_complex *)PyMem_Malloc(
        PyArray_DIM(coeffs, 0) * sizeof(Py_complex)
    );
    if (work == NULL) {
        PyErr_NoMemory();
        goto _fail;
    }

    error = polyroots(
        PyArray_DIM(coeffs, 0),
        (const Py_complex *)PyArray_DATA(coeffs),
        work,
        (Py_complex *)PyArray_DATA(result)
    );
    if (error != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "polyroots() failed: %s",
            error_message(error)
        );
        goto _fail;
    }

    PyMem_Free(work);
    Py_DECREF((PyObject *)coeffs);
    return PyArray_Return(result);

_fail:
    PyMem_Free(work);
    Py_XDECREF((PyObject *)coeffs);
    Py_XDECREF((PyObject *)result);
    return NULL;
}

/*****************************************************************************/
/* Python module */

static PyMethodDef module_methods[] = {
    { "fitexps", (PyCFunction)py_fitexps,
      METH_VARARGS | METH_KEYWORDS, py_fitexps_doc },
    { "fitexpsin", (PyCFunction)py_fitexpsin,
      METH_VARARGS | METH_KEYWORDS, py_fitexpsin_doc },
    { "chebyfwd", (PyCFunction)py_chebyfwd,
      METH_VARARGS | METH_KEYWORDS, py_chebyfwd_doc },
    { "chebyinv", (PyCFunction)py_chebyinv,
      METH_VARARGS | METH_KEYWORDS, py_chebyinv_doc },
    { "chebypoly", (PyCFunction)py_chebypoly,
      METH_VARARGS | METH_KEYWORDS, py_chebypoly_doc },
    { "chebynorm", (PyCFunction)py_chebynorm,
      METH_VARARGS | METH_KEYWORDS, py_chebynorm_doc },
    { "polyroots", (PyCFunction)py_polyroots,
      METH_VARARGS | METH_KEYWORDS, py_polyroots_doc },
    { NULL, NULL, 0, NULL }  /* Sentinel */
};

static int module_exec(
    PyObject *module)
{
    if (_import_array() < 0) {
        return -1;
    }
    if (PyModule_AddStringConstant(module, "__version__", _VERSION_) < 0) {
        return -1;
    }
    return 0;
}

static struct PyModuleDef_Slot module_slots[] = {
    { Py_mod_exec, module_exec },
    /* numpy does not support subinterpreters */
    {
        Py_mod_multiple_interpreters,
        Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED
    },
#ifdef Py_MOD_GIL_NOT_USED
    { Py_mod_gil, Py_MOD_GIL_NOT_USED },
#endif
    { 0, NULL }
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_chebyfit",
    _DOC_,
    0,
    module_methods,
    module_slots,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC
PyInit__chebyfit(void)
{
    return PyModuleDef_Init(&moduledef);
}
