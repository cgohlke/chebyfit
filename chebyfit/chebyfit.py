# chebyfit.py

# Copyright (c) 2008-2026, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# Any code or documentation derived from this source or its documentation,
# including ports, translations, and reimplementations, whether produced by
# humans or AI, MUST retain the above copyright notice and the license text.

"""Fit exponential and harmonic functions using Chebyshev polynomials.

Chebyfit is a Python library that implements the algorithms described in:

    Analytic solutions to modelling exponential and harmonic functions using
    Chebyshev polynomials: fitting frequency-domain lifetime images with
    photobleaching. G C Malachowski, R M Clegg, and G I Redford.
    J Microsc. 2007; 228(3): 282-295. doi: 10.1111/j.1365-2818.2007.01846.x

:Author: `Christoph Gohlke <https://www.cgohlke.com>`_
:License: BSD 3-Clause
:Version: 2026.12.6
:DOI: `10.5281/zenodo.21864030 <https://doi.org/10.5281/zenodo.21864030>`_

Quickstart
----------

Install the chebyfit package and all dependencies from the
`Python Package Index <https://pypi.org/project/chebyfit/>`_::

    python -m pip install -U chebyfit

See `Examples`_ and `Documentation <https://www.cgohlke.com/docs/chebyfit/>`_
for using the programming interface.

Source code and support are available on
`GitHub <https://github.com/cgohlke/chebyfit>`_.

Requirements
------------

This revision was tested with the following requirements and dependencies
(other versions may work):

- `CPython <https://www.python.org>`_ 3.12.10, 3.13.17, 3.14.10, 3.15.2 64-bit
- `Numpy <https://pypi.org/project/numpy>`_ 2.5.5

Revisions
---------

2026.12.6

- Fix buffer overflows in fit_harmonic_decay and for numcoef=1.
- Fix singular matrix detection and improve polynomial root finding.
- Fix out-of-bounds axis, byte-swapped, and non-contiguous input handling.
- Use common array converters and helper functions in C extensions.
- Improve error messages and docstrings.

2026.8.8

- Fix code review issues.
- Improve docstrings.
- Make C extension ABI3 and free-threading compatible.
- Drop support for Python 3.11 and numpy 2.0 (SPEC0).
- Support Python 3.15.

2026.1.18

- …

Refer to the CHANGES file for older revisions.

Examples
--------

Import fit functions:

>>> from chebyfit import fit_exponentials, fit_harmonic_decay

Fit two-exponential decay function:

>>> deltat = 0.5
>>> t = numpy.arange(0, 128, deltat)
>>> data = 1.1 + 2.2 * numpy.exp(-t / 33.3) + 4.4 * numpy.exp(-t / 55.5)
>>> params, fitted = fit_exponentials(data, numexps=2, deltat=deltat)
>>> numpy.allclose(data, fitted)
True
>>> params['offset']
array([1.1])
>>> params['amplitude']
array([[4.4, 2.2]])
>>> params['rate']
array([[55.5, 33.3]])

Fit harmonic function with exponential decay:

>>> tt = t * (2 * math.pi / (t[-1] + deltat))
>>> data = 1.1 + numpy.exp(-t / 22.2) * (
...     3.3 - 4.4 * numpy.sin(tt) + 5.5 * numpy.cos(tt)
... )
>>> params, fitted = fit_harmonic_decay(data, deltat=0.5)
>>> numpy.allclose(data, fitted)
True
>>> params['offset']
array([1.1])
>>> params['rate']
array([22.2])
>>> params['amplitude']
array([[3.3, 4.4, 5.5]])

Fit experimental time-domain image:

>>> data = numpy.fromfile('test.b&h', dtype='float32').reshape((256, 256, 256))
>>> data = data[64 : 64 + 64]
>>> params, fitted = fit_exponentials(data, numexps=1, numcoef=16, axis=0)
>>> numpy.allclose(data.sum(axis=0), fitted.sum(axis=0))
True

"""

from __future__ import annotations

__version__ = '2026.12.6'

__all__ = [
    '__version__',
    'chebyshev_forward',
    'chebyshev_inverse',
    'chebyshev_norm',
    'chebyshev_polynom',
    'fit_exponentials',
    'fit_harmonic_decay',
    'polynom_roots',
]

from typing import TYPE_CHECKING

import numpy

from . import _chebyfit

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def fit_exponentials(
    data: ArrayLike,
    /,
    numexps: int,
    deltat: float = 1.0,
    numcoef: int = 32,
    *,
    axis: int = -1,
) -> tuple[NDArray[numpy.void], NDArray[numpy.float64]]:
    """Fit multi-exponential functions.

    Fits time-domain fluorescence image data.

    Fitted model::

        offset + sum_i(amplitude_i * exp(-t / rate_i) * h_i(t))

    where ``h_i(t) = cos(frequency_i * t)`` if ``frequency_i >= 0``,
    else ``-sin(frequency_i * t)``.
    For pure exponential fits, frequency components are zero.

    Parameters:
        data:
            Experimental data. Converted to float64.
        numexps:
            Number of exponentials to fit (1-8).
        deltat:
            Time between data points.
        numcoef:
            Number of Chebyshev polynomial coefficients.
            Reduced to length of time-axis if larger.
            Must be in range ``2 * numexps + 2`` to 64.
            More coefficients increase accuracy but also sensitivity to noise.
        axis:
            Index of time-axis.

    Returns:
        Tuple of params and fitted data.

        - params:
          Structured array of fitting parameters.
          Shape of *data* with time-axis removed and a trailing axis
          of length 1 appended. Fields:

          - ``offset``: constant baseline.
          - ``amplitude``: amplitudes of exponential components.
          - ``rate``: time constants (lifetimes) in units of *deltat*.
          - ``frequency``: angular frequencies of harmonic components
            (zero for pure exponential decays).
        - fitted:
          Fitted data. Same shape as *data*.

    Raises:
        ValueError:
            Parameters *numexps*, *numcoef*, or *axis* out of range,
            too few coefficients or data points for *numexps*,
            or data cannot be fitted.

    """
    params, fitted = _chebyfit.fitexps(data, numexps, numcoef, deltat, axis)
    dtype = numpy.dtype(
        [
            ('offset', 'f8'),
            ('amplitude', 'f8' if numexps == 1 else f'{numexps}f8'),
            ('rate', 'f8' if numexps == 1 else f'{numexps}f8'),
            ('frequency', 'f8' if numexps == 1 else f'{numexps}f8'),
        ]
    )
    return params.view(dtype), fitted


def fit_harmonic_decay(
    data: ArrayLike,
    /,
    deltat: float = 1.0,
    numcoef: int = 32,
    *,
    axis: int = -1,
) -> tuple[NDArray[numpy.void], NDArray[numpy.float64]]:
    """Fit harmonic functions with exponential decay.

    Fits frequency-domain fluorescence image data with photobleaching.

    Fitted model::

        offset + exp(-t / rate) * (
            amplitude[0]
            - amplitude[1] * sin(2*pi*t/T)
            + amplitude[2] * cos(2*pi*t/T)
        )

    where T is period of data (``numdata * deltat``).

    Parameters:
        data:
            Experimental data. Converted to float64.
        deltat:
            Time between data points.
        numcoef:
            Number of Chebyshev polynomial coefficients.
            Reduced to length of time-axis if larger.
            Must be in range 8 to 64.
            More coefficients increase accuracy but also sensitivity to noise.
        axis:
            Index of time-axis.

    Returns:
        Tuple of params and fitted data.

        - params:
          Structured array of fitting parameters.
          Shape of *data* with time-axis removed and a trailing axis
          of length 1 appended. Fields:

          - ``offset``: constant baseline.
          - ``rate``: time constant (lifetime) in units of *deltat*.
          - ``amplitude``: three components:
            [0] DC (constant), [1] sine, [2] cosine.
        - fitted:
          Fitted data. Same shape as *data*.

    Raises:
        ValueError:
            Parameters *numcoef* or *axis* out of range,
            too few coefficients or data points, or data cannot be fitted.

    """
    params, fitted = _chebyfit.fitexpsin(data, numcoef, deltat, axis)
    dtype = numpy.dtype(
        [('offset', 'f8'), ('rate', 'f8'), ('amplitude', '3f8')]
    )
    return params.view(dtype), fitted


def chebyshev_forward(
    data: ArrayLike, /, numcoef: int = 32
) -> NDArray[numpy.float64]:
    """Return forward Chebyshev transform coefficients dj.

    Parameters:
        data:
            One-dimensional input data. Converted to float64.
        numcoef:
            Number of coefficients to compute.
            Must be positive. Reduced to ``len(data)`` and 64 if larger.

    Returns:
        Chebyshev coefficients, 1-D array of shape ``(numcoef,)``.

    Raises:
        ValueError:
            Data not one-dimensional or empty, or *numcoef* < 1.

    Examples:
        >>> data = 1.1 + 2.2 * numpy.exp(-numpy.arange(32) / 3.3)
        >>> chebyshev_forward(data, 16)[:8]
        array([1.36, 0.61, 0.61, 0.41, 0.2 , 0.08, 0.03, 0.01])

    """
    return numpy.asarray(_chebyfit.chebyfwd(data, numcoef))


def chebyshev_inverse(
    coef: ArrayLike, /, numdata: int
) -> NDArray[numpy.float64]:
    """Return reconstructed data from Chebyshev coefficients dj.

    Parameters:
        coef:
            Chebyshev coefficients from `chebyshev_forward`.
            Converted to float64.
        numdata:
            Number of data points to reconstruct. Must be positive
            and at least ``len(coef)``.

    Returns:
        Reconstructed data, 1-D array of shape ``(numdata,)``.

    Raises:
        ValueError:
            Parameter *coef* not one-dimensional, ``len(coef)`` not in 1-64,
            or ``numdata < len(coef)``.

    Examples:
        >>> data = 1.1 + 2.2 * numpy.exp(-numpy.arange(32) / 3.3)
        >>> data2 = chebyshev_inverse(chebyshev_forward(data, 16), len(data))
        >>> numpy.allclose(data, data2)
        True

    """
    return numpy.asarray(_chebyfit.chebyinv(coef, numdata))


def chebyshev_norm(numdata: int, numcoef: int = 32) -> NDArray[numpy.float64]:
    """Return Chebyshev polynomial normalization factors Rj.

    Rj is the sum of squares of Tj(t) over data points, such that
    Tj(t)/sqrt(Rj) are orthonormal.

    Parameters:
        numdata:
            Number of data points. Must be positive.
        numcoef:
            Number of normalization factors to compute (1-64).
            Must not exceed *numdata*.

    Returns:
        Normalization factors, 1-D array of shape ``(numcoef,)``.

    Raises:
        ValueError:
            Parameters *numcoef* or *numdata* out of range,
            or *numcoef* > *numdata*.

    Examples:
        >>> chebyshev_norm(4, 4)
        array([ 4.  ,  2.22,  4.  , 20.  ])

    """
    return numpy.asarray(_chebyfit.chebynorm(numdata, numcoef))


def chebyshev_polynom(
    numdata: int, numcoef: int = 32, *, norm: bool = False
) -> NDArray[numpy.float64]:
    """Return discrete Chebyshev polynomials Tj(t), optionally divided by Rj.

    Parameters:
        numdata:
            Number of data points. Must be positive.
        numcoef:
            Number of polynomial orders to compute (1-64).
            Must not exceed *numdata*.
        norm:
            If True, divide each Tj(t) by normalization factor Rj,
            such that the sum of Tj(t) * Tj(t)/Rj over data points is 1.
            If False (default), return unnormalized polynomials.

    Returns:
        Chebyshev polynomials, 2-D array of shape ``(numcoef, numdata)``.

    Raises:
        ValueError:
            Parameters *numcoef* or *numdata* out of range,
            or *numcoef* > *numdata*.

    Examples:
        >>> chebyshev_polynom(numdata=4, numcoef=2, norm=False)
        array([[ 1.  ,  1.  ,  1.  ,  1.  ],
            [ 1.  ,  0.33, -0.33, -1.  ]])

    """
    return numpy.asarray(_chebyfit.chebypoly(numdata, numcoef, norm))


def polynom_roots(coeffs: ArrayLike, /) -> NDArray[numpy.complex128]:
    """Return complex roots of complex polynomial.

    Uses Laguerre's method with deflation and root polishing.

    Parameters:
        coeffs:
            Polynomial coefficients ordered from smallest to largest power.
            Converted to complex128.

    Returns:
        Complex roots, 1-D array of shape ``(len(coeffs) - 1,)``.

    Raises:
        ValueError:
            Parameter *coeffs* not one-dimensional or empty,
            or root finding did not converge.

    Examples:
        >>> polynom_roots([-250.0, 155.0, -9.0, -5.0, 1.0])
        array([ 2.+0.j,  4.-3.j,  4.+3.j, -5.+0.j])

    """
    return numpy.asarray(_chebyfit.polyroots(coeffs))
