#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''

Various Deconvolution approaches used for the RF technique.

:copyright:
   The PyGLImER development team (makus@gfz-potsdam.de).
:license:
    EUROPEAN UNION PUBLIC LICENCE v. 1.2
   (https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12)
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Wednesday, 16th October 2019 02:24:30 pm
Last Modified: Friday, 20th January 2023 03:50:29 pm

'''

import numpy as np
from scipy.signal.windows import dpss
from scipy.fftpack import next_fast_len

import pyglimer.utils.signalproc as sptb


def it(P, H, dt, shift=0, width=2.5, omega_min=0.5, it_max=200):
    """
    Iterative deconvolution after Ligorria & Ammon (1999)
    Essentially, P will be deconvolved from H.

    :param P: The source wavelet estimation / denominator.
    :type P: 1D np.ndarray
    :param H: The enumerator (impulse response * source wavelet estimation).
    :type H: 1D np.ndarray
    :param dt: Sampling interval [s].
    :type dt: float
    :param shift: Time shift of main arrival [s]. The default is 0.
    :type shift: float, optional
    :param width: Gaussian width parameter. The default is 2.5.
    :type width: float, optional
    :param omega_min: Convergence control parameter (percentage improvement
        per iteration). The default is 0.5.
    :type omega_min: float, optional
    :param it_max: Maximal number of iterations before the algorithm
        interrupts, defaults to 400
    :type it_max: int, optional
    :return: rf : The receiver function.
        it : Number of iterations until algorithm converged.
        IR : Estimation of the medium's impulse response.
    :rtype: rf : np.ndarray
        it : int
        IR : np.ndarray
    """

    omega_min = omega_min/100  # change from per cent to decimal
    # create proper numpy arrays (allow functions on arrays as in Matlab)
    P = np.array(P, dtype=float)
    H = np.array(H, dtype=float)
    N = len(H)
    N2 = next_fast_len(N)

    # Pad input with zeros to the next power of 2
    P = np.append(P, np.zeros(N2-len(P)))
    H = np.append(H, np.zeros(N2-len(H)))

    # PREPARING PARAMETERS FOR LOOP #
    it = 0  # number of iteration
    r = H  # the first residual value

    # Begin iterative process:
    IR = np.zeros(N2)
    omega = 1  # start value

    # WHILE LOOP FOR ITERATIVE DECON #####
    while omega > omega_min and it < it_max:
        it = it+1

        # find cross-correlation
        a = sptb.corrf(r, P, N2)
        # Find position of maximum correlation, with k*dt
        k = np.argmax(abs(a[0:N2]))

        # Find amplitude of point with highest correlation
        # That dt is here because I don't have it in the corrf function
        ak = a[k]/(np.sum(np.power(P, 2))*dt)

        IR[k] = IR[k] + ak  # construct estimated impulse response

        # convolve impulse response and source wavelet:
        est = sptb.convf(IR, P, N2, dt)

        # compute residual for ongoing iteration it
        r_new = H - est
        omega = abs((
            np.linalg.norm(r)**2 - np.linalg.norm(r_new)**2)
            / np.linalg.norm(r)**2)
        r = r_new

    # Create receiver function
    Gauss = sptb.gaussian(N2, dt, width)
    rf = sptb.filter(IR, Gauss, dt)

    # shift and truncate RF
    if shift:  # only if shift !=0
        # rf = sptb.sshift(rf, N2, dt, shift)
        rf = np.roll(rf, round(shift/dt))
    rf = rf[0:N]

    return rf, it, IR


def spectraldivision(v, u, ndt, tshift, regul, phase, test=False):
    """
    Function spectraldivision(v,u,ndt,tshift,regul) is a standard spectral
    division frequency domain deconvolution.

    :param v: Source wavelet estimation (denominator).
    :type v: 1D np.ndarray
    :param u: Impulse response convolved by v (enumerator).
    :type u: 1D np.ndarray
    :param ndt: Sampling interval [s].
    :type ndt: float
    :param tshift: Time shift of primary arrival [s].
    :type tshift: float
    :param regul: Regularization, can be chosen by the variable "regul", this
        can be 'con', 'wat', or 'fqd' for constant damping factor, waterlevel,
        or frequency-dependent damping, respectively
    :type regul: str
    :param phase: Phase either "P" for Ps or "S" for Sp.
    :type phase: str
    :raises Exception: for uknown regulisations
    :return: qrf : Receiver function.
        lrf : Output of deoncolution of source wavelet estimation from
        longitudinal component.
    :rtype: 1D np.ndarray
    """
    phase = phase[-1].upper()

    N = len(v)

    # pre-event noise needed for regularisation parameter
    vn = np.zeros(N)
    if phase == "P":
        vn[:round((tshift-2)/ndt)] = v[:round((tshift-2)/ndt)]
    elif phase == "S":
        vn[:round((tshift/2)/ndt)] = v[:round((tshift/2)/ndt)]
    else:
        raise ValueError('Unknown teleseismic phase')

    # number of points in fft
    nf = next_fast_len(N)

    # fourier transform
    uf = np.fft.fft(u, n=nf)
    vf = np.fft.fft(v, n=nf)
    vnf = np.fft.fft(vn, n=nf)

    # denominator and regularisation
    den = np.multiply(vf, np.conj(vf))
    noise = np.multiply(vnf, np.conj(vnf))

    # which regularization do you want?
    freqdep = regul == 'fqd'
    const = regul == 'con'
    water = regul == 'wat'

    if not freqdep and not const and not water:
        raise ValueError(
            "Regularization not defined (your input: regul=%s. " % regul
            + 'Use either "fqd" for frequency-dependent or "con" for constant '
            + "value regularization or 'wat' for water-level.")

    # constant damping factor regularization
    if test:
        eps = max(den.real)*0.25
        # den = den + eps
        den[den.real < eps] = eps
    elif const:
        eps = max(noise.real)
        den = den + eps

    # frequency-dependent damping
    elif freqdep:
        den = den+noise

    # waterlevel regularization
    elif water:
        eps = max(noise.real)
        den[den.real < eps] = eps

    # numerator
    num = np.multiply(uf, np.conj(vf))
    numl = np.multiply(vf, np.conj(vf))

    # deconvolution, with scaling by 1/ndt to bring back
    # rfl peak close to unity, for any value of ndt
    rfq = num/den*(1/ndt)
    rfl = numl/den*(1/ndt)

    # SR: this is the cos^2 filter discussed in Park and Levin, 2000,
    # on page 1509 (top of right column), with fc set to 1 Hz - probably
    # comes from Helffrich's code.
    if freqdep:
        N2 = np.floor(np.size(rfq)/2)
        for i in range(int(N2)):
            fac = np.cos(np.pi/2*(i-1)/N2)**2
            rfq[i] = rfq[i]*fac

    # back transformation
    v = np.fft.fftfreq(nf, ndt)*2*np.pi
    # Re-Introduce Time shift
    dt = np.exp(-1j*v*tshift)  # /ndt
    rfq = np.multiply(rfq, dt)
    rfl = np.multiply(rfl, dt)

    qrft = np.fft.ifft(rfq, n=nf)
    qrf = qrft.real

    qrf = qrf[:N]
    lrft = np.fft.ifft(rfl, n=nf)
    lrf = lrft[:N].real
    lrf = lrf[:N]
    return qrf, lrf


def multitaper(
        P: np.ndarray, D: np.ndarray, dt: float, tshift: int or float,
        regul: str):
    """
    Estimate a receiver function with overlapping 50 s DPSS windows.

    The tapered spectra retain their complex phase until the cross-spectrum
    is formed. The normalization wavelet uses the source auto-spectrum.
    Apply the desired low-pass filter to the returned receiver function.

    Parameters
    ----------
    P : np.ndarray
        Source time function estimation.
    D : np.ndarray
        Component containing the converted wave.
    dt : float
        Sampling interval [s].
    tshift : float
        Time shift of primary arrival [s].
    regul : str
        Regularization, either 'fqd' for frequency dependent or 'con' for
        constant.

    Raises
    ------
    ValueError
        For an unknown regularization.

    Returns
    -------
    rf : np.ndarray
        The receiver function.
    lrf : np.ndarray
        The source wavelet deconvolved by itself.
    var_rf : None
        Variance is not estimated.
    tmpp : np.ndarray
        Complex receiver-function spectrum before the time shift.

    """

    # wavelet always in the center of the window
    # Original from Ved's
    # win_len = tshift*2;
    # Modification to get P&L
    # win_len = length(P)*dt;
    # Modificaiton to get Helffrich
    win_len = 50

    Nwin = round(win_len/dt)

    # Fraction of overlap overlap between moving time windows. As your TB
    # increases, the frequency smearing gets worse, which means that the RFs
    # degrate at shorter and shorter lag times. Therefore, as you increase TB,
    # you should also increase Poverlap.
    Poverlap = 0.75

    # Length of waveforms;
    nh = len(P)

    # tapernumber, bandwith
    # is in general put to NT=3, and bandwidth to 2.5
    # TB=2.5;
    # #NT=2*TB-1; #4 tapers
    # NT=3;
    TB = 4
    # NT=2*TB-1; #4 tapers
    NT = 3

    # Create moving time windowed slepians
    starts = np.arange(0, nh-Nwin+1, round((1-Poverlap)*Nwin))

    # Construct Slepians
    Etmp, lambdas = dpss(Nwin, TB, Kmax=NT, return_ratios=True)
    Etmp = Etmp.T  # 05.08.2020 tranpose slepian windows
    E = np.zeros((len(starts)*NT, nh))

    # Start Index
    n = 0

    # Keep the phase until the cross-spectrum has been formed. Taking
    # real parts here would make positive and negative lags indistinguishable.
    ESTP = np.zeros((NT, nh), dtype=complex)
    ESTD = np.zeros_like(ESTP)
    DEN_noise = np.zeros((NT, nh))

    # End the pre-event noise window two seconds before the arrival.
    noise_end = max(0, round((tshift - 2) / dt))
    Pn = np.zeros_like(P)
    Pn[:noise_end] = P[:noise_end]

    # Multitaper
    # SR: problem here is how the loop is done ... there's only a peak
    # at the pulse because the two windows of the num and den are moving
    # together. One should first compute the entire estimate of the wavelet
    # and the data for each valie of k, and then do the sum of products for
    # each k!!!

    for k in range(NT):
        for j in starts:
            E[n, j:j+Nwin] = Etmp[:, k].transpose()

            tmp1 = np.fft.fft(np.multiply(E[n, :], P))
            tmp2 = np.fft.fft(np.multiply(E[n, :], D))

            ESTP[k, :] = ESTP[k, :] + lambdas[k]*tmp1
            ESTD[k, :] = ESTD[k, :] + lambdas[k]*tmp2

            tmp1n = np.fft.fft(np.multiply(E[n, :], Pn))
            DEN_noise[k, :] += lambdas[k] * np.abs(tmp1n)**2
            n += 1

    cross = np.sum(ESTP.conj() * ESTD, axis=0)
    power = np.sum(np.abs(ESTP)**2, axis=0)
    if regul == 'fqd':
        denominator = power + DEN_noise.sum(axis=0)
        # Apply the original cosine taper to both signs of frequency.
        bins = np.abs(np.fft.fftfreq(nh)) * nh
        taper = np.cos(np.pi / 2 * bins / (nh // 2 + 1))**2
    elif regul == 'con':
        # The constant regularizer is added once per taper.
        denominator = power + NT * (DEN_noise.max() + 1)
        taper = 1.
    else:
        raise ValueError("regul must be 'fqd' or 'con'")

    scale = np.divide(taper, denominator, out=np.zeros_like(power),
                      where=denominator > 0) / dt
    tmpp = cross * scale
    # Normalization uses the source deconvolved by itself, independently
    # of the converted component.
    tmpp_l = power * scale
    shift = round(tshift / dt)
    rf = np.roll(np.fft.ifft(tmpp).real, shift)
    lrf = np.roll(np.fft.ifft(tmpp_l).real, shift)
    return rf, lrf, None, tmpp
