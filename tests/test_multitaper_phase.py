"""Time direction and source normalisation of multitaper RFs."""
import numpy as np
import pytest

from pyglimer.rf.deconvolve import multitaper


@pytest.mark.parametrize("regul", ["con", "fqd"])
@pytest.mark.parametrize("n, lag, polarity", [(1200, 35, 1), (1201, -27, -1)])
def test_signed_delay(regul, n, lag, polarity):
    """A delayed conversion must not appear at its mirror lag."""
    source = np.zeros(n)
    response = np.zeros(n)
    source[300] = 10
    response[300 + lag] = polarity * 5
    rf, lrf, _, spectrum = multitaper(source, response, 0.1, 30, regul)
    assert np.argmax(np.abs(rf)) == 300 + lag
    assert polarity * rf[300 + lag] > 0
    assert abs(rf[300 - lag]) < 0.01 * abs(rf[300 + lag])
    assert np.argmax(lrf) == 300
    np.testing.assert_allclose(np.fft.ifft(spectrum).imag, 0, atol=1e-12)


@pytest.mark.parametrize("regul", ["con", "fqd"])
def test_source_wavelet_independent_of_response(regul):
    """The normalization trace is the source deconvolved by itself."""
    source = np.zeros(1000)
    source[250] = 10
    reference, wavelet, _, _ = multitaper(source, source, 0.1, 25, regul)
    response, other, _, _ = multitaper(source, -0.25 * source, 0.1, 25, regul)
    np.testing.assert_allclose(wavelet, reference, atol=1e-12)
    np.testing.assert_allclose(other, reference, atol=1e-12)
    np.testing.assert_allclose(response, -0.25 * reference, atol=1e-12)


def test_short_pre_event_interval():
    """With no pre-event noise, a negative slice must not use the signal."""
    source = np.zeros(1000)
    source[250] = 10
    at_zero = multitaper(source, source, 0.1, 0, 'con')[0]
    at_two = multitaper(source, source, 0.1, 2, 'con')[0]
    np.testing.assert_allclose(at_zero, np.roll(at_two, -20), atol=1e-12)
