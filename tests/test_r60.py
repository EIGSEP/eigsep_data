"""The R60 corrections of a run's S11 readings."""

import numpy as np
import pytest

from eigsep_data.calibration import r60

F = np.arange(1.0, 250.0, 0.249)
HIGH = F > 46.875
BETA = -6e-5 + 7e-5j * (F - 147.5) / 100
STEP = 7.6e-3 * np.exp(2.8j)
SIGMA = {"ant": 5e-5, "rec": 8e-4}
T0 = r60.REC_ONSET_UNIX


def test_pool_shrinks_to_the_class_mean_by_the_scatter_it_finds():
    rng = np.random.default_rng(7)
    err = np.full(40, 1e-3)
    noise = rng.normal(size=40) + 1j * rng.normal(size=40)
    tight = 5e-3 + 1e-4 * noise
    np.testing.assert_allclose(r60.pool(tight, err), tight.mean())
    wide = 5e-3 + 1e-2 * noise
    k = (wide - r60.pool(wide, err)) / (wide - wide.mean())
    np.testing.assert_allclose(k, 1e-6 / (1e-6 + 2e-4), rtol=0.5)
    np.testing.assert_array_equal(r60.pool(wide[:2], err[:2]), wide[:2])


@pytest.fixture
def vc():
    return pytest.importorskip("eigsep_cal.vna_corrections")


def cable(amp, tau_us):
    return amp * np.exp(-2j * np.pi * F * tau_us)


def test_a_known_conjugate_term_and_steps_are_removed(vc):
    """Truth: an error network E, true standards, and a receiver whose
    reading steps; the 0 dBm antenna steps at the internal plane."""
    from eigsep_cal import calkit

    rng = np.random.default_rng(1)

    def read(y, mode):  # with D5's noise at 0 and -40 dBm
        n = rng.normal(size=F.size) + 1j * rng.normal(size=F.size)
        return vc.apply_conjugate(y + SIGMA[mode] * n, BETA)

    true = np.array([cable(0.98, 1e-3), cable(-0.98, 1e-3), 0.01 + 0 * F])
    net = np.array([cable(0.02, 5e-3), cable(0.95, 4e-3), cable(0.03, 6e-3)])
    ant, rec = cable(0.5, 0.05), cable(0.2, 0.01)
    osls = {"ant": {}, "rec": {}}
    readings = {"ant": {}, "rec": {}}
    for i in range(4):
        for mode, bank in osls.items():
            bank[T0 + i + 0.5 * (mode == "rec")] = np.array(
                [read(calkit.embed_sparams(net, s), mode) for s in true]
            )
        y = calkit.embed_sparams(net, ant + 8e-4 * HIGH)
        readings["ant"][T0 + i] = read(y, "ant")
        y = calkit.embed_sparams(net, rec) + STEP * HIGH
        readings["rec"][T0 + i + 0.5] = read(y, "rec")
    out = r60.correct_readings(F, readings, osls, true, true, BETA)
    for dut, want, tol in (("ant", ant, 4e-4), ("rec", rec, 1e-3)):
        for t, raw in readings[dut].items():
            osl = np.array([out[k, t] for k in r60.STANDARDS])
            e = calkit.network_sparams(true, osl)
            got = calkit.de_embed_sparams(e, out[dut, t])
            assert np.abs((got - want)[HIGH].mean()) < tol
            low = vc.remove_conjugate(raw, BETA)[~HIGH]
            np.testing.assert_array_equal(out[dut, t][~HIGH], low)
