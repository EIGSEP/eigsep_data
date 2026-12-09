"""The builders' optional ``correct`` hook reaches every S11 calibration."""

import sys
import types

import numpy as np
import pytest

from eigsep_data.calibration import build_noise_source as bns
from eigsep_data.calibration import build_tcal as bt

T = [10.0, 20.0]
CFG = dict(
    s11_epoch_split_utc="1970-01-01T00:00:15Z",
    span_utc=["1970-01-01T00:00:00Z", "1970-01-01T00:01:00Z"],
    limits={"s11_hold_s": 1.0},
    s11_year=2026,
    s11_pattern="*.h5",
)


class FakeS11:
    """``eigsep_cal.S11``: ``calibrate`` passes every reading to
    ``correct(reading, name, t)``, as eigsep_cal does."""

    freqs, skipped = np.linspace(50e6, 60e6, 5), []

    def __init__(self, *args, **kw):
        pass

    def calibrate(self, *args, **kw):
        fix = kw.get("correct", lambda y, name, t: y)
        self.kw = kw
        self.g = {
            d: [fix(i + 0.0 * self.freqs, d, t) for t in T]
            for i, d in enumerate(("ant", "amb", "rec"))
        }
        return self

    def get_all_s11s(self, dut, plane):
        return T, self.g[dut]


@pytest.fixture(autouse=True)
def fake_eigsep_cal(monkeypatch):
    monkeypatch.setitem(sys.modules, "eigsep_cal", types.ModuleType("x"))
    monkeypatch.setattr(sys.modules["eigsep_cal"], "S11", FakeS11, False)
    s11 = types.ModuleType("eigsep_cal.s11")
    s11.PACKAGED_FILES = {2026: {"switchpaths": "sw"}}
    monkeypatch.setitem(sys.modules, "eigsep_cal.s11", s11)


def test_tcal_s11_without_a_hook_is_unchanged_and_with_one_corrected():
    ch, seen = np.array([51.0, 55.0, 59.0]), []
    plain = bt.s11_on_channels("d", "sw", "osl", ch, CFG)[0]
    fixed = bt.s11_on_channels(
        "d", "sw", "osl", ch, CFG, lambda y, n, t: seen.append(n) or y + 1
    )[0]
    assert sorted(seen) == sorted(["ant", "amb", "rec"] * 2)
    for d in plain:
        np.testing.assert_array_equal(fixed[d][1], plain[d][1] + 1)


def test_bench_s11_passes_only_the_options_given():
    def hook(y, name, t):
        return y

    assert bns.bench_s11("d", CFG).kw == {}
    got = bns.bench_s11("d", CFG, hook, "osl.npz").kw
    assert got == {"correct": hook, "osldata": "osl.npz", "switchpaths": "sw"}


@pytest.mark.parametrize("main", [bt.main, bns.main])
def test_a_hook_without_corrections_to_record_is_refused(main):
    with pytest.raises(ValueError, match="corrections to record"):
        main(["v0000"], correct=lambda y, name, t: y)
