"""The Copper Mountain R60's two errors, removed from a run's S11 readings.

The R60 VNA adds a conjugate (IQ-image) term to every reading and steps by a
complex constant at 46.875 MHz. The internal OSL removes neither.
``eigsep_cal.vna_corrections`` has the corrections of one reading; this module
says which reading gets which, and gives a builder the ``correct`` hook and
the ``osldata`` for ``eigsep_cal.S11.calibrate``.

1. **Conjugate term:** ``beta(nu)``, a line in frequency from the config,
   removed from every reading, including the lab capture that characterizes
   the internal standards.
2. **Step, 0 dBm readings** (every DUT but the receiver): the VNA's error
   terms carry it, so it is one constant at the VNA's internal plane. It is
   fitted and removed there and the reading embedded back; the 0 dBm
   standards and the lab capture stay as read.
3. **Step, receiver chain** (-40 dBm): the step is an offset of the reading
   with the powered receiver, so it is removed from the readings of the
   receiver and of its standards. The receiver is calibrated with its own
   characterization of the standards, from the lab capture with its step
   removed.

The side below 46.875 MHz stays as read (a convention: which side is right is
not known). A single fit is noisy, so the step removed is partially pooled
over the readings of a class (:func:`pool`). Frequencies in MHz, delays in us.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from ..provenance import sha256
from ._common import config_record

#: ``beta(nu) = b0 + b1 (nu - BETA_NU0) / BETA_SCALE``.
BETA_NU0, BETA_SCALE = 147.5, 100.0
#: The step fits' band: without the first sweep point, which can glitch.
FIT_BAND = (1.2, 125.3)
#: The step fits' delay reach [us] and number of DPSS terms per reading, for
#: the R60's 2026 field grid.
WINDOWS = {
    "ant": (1.6, 234),
    "amb": (0.8, 133),
    "load": (0.8, 133),
    "noise": (0.8, 133),
    "sp1": (1.2, 185),
    "sp1_open": (1.2, 185),
    "sp1_short": (1.2, 185),
    "rec": (0.8, 131),
    "standard": (0.6, 105),  # the -40 dBm internal standards
    "lab": (1.2, 186),
}
#: The field receiver first delivered power on 2026-07-13, and its step
#: appeared then: earlier and later readings are pooled apart.
REC_ONSET_UNIX = 1783916571.0  # 2026-07-13T04:22:51Z
#: Smaller classes keep their own fits.
POOL_MIN_N = 3
STANDARDS = ("VNAO", "VNAS", "VNAL")
MANUAL = ("MANUALO", "MANUALS", "MANUALL")


def pool(a, err):
    """The steps to remove, given one class's fits ``a`` +- ``err``.

    Empirical Bayes for ``a_i ~ CN(mu, tau2 + err_i^2)``: ``mu`` and
    ``tau2 >= 0`` by maximum likelihood, then each reading's posterior mean
    ``mu + (a_i - mu) tau2 / (tau2 + err_i^2)``.
    """
    a, var = np.asarray(a, complex), np.asarray(err, float) ** 2
    if a.size < POOL_MIN_N:
        return a

    def mean(tau2):
        w = 1.0 / (tau2 + var)
        return np.sum(w * a) / np.sum(w)

    def nll(tau2):
        v = tau2 + var
        return np.sum(np.log(np.pi * v) + np.abs(a - mean(tau2)) ** 2 / v)

    hi = 100.0 * max(2 * np.var(a), var.max())
    fit = minimize_scalar(
        nll, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-6 * hi}
    )
    tau2 = fit.x if fit.fun < nll(0.0) else 0.0
    mu = mean(tau2)
    return mu + (a - mu) * tau2 / (tau2 + var)


def _fit(f, y, window):
    from eigsep_cal.vna_corrections import fit_step

    return fit_step(f, y, *WINDOWS[window], band_mhz=FIT_BAND)


def characterize_osl(lab, beta, step=False):
    """The internal standards' true reflections, ``(3, nf)`` in O, S, L
    order, from the lab capture ``lab``: the VNA's error network from the
    S911T kit's traces, de-embedded from the internal standards'. ``step``
    also removes each trace's own step."""
    from eigsep_cal import calkit
    from eigsep_cal.vna_corrections import remove_conjugate, remove_step

    f = lab["freqs"] / 1e6

    def trace(k):
        y = remove_conjugate(lab[k], beta)
        return remove_step(f, y, _fit(f, y, "lab")[0]) if step else y

    kit = calkit.S911T(freq_Hz=lab["freqs"]).std_gamma
    network = calkit.network_sparams(kit, np.array([trace(k) for k in MANUAL]))
    return calkit.de_embed_sparams(
        network, np.array([trace(k) for k in STANDARDS])
    )


def correct_readings(f, readings, osls, true, true_rec, beta):
    """Every reading of a run, corrected.

    ``readings[dut][t]`` and ``osls["ant" | "rec"][t]`` (O, S, L) are the
    raw readings, as ``eigsep_cal.S11`` holds them; ``true`` and
    ``true_rec`` the internal standards' true reflections for the 0 dBm and
    the receiver chain. Returns ``{(name, t): reading}``, the standards
    under :data:`STANDARDS`.
    """
    from eigsep_cal import calkit
    from eigsep_cal.vna_corrections import remove_conjugate, remove_step

    out = {
        (k, t): remove_conjugate(y, beta)
        for bank in osls.values()
        for t, osl in bank.items()
        for k, y in zip(STANDARDS, osl)
    }

    def network(mode, t, model):
        """The error network of the set nearest ``t``, as ``calibrate``
        pairs them."""
        times = np.array(list(osls[mode]))
        t = times[np.argmin(np.abs(times - t))]
        return calkit.network_sparams(
            model, np.array([out[k, t] for k in STANDARDS])
        )

    # Each curve at the plane where its step is a constant, by class.
    curves = {}
    for t in osls["rec"]:
        for k in STANDARDS:
            curves.setdefault((k, None), {})[t] = out[k, t]
    for dut, by_time in readings.items():
        for t, y in by_time.items():
            y = out[dut, t] = remove_conjugate(y, beta)
            on = t >= REC_ONSET_UNIX if dut == "rec" else None
            if dut != "rec":
                y = calkit.de_embed_sparams(network("ant", t, true), y)
            curves.setdefault((dut, on), {})[t] = y

    fixed = {}
    for (name, _), by_time in curves.items():
        window = "standard" if name in STANDARDS else name
        fits = [_fit(f, y, window) for y in by_time.values()]
        for (t, y), a in zip(by_time.items(), pool(*zip(*fits))):
            fixed[name, t] = remove_step(f, y, a)
    out.update({k: y for k, y in fixed.items() if k[0] in STANDARDS})

    # Back to readings; the untouched side stays as read.
    high = remove_step(f, np.zeros(f.size), 1.0) != 0
    for (dut, t), g in fixed.items():
        if dut in STANDARDS:
            continue
        mode = "rec" if dut == "rec" else "ant"
        if dut == "rec":
            # calibrate takes one characterization, the 0 dBm chain's
            g = calkit.de_embed_sparams(network(mode, t, true_rec), g)
        y = calkit.embed_sparams(network(mode, t, true), g)
        out[dut, t] = np.where(high, y, out[dut, t])
    return out


def builder_options(cfg, s11_dir, find, out_root, osl_path, **s11_kw):
    """A builder's ``correct``, ``osldata`` and ``corrections``, from its
    config entry ``s11_corrections``: ``beta`` (``b0`` and ``b1``, each
    ``[re, im]``) and ``lab_osl``, the lab capture's path in the campaign
    tree, which ``find`` resolves. ``s11_dir`` and ``s11_kw`` are the run's
    ``S11`` arguments. The characterization is written to ``osl_path``."""
    from eigsep_cal import S11

    lab_path = find(cfg["lab_osl"])
    lab = dict(np.load(lab_path))
    s11 = S11(str(s11_dir), **s11_kw)
    if not np.array_equal(lab["freqs"], s11.freqs):
        raise ValueError(f"{lab_path} is not on the sweeps' frequencies")
    f = s11.freqs_mhz
    b0, b1 = (complex(*cfg["beta"][k]) for k in ("b0", "b1"))
    beta = b0 + b1 * ((f - BETA_NU0) / BETA_SCALE)
    true = characterize_osl(lab, beta)
    readings = {d: dict(zip(*s11.get_all_s11s(d, "raw"))) for d in s11.duts}
    fixed = correct_readings(
        f, readings, s11.osls, true, characterize_osl(lab, beta, True), beta
    )
    Path(osl_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(osl_path, freqs=lab["freqs"], O=true[0], S=true[1], L=true[2])
    record = {
        **cfg,
        "lab_osl_sha256": sha256(lab_path),
        "internal_osl": config_record(osl_path, out_root),
    }
    return {
        "correct": lambda y, name, t: fixed[name, t],
        "osldata": osl_path,
        "corrections": {"s11_corrections": record},
    }
