"""Build ``derived/tcal/<version>/``: the field temperature calibration.

Collects, for the stretches of a campaign where the RF switch was cycling
through its calibrators, everything :mod:`eigsep_data.products.tcal` needs
to put an integration of the switched input on a kelvin scale at
reference plane P:

- one masked, integration-time-weighted mean spectrum per ambient-load
  (RFAMB) and noise-source (RFNON) visit, labelled with its receiver
  regime from the curated calibration windows;
- every field S11 sweep of the antenna, the ambient load and the receiver,
  calibrated to plane P with ``eigsep_cal.S11`` and put on the correlator
  channels;
- every load-thermistor reading in the same span;
- the noise-source excess as the receiver takes it, ``t_ns_k``: an assumed
  value, or one value per channel built from a bench-measured
  ``derived/noise_source/<version>/`` (:func:`noise_source_tns`), applied
  to every integration. Two options of the config's ``t_ns`` (absent in
  v0004, whose behaviour is the default): ``t_off``, the noise path's
  temperature when off taken as the noise-diode board's thermistor rather
  than the load's (:func:`board_minus_load`), and ``load_path``, the
  ambient load's noise carried to P through its switch path. The
  ``visit_rejection`` option ``comb_mask``/``comb_max_fraction`` (from
  v0006) drops whole visits an identified comb hits (:func:`comb_hit`).
  A third ``t_ns`` option,
  ``per_integration`` (from v0006; needs ``t_off``), stores ``T_NS``'s
  linear terms and the board-minus-load difference at each noise-source
  visit (:func:`tns_terms`, :func:`visit_board_minus_load`), so that the
  reader evaluates ``T_NS`` per integration from the measured
  temperatures instead of applying ``t_ns_k`` to every one. The build
  stops if a kept visit has no reading in its dwell.
- The config's ``s11_corrections`` (from v0006) removes the R60 VNA's
  conjugate term and 46.875 MHz step from every S11 reading
  (:mod:`~eigsep_data.calibration.r60`) and writes the internal OSL it used
  beside the product, ``internal_osl.npz``.

The campaign's choices (span, switched input, flag product, visit
rejection, interpolation limits, the noise source) are the version's
``config.json``; the manifest records it. It writes ``solutions.npz`` and
``manifest.json``; the hand-written ``README.md`` beside them says what the
product is for. Run::

    EIGSEP_CAMPAIGN_ROOT=/path/to/marjum-2026-07 eigsep-build-tcal v0004

The calibration itself (interpolation, limits, equations) is applied when a
row is loaded, by :mod:`eigsep_data.products.tcal` and ``eigsep_cal.dicke``;
nothing here computes a temperature.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..clock import to_unix_time
from ..index import MetadataIndex
from ..numerics import interp_complex, weighted_mean
from ..paths import get_campaign_root
from ..products.base import derived_dir
from ..provenance import sha256
from ..units import celsius_to_kelvin
from . import r60
from ._common import code_provenance, config_record, load_config


def regime_of(files, windows):
    """Receiver regime of each visit, from the curated cal windows.

    Matched on file, not time: the windows are bounded by filenames, which
    are file close times and trail the rows by a minute or two. A visit
    takes the label of the window whose ``file_first`` .. ``file_last``
    range holds its first file; a visit in no window gets none and is
    dropped rather than guessed.
    """
    out = []
    for f in files:
        hit = windows[(windows.file_first <= f) & (windows.file_last >= f)]
        out.append(hit.receiver_regime.iloc[0] if len(hit) else "")
    return np.array(out, dtype=str)


def select_span(index, cfg, **kw):
    sel = index.select(time=tuple(cfg["span_utc"]), **kw)
    return sel.select(files=tuple(cfg["files"]))


def visits(index, state, windows, cfg):
    key = cfg["key"]
    sel = select_span(index, cfg, rfswitch=state)
    loaded = sel.load(keys=[key])
    p = np.asarray(loaded.data[key], dtype=float)
    t = loaded.meta.time_best.to_numpy(dtype=float)
    tau = loaded.meta.integration_time.to_numpy(dtype=float)
    files = loaded.meta.file.to_numpy(str)
    order = np.argsort(t, kind="stable")
    p, t, tau, files = p[order], t[order], tau[order], files[order]
    freqs = np.asarray(loaded.freq, dtype=float)
    words, tested = flag_words(sel, t, freqs, index, cfg)
    rfi = on_full_axis(words, tested, freqs.size, cfg["rfi_mask"])
    rej = cfg["visit_rejection"]
    comb = None
    if "comb_mask" in rej:
        # on the channels the flag product tested only: the rest of the
        # axis carries no flag and would dilute a visit's fraction
        comb = (words & rej["comb_mask"]) != 0
    masked_frac = []
    usable = ~np.all(p == 0, axis=1)
    starts = np.flatnonzero(np.r_[True, np.diff(t) > cfg["max_row_gap_s"]])
    stops = np.r_[starts[1:], t.size]
    rows = []
    for a, b in zip(starts, stops):
        use = a + np.flatnonzero(usable[a:b])
        spec = None
        if use.size:
            spec, frac = masked_mean(p[use], tau[use], rfi[use])
            masked_frac.append(frac)
        rows.append(
            {
                "t": (
                    np.average(t[use], weights=tau[use])
                    if use.size
                    else np.nan
                ),
                "file": files[a],
                "n": use.size,
                "p": spec,
                **({"comb": float(comb[use].mean()) if use.size else 0.0}
                   if comb is not None else {}),
            }
        )
    v = pd.DataFrame(rows)
    v["regime"] = regime_of(v.file, windows)
    regimes = tuple(cfg["regimes"])
    keep = (v.n >= cfg["min_visit_rows"]) & v.regime.isin(regimes)
    log = {
        "visits_found": int(len(v)),
        "dropped_partial": int((v.n < cfg["min_visit_rows"]).sum()),
        "dropped_regime": int(
            ((v.n >= cfg["min_visit_rows"]) & ~v.regime.isin(regimes)).sum()
        ),
        "kept": int(keep.sum()),
        "rows_per_visit": [int(v.n[keep].min()), int(v.n[keep].max())],
        "masked_sample_fraction": {
            "median_over_visits": float(np.median(masked_frac)),
            "max_over_visits": float(np.max(masked_frac)),
        },
    }
    v = v[keep].reset_index(drop=True)
    if comb is not None:
        log["dropped_comb"], v = comb_hit(v, rej["comb_max_fraction"])
    bad, v = contaminated(v, freqs, rej)
    log["dropped_contaminated"] = bad
    log["kept"] = int(len(v))
    return v, freqs, log


def flag_words(sel, t, freqs, index, cfg):
    """The flag product's words on the raw rows, and the slice of the
    correlator axis ``freqs`` their channels cover.

    The flag cubes cover only their tested domain. Rows are matched to the
    raw load (times ``t``, sorted) by time, which must agree exactly.
    """
    fb = sel.load_bundle(
        key=cfg["key"], root=index_root(index), products=[cfg["flags"]]
    )
    skipped = fb.provenance["products"]["flags"]["skipped"]
    if skipped:
        raise SystemExit(f"{cfg['flags']} missing for {skipped}")
    order = np.argsort(fb.t, kind="stable")
    if not np.array_equal(fb.t[order], t):
        raise SystemExit("flag rows do not align with the raw rows")
    lo = int(np.argmin(np.abs(freqs - fb.freqs_mhz[0])))
    assert np.allclose(freqs[lo : lo + fb.freqs_mhz.size], fb.freqs_mhz)
    return fb.flags[order], slice(lo, lo + fb.freqs_mhz.size)


def on_full_axis(words, tested, nchan, mask):
    """The bits ``mask`` of the flag ``words`` on the full correlator axis
    of ``nchan`` channels. Channels outside ``tested``, the slice the
    words cover, carry no flag information and are left unflagged."""
    out = np.zeros((words.shape[0], nchan), dtype=bool)
    out[:, tested] = (words & mask) != 0
    return out


def index_root(index):
    """The campaign tree the index's raw data (and flag cubes) live in."""
    return Path(index.data_dir).resolve().parent


def masked_mean(p, tau, rfi):
    """Integration-time-weighted mean of one visit, masked per sample.

    Masks the flag product's RFI and wrapped (negative) samples. Returns the
    spectrum (NaN in a channel with no unmasked sample) and the fraction of
    samples masked.
    """
    bad = rfi | (p < 0)
    spec = weighted_mean(p, np.where(bad, 0.0, tau[:, None]), axis=0)
    return spec, float(bad.mean())


def comb_hit(v, max_fraction):
    """Drop whole visits in which the config's ``comb_mask`` bits (an
    identified comb) cover more than ``max_fraction`` of the cells the
    flag product tested: masking those cells leaves comb power in the
    rest of such a visit. Returns the dropped visits (UTC and fraction)
    and the rest."""
    hit = (v.comb > max_fraction).to_numpy()
    dropped = [
        {
            "utc": datetime.fromtimestamp(t, timezone.utc).strftime(
                "%m-%d %H:%M"
            ),
            "comb_fraction": float(c),
        }
        for t, c in zip(v.t[hit], v.comb[hit])
    ]
    return dropped, v[~hit].reset_index(drop=True)


def contaminated(v, freqs, rej):
    """Drop visits that disagree with their neighbours in many channels.

    A visit is dropped when more than ``max_bad_channels`` channels in
    ``band_mhz`` sit more than ``frac`` from the median of its neighbouring
    visits (up to two either side, same regime). Returns the dropped visits
    (UTC and channel count) and the rest. (The median is a flagging
    statistic here, not an estimate.)
    """
    band = (freqs >= rej["band_mhz"][0]) & (freqs < rej["band_mhz"][1])
    p = np.stack(v.p.to_list())
    n_bad = np.zeros(len(v), dtype=int)
    for i in range(len(v)):
        nb = [
            j
            for j in range(i - 2, i + 3)
            if j != i and 0 <= j < len(v) and v.regime[j] == v.regime[i]
        ]
        if len(nb) < 2:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            r = p[i][band] / np.median(p[nb][:, band], axis=0)
        n_bad[i] = int(np.sum(np.abs(r - 1) > rej["frac"]))
    drop = n_bad > rej["max_bad_channels"]
    dropped = [
        {
            "utc": datetime.fromtimestamp(t, timezone.utc).strftime(
                "%m-%d %H:%M"
            ),
            "channels_off": int(n),
        }
        for t, n in zip(v.t[drop], n_bad[drop])
    ]
    return dropped, v[~drop].reset_index(drop=True)


def s11_on_channels(
    s11_dir, switch_path, osl_path, freqs_mhz, cfg, correct=None
):
    from eigsep_cal import S11

    kw = {} if correct is None else {"correct": correct}
    s = S11(s11_dir).calibrate(switch_path, osl_path, **kw)
    fs = s.freqs / 1e6
    split = to_unix_time(cfg["s11_epoch_split_utc"])
    span = [to_unix_time(x) for x in cfg["span_utc"]]
    out, log = {}, {"skipped_files": [list(x) for x in s.skipped]}
    for dut in ("ant", "amb", "rec"):
        t, g = s.get_all_s11s(dut, "default")
        t = np.asarray(t, dtype=float)
        keep = (t >= span[0]) & (t < span[1])
        t, g = t[keep], np.asarray(g)[keep]
        on = interp_complex(freqs_mhz, fs, g)
        epoch = np.where(t < split, "pre-gap", "post-gap")
        out[dut] = (t, on, epoch)
        log[dut] = {
            "sweeps": int(t.size),
            "plane": "lna (P)" if dut != "rec" else "dut (P, receiver)",
            "utc": [
                datetime.fromtimestamp(x, timezone.utc).strftime("%m-%d %H:%M")
                for x in t
            ],
        }
    # The hold limit must keep a held sweep inside its own epoch.
    for dut, (t, _, epoch) in out.items():
        pre, post = t[epoch == "pre-gap"], t[epoch == "post-gap"]
        if pre.size and post.size:
            assert (
                cfg["limits"]["s11_hold_s"] < (post.min() - pre.max()) / 2
            ), dut
    return out, log, fs


def thermistor(index, cfg):
    sel = index.select(time=tuple(cfg["span_utc"]))
    m = sel.meta
    t = m.time_best.to_numpy(dtype=float)
    c = pd.to_numeric(m[cfg["load_thermistor_c"]], errors="coerce").to_numpy(
        float
    )
    ok = np.isfinite(t) & np.isfinite(c)
    order = np.argsort(t[ok], kind="stable")
    tt, kk = t[ok][order], celsius_to_kelvin(c[ok][order])
    # Collapse duplicate timestamps (one row per file per integration).
    tt, first = np.unique(tt, return_index=True)
    return (
        tt,
        kk[first].astype(np.float32),
        {
            "readings": int(tt.size),
            "rows_without_reading": int((~ok).sum()),
            "range_k": [float(kk.min()), float(kk.max())],
        },
    )


def board_minus_load(index, cfg, board_c, window_utc=None, valid_c=(5, 60)):
    """The noise-diode board's thermistor minus the load's, per reading.

    Rows of ``index`` in ``window_utc`` (default the config's span) where
    both read inside ``valid_c`` (deg C; outside it a thermistor is
    unplugged or railed), one per timestamp. Returns the times and the
    differences (K)."""
    sel = index.select(time=tuple(window_utc or cfg["span_utc"]))
    m = sel.meta
    t = m.time_best.to_numpy(dtype=float)
    tb = pd.to_numeric(m[board_c], errors="coerce").to_numpy(float)
    tl = pd.to_numeric(m[cfg["load_thermistor_c"]], errors="coerce")
    tl = tl.to_numpy(float)
    lo, hi = valid_c
    ok = np.isfinite(t) & (tb > lo) & (tb < hi) & (tl > lo) & (tl < hi)
    t, d = t[ok], (tb - tl)[ok]
    order = np.argsort(t, kind="stable")
    t, first = np.unique(t[order], return_index=True)
    return t, d[order][first]


def noise_source_tns(
    ns,
    freqs,
    s11,
    therm_k,
    check_band_mhz,
    dt_board_k=None,
    load_gain=None,
):
    """``t_ns_k`` per channel from a ``noise_source`` product.

    ``T_NS = M_NS (T_off + T_ex) - M_amb T_load``
    (``eigsep_cal.noise_source.tns_as_received``): the bench excess at P (the
    product's smooth fit), the noise-source path's reflection at P (lab) and
    the field receiver's and ambient load's reflections at P, averaged over
    the campaign's sweeps, with T_load the mean load thermistor. One spectrum
    for every integration; the check records how far it would move if each
    receiver sweep (with its nearest ambient-load sweep) were used.

    By default T_off = T_load. ``dt_board_k`` (times, differences), from
    :func:`board_minus_load`, sets T_off = T_load + their mean, the diode
    board's temperature, and the check then also records how far T_NS
    would move if each reading's own difference were used. ``load_gain``
    (per channel) carries the ambient load to P through its switch path:
    ``T_load,P = G T_load + (1 - G) T_off`` in the load term."""
    from eigsep_cal.dicke import mismatch
    from eigsep_cal.noise_source import tns_as_received

    t_ex = ns.on(freqs, smooth=True)
    idx = np.searchsorted(ns.freqs, freqs)
    g_ns = ns.gamma_ns[np.clip(idx, 0, ns.freqs.size - 1)]
    (tr, gr, _), (ta, ga, _) = s11["rec"], s11["amb"]
    t_load = float(np.mean(therm_k))
    near = np.array([np.argmin(np.abs(ta - t)) for t in tr])
    b = (freqs >= check_band_mhz[0]) & (freqs <= check_band_mhz[1])
    extra = {}
    if dt_board_k is None and load_gain is None:
        t_ns = tns_as_received(
            t_ex, g_ns, np.mean(gr, axis=0), np.mean(ga, axis=0), t_load
        )
        per_sweep = tns_as_received(t_ex, g_ns, gr, ga[near], t_load)
    else:
        dt = 0.0 if dt_board_k is None else float(np.mean(dt_board_k[1]))
        t_off = t_load + dt
        gain = 1.0 if load_gain is None else np.asarray(load_gain, float)
        t_load_p = gain * t_load + (1.0 - gain) * t_off
        g_rec, g_amb = np.mean(gr, axis=0), np.mean(ga, axis=0)
        t_ns = tns_as_received(t_ex, g_ns, g_rec, g_amb, t_load_p, t_off)
        per_sweep = tns_as_received(
            t_ex, g_ns, gr, ga[near], t_load_p, t_off
        )
        extra["t_off_k"] = t_off
        if load_gain is not None:
            extra["load_path_gain_in_band"] = [
                float(np.nanmin(gain[b])),
                float(np.nanmax(gain[b])),
            ]
        if dt_board_k is not None:
            # d T_NS / d T_off at fixed T_load: M_NS - (1 - G) M_amb.
            m_ns = np.real(mismatch(g_ns, g_rec))
            m_amb = np.real(mismatch(g_amb, g_rec))
            slope = np.nanmean(((m_ns - (1.0 - gain) * m_amb) / t_ns)[b])
            d = np.asarray(dt_board_k[1], float)
            frac = slope * (d - dt)
            hours = np.floor(np.asarray(dt_board_k[0]) / 3600.0)
            hourly = pd.Series(frac).groupby(hours).mean().to_numpy()
            extra["board_minus_load_k"] = {
                "readings": int(d.size),
                "mean": dt,
                "std": float(np.std(d)),
                "p05_p95": [float(np.percentile(d, 5)),
                            float(np.percentile(d, 95))],
                "min_max": [float(d.min()), float(d.max())],
            }
            extra["frac_change_if_per_reading"] = {
                "band_mean_dtns_dtoff_per_k": float(slope),
                "rms": float(np.sqrt(np.mean(frac**2))),
                "p05_p95": [float(np.percentile(frac, 5)),
                            float(np.percentile(frac, 95))],
                "max_abs": float(np.max(np.abs(frac))),
                "hourly_mean_max_abs": float(np.max(np.abs(hourly))),
            }
    dev = (per_sweep[:, b] - t_ns[b]) / t_ns[b]
    check = {
        "band_mhz": list(check_band_mhz),
        "receiver_sweeps": int(tr.size),
        "max_abs_frac_change_if_per_sweep": float(np.nanmax(np.abs(dev))),
        "rms_frac_change_if_per_sweep": float(np.sqrt(np.nanmean(dev**2))),
        "t_load_k": t_load,
        "t_ns_k_range_in_band": [
            float(np.nanmin(t_ns[b])),
            float(np.nanmax(t_ns[b])),
        ],
        **extra,
    }
    return t_ns.astype(float), check


def tns_terms(ns, freqs, s11, load_gain=None):
    """The terms of ``T_NS = c0 + c_off T_off + c_load T_load``, per channel:
    :func:`noise_source_tns`'s equation with the same campaign-mean
    reflections, ``c0 = M_NS T_ex``, ``c_off = M_NS - (1 - G) M_amb``,
    ``c_load = -G M_amb`` (``G = 1`` without ``load_gain``)."""
    from eigsep_cal.dicke import mismatch

    t_ex = ns.on(freqs, smooth=True)
    idx = np.searchsorted(ns.freqs, freqs)
    g_ns = ns.gamma_ns[np.clip(idx, 0, ns.freqs.size - 1)]
    g_rec = np.mean(s11["rec"][1], axis=0)
    g_amb = np.mean(s11["amb"][1], axis=0)
    m_ns = np.real(mismatch(g_ns, g_rec))
    m_amb = np.real(mismatch(g_amb, g_rec))
    gain = 1.0 if load_gain is None else np.asarray(load_gain, float)
    return (
        m_ns * t_ex,
        m_ns - (1.0 - gain) * m_amb,
        -gain * m_amb * np.ones_like(m_ns),
    )


def visit_board_minus_load(dt_board_k, visit_t, dwell_s):
    """Mean board-minus-load difference (K) over the readings within
    ``dwell_s`` of each visit time (NaN where there are none), and the
    number of readings. The diode heats its board in every noise-source
    dwell, so a visit sees more than the all-readings mean."""
    t, d = (np.asarray(a, float) for a in dt_board_k)
    lo = np.searchsorted(t, np.asarray(visit_t) - dwell_s, side="left")
    hi = np.searchsorted(t, np.asarray(visit_t) + dwell_s, side="right")
    cs = np.concatenate([[0.0], np.cumsum(d)])
    n = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)
    return mean, n


def check_config(cfg):
    """Refuse options that cannot be built together, before any load."""
    rej, tns = cfg["visit_rejection"], cfg["t_ns"]
    if ("comb_mask" in rej) != ("comb_max_fraction" in rej):
        raise SystemExit(
            "visit_rejection: comb_mask and comb_max_fraction go together"
        )
    if "per_integration" in tns:
        missing = [k for k in ("noise_source", "t_off") if k not in tns]
        if missing:
            raise SystemExit(
                "t_ns.per_integration needs t_ns." + ", t_ns.".join(missing)
            )
        if "dwell_s" not in tns["per_integration"]:
            raise SystemExit("t_ns.per_integration needs dwell_s")


def main(argv=None, correct=None, corrections=None, osldata=None):
    """The command. From Python, ``correct`` is passed to every
    ``S11.calibrate`` (``eigsep_cal``'s reading-correction hook) and
    ``osldata`` replaces the packaged internal-OSL file; ``corrections``,
    required with ``correct``, says what the hook applies and is written
    verbatim as top-level keys of the manifest."""
    if correct is not None and not corrections:
        raise ValueError("a correct hook needs corrections to record")
    import eigsep_cal.s11

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("version", help="product version, e.g. v0004")
    ap.add_argument(
        "--products",
        help="campaign tree to read the config from and write derived/tcal/ "
        "in (default: the campaign root, which also supplies the raw data)",
    )
    ap.add_argument(
        "--config", help="build config (default: <version dir>/config.json)"
    )
    args = ap.parse_args(argv)

    root = get_campaign_root(required=True)
    proot = Path(args.products) if args.products else root
    out_dir = derived_dir(proot, "tcal", args.version)
    cfg, cfg_path = load_config(proot, "tcal", args.version, args.config)
    check_config(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    switch = root / cfg["switch_sparams"]
    if correct is None and "s11_corrections" in cfg:
        r = r60.builder_options(
            cfg["s11_corrections"],
            root / "data" / "s11",
            lambda rel: root / rel,
            proot,
            out_dir / "internal_osl.npz",
        )
        correct, osldata = r["correct"], r["osldata"]
        corrections = r["corrections"]
    packaged = eigsep_cal.s11.PACKAGED_FILES[cfg["osl_year"]]["osldata"]
    osl = osldata or packaged
    windows = pd.DataFrame(
        [json.loads(x) for x in open(root / cfg["cal_windows"])]
    )
    limits = cfg["limits"]

    index = MetadataIndex(root / "data")
    amb, freqs, amb_log = visits(index, "RFAMB", windows, cfg)
    non, freqs_n, non_log = visits(index, "RFNON", windows, cfg)
    assert np.array_equal(freqs, freqs_n)
    s11, s11_log, vna_mhz = s11_on_channels(
        root / "data" / "s11", switch, osl, freqs, cfg, correct
    )
    therm_t, therm_k, therm_log = thermistor(index, cfg)

    tns_cfg = cfg["t_ns"]
    ns_input = None
    if "noise_source" in tns_cfg:
        from ..products import noise_source

        ver = tns_cfg["noise_source"]
        ns_root = next(
            r
            for r in (proot, root)
            if (
                derived_dir(r, "noise_source", ver) / "solutions.npz"
            ).is_file()
        )
        ns = noise_source.load(ver, root=ns_root)
        dt_board, load_gain = None, None
        formula = (
            "M_NS (T_load + T_ex) - M_amb T_load, campaign-mean field "
            "Gamma_rec and Gamma_amb at P, lab Gamma_NS at P, mean load "
            "thermistor"
        )
        if "t_off" in tns_cfg:
            to = tns_cfg["t_off"]
            dt_board = board_minus_load(
                index,
                cfg,
                to["board_thermistor_c"],
                to.get("window_utc"),
                tuple(to.get("valid_c", (5, 60))),
            )
        if "load_path" in tns_cfg:
            from ..noise_source_bench import path_gain

            with np.load(switch) as sp:
                g = path_gain(np.zeros(vna_mhz.size), sp[tns_cfg["load_path"]])
            load_gain = np.interp(freqs, vna_mhz, g, left=np.nan, right=np.nan)
        if dt_board is not None or load_gain is not None:
            formula = (
                "M_NS (T_off + T_ex) - M_amb T_load,P; T_off = T_load + "
                "mean(diode board - load thermistor)"
                if dt_board is not None
                else "M_NS (T_load + T_ex) - M_amb T_load,P; T_off = T_load"
            )
            formula += (
                "; T_load,P = G T_load + (1 - G) T_off, G the "
                f"{tns_cfg['load_path']} path's available gain (Gamma = 0)"
                if load_gain is not None
                else "; T_load,P = T_load"
            )
            formula += (
                "; campaign-mean field Gamma_rec and Gamma_amb at P, lab "
                "Gamma_NS at P, mean load thermistor"
            )
        t_ns, check = noise_source_tns(
            ns,
            freqs,
            s11,
            therm_k,
            tns_cfg["check_band_mhz"],
            dt_board_k=dt_board,
            load_gain=load_gain,
        )
        per_int = {}
        if "per_integration" in tns_cfg:
            to, pi = tns_cfg["t_off"], tns_cfg["per_integration"]
            c0, c_off, c_load = tns_terms(ns, freqs, s11, load_gain)
            t_off = check["t_off_k"]
            again = c0 + c_off * t_off + c_load * check["t_load_k"]
            ok = np.isfinite(t_ns)
            if not np.allclose(again[ok], t_ns[ok], rtol=1e-9, atol=0):
                raise RuntimeError("T_NS terms do not reproduce t_ns_k")
            dwell, n = visit_board_minus_load(
                board_minus_load(
                    index, cfg, to["board_thermistor_c"], None,
                    tuple(to.get("valid_c", (5, 60))),
                ),
                non.t.to_numpy(float),
                float(pi["dwell_s"]),
            )
            if np.any(n == 0):
                # A NaN here would take the calibration of every row the
                # visit brackets with it (products.tcal interpolates it).
                raise SystemExit(
                    "t_ns.per_integration: no valid board and load reading "
                    f"within {float(pi['dwell_s']):g} s of the noise-source "
                    "visits at "
                    + ", ".join(
                        datetime.fromtimestamp(x, timezone.utc).strftime(
                            "%m-%d %H:%M"
                        )
                        for x in non.t.to_numpy(float)[n == 0]
                    )
                )
            per_int = dict(
                t_ns_c0_k=c0, t_ns_c_off=c_off, t_ns_c_load=c_load,
                non_dboard_k=dwell,
            )
            check["per_integration"] = {
                "dwell_s": float(pi["dwell_s"]),
                "readings_per_visit": [int(n.min()), int(n.max())],
                "visit_board_minus_load_k": {
                    "mean": float(np.mean(dwell)),
                    "min_max": [float(np.min(dwell)),
                                float(np.max(dwell))],
                },
            }
            formula += (
                "; per integration (reader): T_off(t) = T_load(t) + D(t), "
                "D the noise-source visits' dwell-mean board - load, "
                "interpolated as the visit spectra"
            )
        t_ns_model = {
            "t_ns_k": "spectrum on freqs (solutions.npz)"
            + ("; at the campaign means, superseded per integration by "
               "t_ns_c0_k, t_ns_c_off, t_ns_c_load and non_dboard_k"
               if per_int else ""),
            "t_ns_source": f"derived/noise_source/{ver}: bench-measured excess at P "
            "(smooth fit), converted to the field receiver with "
            "eigsep_cal.noise_source.tns_as_received",
            "t_ns_formula": formula,
            "t_ns_check": check,
        }
        ns_input = {
            "version": ver,
            "sha256": sha256(
                derived_dir(ns_root, "noise_source", ver) / "solutions.npz"
            ),
            "provenance": ns.manifest.get("provenance", {}).get("code"),
        }
    else:
        t_ns = float(tns_cfg["assumed_k"])
        t_ns_model = {"t_ns_k": t_ns, "t_ns_source": tns_cfg["source"]}
        per_int = {}

    sols = dict(
        freqs=freqs,
        keys=np.array([cfg["key"]]),
        t_ns_k=t_ns,
        **limits,
        amb_t=amb.t.to_numpy(float),
        amb_p=np.stack(amb.p.to_list()),
        amb_regime=amb.regime.to_numpy(str),
        non_t=non.t.to_numpy(float),
        non_p=np.stack(non.p.to_list()),
        non_regime=non.regime.to_numpy(str),
        therm_t=therm_t,
        therm_k=therm_k,
        **per_int,
    )
    for dut, (t, g, epoch) in s11.items():
        sols[f"s11_{dut}_t"] = t
        sols[f"s11_{dut}"] = g.astype(np.complex64)
        sols[f"s11_{dut}_epoch"] = epoch
    np.savez_compressed(out_dir / "solutions.npz", **sols)

    manifest = {
        "provenance": {
            "product": "tcal",
            "version": args.version,
            "built_utc": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "builder": "eigsep_data.calibration.build_tcal (eigsep-build-tcal)",
            "argv": sys.argv[1:],
            "config": config_record(cfg_path, proot),
            "code": code_provenance(),
        },
        "applies_to": {
            "keys": [cfg["key"]],
            "antenna": cfg["antenna"],
            "plane": "P",
        },
        "model": {
            "equations": "eigsep_cal.dicke.tstar_coefficients, receiver_s11_coefficients",
            **t_ns_model,
            "visit_average": "integration-time-weighted mean; per-sample mask: flag-product RFI bits, wrapped samples, dropped integrations",
            "flags": cfg["flags"],
            "rfi_mask": cfg["rfi_mask"],
            "visit_rejection": cfg["visit_rejection"],
            "omits": [
                "receiver noise waves",
                *(
                    [
                        "noise-source port mismatch (VNANON/RFNON paths uncharacterized)"
                    ]
                    if ns_input is None
                    else []
                ),
                "loss in balun, coax and RFANT switch path (temperatures stay at P)",
            ],
        },
        "limits": limits,
        "inputs": {
            "switch_sparams": {
                "path": cfg["switch_sparams"],
                "sha256": sha256(switch),
            },
            "internal_osl": {
                "path": (
                    config_record(osldata, proot)["path"]
                    if osldata
                    else "eigsep_cal package data/" + Path(osl).name
                ),
                "sha256": sha256(osl),
            },
            "s11_manifest_sha256": sha256(
                root / "data" / "s11" / "manifest.csv"
            ),
            "cal_windows_sha256": sha256(root / cfg["cal_windows"]),
            **({"noise_source": ns_input} if ns_input else {}),
            "span_utc": cfg["span_utc"],
            "regimes": cfg["regimes"],
            "s11_epoch_split_utc": cfg["s11_epoch_split_utc"],
        },
        "contents": {
            "amb_visits": amb_log,
            "non_visits": non_log,
            "s11": s11_log,
            "thermistor": therm_log,
        },
    }
    manifest.update(corrections or {})
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest["contents"], indent=1)[:3000])
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
