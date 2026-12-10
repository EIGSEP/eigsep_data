"""Identified exclusion reasons, bits 11-15 of the flags mask.

Each function ORs one identified reason into the flagger's ``uint16``
mask on its native (row, channel) axes and leaves bits 0-9 unchanged;
:func:`add_release_bits` applies all four, as the v4 release run does.
Both reasons are box-air's 1.000 MHz comb on input 4 in wiring phase
C, on channels within 0.15 MHz of an integer MHz:

- bit 12, ``identified_self_emi``: every row of a file that the
  ``boxair_emi_presence`` curation marks ``boxair_emi: true``;
- bit 13, ``identified_calibration_comb``: the identified native rows,
  in every switch state.

Bit 14, ``dead_input``, is not RFI: whole rows where the input's
low-band power is below ``DEAD_FRACTION`` of its switch state's
reference, on any input: a dead input (the box unpowered or its LNA
off) or an abnormally low level.

Bit 15, ``recurring_line``, is an external line at 152.10 MHz
(channel 623) that box-air sees in the antenna state on every date and
box-gnd in every state; it is set on that channel of every sky row
(bit 0 clear) of any input.

Bit 11, ``identified_boxair_line``, is box-air's 110.60 MHz line
(channel 453), set on every sky row of box-air's input in phase C and
of its ADC mux copy. It is not part of the flagger run:
:func:`add_line_release` adds it to an existing release (``v4`` ->
``v5``), and on the same rows the Panda's 149.90 MHz line (channel
614) while the Panda is on (``v5`` -> ``v6``). Bit 10 stays free
because the RFI prototype lineage gives it a meaning (retracted) that
some consumers keep. A consumer that excludes every non-advisory bit,
v3's default, excludes bits 11-15 without change.
"""

import json
import shutil
from pathlib import Path

import numpy as np

UNION_BITS = {
    "12": {"name": "identified_self_emi", "rfi": True},
    "13": {"name": "identified_calibration_comb", "rfi": True},
    "14": {"name": "dead_input", "rfi": False},
    "15": {"name": "recurring_line", "rfi": True},
}
UNION_MEANINGS = {
    "identified_self_emi": (
        "box-air's 1.000 MHz self-EMI: input 4, phase C, channels within "
        "0.15 MHz of an integer MHz, every row of a curated file"
    ),
    "identified_calibration_comb": (
        "calibration comb: input 4, phase C, channels within 0.15 MHz of "
        "an integer MHz, identified native rows in every switch state"
    ),
    "dead_input": (
        "whole row: the input's 62.5-70.3 MHz power per second is below "
        "0.3 of its switch state's reference (a dead input or an "
        "abnormally low level)"
    ),
    "recurring_line": (
        "external line at 152.10 MHz (channel 623), every sky row of any "
        "input"
    ),
}
SELF_EMI_BIT = 12
CALIBRATION_COMB_BIT = 13
COMB_HALFWIDTH_MHZ = 0.15
COMB_INPUT = "4"
COMB_PHASE = "C"
DEAD_INPUT_BIT = 14
DEAD_BAND_MHZ = (62.5, 70.3125)
DEAD_FRACTION = 0.3
RECURRING_LINE_BIT = 15
RECURRING_LINES_MHZ = (152.10,)
LINE_HALFWIDTH_MHZ = 0.12
IDENTIFIED_LINE_BIT = 11
IDENTIFIED_LINES_MHZ = (110.60,)
# box-air's input in phase C and the ADC mux copy of it
IDENTIFIED_LINE_INPUTS = {"4": ("4", "5")}
IDENTIFIED_LINE = {
    "advisory": False,
    "bit": IDENTIFIED_LINE_BIT,
    "meaning": (
        "box-air's 110.60 MHz line (native channel 453): every sky row "
        "(bit 0 clear) of box-air in phase C, its input 4 and the ADC mux "
        "copy 5 where present; interference from box-air itself, its "
        "strength set by the antenna's roll (memo 006)"
    ),
    "name": "identified_boxair_line",
    "rfi": True,
    "value": 1 << IDENTIFIED_LINE_BIT,
}
PANDA_LINES_MHZ = (149.90,)
PANDA_LINE = dict(
    IDENTIFIED_LINE,
    meaning=IDENTIFIED_LINE["meaning"]
    + "; and the Panda's 149.90 MHz line (channel 614) on the same rows "
    "while the Panda is on (memo 007)",
)


def comb_channels(freqs_mhz, halfwidth=COMB_HALFWIDTH_MHZ):
    """Channels strictly within ``halfwidth`` MHz of an integer MHz."""
    f = np.asarray(freqs_mhz, dtype=float)
    return np.abs(f - np.round(f)) < halfwidth


def read_self_emi(path):
    """Map file name to ``boxair_emi`` from the curation JSONL.

    A provenance-only header line is skipped. Duplicate files and
    non-boolean ``boxair_emi`` values raise.
    """
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if set(row) == {"provenance"}:
            continue
        name, value = row["file"], row.get("boxair_emi")
        if name in out:
            raise ValueError(f"duplicate curation record for {name}")
        if type(value) is not bool:
            raise ValueError(f"{name}: boxair_emi must be true or false")
        out[name] = value
    return out


def _check(flags, freqs_mhz):
    flags = np.asarray(flags)
    if flags.dtype != np.uint16 or flags.ndim != 2:
        raise ValueError("flags must be a 2-D uint16 v3 mask")
    if flags.shape[1] != len(freqs_mhz):
        raise ValueError("flags and frequency axis differ in length")
    return flags.copy()


def add_self_emi(flags, freqs_mhz, input_key, phase, boxair_emi):
    """Return a copy of ``flags`` with bit 12 on the self-EMI channels.

    No-op unless ``boxair_emi`` is true and the block is input 4 in
    phase C.
    """
    out = _check(flags, freqs_mhz)
    if boxair_emi and str(input_key) == COMB_INPUT and phase == COMB_PHASE:
        out[:, comb_channels(freqs_mhz)] |= np.uint16(1 << SELF_EMI_BIT)
    return out


def add_calibration_comb(flags, freqs_mhz, input_key, phase, rows):
    """Return a copy of ``flags`` with bit 13 on the identified comb rows.

    ``rows`` are native row indices into ``flags``. No-op unless the
    block is input 4 in phase C.
    """
    out = _check(flags, freqs_mhz)
    rows = np.asarray(rows, dtype=int)
    if rows.size and (rows.min() < 0 or rows.max() >= out.shape[0]):
        raise ValueError("comb rows outside the native row axis")
    if str(input_key) == COMB_INPUT and phase == COMB_PHASE:
        sel = np.ix_(rows, np.flatnonzero(comb_channels(freqs_mhz)))
        out[sel] |= np.uint16(1 << CALIBRATION_COMB_BIT)
    return out


def read_calibration_comb(path):
    """Map file name to the identified comb rows from a curation JSONL.

    One record per file: ``{"file": ..., "input": "4", "rows": [[first,
    last], ...]}`` with inclusive native row ranges, as
    :func:`add_calibration_comb` takes them. A provenance-only header
    line is skipped. Duplicate files, other inputs and empty or
    reversed ranges raise.
    """
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if set(rec) == {"provenance"}:
            continue
        name = rec["file"]
        if name in out:
            raise ValueError(f"duplicate comb record for {name}")
        if str(rec["input"]) != COMB_INPUT:
            raise ValueError(f"{name}: comb rows are input {COMB_INPUT}")
        ranges = np.asarray(rec["rows"], dtype=int).reshape(-1, 2)
        if not len(ranges) or np.any(ranges[:, 1] < ranges[:, 0]):
            raise ValueError(f"{name}: empty or reversed row range")
        out[name] = np.unique(
            np.concatenate([np.arange(a, b + 1) for a, b in ranges])
        )
    return out


def band_power(spectra, freqs_mhz, integration_time, band=DEAD_BAND_MHZ):
    """Per-row median auto power in ``band``, per second of integration."""
    f = np.asarray(freqs_mhz, dtype=float)
    sel = (f >= band[0]) & (f < band[1])
    power = np.median(np.asarray(spectra, dtype=float)[:, sel], axis=1)
    return power / np.asarray(integration_time, dtype=float)


def state_reference(power, states):
    """Median :func:`band_power` of each switch state's positive rows.

    Compute it over a whole deployment, with MISSING rows already
    inferred, so that a selection that is all dead still has a live
    reference.
    """
    power, states = np.asarray(power, float), np.asarray(states, object)
    return {
        s: float(np.median(power[(states == s) & (power > 0)]))
        for s in np.unique(states)
        if np.any((states == s) & (power > 0))
    }


def add_dead_input(flags, power, states, reference, fraction=DEAD_FRACTION):
    """Return a copy of ``flags`` with bit 14 on the dead rows.

    A row is dead if its ``power`` (:func:`band_power`) is below
    ``fraction`` times ``reference[state]``; states without a
    reference are not tested. All-zero rows count as dead.
    """
    out = np.asarray(flags)
    if out.dtype != np.uint16 or out.ndim != 2:
        raise ValueError("flags must be a 2-D uint16 v3 mask")
    out = out.copy()
    power, states = np.asarray(power, float), np.asarray(states, object)
    if power.shape != (out.shape[0],) or states.shape != power.shape:
        raise ValueError("power and states need one value per row")
    level = np.array([reference.get(s, np.nan) for s in states])
    dead = power < fraction * level
    out[dead] |= np.uint16(1 << DEAD_INPUT_BIT)
    return out


def _line_channels(freqs_mhz, lines):
    f = np.asarray(freqs_mhz, dtype=float)
    return np.abs(f[:, None] - np.asarray(lines)).min(1) < LINE_HALFWIDTH_MHZ


def _add_lines(flags, freqs_mhz, lines, bit):
    out = _check(flags, freqs_mhz)
    chans = _line_channels(freqs_mhz, lines)
    block = out[:, chans]
    sky = (block & np.uint16(1)) == 0
    block[sky] |= np.uint16(1 << bit)
    out[:, chans] = block
    return out


def add_recurring_line(flags, freqs_mhz, lines=RECURRING_LINES_MHZ):
    """Return a copy of ``flags`` with bit 15 on the recurring lines.

    Channels within ``LINE_HALFWIDTH_MHZ`` (half a channel) of a line,
    on every row without bit 0 (non-sky switch state).
    """
    return _add_lines(flags, freqs_mhz, lines, RECURRING_LINE_BIT)


def add_identified_line(flags, freqs_mhz, lines=IDENTIFIED_LINES_MHZ):
    """Return a copy of ``flags`` with bit 11 on box-air's ``lines``.

    As :func:`add_recurring_line`; which inputs carry it is
    :func:`identified_line_inputs`.
    """
    return _add_lines(flags, freqs_mhz, lines, IDENTIFIED_LINE_BIT)


def _release_mask(m, freqs, lines, skip):
    new = add_identified_line(m, freqs, lines)
    new[skip] = m[skip]
    return new


def identified_line_inputs(record):
    """Input keys that take bit 11, from a file's flags manifest record.

    Box-air's input and its mux copy where the record resolves box-air
    by the phase-C rule; empty otherwise.
    """
    air = record.get("antennas", {}).get("box-air")
    if air is None:
        return ()
    if air["resolved_inputs"]["air_resolution_rule"] != "phase-c":
        return ()
    return IDENTIFIED_LINE_INPUTS.get(air["input_key"], (air["input_key"],))


def add_line_release(
    base_dir,
    out_dir,
    version,
    lines=IDENTIFIED_LINES_MHZ,
    record=IDENTIFIED_LINE,
    skip_rows=None,
):
    """Write release ``version`` to ``out_dir``: ``base_dir``'s with bit 11.

    Every base cell is kept; :func:`add_identified_line` adds ``lines``
    on the datasets :func:`identified_line_inputs` names, except on the
    native rows ``skip_rows[file]``, in the base's storage layout, and a
    day file with none is copied byte for byte. Writes
    ``flag_bits.json`` (the base's, bit 11 as ``record``) and
    ``manifest.json``
    (the base's file records, the base version and the SHA-256 of its
    manifest and day files, and of the new day files). Returns
    ``{day file: {"datasets": n, "cells": n}}`` given the bit.
    """
    import h5py

    import eigsep_data

    from .provenance import package_rev, sha256

    base_dir, out_dir = Path(base_dir), Path(out_dir)
    skip_rows = skip_rows or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((base_dir / "manifest.json").read_text())
    files = manifest["files"]
    days = sorted(base_dir.glob("flags_*.h5"))
    counts = {}
    for src in days:
        dst = out_dir / src.name
        c = counts[src.name] = {"datasets": 0, "cells": 0}
        with h5py.File(src, "r") as h:
            todo = {
                f: identified_line_inputs(files[f])
                for f in h["mask"]
                if f in files
            }
            if not any(todo.values()):
                shutil.copyfile(src, dst)
                continue
            freqs = h["freqs_mhz"][()]
            with h5py.File(dst, "w") as o:
                o.create_dataset("freqs_mhz", data=freqs)
                for f in sorted(h["mask"]):
                    g = o.create_group(f"mask/{f}")
                    for k in sorted(h["mask"][f]):
                        ds = h["mask"][f][k]
                        m = ds[()]
                        if k in todo.get(f, ()):
                            skip = skip_rows.get(f, [])
                            new = _release_mask(m, freqs, lines, skip)
                            c["datasets"] += 1
                            c["cells"] += int((new != m).sum())
                            m = new
                        g.create_dataset(
                            k,
                            data=m,
                            chunks=ds.chunks,
                            compression=ds.compression,
                            compression_opts=ds.compression_opts,
                            shuffle=ds.shuffle,
                        )
    bits = json.loads((base_dir / "flag_bits.json").read_text())
    bits["bits"] = sorted(
        [b for b in bits["bits"] if b["bit"] != record["bit"]] + [record],
        key=lambda b: b["bit"],
    )
    bits["version"] = version
    (out_dir / "flag_bits.json").write_text(json.dumps(bits, indent=2) + "\n")
    base = {
        "version": manifest["version"],
        "manifest_sha256": sha256(base_dir / "manifest.json"),
        "files_sha256": {p.name: sha256(p) for p in days},
    }
    manifest.update(
        version=version,
        base=base,
        added_bits=[record],
        builder={
            "function": "eigsep_data.flag_union.add_line_release",
            **package_rev(eigsep_data),
        },
        files_sha256={p.name: sha256(out_dir / p.name) for p in days},
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n"
    )
    return counts


def check_line_release(
    base_dir, out_dir, lines=IDENTIFIED_LINES_MHZ, skip_rows=None
):
    """Check a :func:`add_line_release` output cell by cell.

    Every cell equals the base's with the added bit 11 cleared, the base
    never sets bit 11 on ``lines``' channels, and the added bit sits
    exactly on the sky rows of those channels, less ``skip_rows``, in
    the datasets :func:`identified_line_inputs` names. Raises
    ``ValueError`` on any departure; returns the number of cells added
    per day file.
    """
    import h5py

    base_dir, out_dir = Path(base_dir), Path(out_dir)
    files = json.loads((base_dir / "manifest.json").read_text())["files"]
    value = np.uint16(1 << IDENTIFIED_LINE_BIT)
    skip_rows = skip_rows or {}
    out = {}
    for src in sorted(base_dir.glob("flags_*.h5")):
        n = 0
        with h5py.File(src, "r") as a, h5py.File(out_dir / src.name) as b:
            freqs = a["freqs_mhz"][()]
            chans = _line_channels(freqs, lines)
            ok = np.array_equal(freqs, b["freqs_mhz"][()])
            ok &= sorted(a["mask"]) == sorted(b["mask"])
            for f in a["mask"] if ok else ():
                want = identified_line_inputs(files[f]) if f in files else ()
                ok &= sorted(a["mask"][f]) == sorted(b["mask"][f])
                for k in a["mask"][f] if ok else ():
                    x, y = a["mask"][f][k][()], b["mask"][f][k][()]
                    expect = x
                    if k in want:
                        skip = skip_rows.get(f, [])
                        expect = _release_mask(x, freqs, lines, skip)
                    ok &= y.dtype == x.dtype
                    ok &= not (x[:, chans] & value).any()
                    ok &= np.array_equal(y, expect)
                    n += int((y != x).sum())
            if not ok:
                raise ValueError(f"{out_dir / src.name} departs from its base")
        out[src.name] = n
    return out


def add_release_bits(
    flags, meta, freqs_mhz, power, states, *, self_emi, comb_rows, reference
):
    """Return a copy of ``flags`` with bits 12-15 on a flagger result.

    ``meta`` gives each row's ``file``, native ``row``, ``input_key``
    and ``filter_phase``; ``power`` (:func:`band_power`) and ``states``
    are per row. ``self_emi`` and ``comb_rows`` are
    :func:`read_self_emi` and :func:`read_calibration_comb` maps (every
    file must be in ``self_emi``); ``reference`` is ``{phase: {state:
    power}}``, :func:`state_reference` per filter phase over the
    deployment.
    """
    phase = meta.filter_phase.astype(str).to_numpy()
    keys = np.char.add(np.char.add(phase, "/"), np.asarray(states, str))
    flat = {
        f"{p}/{s}": v for p, refs in reference.items() for s, v in refs.items()
    }
    out = add_dead_input(flags, power, keys, flat)
    out = add_recurring_line(out, freqs_mhz)
    native = meta.row.to_numpy(dtype=int)
    for name, idx in meta.groupby("file", sort=False).indices.items():
        if name not in self_emi:
            raise KeyError(f"{name} is not in the self-EMI curation")
        key, ph = str(meta.input_key.iloc[idx[0]]), phase[idx[0]]
        block = add_self_emi(out[idx], freqs_mhz, key, ph, self_emi[name])
        rows = np.flatnonzero(np.isin(native[idx], comb_rows.get(name, [])))
        out[idx] = add_calibration_comb(block, freqs_mhz, key, ph, rows)
    return out
