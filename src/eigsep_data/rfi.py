"""
Methods for flagging RFI in autocorrelation data. Many of these methods
are adapted from hera_qm/xrfi.py, but without a lot of the
array-level logic.
"""

import warnings

import hera_filters
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import binary_dilation, convolve, median_filter
from scipy.optimize import least_squares, minimize
from scipy.signal.windows import dpss

# --------- general methods ---------


# from hera_qm
def robust_divide(num, den):
    """
    Prevent division by zero.
    This function will compute division between two array-like objects
    by setting values to infinity when the denominator is small for the
    given data type. This avoids floating point exception warnings that
    may hide genuine problems in the data.

    Parameters
    ----------
    num : array
        The numerator.
    den : array
        The denominator.

    Returns
    -------
    out : array
        The result of dividing num / den. Elements where den is small
        (or zero) are set to infinity.

    """
    thresh = np.finfo(den.dtype).eps
    good = np.abs(den) > thresh
    shape = np.broadcast_shapes(np.shape(num), np.shape(den))
    out = np.full(shape, np.inf)
    np.true_divide(num, den, where=good, out=out)
    return out


def grow_flags(flags, axes=None):
    """
    Grow RFI flags by 1 pixel along `axes`.

    Parameters
    ----------
    flags : ndarray of bool
        2D array of RFI flags.
    axes : int, tuple or None
        Which axis or axes to grow the flags in. None means both time and
        frequency.

    Returns
    -------
    new_flags : ndarray of bool

    """
    new_flags = binary_dilation(flags, axes=axes)
    return new_flags


def broadcast_flags(flags, time_thresh=0.5, freq_thresh=0.5):
    """
    Flag an entire integration or entire channel if the flag occupancy
    is greater than the given threshold.

    Parameters
    ----------
    flags : ndarray of bool
        2D array of RFI flags
    time_thresh : float
        Threshold in time axis (axis 0)
    freq_thresh : float
        Threshold in frequency axis (axis 1)

    Returns
    -------
    new_flags : ndarray of bool

    """
    new_flags = flags.copy()

    ch_means = flags.mean(axis=0)  # avg flag in each channel
    int_means = flags.mean(axis=1)  # avg flag in each integration

    new_flags[:, ch_means > freq_thresh] = True
    new_flags[int_means > time_thresh, :] = True
    return new_flags


# ------ noise estimation methods ------


def radiometer_noise(data, dt, df, auto_corr=True):
    """
    Estimate the radiometer noise level in the data.

    Parameters
    ----------
    data : ndarray
        2D array of data (or data model) to estimate noise from.
    dt : float
        Integration time in seconds.
    df : float
        Channel width in Hz.
    auto_corr : bool
        Whether the data is from autocorrelations or from
        cross-correlations.

    Returns
    -------
    noise : ndarray
        2D array of estimated noise standard deviation.

    """
    noise = np.abs(data) / np.sqrt(dt * df)
    if not auto_corr:
        noise /= np.sqrt(2)
    return noise


def median_absolute_deviation(data, axis=None, kernel_len=None):
    """
    Compute the median absolute deviation (MAD) of the data.

    Parameters
    ----------
    data : ndarray
        Input 2D data array.
    axis : {0, 1} or None
        Axis along which to compute the MAD. If None, compute over
        the raveled array.
    kernel_len : int or None
        If given, compute the MAD in a rolling window of this length
        along the specified axis.

    Returns
    -------
    sigma : ndarray
        The MAD of the data, scaled to be an estimate of the standard
        deviation.

    """
    if kernel_len is not None:
        if axis is None:
            raise ValueError("Must specify axis when using kernel_len")
        shape = [1] * data.ndim
        shape[axis] = kernel_len
        med = median_filter(data, size=tuple(shape), mode="mirror")
        res = np.abs(data - med)
        mad = median_filter(res, size=tuple(shape), mode="mirror")
    else:
        med = np.median(data, axis=axis, keepdims=True)
        res = np.abs(data - med)
        mad = np.median(res, axis=axis, keepdims=True)

    sigma = 1.4826 * mad
    return sigma


# ------ flagging methods ------


def median_flagger(data, nsig=8, kernel_half_width=5, return_z=False):
    """
    Flag data samples using a 1D median filter model and a sigma threshold.

    A rolling median filter is applied along the second axis of the data
    using a window of width ``2 * kernel_half_width + 1``. Samples whose
    residuals from this median model exceed ``nsig`` times an estimate of
    the noise level (from the median absolute deviation) are flagged as RFI.

    Parameters
    ----------
    data : ndarray
        Input data array. Typically 2D with shape ``(ntime, nfreq)``.
    nsig : float, optional
        Sigma threshold used to define outliers in units of the estimated
        standard deviation. Default is 8.
    kernel_half_width : int, optional
        Half-width of the rolling median window along the second axis.
        The full window size is ``2 * kernel_half_width + 1``. Default is 5.
    return_z : bool, optional
        If True, also return the z-score array used for thresholding.
        Default is False.

    Returns
    -------
    flags : ndarray of bool
        Boolean array of the same shape as ``data`` indicating flagged
        samples (True for flagged).
    z_score : ndarray, optional
        Array of z-scores with the same shape as ``data``. Only returned
        if ``return_z`` is True.

    """
    width = 2 * kernel_half_width + 1
    kernel = np.ones((1, width))  # no need to set center to 0 for median

    # median calculation
    model = median_filter(data, footprint=kernel, mode="mirror")
    residuals = data - model

    # estimate noise from data; exact-zero residuals (window median
    # equal to the sample, common in quantized or mostly-zero data)
    # would deflate the MAD to the degenerate all-flagged limit
    nonzero = residuals[residuals != 0]
    if nonzero.size:
        mad = np.median(np.abs(nonzero))
    else:
        mad = np.float64(0.0)
    sigma = 1.4826 * mad

    z_score = robust_divide(residuals, sigma)
    # a sample equal to its model is never an outlier, even if sigma=0
    z_score = np.where(residuals == 0, 0.0, z_score)

    flags = np.where(np.isnan(z_score), True, np.abs(z_score) > nsig)

    if return_z:
        return flags, z_score
    else:
        return flags


# adapted from hera_qm (channel_diff_flagger)
def mean_flagger(data, noise, nsig=6, kernel_widths=[3, 4, 5], flags=None):
    """
    Identify RFI in data using channel differencing kernels. Returns a
    boolean array of flags with values of True indicating channels
    flagged for RFI

    Parameters:
    ----------
    data: np.ndarray
        2D data array of the shape (time, frequency)
    noise: np.ndarray
        2D array for containing an estimate of the noise standard
        deviation. Must be the same shape as the data
    nsig: float, default=6
        The number of sigma in the metric above which to flag pixels.
    kernel_widths: list, default=[3, 4, 5]
        Half-width of the convolution kernels used to produce model.
        True kernel width is (2 * kernel_width + 1)
    flags: np.ndarray, default=None
        2D array of boolean flags to be interpreted as mask for data.
        Must be the same shape as data.

    Returns:
    -------
    flags: np.ndarray
        Array of boolean flags that has the same shape as the data,
        where values of True indicate flagged channels
    """
    if flags is None:
        wgts = np.ones_like(data)
    elif flags.dtype != bool:
        raise TypeError("Input flag array must be type bool")
    else:
        wgts = np.array(np.logical_not(flags), dtype=np.float64)

    # Iterate through kernel widths
    for kw in kernel_widths:
        # Build convolution kernel
        width = 2 * kw + 1
        kernel = np.ones((1, width))
        kernel[0, width // 2] = 0

        # Convolve kernel with data and weights
        _data = convolve(data * wgts, kernel)
        _wgts = convolve(wgts, kernel)

        # Calculate smooth model
        model = robust_divide(_data, _wgts)

        # Estimate noise level in absence of RFI
        sigma = np.abs(model) * (noise / data)
        res = data - model

        # Identify outlier channels (both positive and negative deviations)
        wgts = np.where(np.abs(res) > sigma * nsig, 0.0, 1.0)

    return np.isclose(wgts, 0)


# adapted from hera_qm
def dpss_flagger(
    data,
    noise,
    freqs,
    filter_centers,
    filter_half_widths,
    flags=None,
    nsig=6,
    mode="dpss_solve",
    eigenval_cutoff=[1e-9],
    suppression_factors=[1e-9],
    cache=None,
    return_models=False,
):
    """
    Identify RFI in visibilities by filtering data with discrete
    prolate spheroidal sequences. Returns a boolean array of flags with
    values of True indicating channels flagged for RFI

    Parameters:
    ----------
    data: np.ndarray
        2D data array of the shape (time, frequency)
    noise: np.ndarray
        2D array for containing an estimate of the noise standard
        deviation of the data.
        Must be the same shape as the data.
    freqs: np.ndarray
        1D array of frequencies present in the data in units of Hz
    filter_centers: array-like
        list of floats of centers of delay filter windows in nanosec
    filter_half_widths: array-like
        list of floats of half-widths of delay filter windows in nanosec
    flags: np.ndarray
        2D array of boolean flags to be interpreted as mask for data.
        Must be the same shape as data.
    nsig: float, default=6
        The number of sigma in the metric above which to flag pixels.
    mode: str, default='dpss_solve'
        Method used to solve for DPSS model components. Options are
        'dpss_matrix', 'dpss_solve', and 'dpss_leastsq'.
    eigenval_cutoff: array-like, default=[1e-9]
        List of sinc_matrix eigenvalue cutoffs to use for included
        DPSS modes.
    suppression_factors: array-like, default=[1e-9]
        Specifies the fractional residuals of model to leave in the
        data. For example, 1e-6 means that the filter
        will leave in 1e-6 of data fitted by the model.
    cache: dictionary, default=None
        Dictionary for caching fitting matrices. By default this value
        is None to prevent the size of the cached matrices from getting
        too large. By passing in a cache dictionary, this function could
        be much faster, but the memory requirement will also increase.
    return_models: bool, default=False
        If True, also return the fitted data model and noise (sigma)
        arrays in addition to the flags.

    Returns:
    -------
    flags: np.ndarray
        Array of boolean flags that has the same shape as the data,
        where values of True indicate flagged channels
    model : np.ndarray, optional
        Data model. Returned only if ``return_models`` is True.
    sigma : np.ndarray, optional
        Noise model. Returned only if ``return_models`` is True.
    """
    if len(suppression_factors) == 1 and len(filter_centers) > 1:
        suppression_factors = len(filter_centers) * suppression_factors

    if len(eigenval_cutoff) == 1 and len(filter_centers) > 1:
        eigenval_cutoff = len(filter_centers) * eigenval_cutoff

    if flags is None:
        wgts = np.ones_like(data)
    elif flags.dtype != bool:
        raise TypeError("Input flag array must be type bool")
    else:
        wgts = np.array(np.logical_not(flags), dtype=np.float64)

    # Compute model and residuals
    model, _, _ = hera_filters.dspec.fourier_filter(
        freqs,
        data,
        wgts,
        filter_centers,
        filter_half_widths,
        mode=mode,
        suppression_factors=suppression_factors,
        eigenval_cutoff=eigenval_cutoff,
        cache=cache,
    )
    res = data - model

    # Use smooth model to noise standard deviation without RFI
    sigma = np.abs(model) * (noise / data)

    # Determine weights (flag both positive and negative outliers)
    weights = np.where(np.abs(res) > sigma * nsig, True, False)
    if not return_models:
        return weights
    return weights, model, sigma


def dpss2d(data, At, Af, flags=None):
    """
    Fit a 2D DPSS model to the data.

    Parameters
    ----------
    data : ndarray
        2D array of data to fit. Shape (time, frequency).
    At : ndarray
        Design matrix for time axis.
    Af : ndarray
        Design matrix for frequency axis.
    flags : ndarray of bool
        2D array of flags. Shape (time, frequency).

    Returns
    -------
    model : ndarray
        2D array of the fitted DPSS model. Shape (time, frequency).

    Notes
    -----
    Can use hera_filters.dspec.dpss_operators to generate At and Af.

    """
    if flags is None:
        flags = np.zeros_like(data, dtype=bool)

    wgts = np.logical_not(flags).astype(float)
    fit, _ = hera_filters.dspec.sparse_linear_fit_2D(data, wgts, At, Af)
    dmdl = At @ fit @ Af.T
    return dmdl


# -----------------------------------------------------------------------
# Beam-mapping DPSS pipeline
# -----------------------------------------------------------------------


def flag_rfi_time(data, window=21, sigma=6.0, floor_fraction=0.05):
    """
    Flag short-duration positive RFI independently for each frequency.

    Uses a sliding median baseline to identify positive excursions above
    a local robust threshold, with a per-frequency global floor to prevent
    the threshold from collapsing near beam nulls.

    Parameters
    ----------
    data : np.ndarray, shape (nsample, nfreq)
    window : int
        Length of the median filter window in time (forced odd).
    sigma : float
        Detection threshold in units of local robust sigma.
    floor_fraction : float
        Minimum threshold as a fraction of the per-frequency global MAD.

    Returns
    -------
    rfi_mask : np.ndarray of bool, shape (nsample, nfreq)
    baseline : np.ndarray, shape (nsample, nfreq)
    residual : np.ndarray, shape (nsample, nfreq)
    """
    data = np.asarray(data, dtype=float)
    if window % 2 == 0:
        window += 1

    baseline = median_filter(data, size=(window, 1), mode="nearest")
    residual = data - baseline

    local_mad = median_filter(
        np.abs(residual), size=(window, 1), mode="nearest"
    )
    local_sigma = 1.4826 * local_mad

    freq_scale = 1.4826 * np.nanmedian(
        np.abs(data - np.nanmedian(data, axis=0)), axis=0
    )
    sigma_floor = floor_fraction * freq_scale[None, :]
    effective_sigma = np.maximum(local_sigma, sigma_floor)

    rfi_mask = (residual > sigma * effective_sigma) & np.isfinite(data)
    return rfi_mask, baseline, residual


def build_dpss_basis(
    nchan, nw=4.0, nterms=16, include_poly=True, poly_order=2
):
    """
    Build a smooth spectral basis using DPSS tapers plus optional polynomials.

    Parameters
    ----------
    nchan : int
        Number of spectral channels.
    nw : float
        DPSS time-bandwidth product.
    nterms : int
        Number of DPSS basis vectors.
    include_poly : bool
        If True, append low-order polynomial basis vectors.
    poly_order : int
        Highest polynomial order to include.

    Returns
    -------
    A : np.ndarray, shape (nchan, nbasis)
        Column-normalized basis matrix.
    """
    basis = list(dpss(M=nchan, NW=nw, Kmax=nterms, sym=False))
    if include_poly:
        x = np.linspace(-1, 1, nchan)
        for p in range(poly_order + 1):
            basis.append(x**p)
    A = np.vstack(basis).T
    A = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-30)
    return A


def normalize_each_freq(x, valid=None, eps=1e-30):
    """
    Normalize each frequency column by its valid-sample mean.

    Parameters
    ----------
    x : np.ndarray, shape (ntime, nfreq)
    valid : np.ndarray of bool, optional
        Same shape as x. Defaults to isfinite(x).
    eps : float
        Columns whose mean is below eps are left as NaN.

    Returns
    -------
    out : np.ndarray, shape (ntime, nfreq)
    """
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    if valid is None:
        valid = np.isfinite(x)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(x)
    for fi in range(x.shape[1]):
        good = valid[:, fi]
        if np.sum(good) > 0:
            m = np.nanmean(x[good, fi])
            if np.isfinite(m) and np.abs(m) > eps:
                out[good, fi] = x[good, fi] / m
    return out


def build_frequency_trust_mask(
    freqs,
    min_freq=50.0,
    fm_low=87.0,
    fm_high=108.0,
    max_freq=None,
    exclude_bands=(),
):
    """
    Return a boolean mask of trusted frequency channels.

    Excludes channels below min_freq, above max_freq, the FM band
    [fm_low, fm_high], and any [lo, hi] band in exclude_bands. All
    frequencies assumed to be in MHz.

    Parameters
    ----------
    freqs : array-like, shape (nchan,)
    min_freq : float
        Low-frequency cutoff in MHz. On the Marjum 2026-07 transmitter
        raster, the weak transmitter arm's el=0 Malus's-law fit
        (calibrate_weak_arm) is noise-dominated below the FM band, so a
        beam reconstruction that combines both arms per channel should
        pass ``min_freq=fm_low`` (87.0): the floor and the FM band then
        form one contiguous untrusted region below ~108 MHz.
    fm_low, fm_high : float
        FM band edges in MHz to exclude.
    max_freq : float, optional
        High-frequency cutoff in MHz, e.g. the receive chain's lowpass
        rolloff, above which comb-tone power collapses toward the noise
        floor and a log-space continuum fit becomes unstable.
    exclude_bands : sequence of (float, float), optional
        Additional [lo, hi] MHz bands to exclude beyond the FM band.
        Use with care when the mask feeds fit_dpss_interleaved_fix:
        excluding channels that are normally well measured lowers every
        row's good-channel count, and the per-row ``nmodes + 2``
        good-channel gate there is global across the comb, so a few
        excluded good channels can drop many rows band-wide.

    Returns
    -------
    trusted : np.ndarray of bool, shape (nchan,)
    """
    freqs = np.asarray(freqs, dtype=float)
    trusted = np.isfinite(freqs)
    if min_freq is not None:
        trusted &= freqs >= min_freq
    if max_freq is not None:
        trusted &= freqs <= max_freq
    if fm_low is not None and fm_high is not None:
        trusted &= ~((freqs >= fm_low) & (freqs <= fm_high))
    for lo, hi in exclude_bands or ():
        trusted &= ~((freqs >= lo) & (freqs <= hi))
    return trusted


def make_dpss_fit_mask(
    nchan,
    chs,
    guard_bins=1,
    fit_min_chan=None,
    fit_max_chan=None,
    freqs=None,
    min_freq=50.0,
    fm_low=87.0,
    fm_high=108.0,
    max_freq=None,
    exclude_bands=(),
):
    """
    Build a boolean mask of channels used in the DPSS bandpass fit.

    Comb channels and their guard bins are excluded; optionally also
    channels outside a frequency range or in the FM band.

    Parameters
    ----------
    nchan : int
    chs : array-like of int
        Comb channel indices to mask out.
    guard_bins : int
        Number of channels to exclude on either side of each comb channel.
    fit_min_chan, fit_max_chan : int, optional
        Channel range to fit within (default: full range).
    freqs : array-like, shape (nchan,), optional
        If provided, also applies build_frequency_trust_mask.
    min_freq, fm_low, fm_high, max_freq, exclude_bands :
        Passed to build_frequency_trust_mask when freqs is given.

    Returns
    -------
    fit_mask : np.ndarray of bool, shape (nchan,)
    """
    chs = np.asarray(chs, dtype=int)
    # `is None`, not `or`: fit_max_chan=0 is a real (if degenerate)
    # bound, and the falsy-or idiom silently widened it to the full band.
    if fit_min_chan is None:
        fit_min_chan = 0
    if fit_max_chan is None:
        fit_max_chan = nchan
    fit_min_chan = max(0, int(fit_min_chan))
    fit_max_chan = min(nchan, int(fit_max_chan))

    fit_mask = np.zeros(nchan, dtype=bool)
    fit_mask[fit_min_chan:fit_max_chan] = True

    if freqs is not None:
        freqs = np.asarray(freqs, dtype=float)
        if freqs.shape != (nchan,):
            raise ValueError(
                f"freqs must have shape ({nchan},), got {freqs.shape}"
            )
        fit_mask &= build_frequency_trust_mask(
            freqs, min_freq, fm_low, fm_high, max_freq, exclude_bands
        )

    for c in chs:
        lo = max(0, c - guard_bins)
        hi = min(nchan, c + guard_bins + 1)
        fit_mask[lo:hi] = False

    return fit_mask


def fit_smooth_model_one_spectrum(
    spectrum,
    basis,
    fit_mask,
    constraint_chs=None,
    use_log=True,
    ridge=1e-6,
    min_good_extra=2,
    enforce_comb_upper=True,
    maxiter=300,
    ftol=1e-10,
    constraint_tol=1e-8,
    return_info=False,
):
    """
    Fit one smooth DPSS bandpass model with two-pass IRLS RFI rejection.

    Optionally enforces that the model does not exceed the measured comb
    channel values (useful when the comb tones are reliable upper bounds).

    Parameters
    ----------
    spectrum : array-like, shape (nchan,)
    basis : np.ndarray, shape (nchan, nbasis)
        From build_dpss_basis.
    fit_mask : np.ndarray of bool, shape (nchan,)
        Channels used in the fit.
    constraint_chs : array-like of int, optional
        Comb channels used as upper-bound constraints.
    use_log : bool
        Fit in log-power space (recommended).
    ridge : float
        Ridge regularization strength.
    min_good_extra : int
        Minimum extra channels beyond nbasis required for a valid fit.
    enforce_comb_upper : bool
        If True and constraint_chs is given, apply upper-bound constraints.
    maxiter, ftol : int, float
        SLSQP optimizer settings (used only when constraints are active).
    constraint_tol : float
        Tolerance for constraint satisfaction.
    return_info : bool
        If True, return (model, info_dict).

    Returns
    -------
    model : np.ndarray, shape (nchan,)
        NaN where the fit failed.
    info : dict, only if return_info=True
    """
    y = np.asarray(spectrum, dtype=float)
    nchan, nbasis = basis.shape

    good = fit_mask & np.isfinite(y)
    if use_log:
        good &= y > 0

    def _fail(msg):
        info = {
            "success": False,
            "message": msg,
            "constraint_active": False,
            "max_constraint_violation": np.nan,
        }
        m = np.full(nchan, np.nan)
        return (m, info) if return_info else m

    if np.sum(good) < nbasis + min_good_extra:
        return _fail("Not enough valid fit channels")

    Ag = basis[good]
    if use_log:
        floor_val = np.percentile(y[good], 1)
        yy = np.log(np.clip(y[good], floor_val, None))
    else:
        yy = y[good]

    # First pass: ridge fit
    lhs = Ag.T @ Ag + ridge * np.eye(nbasis)
    rhs = Ag.T @ yy
    try:
        coeff0 = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        coeff0 = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

    # Identify positive outliers (RFI) via MAD and refit
    residuals = yy - Ag @ coeff0
    med_res = np.median(residuals)
    std_robust = 1.4826 * np.median(np.abs(residuals - med_res))
    rfi_mask = residuals > (med_res + 3.0 * (std_robust + 1e-8))
    Ag_fit, yy_fit = Ag[~rfi_mask], yy[~rfi_mask]

    # Re-check after clipping: the ridge term makes lhs2 positive definite
    # for any ridge > 0, so np.linalg.solve succeeds even when Ag_fit has
    # fewer rows than nbasis and the fit is underdetermined.
    if Ag_fit.shape[0] < nbasis + min_good_extra:
        return _fail("Not enough valid fit channels after RFI clipping")

    lhs2 = Ag_fit.T @ Ag_fit + ridge * np.eye(nbasis)
    rhs2 = Ag_fit.T @ yy_fit
    try:
        coeff0 = np.linalg.solve(lhs2, rhs2)
    except np.linalg.LinAlgError:
        coeff0 = np.linalg.lstsq(lhs2, rhs2, rcond=None)[0]

    def _build_model(coeff):
        m = basis @ coeff
        return np.exp(m) if use_log else m

    # No constraints
    if (
        not enforce_comb_upper
        or constraint_chs is None
        or len(constraint_chs) == 0
    ):
        info = {
            "success": True,
            "message": "Unconstrained ridge fit",
            "constraint_active": False,
            "max_constraint_violation": 0.0,
        }
        return (
            (_build_model(coeff0), info)
            if return_info
            else _build_model(coeff0)
        )

    # Check which constraint channels are valid
    constraint_chs = np.asarray(constraint_chs, dtype=int)
    yc = y[constraint_chs]
    ok = np.isfinite(yc) & (
        yc > 0 if use_log else np.ones_like(yc, dtype=bool)
    )
    chs_ok = constraint_chs[ok]

    if len(chs_ok) == 0:
        info = {
            "success": True,
            "message": "No valid constraint channels",
            "constraint_active": False,
            "max_constraint_violation": np.nan,
        }
        return (
            (_build_model(coeff0), info)
            if return_info
            else _build_model(coeff0)
        )

    Ac = basis[chs_ok]
    upper = np.log(y[chs_ok]) if use_log else y[chs_ok]

    if np.max(Ac @ coeff0 - upper) <= constraint_tol:
        viol = float(max(0.0, np.max(Ac @ coeff0 - upper)))
        info = {
            "success": True,
            "message": "Unconstrained solution already feasible",
            "constraint_active": False,
            "max_constraint_violation": viol,
        }
        return (
            (_build_model(coeff0), info)
            if return_info
            else _build_model(coeff0)
        )

    # Constrained SLSQP
    def objective(c):
        r = Ag_fit @ c - yy_fit
        return 0.5 * np.dot(r, r) + 0.5 * ridge * np.dot(c, c)

    def gradient(c):
        return Ag_fit.T @ (Ag_fit @ c - yy_fit) + ridge * c

    result = minimize(
        objective,
        coeff0,
        jac=gradient,
        constraints={
            "type": "ineq",
            "fun": lambda c: upper - Ac @ c,
            "jac": lambda c: -Ac,
        },
        method="SLSQP",
        options={"maxiter": maxiter, "ftol": ftol, "disp": False},
    )

    viol = float(max(0.0, np.max(Ac @ result.x - upper)))
    success = result.success and viol <= constraint_tol
    if not success:
        return _fail(result.message)

    info = {
        "success": True,
        "message": result.message,
        "constraint_active": True,
        "max_constraint_violation": viol,
    }
    m = _build_model(result.x)
    return (m, info) if return_info else m


def fit_dpss_model_per_time(
    raw,
    chs,
    freqs,
    nw=4.0,
    nterms=8,
    include_poly=True,
    poly_order=2,
    guard_bins=1,
    fit_min_chan=None,
    fit_max_chan=None,
    min_freq=50.0,
    fm_low=87.0,
    fm_high=108.0,
    max_freq=None,
    exclude_bands=(),
    use_log=True,
    ridge=1e-6,
    enforce_comb_upper=True,
    mask_untrusted_output=True,
    constraint_tol=1e-8,
    optimizer_maxiter=300,
    optimizer_ftol=1e-10,
    verbose=True,
):
    """
    Fit a smooth DPSS bandpass model independently at each time sample and
    return the comb-channel residuals.

    Parameters
    ----------
    raw : np.ndarray, shape (ntime, nchan)
        Raw spectra.
    chs : array-like of int
        Comb channel indices.
    freqs : array-like, shape (nchan,)
        Frequency axis in MHz.
    nw, nterms, include_poly, poly_order : see build_dpss_basis.
    guard_bins : int
        Channels around comb tones excluded from the fit.
    fit_min_chan, fit_max_chan : int, optional
        Channel range restriction.
    min_freq, fm_low, fm_high, max_freq, exclude_bands :
        Frequency trust mask parameters (MHz), see build_frequency_trust_mask.
        max_freq excludes the top-of-band region where measured comb power
        collapses toward the receive chain's own lowpass rolloff and the
        log-space fit becomes unstable.
    use_log : bool
        Fit in log-power space.
    ridge : float
        Ridge regularization.
    enforce_comb_upper : bool
        Enforce upper bounds at comb channels.
    mask_untrusted_output : bool
        Set untrusted comb frequencies to NaN in the output.
    constraint_tol, optimizer_maxiter, optimizer_ftol :
        Passed to fit_smooth_model_one_spectrum.
    verbose : bool

    Returns
    -------
    dict with keys:
        model_raw, reduced, test_data, fit_mask, trusted_freq_mask,
        trusted_comb_mask, trusted_constraint_chs, basis, chs, freqs,
        fit_success
    """
    raw = np.asarray(raw, dtype=float)
    chs = np.asarray(chs, dtype=int)
    freqs = np.asarray(freqs, dtype=float)
    ntime, nchan = raw.shape

    if freqs.shape != (nchan,):
        raise ValueError(
            f"freqs must have shape ({nchan},), got {freqs.shape}"
        )
    if np.any(chs < 0) or np.any(chs >= nchan):
        raise ValueError(
            "Some entries of chs are outside the raw spectral axis."
        )

    trusted_freq_mask = build_frequency_trust_mask(
        freqs, min_freq, fm_low, fm_high, max_freq, exclude_bands
    )
    trusted_comb_mask = trusted_freq_mask[chs]
    trusted_constraint_chs = chs[trusted_comb_mask]

    basis = build_dpss_basis(
        nchan,
        nw=nw,
        nterms=nterms,
        include_poly=include_poly,
        poly_order=poly_order,
    )
    fit_mask = make_dpss_fit_mask(
        nchan,
        chs,
        guard_bins=guard_bins,
        fit_min_chan=fit_min_chan,
        fit_max_chan=fit_max_chan,
        freqs=freqs,
        min_freq=min_freq,
        fm_low=fm_low,
        fm_high=fm_high,
        max_freq=max_freq,
        exclude_bands=exclude_bands,
    )
    if verbose:
        print("number of fit channels:", np.sum(fit_mask))

    model_raw = np.full_like(raw, np.nan)
    fit_success = np.zeros(ntime, dtype=bool)
    constraint_active = np.zeros(ntime, dtype=bool)
    max_violation = np.full(ntime, np.nan)

    for ti in range(ntime):
        model_t, info = fit_smooth_model_one_spectrum(
            spectrum=raw[ti],
            basis=basis,
            fit_mask=fit_mask,
            constraint_chs=trusted_constraint_chs,
            use_log=use_log,
            ridge=ridge,
            enforce_comb_upper=enforce_comb_upper,
            maxiter=optimizer_maxiter,
            ftol=optimizer_ftol,
            constraint_tol=constraint_tol,
            return_info=True,
        )
        model_raw[ti] = model_t
        fit_success[ti] = info["success"]
        constraint_active[ti] = info["constraint_active"]
        max_violation[ti] = info["max_constraint_violation"]

        if verbose and ti % 500 == 0:
            print(
                f"fit {ti}/{ntime} (success={fit_success[ti]}, "
                f"constraint={constraint_active[ti]})"
            )

    reduced = raw[:, chs] - model_raw[:, chs]
    if mask_untrusted_output:
        reduced[:, ~trusted_comb_mask] = np.nan

    test_data = normalize_each_freq(reduced, valid=np.isfinite(reduced))

    if verbose:
        print("\nDPSS fit diagnostics")
        print(f"successful fits: {np.sum(fit_success)}/{ntime}")
        print(f"fraction successful: {np.mean(fit_success):.3f}")

    return {
        "model_raw": model_raw,
        "reduced": reduced,
        "test_data": test_data,
        "fit_mask": fit_mask,
        "trusted_freq_mask": trusted_freq_mask,
        "trusted_comb_mask": trusted_comb_mask,
        "trusted_constraint_chs": trusted_constraint_chs,
        "basis": basis,
        "chs": chs,
        "freqs": freqs,
        "fit_success": fit_success,
    }


def robust_dpss_fit(y, B, sigma=4.0, max_iter=4, min_points=None):
    """
    Robust iterative DPSS fit to one spectrum with MAD clipping.

    Parameters
    ----------
    y : np.ndarray, shape (nfreq,)
    B : np.ndarray, shape (nfreq, nmodes)
    sigma : float
        MAD clipping threshold.
    max_iter : int
        Maximum clipping iterations.
    min_points : int, optional
        Minimum channels to retain (default: nmodes + 3).

    Returns
    -------
    model : np.ndarray, shape (nfreq,)
    good : np.ndarray of bool, shape (nfreq,)
    """
    y = np.asarray(y, dtype=float)
    nmodes = B.shape[1]
    if min_points is None:
        min_points = nmodes + 3

    good = np.isfinite(y)
    if np.sum(good) < min_points:
        return np.full_like(y, np.nan), good

    coeff0 = np.linalg.lstsq(B[good], y[good], rcond=None)[0]
    result = least_squares(
        lambda c: B[good] @ c - y[good], coeff0, loss="soft_l1", f_scale=1.0
    )
    coeff = result.x

    for _ in range(max_iter):
        model = B @ coeff
        residual = y - model
        r = residual[good]
        center = np.nanmedian(r)
        mad = np.nanmedian(np.abs(r - center))
        robust_sigma = 1.4826 * mad

        if not np.isfinite(robust_sigma) or robust_sigma <= 0:
            break

        new_good = np.isfinite(y) & (
            np.abs(residual - center) <= sigma * robust_sigma
        )
        if np.sum(new_good) < min_points:
            break
        if np.array_equal(new_good, good):
            good = new_good
            break
        good = new_good
        coeff = np.linalg.lstsq(B[good], y[good], rcond=None)[0]

    if np.sum(good) < min_points:
        return np.full_like(y, np.nan), good

    coeff = np.linalg.lstsq(B[good], y[good], rcond=None)[0]
    return B @ coeff, good


def dpss_fit_logspace(y, B, eps=1e-12):
    """
    Fit a DPSS model to one spectrum in log-power space.

    Parameters
    ----------
    y : np.ndarray, shape (nfreq,)
        Power measurements (must be positive for valid channels).
    B : np.ndarray, shape (nfreq, nmodes)
    eps : float
        Floor applied before log.

    Returns
    -------
    model : np.ndarray, shape (nfreq,)
        Positive DPSS model in linear power units. NaN if fit fails.
    """
    y = np.asarray(y, dtype=float)
    good = np.isfinite(y) & (y > 0)
    if np.sum(good) < B.shape[1] + 2:
        return np.full_like(y, np.nan)

    ylog = np.log(np.maximum(y[good], eps))
    coeff, *_ = np.linalg.lstsq(B[good], ylog, rcond=None)
    return np.exp(B @ coeff)


def fit_dpss_interleaved_fix(
    P_meas,
    freqs,
    rfi_mask=None,
    nmodes=8,
    NW=4.0,
    max_bad_fraction=0.35,
    return_measured_mask=False,
    trust_mask=None,
    max_cond=None,
    return_cond=False,
):
    """
    Separate and reconstruct two interleaved tone sets (even/odd columns)
    with DPSS fits, preserving clean measured values.

    Good measured tones are kept. At any given frequency slot, only ONE
    of the two arms was ever physically measured there (the other arm's
    tones live at the interleaved, opposite-parity frequencies) -- that
    other arm's value is always reconstructed from its own DPSS model
    interpolated onto this slot, every row, by construction (not just
    at flagged/missing samples), so P1_hat/P6_hat/G_hat always combine
    one arm's real measurement with the other arm's DPSS extrapolation.

    A different situation -- a tone flagged or missing at a row where
    that same arm's own native slot should have been a real measurement
    -- is NOT reconstructed: it is left as NaN rather than fabricated
    from that arm's smooth model at other frequencies. Where a dwell's
    support for an arm is locally thin, that "rescue" fill can be
    substantially wrong. Other visits to the same (channel, pixel) still
    contribute when one dwell's same-arm reading is dropped this way.

    Parameters
    ----------
    P_meas : np.ndarray, shape (nsample, nfreq)
    freqs : np.ndarray, shape (nfreq,)
    rfi_mask : np.ndarray of bool, shape (nsample, nfreq), optional
    nmodes : int
        Number of DPSS modes per tone set.
    NW : float
        DPSS time-bandwidth product.
    max_bad_fraction : float
        Time samples with more than this fraction of RFI-flagged channels
        are skipped entirely.
    return_measured_mask : bool
        If True, also return per-arm boolean masks marking which cells
        are that arm's own direct measurement (as opposed to a DPSS fill,
        whether from a same-arm gap or the routine cross-arm slot).
    trust_mask : np.ndarray of bool, shape (nfreq,), optional
        Restricts each arm's DPSS basis/fit to only the native slots
        where trust_mask is True (e.g. from build_frequency_trust_mask).
        Output is still evaluated/filled across the full freqs grid --
        this only changes which slots the fit is BUILT from; a genuine
        measurement outside trust_mask is still passed through verbatim.
        Default None preserves the original full-domain behavior.

        Why this matters: a stretch of native slots that is essentially
        always unmeasured (e.g. below a weak arm's SNR floor) adds no
        data to the fit but wrecks its conditioning. On the Marjum
        2026-07 cross-correlation data, with 14 of 50 slots always empty
        below the floor, cond(A) is ~1e10-1e11 at every dwell, and the
        cross-arm fill there is numerically arbitrary (sometimes of the
        wrong sign); restricting the fit to the 36 trusted slots brings
        cond(A) down to single or low-triple digits. Excluding slots
        that ARE normally measured is different: it removes real data
        from every row's good-channel count (see
        build_frequency_trust_mask's ``exclude_bands``).

    max_cond : float, optional
        Per-row, per-arm gate on the condition number of the good_fit
        design matrix, guarding the routine cross-arm fill (the
        same-arm-gap case is always left NaN, above). trust_mask removes
        the worst conditioning; what remains depends on exactly which
        trusted slots are flagged in a row, not how many, so a
        good-channel count does not predict it (rows with the same count
        range from cond ~2 to ~1e4 at nmodes=23 against ~27-31 points).
        A row/arm above max_cond is treated as a failed fit: its
        non-measured slots stay NaN, measured values still pass through.
        Default None fits unconditionally.
    return_cond : bool
        If True, also return per-row, per-arm condition numbers of the
        good_fit design matrix actually used (NaN where the fit was
        skipped). Useful for choosing max_cond empirically.

    Returns
    -------
    P1_hat : np.ndarray, shape (nsample, nfreq)  — even-indexed tone set
    P6_hat : np.ndarray, shape (nsample, nfreq)  — odd-indexed tone set
    G_hat  : np.ndarray, shape (nsample, nfreq)  — P1_hat + P6_hat
    bad_time : np.ndarray of bool, shape (nsample,)
    rfi_occupancy : np.ndarray, shape (nsample,)
    P1_measured, P6_measured : np.ndarray of bool, shape (nsample, nfreq)
        Only returned if return_measured_mask is True.
    P1_cond, P6_cond : np.ndarray, shape (nsample,)
        Only returned if return_cond is True.
    """
    P_meas = np.asarray(P_meas, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    nsample, nfreq = P_meas.shape

    if rfi_mask is None:
        rfi_mask = np.zeros_like(P_meas, dtype=bool)
    else:
        rfi_mask = np.asarray(rfi_mask, dtype=bool)
    if rfi_mask.shape != P_meas.shape:
        raise ValueError("rfi_mask must have the same shape as P_meas")

    idx1, idx6 = np.arange(0, nfreq, 2), np.arange(1, nfreq, 2)
    f1, f6 = freqs[idx1], freqs[idx6]

    if trust_mask is not None:
        trust_mask = np.asarray(trust_mask, dtype=bool)
        if trust_mask.shape != freqs.shape:
            raise ValueError("trust_mask must have the same shape as freqs")
        keep1, keep6 = trust_mask[idx1], trust_mask[idx6]
    else:
        keep1 = np.ones(len(idx1), dtype=bool)
        keep6 = np.ones(len(idx6), dtype=bool)

    nm1, nm6 = min(nmodes, int(keep1.sum())), min(nmodes, int(keep6.sum()))
    B1 = dpss(int(keep1.sum()), NW=NW, Kmax=nm1).T
    B6 = dpss(int(keep6.sum()), NW=NW, Kmax=nm6).T
    f1_fit, f6_fit = f1[keep1], f6[keep6]

    P1_hat = np.full_like(P_meas, np.nan)
    P6_hat = np.full_like(P_meas, np.nan)
    P1_measured = np.zeros_like(P_meas, dtype=bool)
    P6_measured = np.zeros_like(P_meas, dtype=bool)
    P1_cond = np.full(nsample, np.nan)
    P6_cond = np.full(nsample, np.nan)

    rfi_occupancy = np.mean(rfi_mask, axis=1)
    bad_time = rfi_occupancy > max_bad_fraction

    for si in range(nsample):
        if bad_time[si]:
            continue

        for (
            y_sub,
            bad_sub,
            keep,
            B_sub,
            f_sub,
            idx_sub,
            P_hat,
            measured,
            cond_arr,
        ) in [
            (
                P_meas[si, idx1],
                rfi_mask[si, idx1],
                keep1,
                B1,
                f1_fit,
                idx1,
                P1_hat,
                P1_measured,
                P1_cond,
            ),
            (
                P_meas[si, idx6],
                rfi_mask[si, idx6],
                keep6,
                B6,
                f6_fit,
                idx6,
                P6_hat,
                P6_measured,
                P6_cond,
            ),
        ]:
            # The basis is built/fit only from trust_mask-kept slots (restricts
            # conditioning to the genuinely usable sub-domain). The measured-
            # value passthrough below is UNCONDITIONAL -- independent of
            # trust_mask and of whether the fit itself has enough trusted
            # support to run -- since a genuine reading at any native
            # position must never be dropped just because a DIFFERENT
            # (cross-arm/extrapolated) position's fit was skipped that row.
            good_all = ~(bad_sub | ~np.isfinite(y_sub))
            good_fit = ~(bad_sub[keep] | ~np.isfinite(y_sub[keep]))
            if np.sum(good_fit) >= B_sub.shape[1] + 2:
                Asub = B_sub[good_fit]
                cond = np.linalg.cond(Asub)
                cond_arr[si] = cond
                if max_cond is None or cond <= max_cond:
                    coeff, *_ = np.linalg.lstsq(
                        Asub, y_sub[keep][good_fit], rcond=None
                    )
                    smooth = B_sub @ coeff
                    P_hat[si, :] = interp1d(
                        f_sub,
                        smooth,
                        kind="linear",
                        bounds_error=False,
                        fill_value="extrapolate",
                    )(freqs)
                    # Never fabricate a same-arm value: idx_sub positions
                    # are this arm's OWN native slots, so wherever this
                    # arm's own reading was flagged/missing this row
                    # (~good_all), the smooth-model guess above is a
                    # "rescue" for something that should have just been
                    # a real measurement -- the same kind of fabrication
                    # this pipeline already rejects elsewhere (e.g. the
                    # P_clean baseline-fill fix). Leave it NaN instead;
                    # other visits to that (channel, pixel) still
                    # contribute. This does NOT touch the complementary
                    # positions (the other arm's native slots) here,
                    # which are always a cross-arm extrapolation by
                    # construction, every row, not a rescue of a missed
                    # reading -- that part of the smooth fill is kept.
                    P_hat[si, idx_sub[~good_all]] = np.nan
            P_hat[si, idx_sub[good_all]] = y_sub[good_all]
            measured[si, idx_sub[good_all]] = True

    G_hat = P1_hat + P6_hat
    extra = ()
    if return_measured_mask:
        extra = extra + (P1_measured, P6_measured)
    if return_cond:
        extra = extra + (P1_cond, P6_cond)
    return (P1_hat, P6_hat, G_hat, bad_time, rfi_occupancy) + extra


def freq_axis_flag_reduced(
    P,
    sigma=6.0,
    window=9,
    floor_fraction=0.05,
    chronic_thresh=0.10,
    spike_multiple=10.0,
):
    """
    Flag RFI along frequency in a comb-reduced quantity.

    ``P`` holds one value per comb tone, arms interleaved (arm =
    column % 2), e.g. a reduced tone residual or the magnitude of a
    reduced cross-correlation. Each arm is checked with
    :func:`flag_rfi_time` run along frequency instead of time, which
    catches bursts clustered in time that drag a time-axis median up
    with them.

    A tone flagged more than ``chronic_thresh`` of the time is exempted
    as a persistent hardware feature only if it also never exceeds
    ``spike_multiple`` times its own median; a plain chronic-fraction
    cut would exempt exactly the worst-contaminated tones.

    Parameters
    ----------
    P : np.ndarray, shape (ntime, ntone)
        Real-valued.
    sigma, window, floor_fraction :
        Passed to flag_rfi_time.
    chronic_thresh : float
    spike_multiple : float

    Returns
    -------
    mask : np.ndarray of bool, shape (ntime, ntone)
    """
    P = np.asarray(P, dtype=float)
    ntime, ntone = P.shape
    mask = np.zeros((ntime, ntone), dtype=bool)
    for arm in (0, 1):
        idx = np.arange(arm, ntone, 2)
        sub = P[:, idx]
        mask_T, _, _ = flag_rfi_time(
            sub.T, window=window, sigma=sigma, floor_fraction=floor_fraction
        )
        mask_sub = mask_T.T
        frac = mask_sub.mean(axis=0)
        med = np.nanmedian(sub, axis=0)
        spikes = (sub > spike_multiple * med[None, :]).any(axis=0)
        mask_sub[:, (frac > chronic_thresh) & ~spikes] = False
        mask[:, idx] = mask_sub
    return mask


def _nan_rolling_median(x, window):
    """
    NaN-aware centered rolling median along axis 0, independently per
    column, with edge-replicated padding. NaN inputs (already-excluded
    points) are ignored by the median at every window position that
    still has at least one non-NaN value; positions whose entire window
    is NaN return NaN.
    """
    half = window // 2
    padded = np.pad(x, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(windows, axis=-1)


def flag_dpss_interleaved_outliers(
    P1_hat,
    P6_hat,
    P1_measured,
    P6_measured,
    window=31,
    sigma=7.0,
    rel_floor=0.3,
    max_iter=5,
):
    """
    Detect implausible values in fit_dpss_interleaved_fix's DPSS-modeled
    (not genuinely measured) output and replace them with NaN.

    A cell is model-derived, not a real measurement, whenever
    P1_measured/P6_measured (from
    fit_dpss_interleaved_fix(..., return_measured_mask=True)) is False
    there -- this covers both the routine cross-arm component (always
    modeled at every position of the *other* arm) and the rarer same-arm
    gap case (a column's own tone happened to be unmeasured at that
    specific time, so its own arm's smooth model filled it in instead).
    Both are the output of the same per-time global least-squares DPSS
    fit and carry the same instability risk: if a real anchor tone near
    the frequency of interest happens to be missing at a given time, the
    fit can become poorly conditioned and swing to an unrealistic value
    there, even though every other time sample is fine. This isn't
    caught by a simple whole-column magnitude check (e.g. ">15x column
    median") when the column's own median is itself pulled up by
    legitimate large values elsewhere (e.g. a real antenna dwell near a
    scan turnaround) -- the blowup and the real large values can be
    similar in magnitude, only the local (in time) context distinguishes
    them.

    Detection is iterative (sigma-clipping style, like robust_dpss_fit's
    MAD clipping): a single pass can still be fooled when a blowup
    episode is wide enough that a naive local window centered on its
    interior is itself mostly filled with the episode, biasing the local
    median toward the blowup's own level. Each iteration excludes
    already-flagged cells from the local median/MAD computation (via a
    NaN-aware rolling median) before re-testing every candidate cell
    against that refined baseline, so a wide episode gets "eaten into"
    from its edges over successive iterations until the whole episode is
    caught. Iteration stops once nothing new is flagged.

    Genuinely measured cells (P*_measured is True) are never flagged
    here, regardless of how they look -- they're already subject to the
    separate, already-tuned RFI detection on P_meas upstream (e.g.
    flag_rfi_time), and re-checking them here with a different window
    would double up on that decision with an unrelated threshold instead
    of targeting this specific failure mode. They do, however,
    contribute to the local baseline that unmeasured cells are compared
    against (unless/until excluded by a later iteration), so a real
    local trend (e.g. a genuine antenna dwell) is correctly used as
    context rather than discarded.

    Parameters
    ----------
    P1_hat, P6_hat : np.ndarray, shape (nsample, nfreq)
        Output of fit_dpss_interleaved_fix (even/odd-indexed tone sets).
    P1_measured, P6_measured : np.ndarray of bool, shape (nsample, nfreq)
        The measured-mask outputs of the same fit_dpss_interleaved_fix
        call (return_measured_mask=True).
    window : int
        Length of the sliding median window in time (forced odd).
    sigma : float
        Detection threshold in units of local robust sigma.
    rel_floor : float
        A flagged sample must also deviate from its local median by at
        least this fraction of the local median's own magnitude, so
        numerical noise near a near-zero baseline isn't flagged.
    max_iter : int
        Maximum number of clipping iterations. Stops early once a pass
        flags nothing new.

    Returns
    -------
    P1_clean, P6_clean : np.ndarray, shape (nsample, nfreq)
        Copies of the inputs with detected model-derived outliers set to
        NaN. Genuinely measured cells are always returned unchanged.
    P1_outlier, P6_outlier : np.ndarray of bool, shape (nsample, nfreq)
        Masks marking which cells were flagged (always False at
        genuinely measured cells).
    """
    if window % 2 == 0:
        window += 1

    def _flag(P, measured):
        P = np.asarray(P, dtype=float)
        measured = np.asarray(measured, dtype=bool)
        all_finite = np.isfinite(P)
        candidate = all_finite & ~measured

        flagged = np.zeros_like(candidate)
        for _ in range(max_iter):
            baseline_input = np.where(flagged, np.nan, P)
            local_med = _nan_rolling_median(baseline_input, window)
            local_mad = _nan_rolling_median(
                np.abs(baseline_input - local_med), window
            )
            local_sigma = np.maximum(1.4826 * local_mad, 1e-30)

            resid = P - local_med
            new_flagged = (
                candidate
                & np.isfinite(local_med)
                & (
                    (
                        (np.abs(resid) > sigma * local_sigma)
                        & (np.abs(resid) > rel_floor * np.abs(local_med))
                    )
                    | (P < 0)
                )
            )
            if np.array_equal(new_flagged, flagged):
                break
            flagged = new_flagged
        return flagged

    P1_outlier = _flag(P1_hat, P1_measured)
    P6_outlier = _flag(P6_hat, P6_measured)

    P1_clean = np.asarray(P1_hat, dtype=float).copy()
    P6_clean = np.asarray(P6_hat, dtype=float).copy()
    P1_clean[P1_outlier] = np.nan
    P6_clean[P6_outlier] = np.nan
    return P1_clean, P6_clean, P1_outlier, P6_outlier


def flag_unbracketed_fills(measured, trust_mask=None):
    """
    Flag DPSS-filled cells that are extrapolations rather than
    interpolations: an unmeasured cell whose two frequency neighbours
    are not both trusted measurements of the same arm.

    In the interleaved comb the arms alternate tone by tone, so an arm's
    fill at column ``j`` sits between that arm's own tones at ``j - 1``
    and ``j + 1``. When both are measured (and trusted) the fill is the
    routine interleaved-comb interpolation. When either is missing, the
    per-time DPSS fit has no anchor on that side and can swing far off.

    Why: on Marjum 2026-07 every DPSS fill more than 100x its channel's
    median (up to ~1e8x near the 230 MHz trust edge) lacked an anchor on
    one side, while bracketed fills stayed within the spread of the
    measured data. These blow-ups are isolated in time but persist over
    tens of integrations, so the local-in-time
    :func:`flag_dpss_interleaved_outliers` misses them.

    Parameters
    ----------
    measured : np.ndarray of bool, shape (nsample, nfreq)
        One arm's measured mask from
        fit_dpss_interleaved_fix(..., return_measured_mask=True).
    trust_mask : np.ndarray of bool, shape (nfreq,), optional
        Columns outside it never count as anchors (the fit does not use
        them), so a fill next to an untrusted column is unbracketed.

    Returns
    -------
    unbracketed : np.ndarray of bool, shape (nsample, nfreq)
        True at unmeasured cells lacking a trusted measured neighbour on
        either side. Always False at measured cells.
    """
    measured = np.asarray(measured, dtype=bool)
    anchor = measured.copy()
    if trust_mask is not None:
        anchor &= np.asarray(trust_mask, dtype=bool)[None, :]
    below = np.zeros_like(anchor)
    above = np.zeros_like(anchor)
    below[:, 1:] = anchor[:, :-1]
    above[:, :-1] = anchor[:, 1:]
    return ~measured & ~(below & above)


def flag_absurd_cells(vals, axis=None, n_mad=5.0):
    """
    Flag values that are implausibly large (or negative) relative to a
    robust median + n_mad*MAD reference, in place of a fixed multiple
    of the plain median (e.g. a ">15x median" rule).

    Why: a fixed multiplier tuned on a well-behaved case is too loose
    where the data are intrinsically noisier. On one poorly behaved
    Marjum 2026-07 channel a >15x-median cutoff left 35 cells in the
    5-15x range that still dominated a max-normalized map. The
    median + n_mad*MAD reference scales with each case's own spread.

    One-sided (high side, plus any negative value) by design: real deep
    antenna nulls can legitimately be very small, so only an
    unphysically large value is a safe "this can't be real" signal.

    Parameters
    ----------
    vals : np.ndarray
        Values to check. Can be any shape.
    axis : int or None
        Axis along which to compute the median/MAD reference (e.g. 0
        for a per-column reference, matching this pipeline's existing
        per-frequency-channel absurd-cell convention). None computes a
        single reference over the whole array.
    n_mad : float
        Threshold in units of 1.4826*MAD above the median (1.4826
        makes MAD a consistent estimator of the standard deviation for
        normally-distributed data).

    Returns
    -------
    absurd : np.ndarray of bool, same shape as vals
    """
    vals = np.asarray(vals, dtype=float)
    positive = np.where(vals > 0, vals, np.nan)
    med = np.nanmedian(positive, axis=axis, keepdims=(axis is not None))
    mad = np.nanmedian(
        np.abs(positive - med), axis=axis, keepdims=(axis is not None)
    )
    thresh = med + n_mad * 1.4826 * mad
    return (np.abs(vals) > thresh) | (vals < 0)


def fit_dpss_interleaved_log(P_meas, freqs, nmodes=4, NW=4.0, eps=1e-12):
    """
    Reconstruct two interleaved tone sets (even/odd columns) using DPSS
    fits in log-power space, then interpolate onto the full frequency grid.

    Parameters
    ----------
    P_meas : np.ndarray, shape (nsample, nfreq)
        RFI-cleaned interleaved power. Even columns = set 1, odd = set 6.
    freqs : np.ndarray, shape (nfreq,)
    nmodes : int
    NW : float
    eps : float
        Floor before log.

    Returns
    -------
    P1_hat : np.ndarray, shape (nsample, nfreq)
    P6_hat : np.ndarray, shape (nsample, nfreq)
    G_hat  : np.ndarray, shape (nsample, nfreq)  — P1_hat + P6_hat
    """
    P_meas = np.asarray(P_meas, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    nsample, nfreq = P_meas.shape

    if freqs.ndim != 1 or len(freqs) != nfreq:
        raise ValueError(
            f"freqs must be 1D with length {nfreq}, got {freqs.shape}"
        )

    idx1, idx6 = np.arange(0, nfreq, 2), np.arange(1, nfreq, 2)
    f1, f6 = freqs[idx1], freqs[idx6]

    nm1, nm6 = min(nmodes, len(idx1)), min(nmodes, len(idx6))
    B1 = dpss(len(idx1), NW=NW, Kmax=nm1).T
    B6 = dpss(len(idx6), NW=NW, Kmax=nm6).T

    P1_hat = np.full((nsample, nfreq), np.nan)
    P6_hat = np.full((nsample, nfreq), np.nan)

    for si in range(nsample):
        for y_sub, B_sub, f_sub, idx_sub, P_hat in [
            (P_meas[si, idx1], B1, f1, idx1, P1_hat),
            (P_meas[si, idx6], B6, f6, idx6, P6_hat),
        ]:
            smooth = dpss_fit_logspace(y_sub, B_sub, eps=eps)
            if not np.any(np.isfinite(smooth)):
                continue
            P_hat[si, :] = interp1d(
                f_sub,
                smooth,
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )(freqs)
            good = np.isfinite(y_sub) & (y_sub > 0)
            P_hat[si, idx_sub[good]] = y_sub[good]

    return P1_hat, P6_hat, P1_hat + P6_hat


# ------ narrow lines and the signal loss of a mask ------


def line_excess(
    power, flags, freqs_mhz, line, left, right, exclude, fallback=None
):
    """
    Per-row fractional excess of a narrow line over its neighbours.

    ``x = P[:, line] / B - 1``, with ``B`` the linear interpolation in
    frequency, to the line, between the means of the ``left`` and the
    ``right`` reference columns. Reference cells with any ``exclude``
    flag bit set, or non-positive power, are left out; where one side
    has none left, ``B`` is the other side's mean. The line column is
    not masked. With ``fallback``, rows where both sides are empty are
    redone with the ``fallback`` bits in place of ``exclude``.

    Parameters
    ----------
    power : np.ndarray, shape (nrow, nchan)
        Auto power.
    flags : np.ndarray of uint, shape (nrow, nchan)
        Flag bitfields of the same cells.
    freqs_mhz : np.ndarray, shape (nchan,)
    line : int
        Column of the line.
    left, right : sequence of int
        Reference columns below and above it.
    exclude, fallback : int
        Bitmasks of the reference cells to leave out.

    Returns
    -------
    x, b : np.ndarray, shape (nrow,)
        Excess and reference power; NaN where ``P[:, line] <= 0`` or
        no reference cell is left.
    ref_var : np.ndarray, shape (nrow,)
        ``var(B) / B**2`` in units of one channel's radiometer variance
        ``1 / (dnu tau)``: the weights' squares over the cell counts.
    """
    power = np.asarray(power, dtype=float)
    flags = np.asarray(flags)
    f = np.asarray(freqs_mhz, dtype=float)
    fr = np.mean(f[list(right)])
    w = (fr - f[line]) / (fr - np.mean(f[list(left)]))  # left's weight

    def one(bits):
        cut = ((flags & bits) != 0) | (power <= 0)

        def side(cols):
            v = np.where(cut[:, cols], np.nan, power[:, cols])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmean(v, 1), np.isfinite(v).sum(1)

        lo, n_lo = side(list(left))
        hi, n_hi = side(list(right))
        both = np.isfinite(lo) & np.isfinite(hi)
        b = np.where(
            both, w * lo + (1 - w) * hi, np.where(np.isfinite(lo), lo, hi)
        )
        var = np.where(
            both,
            w**2 / np.maximum(n_lo, 1) + (1 - w) ** 2 / np.maximum(n_hi, 1),
            1 / np.maximum(np.where(np.isfinite(lo), n_lo, n_hi), 1),
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            x = power[:, line] / b - 1
        x[power[:, line] <= 0] = np.nan
        return x, b, var

    x, b, var = one(exclude)
    if fallback is not None:
        x2, b2, var2 = one(fallback)
        redo = ~np.isfinite(x) & np.isfinite(x2)
        x = np.where(redo, x2, x)
        b = np.where(redo, b2, b)
        var = np.where(redo, var2, var)
    return x, b, var


def trough_signal_loss(
    keep, masked, bins, freqs_mhz, groups, centres_mhz, fwhms_mhz
):
    """
    Signal loss of a mask on injected unit-depth Gaussian troughs.

    A trough ``-exp(-4 ln2 ((f - centre) / fwhm)**2)`` is averaged
    over each group of columns in each time bin, every column weighted
    by its number of kept samples there. A mask changes the weights and
    so the group values; the trough's shape across a group is what it
    can bias.

    Parameters
    ----------
    keep, masked : np.ndarray of bool, shape (nrow, nchan)
        Samples kept without and with the mask.
    bins : np.ndarray of int, shape (nrow,)
        Time bin of each row.
    freqs_mhz : np.ndarray, shape (nchan,)
    groups : sequence of sequence of int
        Columns averaged together.
    centres_mhz, fwhms_mhz : sequence of float
        The troughs: every centre with every width.

    Returns
    -------
    dict
        ``{(centre, fwhm): {"max_bin_change": ..., "max_mean_change":
        ...}}``, in units of the depth: the largest absolute change of
        a group value in any bin, and of a group's mean over the bins
        weighted by its masked counts. Bins where a group keeps no
        sample are skipped.
    """
    keep, masked = np.asarray(keep, bool), np.asarray(masked, bool)
    f = np.asarray(freqs_mhz, dtype=float)
    _, inv = np.unique(np.asarray(bins), return_inverse=True)
    nbin = inv.max() + 1 if inv.size else 0

    def counts(k, cols):
        return np.array(
            [np.bincount(inv[k[:, c]], minlength=nbin) for c in cols],
            dtype=float,
        )

    n0 = [counts(keep, g) for g in groups]
    n1 = [counts(masked, g) for g in groups]
    out = {}
    for centre in centres_mhz:
        for fwhm in fwhms_mhz:
            dmax = dmean = 0.0
            for g, a, b in zip(groups, n0, n1):
                p = -np.exp(
                    -4 * np.log(2) * ((f[list(g)] - centre) / fwhm) ** 2
                )[:, None]
                with np.errstate(invalid="ignore", divide="ignore"):
                    dv = (b * p).sum(0) / b.sum(0) - (a * p).sum(0) / a.sum(0)
                ok = np.isfinite(dv)
                if ok.any():
                    w = b.sum(0)[ok]
                    dmax = max(dmax, float(np.max(np.abs(dv[ok]))))
                    dmean = max(
                        dmean, abs(float(np.sum(w * dv[ok]) / np.sum(w)))
                    )
            out[(centre, fwhm)] = {
                "max_bin_change": dmax,
                "max_mean_change": dmean,
            }
    return out
