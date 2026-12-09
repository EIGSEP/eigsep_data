import healpy as hp
import numpy as np

import eigsep_data.beam_mapping as bm

PSI = 142.164


def test_stripe_split_holds_out_whole_azimuth_stripes():
    az = np.arange(-180.0, 180.0, 1.0)
    split = bm.stripe_split(az)
    k = np.floor((az + 180) / 12).astype(int)
    np.testing.assert_array_equal(split[k % 5 == 1], 1)
    np.testing.assert_array_equal(split[k % 5 == 3], 2)
    np.testing.assert_array_equal(split[(k % 5 != 1) & (k % 5 != 3)], 0)
    assert np.all(split[:12] == split[0])                       # a stripe is never split


def dipole_fields(nfreq=2, nside=16):
    v = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))
    e = np.array([1.0, 0, 0])[:, None] - v[0][None, :] * v
    return np.repeat(e[None].astype(complex), nfreq, axis=0)


def small_data(n=50, seed=0):
    rng = np.random.default_rng(seed)
    az, el = rng.uniform(-180, 180, n), rng.uniform(-180, 180, n)
    channels = np.array([640, 648])
    return bm.ToothData(t=np.arange(n), az_deg=az, el_deg=el, data=rng.normal(size=(2, n)),
                        good=np.ones((2, n), bool), channels=channels, freqs_mhz=channels * 250 / 1024,
                        split=bm.stripe_split(az))


def test_hfss_power_matches_the_transmitter_coupling_path():
    data = small_data()
    model = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0], alpha0_deg=40.0, az_offset_deg=-16.0)
    params = np.array([1.0, 0.5, -0.4, 0.3, -0.2])
    fields = dipole_fields()
    a = bm.hfss_power(fields, data, model, params)
    R = model.rotations(data.az_deg, data.el_deg, params)
    for f, arm in enumerate(data.arms):
        b = bm.transmitter_power(fields[f:f + 1], R, model.transmitter(params), arm)
        np.testing.assert_allclose(a[f], b[0], atol=1e-12)


def test_score_and_subset():
    data = small_data()
    records = bm.score(data, data.data, 'perfect')
    assert {r['split'] for r in records} == {'train', 'validation', 'test', 'all'}
    assert all(r['fractional_rms'] == 0 for r in records if r['n'])
    sub = data.subset(np.arange(10))
    assert sub.data.shape == (2, 10) and sub.az_deg.shape == (10,)
    np.testing.assert_array_equal(sub.arms, data.arms)


def test_nan_data_is_masked():
    data = small_data()
    data.data[0, 3] = np.nan
    data = bm.ToothData(**{**data.__dict__})
    assert not data.good[0, 3]


def test_axle_tilt_lowers_the_psi_end_of_the_axle():
    model = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0], axle_tilt_deg=4.0)
    R = model.rotations(np.array([0.0]), np.array([0.0]), np.zeros(6))[0]
    psi = np.deg2rad(PSI)
    tau = np.deg2rad(4.0)
    # at az = el = 0 the dipole arm (+x body) lies along the axle
    np.testing.assert_allclose(R @ [1, 0, 0], [np.cos(psi) * np.cos(tau), np.sin(psi) * np.cos(tau), -np.sin(tau)],
                               atol=1e-12)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_axle_tilt_correction_adds_to_the_model_tilt_and_five_params_mean_no_tilt():
    data = small_data()
    base = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0])
    five = np.array([1.0, 0.5, -0.4, 0.3, -0.2])
    np.testing.assert_allclose(base.rotations(data.az_deg, data.el_deg, five),
                               base.rotations(data.az_deg, data.el_deg, np.r_[five, 0.0]), atol=0)
    tilted = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0], axle_tilt_deg=2.5)
    np.testing.assert_allclose(tilted.rotations(data.az_deg, data.el_deg, np.r_[five, 1.0]),
                               base.rotations(data.az_deg, data.el_deg, np.r_[five, 3.5]), atol=1e-12)
    assert len(bm.PARAM_NAMES) == 6 and bm.PARAM_NAMES[5] == 'axle_tilt_delta_deg'



def test_scalar_tilt_rotations_are_unchanged():
    data, p = small_data(), np.array([1.0, 0.5, -0.4, 0.3, -0.2, 0.7])
    model = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0],
                               az_offset_deg=16.0, axle_tilt_deg=5.9)
    # the expression before per-sample tilts
    R = bm.mount_rotation(data.az_deg + 16.0 + p[1], data.el_deg + p[2], PSI)
    a = np.deg2rad(5.9 + p[5])
    ry = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0],
                   [-np.sin(a), 0.0, np.cos(a)]])
    axle = bm.mount_rotation(0.0, 0.0, PSI)
    np.testing.assert_array_equal(
        model.rotations(data.az_deg, data.el_deg, p), axle @ ry @ axle.T @ R)


def test_per_sample_tilt_and_el_offset():
    data, p = small_data(), np.array([1.0, 0.5, -0.4, 0.3, -0.2, 0.7])
    rng = np.random.default_rng(1)
    tilt, del_ = rng.normal(5.9, 0.9, 50), rng.normal(0, 0.5, 50)
    model = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0],
                               axle_tilt_deg=tilt, el_offset_deg=del_)
    R = model.rotations(data.az_deg, data.el_deg, p)
    for i in (0, 17, 49):
        one = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0],
                                 axle_tilt_deg=tilt[i])
        np.testing.assert_allclose(R[i], one.rotations(
            data.az_deg[i:i + 1], data.el_deg[i:i + 1] + del_[i], p)[0],
            rtol=0, atol=1e-15)
    idx = np.arange(5, 40, 3)          # frame() takes its samples' values
    np.testing.assert_array_equal(model.frame(data, p, idx)[2],
                                  model.frame(data, p)[2][:, idx])


def joint_fit_problem():
    data = small_data()
    fields = dipole_fields(nfreq=4)
    fields = fields * (1 + 0.1 * np.arange(4))[:, None, None]
    freqs = np.linspace(data.freqs_mhz[0] - 1, data.freqs_mhz[-1] + 1, 4)
    lmax, sh, _ = bm.select_lmax(fields, candidates=(2, 4))
    basis = bm.pca_basis(freqs, fields)
    c0 = bm.initial_coefficients(basis, sh)
    model = bm.TxGeometryModel(PSI, [0, 0, 91.0], [7, 3, 0])
    params = np.array([1.0, 0.5, -0.4, 0.3, -0.2])
    return bm.JointBeamFit(data, model, params, lmax, basis, c0), data


def test_fit_tolerances_default_unchanged_and_tighter_converges_further():
    jf, data = joint_fit_problem()
    train = np.ones(len(data.t), bool)
    kwargs = dict(penalty=1e-3, maxiter=500, check_gradients=False)
    _, _, _, default = jf.fit(train, **kwargs)
    _, _, _, explicit = jf.fit(train, gtol=1e-6, ftol=1e-9, **kwargs)
    assert default['loss'] == explicit['loss']                  # the defaults
    assert default['iterations'] == explicit['iterations']
    _, _, _, tight = jf.fit(train, gtol=1e-10, ftol=1e-15, **kwargs)
    assert tight['loss'] <= default['loss']
    assert tight['gradient_max'] <= default['gradient_max']
