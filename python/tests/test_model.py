"""Tests for :mod:`cyclops.model` and the binding boundary itself."""

from __future__ import annotations

import numpy as np
import pytest

import cyclops
from cyclops import Control, CyclopsData, CyclopsError, CyclopsModel, Prior, _cyclops
from cyclops.data import INTERCEPT_ID


def _logistic(dataset, **kwargs):
    data = CyclopsData.from_arrays(
        dataset.X, dataset.y, "lr", add_intercept=True, **kwargs
    )
    return data, CyclopsModel(data)


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_version_matches_r_package():
    """The wheel must report the Cyclops version it was built from."""
    assert cyclops.__version__ == _cyclops.version()
    assert cyclops.__version__.count(".") >= 2


def test_gpu_devices_is_a_list():
    assert isinstance(cyclops.list_gpu_devices(), list)


def test_model_capability_predicates():
    assert _cyclops.requires_strata(_cyclops.ModelKind.CONDITIONAL_LOGISTIC)
    assert not _cyclops.requires_strata(_cyclops.ModelKind.LOGISTIC)
    assert _cyclops.removes_intercept(_cyclops.ModelKind.COX)
    assert not _cyclops.removes_intercept(_cyclops.ModelKind.LOGISTIC)
    assert _cyclops.requires_offset(
        _cyclops.ModelKind.SELF_CONTROLLED_CASE_SERIES
    )
    assert _cyclops.requires_time(_cyclops.ModelKind.COX)


def test_all_model_types_are_constructible():
    for model_type in cyclops.MODEL_TYPES:
        assert CyclopsData.create(model_type).model_type == model_type


# ---------------------------------------------------------------------------
# Fit lifecycle
# ---------------------------------------------------------------------------


def test_fit_result_fields(small):
    _, model = _logistic(small)
    result = model.fit()

    assert result.return_flag == "SUCCESS"
    assert result.converged
    assert result.iterations > 0
    assert result.coefficients.shape == (small.n_features + 1,)
    assert result.covariate_ids.shape == result.coefficients.shape
    assert result.covariate_count == small.n_features + 1
    assert result.fit_seconds >= 0.0
    assert result.log_prior == 0.0  # no prior
    assert "FitResult(" in repr(result)


def test_unfinalized_data_is_rejected(small):
    data = CyclopsData.create("lr")
    data.set_outcome(small.y)
    data.add_dense_covariate(1, small.X[:, 0])
    with pytest.raises(ValueError, match="finalize"):
        CyclopsModel(data)


def test_model_without_covariates_is_rejected(small):
    data = CyclopsData.create("lr")
    data.set_outcome(small.y)
    data.finalize()
    with pytest.raises(CyclopsError, match="incompletely loaded"):
        CyclopsModel(data)


def test_refitting_is_idempotent(small):
    _, model = _logistic(small)
    first = model.fit()
    second = model.fit()
    np.testing.assert_allclose(first.coefficients, second.coefficients, rtol=1e-12)
    np.testing.assert_allclose(
        first.log_likelihood, second.log_likelihood, rtol=1e-14
    )


def test_prior_can_be_changed_between_fits(small):
    _, model = _logistic(small)
    unpenalized = model.fit()
    assert unpenalized.log_prior == 0.0

    model.set_prior(Prior(kind="laplace", variance=0.01))
    penalized = model.fit()
    assert np.abs(penalized.coefficients).sum() < np.abs(unpenalized.coefficients).sum()
    # log_prior is the normalised Laplace log density, so its sign depends on the
    # rate; what must change is that it is now contributing at all.
    assert penalized.log_prior != 0.0


def test_control_can_be_changed_between_fits(small):
    _, model = _logistic(small)
    model.fit(Control(max_iterations=1))
    assert model.fit(Control(max_iterations=1)).return_flag == "MAX_ITERATIONS"
    assert model.fit(Control(max_iterations=1000)).return_flag == "SUCCESS"


def test_data_outlives_the_model(small):
    """Cyclops holds the data by reference; the binding must keep it alive."""
    import gc

    data, model = _logistic(small)
    reference = model.fit().coefficients
    del data
    gc.collect()
    np.testing.assert_allclose(model.fit().coefficients, reference, rtol=1e-12)


# ---------------------------------------------------------------------------
# Fixed coefficients and weights
# ---------------------------------------------------------------------------


def test_fixed_coefficients_stay_at_their_start(small):
    data, model = _logistic(small)
    start = np.zeros(data.n_covariates)
    start[2] = 0.75
    fixed = np.zeros(data.n_covariates, dtype=bool)
    fixed[2] = True

    model.set_start_values(start)
    model.set_fixed(fixed)
    result = model.fit()
    assert result.coefficients[2] == pytest.approx(0.75)


def test_start_values_and_fixed_are_sized_by_estimated_coefficients(small):
    """Both exclude the offset column, matching `coefficients()`."""
    data = CyclopsData.from_arrays(
        small.X, small.counts, "pr", offset=small.offset, add_intercept=True
    )
    model = CyclopsModel(data)
    estimated = data.n_covariates - 1  # the offset is not estimated
    assert estimated == small.n_features + 1

    model.set_start_values(np.zeros(estimated))
    model.set_fixed([False] * estimated)
    assert model.fit().coefficients.shape == (estimated,)

    with pytest.raises(CyclopsError, match="each estimated coefficient"):
        model.set_start_values(np.zeros(data.n_covariates))
    with pytest.raises(CyclopsError, match="each estimated coefficient"):
        model.set_fixed([False] * data.n_covariates)


def test_weights_length_is_validated(small):
    _, model = _logistic(small)
    with pytest.raises(CyclopsError, match="weight for each data row"):
        model.set_weights(np.ones(small.n_samples - 1))


def test_negative_weights_are_rejected(small):
    _, model = _logistic(small)
    weights = np.ones(small.n_samples)
    weights[0] = -1.0
    with pytest.raises(CyclopsError, match="non-negative"):
        model.set_weights(weights)


def test_censor_weights_range_is_validated(small):
    _, model = _logistic(small)
    weights = np.ones(small.n_samples)
    weights[0] = 1.5
    with pytest.raises(CyclopsError, match=r"\[0, 1\]"):
        model.set_censor_weights(weights)


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------


def test_prior_info_describes_the_penalty(small):
    _, model = _logistic(small)
    model.set_prior(Prior(kind="laplace", variance=2.0))
    # Cyclops parameterises Laplace by rate = sqrt(2 / variance).
    assert model.fit().prior_info.startswith("Laplace(1)")


def test_per_covariate_priors(small):
    data, model = _logistic(small)
    n = data.n_covariates
    model.set_prior(
        Prior(
            kind="laplace",
            kinds=["none"] + ["laplace"] * (n - 1),
            variances=[1.0] + [1e-4] * (n - 1),
        )
    )
    result = model.fit()
    regularized = model.is_regularized()
    assert not regularized[0]
    assert all(regularized[1:])
    assert result.coefficients[0] != 0.0


def test_per_covariate_priors_length_is_validated(small):
    _, model = _logistic(small)
    with pytest.raises(CyclopsError, match="one kind and one variance"):
        model.set_prior(Prior(kind="laplace", kinds=["laplace"], variances=[1.0]))


def test_prior_kinds_without_variances_raises(small):
    _, model = _logistic(small)
    with pytest.raises(ValueError, match="supplied together"):
        model.set_prior(Prior(kind="laplace", kinds=["laplace"]))


def test_invalid_variance_string_raises(small):
    _, model = _logistic(small)
    with pytest.raises(ValueError, match="number or 'cv'"):
        model.set_prior(Prior(kind="laplace", variance="auto"))


def test_excluding_an_unknown_covariate_raises(small):
    _, model = _logistic(small)
    with pytest.raises(CyclopsError, match="not found"):
        model.set_prior(Prior(kind="laplace", variance=1.0, exclude=[123456]))


# ---------------------------------------------------------------------------
# Control validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"cv_search": "brent"}, "cv_search"),
        ({"threads": 0}, "threads"),
        ({"starting_variance": 0.0}, "starting_variance"),
        ({"convergence": "nope"}, "Unknown convergence"),
        ({"selector": "nope"}, "Unknown selector"),
        ({"algorithm": "nope"}, "Unknown algorithm"),
        ({"noise": "nope"}, "Unknown noise"),
    ],
)
def test_control_validation(small, kwargs, message):
    _, model = _logistic(small)
    with pytest.raises(ValueError, match=message):
        model.set_control(Control(**kwargs))


def test_unset_seed_is_accepted(small):
    """R substitutes `as.integer(Sys.time())`; an unset seed must not reach C++."""
    _, model = _logistic(small)
    model.set_control(Control(seed=None))
    assert model.fit().return_flag == "SUCCESS"


def test_mm_reaches_the_same_mode_as_ccd(small):
    """Majorization-minimization is a different route to the same optimum.

    This also guards the `pid`-fallback fix in ModelData::binaryReductionByStratum:
    MM's METHOD_2 bound indexes by stratum, and unstratified data leave the
    stratum vector empty.
    """
    _, ccd = _logistic(small)
    reference = ccd.fit()

    _, mm = _logistic(small)
    # Keep the default tolerance: MM raises "Non-increasing!" when floating-point
    # noise near the optimum makes the objective dip, which a tolerance far below
    # 1e-6 reliably provokes.
    result = mm.fit(Control(algorithm="mm", max_iterations=5000))

    assert result.return_flag == "SUCCESS"
    np.testing.assert_allclose(
        result.coefficients, reference.coefficients, rtol=1e-4, atol=1e-6
    )


def test_kkt_swindle_reaches_the_same_mode(small):
    """Active-set screening is an optimisation, not a different model."""
    _, plain = _logistic(small)
    plain.set_prior(Prior(kind="laplace", variance=0.05))
    baseline = plain.fit(Control(tolerance=1e-10))

    _, screened = _logistic(small)
    screened.set_prior(Prior(kind="laplace", variance=0.05))
    swindled = screened.fit(Control(tolerance=1e-10, use_kkt_swindle=True))

    np.testing.assert_allclose(
        swindled.coefficients, baseline.coefficients, rtol=1e-5, atol=1e-7
    )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def test_fisher_information_is_symmetric_positive_definite(small):
    _, model = _logistic(small)
    model.fit()
    information = model.fisher_information()
    n = small.n_features + 1
    assert information.shape == (n, n)
    np.testing.assert_allclose(information, information.T, rtol=1e-10)
    assert np.all(np.linalg.eigvalsh(information) > 0)


def test_standard_errors_match_inverse_information(small):
    _, model = _logistic(small)
    model.fit()
    expected = np.sqrt(np.diag(np.linalg.inv(model.fisher_information())))
    np.testing.assert_allclose(model.standard_errors(), expected, rtol=1e-8)


def test_hessian_diagonal_is_negative_at_the_mode(small):
    """The log-likelihood Hessian is negative definite at a maximum."""
    data, model = _logistic(small)
    model.fit()
    diagonal = model.hessian_diagonal(data.covariate_ids)
    assert np.all(diagonal < 0)
    # ...and it must agree with the Fisher information's diagonal.
    np.testing.assert_allclose(
        -diagonal, np.diag(model.fisher_information()), rtol=1e-8
    )


def test_profile_curve_with_derivatives(small):
    _, model = _logistic(small)
    result = model.fit()
    covariate = int(result.covariate_ids[1])
    estimate = result.coefficients[1]
    points = estimate + np.linspace(-0.4, 0.4, 9)

    curve = model.profile_likelihood(covariate, points, with_derivatives=True)
    assert curve.values.shape == points.shape
    assert curve.derivatives.shape == points.shape
    # The profile derivative changes sign across the maximum.
    assert curve.derivatives[0] > 0 > curve.derivatives[-1]


def test_confidence_intervals_widen_with_threshold(small):
    data, model = _logistic(small)
    model.fit()
    ids = [int(data.covariate_ids[1])]
    narrow = model.confidence_intervals(ids, threshold=0.5)[0]
    wide = model.confidence_intervals(ids, threshold=1.920729)[0]
    assert wide.lower < narrow.lower
    assert wide.upper > narrow.upper


def test_log_likelihood_accessors_agree(small):
    _, model = _logistic(small)
    result = model.fit()
    assert model.log_likelihood == pytest.approx(result.log_likelihood)
    assert model.log_prior == pytest.approx(result.log_prior)
    np.testing.assert_allclose(model.coefficients, result.coefficients)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def test_silent_by_default(small):
    _, model = _logistic(small)
    model.fit()
    assert model.take_log() == []


def test_noisy_mode_emits_progress(small):
    data = CyclopsData.from_arrays(
        small.X, small.y, "lr", add_intercept=True, silent=False
    )
    model = CyclopsModel(data, control=Control(noise="noisy"))
    model.fit()
    messages = model.take_log()
    assert messages, "expected progress output at noise='noisy'"
    assert model.take_log() == [], "take_log() must drain the buffer"


# ---------------------------------------------------------------------------
# Errors surface as Python exceptions, not crashes
# ---------------------------------------------------------------------------


def test_cyclops_error_is_a_runtime_error():
    assert issubclass(CyclopsError, RuntimeError)


def test_unknown_covariate_lookup_raises(small):
    _, model = _logistic(small)
    model.fit()
    with pytest.raises(CyclopsError, match="not found"):
        model.hessian_diagonal([999999])


def test_repr(small):
    _, model = _logistic(small)
    assert "CyclopsModel(model_type='lr'" in repr(model)


# ---------------------------------------------------------------------------
# Regressions from the code review
# ---------------------------------------------------------------------------


def test_poor_blr_retry_does_not_rewrite_the_caller_options(small):
    """The Lange retry must be scoped to the fit() that needed it.

    R recurses with a modified *local* control, so the caller's configuration
    survives. Leaving the model on Lange made a second fit() reach a different
    coefficient than a fresh model with identical stated options.
    """
    # A Jeffreys prior on a treatment-separated Cox arm trips POOR_BLR_STEP under
    # the gradient criterion (the R suite's test-finiteMLE.R case).
    rng = np.random.default_rng(123)
    n = 1000
    censor = rng.exponential(100.0, n)
    exposed = rng.random(n) < 0.5
    event_time = np.full(n, np.inf)
    event_time[~exposed] = rng.exponential(100.0, int((~exposed).sum()))
    time = np.minimum(censor, event_time)
    outcome = (event_time < censor).astype(float)
    X = exposed.astype(float).reshape(-1, 1)

    def build():
        data = CyclopsData.from_arrays(X, outcome, "cox", time=time)
        return CyclopsModel(
            data,
            prior=Prior(kind="jeffreys"),
            control=Control(convergence="gradient", max_iterations=100),
        )

    model = build()
    first = model.fit()
    fresh = build().fit()

    # The retry ran, so the flag is no longer POOR_BLR_STEP...
    assert first.return_flag == "SUCCESS"
    # ...and a pristine model with the same options agrees.
    np.testing.assert_allclose(
        first.coefficients, fresh.coefficients, rtol=1e-10, atol=1e-12
    )
    assert first.iterations == fresh.iterations
    # The caller's criterion is still in force for anything that follows.
    assert model.control.convergence == "gradient"


def test_per_covariate_priors_still_honour_exclusions(small):
    """`exclude` and the automatic intercept exclusion apply to both prior forms."""
    data = CyclopsData.from_arrays(
        small.X, small.y, "lr", add_intercept=True
    )
    model = CyclopsModel(data)
    n = data.n_covariates
    ids = data.covariate_ids

    model.set_prior(
        Prior(
            kind="laplace",
            kinds=["laplace"] * n,
            variances=[1e-4] * n,
            exclude=[int(ids[2])],
        )
    )
    regularized = model.is_regularized()
    assert not regularized[0], "intercept must stay unpenalized by default"
    assert not regularized[2], "explicitly excluded covariate must be unpenalized"
    assert regularized[1] and regularized[3], "the rest must be penalized"


def test_per_covariate_priors_can_force_the_intercept(small):
    data = CyclopsData.from_arrays(small.X, small.y, "lr", add_intercept=True)
    model = CyclopsModel(data)
    n = data.n_covariates
    model.set_prior(
        Prior(
            kind="laplace",
            kinds=["laplace"] * n,
            variances=[1e-4] * n,
            force_intercept=True,
        )
    )
    assert all(model.is_regularized())


def test_intercept_after_offset_is_rejected(small):
    """The offset must stay at column 0; inserting ahead of it corrupts indexing."""
    reserved = -(2**63)

    def build(intercept_first: bool):
        data = CyclopsData.create("pr")
        data.set_outcome(small.counts)
        data.add_dense_covariate(reserved, small.offset)
        data.add_covariates(small.X, covariate_ids=np.arange(1, small.n_features + 1))
        if intercept_first:
            data.add_intercept()
            data.set_offset(reserved)
        else:
            data.set_offset(reserved)
            data.add_intercept()
        return data

    good = build(intercept_first=True)
    assert good.covariate_ids[0] == -1        # offset
    assert good.intercept_label == INTERCEPT_ID

    with pytest.raises(CyclopsError, match="before promoting the offset"):
        build(intercept_first=False)


@pytest.mark.parametrize(
    "seed,expected",
    [(0, 0), (42, 42), (2**31 - 2, 2**31 - 2), (-1, -1), (-99, -99)],
)
def test_seed_passthrough_in_the_portable_range(small, seed, expected):
    from cyclops.model import _portable_seed

    assert _portable_seed(seed) == expected


def test_large_seed_is_folded_into_the_portable_range(small):
    """`long` is 32-bit on Windows, so a wide seed must be narrowed here.

    Otherwise the same random_state either overflows the binding or narrows
    differently per platform, and cross-validation picks different folds.
    """
    from cyclops.model import _portable_seed

    for seed in (2**40, -(2**40), 2**63 - 1):
        folded = _portable_seed(seed)
        assert 0 <= folded < 2**31 - 1, folded

    # And it must actually reach the optimizer without raising on any platform.
    data = CyclopsData.from_arrays(small.X, small.y, "lr", add_intercept=True)
    model = CyclopsModel(data, control=Control(seed=2**40))
    assert model.fit().return_flag == "SUCCESS"


def test_control_presets_match_r_create_control():
    """Settings left at None take the fitter's presets (FitterPresets, shared
    with R's createControl())."""
    from cyclops import _cyclops

    def get(r, *names):
        return tuple(r[name] for name in names)

    r = _cyclops.resolve_control("default", "lr", 10, False)
    assert get(r, "algorithm", "convergence", "tolerance", "max_iterations") == (
        "auto", "gap", 1e-6, 5000
    )
    assert get(r, "cv_convergence", "cv_tolerance", "fallback_convergence") == (
        "gap", 1e-5, "gradient"
    )
    r = _cyclops.resolve_control("super", "lr", 5000, False, algorithm="ccd")
    assert get(r, "convergence", "cv_convergence", "cv_tolerance") == (
        "kkt", "kkt", 3e-3
    )
    assert get(r, "active_set_every", "adaptive_intercept", "cv_search_direction") == (
        10, True, "down"
    )
    r = _cyclops.resolve_control("default", "pr", 10, False)
    assert get(r, "algorithm", "convergence") == ("ccd", "gradient")
    r = _cyclops.resolve_control(
        "default", "lr", 10, False, algorithm="ccd", active_set_every=10
    )
    assert "activeSetEvery needs" in r["error"]
    r = _cyclops.resolve_control(
        "super", "lr", 10, False, algorithm="ccd", tolerance=1e-3
    )
    assert r["warnings"] and "tolerance is ignored" in r["warnings"][0]


def test_control_reports_convergence():
    """A fit under the presets reports what it did, as R's fit$convergence."""
    import numpy as np

    from cyclops import CyclopsData, CyclopsModel, Prior

    rng = np.random.default_rng(3)
    X = rng.binomial(1, 0.3, size=(500, 8)).astype(float)
    eta = X[:, 0] - X[:, 1] - 0.5
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)), size=500).astype(float)
    data = CyclopsData.from_arrays(X, y, "lr", add_intercept=True)
    data.finalize() if hasattr(data, "finalize") and not data.is_finalized else None
    fit = CyclopsModel(data, prior=Prior("laplace", variance=0.5, exclude=[0])).fit()
    assert fit.converged
    assert fit.convergence["certificate"] == "dual"
    assert fit.convergence["gapEstimate"] <= fit.convergence["tauEff"]


def test_control_option_spellings_and_fitters():
    """Option names in any spelling (or native enums) resolve alike; the legacy
    fitter is R only."""
    import pytest

    from cyclops import Control, _cyclops

    for algorithm in ("auto", "AUTO", " Auto ", _cyclops.AlgorithmKind.AUTO):
        options = Control(algorithm=algorithm)._to_options("lr", 10)
        assert options.algorithm == _cyclops.AlgorithmKind.AUTO
        assert options.convergence == _cyclops.ConvergenceKind.GAP
        assert options.fallback_convergence == _cyclops.ConvergenceKind.GRADIENT
    options = Control(convergence="KKT")._to_options("lr", 10)
    assert options.convergence == _cyclops.ConvergenceKind.KKT
    with pytest.raises(ValueError, match="R only"):
        Control(fitter="legacy")._to_options("lr", 10)


def test_merge_duplicates_default_follows_the_prior(small):
    """Logistic "auto" with a Laplace prior keeps the Newton-first path and merges
    duplicate columns by default, as in R; without an L1 prior it runs coordinate
    descent first and does not."""
    control = Control()
    assert control._to_options("lr", 100, l1_prior=True).merge_duplicates
    assert not control._to_options("lr", 100, l1_prior=False).merge_duplicates
    assert Control(algorithm="newton")._to_options("lr", 100).merge_duplicates

    X = np.column_stack([small.X, small.X[:, 0]])  # an exact duplicate column
    data = CyclopsData.from_arrays(X, small.y, "lr", add_intercept=True)
    laplace = Prior("laplace", 0.1)

    def coefficients(prior, **kwargs):
        model = CyclopsModel(data, prior=prior, control=Control(**kwargs))
        model.fit()
        return model.coefficients

    merged = coefficients(laplace, merge_duplicates=True)
    np.testing.assert_array_equal(coefficients(laplace), merged)
    # the default is resolved again when the prior changes
    model = CyclopsModel(data, prior=Prior("normal", 0.1))
    model.set_prior(laplace)
    model.fit()
    np.testing.assert_array_equal(model.coefficients, merged)


def test_wide_cox_threaded_fit_cv_and_profile_are_exact():
    """Wide Cox (p >= 32, dense-at-end) single fit, CV with threads > folds, and
    post-profile refit must be bitwise thread-invariant."""
    rng = np.random.default_rng(77)
    n, p = 2000, 80
    X = rng.binomial(1, 0.15, size=(n, p)).astype(float)
    X[:, 70:] = rng.normal(size=(n, 10))
    eta = (
        X[:, :5] @ np.array([0.4, -0.35, 0.3, -0.25, 0.2])
        + X[:, 70:72] @ np.array([0.3, -0.25])
    )
    time = np.ceil(rng.exponential(1.0 / (0.05 * np.exp(eta))))
    y = rng.binomial(1, 0.65, size=n).astype(float)

    data1 = CyclopsData.from_arrays(X, y, "cox", time=time)
    data4 = CyclopsData.from_arrays(X, y, "cox", time=time)

    for prior in (Prior("laplace", variance=0.05), Prior("normal", variance=0.2)):
        m1 = CyclopsModel(
            data1,
            prior=prior,
            control=Control(convergence="gap", tolerance=1e-6, threads=1),
        )
        m4 = CyclopsModel(
            data4,
            prior=prior,
            control=Control(convergence="gap", tolerance=1e-6, threads=4),
        )
        r1, r4 = m1.fit(), m4.fit()
        assert r1.converged and r4.converged
        np.testing.assert_array_equal(r4.coefficients, r1.coefficients)
        assert r4.log_likelihood == r1.log_likelihood

    # CV with threads > folds (6 threads / 3 folds exercises setSecondOrderThreads(2))
    cv_prior = Prior("laplace", variance="cv")
    cv1 = CyclopsModel(
        data1,
        prior=cv_prior,
        control=Control(
            convergence="gap",
            tolerance=1e-6,
            fold=3,
            seed=7,
            starting_variance=0.05,
            threads=1,
        ),
    ).fit()
    cv6 = CyclopsModel(
        data4,
        prior=cv_prior,
        control=Control(
            convergence="gap",
            tolerance=1e-6,
            fold=3,
            seed=7,
            starting_variance=0.05,
            threads=6,
        ),
    ).fit()
    assert cv6.variance == cv1.variance
    np.testing.assert_array_equal(cv6.coefficients, cv1.coefficients)

    # Profile / confidence interval lifecycle must restore thread state cleanly
    cid = int(data1.covariate_ids[0])
    prof_prior = Prior("normal", variance=0.5, exclude=[cid])
    m_prof1 = CyclopsModel(data1, prior=prof_prior, control=Control(threads=1))
    m_prof4 = CyclopsModel(data4, prior=prof_prior, control=Control(threads=4))
    m_prof1.fit()
    m_prof4.fit()
    ci1 = m_prof1.confidence_intervals([cid], threads=1)[0]
    ci4 = m_prof4.confidence_intervals([cid], threads=2)[0]
    assert ci4.lower == pytest.approx(ci1.lower, abs=1e-5)
    assert ci4.upper == pytest.approx(ci1.upper, abs=1e-5)
    r_after1 = m_prof1.fit()
    r_after4 = m_prof4.fit()
    np.testing.assert_array_equal(r_after4.coefficients, r_after1.coefficients)


def test_singular_laplace_logistic_across_panel_boundary():
    """Blocked solveSemidefinite (nb = 64) + kept rank-revealing FaceFactor across
    p = 72 with duplicates and linear sums matches CCD without eigendecompositions."""
    rng = np.random.default_rng(88)
    n, p_base = 2000, 68
    X_base = rng.binomial(1, 0.25, size=(n, p_base)).astype(float)
    X = np.column_stack([
        X_base,
        X_base[:, 0],
        X_base[:, 1],
        X_base[:, 2] + X_base[:, 3],
        X_base[:, 4] + X_base[:, 5],
    ])
    w = np.array([0.4, -0.35, 0.3, -0.25, 0.25, -0.2, 0.2, -0.15, 0.15, -0.1])
    eta = -0.8 + X_base[:, :10] @ w
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta)), size=n).astype(float)

    data = CyclopsData.from_arrays(X, y, "lr", add_intercept=True)
    prior = Prior("laplace", variance=2.0)
    newt = CyclopsModel(
        data,
        prior=prior,
        control=Control(
            algorithm="newton",
            convergence="gap",
            tolerance=1e-8,
            merge_duplicates=False,
        ),
    ).fit()
    ccd = CyclopsModel(
        data,
        prior=prior,
        control=Control(
            algorithm="ccd",
            convergence="kkt",
            tolerance=1e-8,
            max_iterations=50000,
            merge_duplicates=False,
        ),
    ).fit()
    assert newt.converged
    assert newt.convergence["rankDeficientFaceRounds"] > 0
    assert newt.convergence["eigenFaceRounds"] == 0
    obj_newt = -(newt.log_likelihood + newt.log_prior)
    obj_ccd = -(ccd.log_likelihood + ccd.log_prior)
    assert obj_newt - obj_ccd <= 1e-6 + 1e-9 * abs(obj_ccd)


def test_prox_newton_near_null_no_cycling():
    """Near-duplicate columns differing only on tail rows must not 2-cycle."""
    rng = np.random.default_rng(7)
    n = 1000
    x1 = rng.binomial(1, 0.25, size=n).astype(float)
    x1[:4] = [1.0, 1.0, 0.0, 0.0]
    x2 = x1.copy()
    x2[:4] = [0.0, 0.0, 1.0, 1.0]
    x3 = rng.binomial(1, 0.3, size=n).astype(float)
    eta = -0.2 + 3.0 * x1 - 1.0 * x3
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta)), size=n).astype(float)
    y[:4] = 0.0
    offset = np.zeros(n)
    offset[:4] = -21.0
    X = np.column_stack([x1, x2, x3])

    data = CyclopsData.from_arrays(
        X, y, "lr", offset=offset, offset_already_log=True, add_intercept=True
    )
    prior = Prior("laplace", variance=5.0, exclude=[0])
    newt = CyclopsModel(
        data,
        prior=prior,
        control=Control(
            algorithm="newton",
            convergence="gap",
            tolerance=1e-8,
            max_iterations=30,
            merge_duplicates=False,
        ),
    ).fit()
    ccd = CyclopsModel(
        data,
        prior=prior,
        control=Control(
            algorithm="ccd",
            convergence="kkt",
            tolerance=1e-8,
            max_iterations=50000,
            merge_duplicates=False,
        ),
    ).fit()
    assert newt.converged
    assert newt.convergence["rankDeficientFaceRounds"] > 0
    assert newt.convergence["faceRounds"] < 50
    assert newt.convergence["fallbacks"] == 0
    obj_newt = -(newt.log_likelihood + newt.log_prior)
    obj_ccd = -(ccd.log_likelihood + ccd.log_prior)
    assert obj_newt - obj_ccd <= 1e-6 + 1e-9 * abs(obj_ccd)


# ---------------------------------------------------------------------------
# Lower bounds (createPrior(lowerBound=))
# ---------------------------------------------------------------------------


def _bounded_logistic(seed=2, n=500, p=12):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.array([1.0, -1.0, 0.8, -0.5, 0.5, -1.5] + [0.0] * (p - 6))
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.2 + X @ beta)))).astype(float)
    data = CyclopsData.from_arrays(X, y, "lr", add_intercept=True)
    return X, y, data


def _bounded_fit(data, variance, lower_bound, **control):
    model = CyclopsModel(data)
    model.set_prior(Prior("laplace", variance, lower_bound=lower_bound))
    control.setdefault("convergence", "gap")
    return model.fit(Control(tolerance=1e-10, **control))


def test_lower_bound_zero_keeps_coefficients_non_negative():
    X, y, data = _bounded_logistic()
    n = X.shape[0]
    variance = 2.0 / (n * 0.005) ** 2
    free = _bounded_fit(data, variance, None)
    assert (free.coefficients[1:] < 0).sum() >= 3

    result = _bounded_fit(data, variance, 0.0)
    assert result.return_flag == "SUCCESS"
    beta = result.coefficients
    assert np.all(beta[1:] >= 0.0)
    assert np.all(beta[1:][free.coefficients[1:] < 0] == 0.0)
    # one-sided optimality: at 0 the gradient of -log likelihood is at least -lambda
    lam = np.sqrt(2.0 / variance)
    eta = beta[0] + X @ beta[1:]
    g = X.T @ (1.0 / (1.0 + np.exp(-eta)) - y)
    at_zero = beta[1:] == 0.0
    assert np.all(g[at_zero] >= -lam * (1 + 1e-6))
    assert np.allclose(g[~at_zero], -lam, rtol=1e-5)

    # one value bounds all but the intercept: the same as the per-coefficient form
    per_coefficient = _bounded_fit(data, variance, [-np.inf] + [0.0] * X.shape[1])
    np.testing.assert_allclose(per_coefficient.coefficients, beta, atol=1e-9)
    # the same answer by plain coordinate descent
    ccd = _bounded_fit(data, variance, 0.0, algorithm="ccd", convergence="kkt")
    np.testing.assert_allclose(ccd.coefficients, beta, atol=1e-7)


def test_lower_bounds_are_validated():
    _, _, data = _bounded_logistic()
    for bad in (0.5, False, [False], "0", -1 + 1j, [], [[0.0]], float("nan")):
        with pytest.raises(ValueError, match="0 or negative"):
            CyclopsModel(data).set_prior(Prior("laplace", 1.0, lower_bound=bad))
    with pytest.raises(CyclopsError, match="one per estimated coefficient"):
        CyclopsModel(data).set_prior(Prior("laplace", 1.0, lower_bound=[0.0, 0.0]))
    with pytest.raises(CyclopsError, match="Newton steps are not available"):
        _bounded_fit(data, 1.0, 0.0, algorithm="newton")
    with pytest.raises(CyclopsError, match="kkt swindle"):
        _bounded_fit(data, 1.0, 0.0, use_kkt_swindle=True)
    with pytest.raises(CyclopsError, match="needs coordinate descent"):
        _bounded_fit(data, 1.0, 0.0, algorithm="mm", convergence="gap")
    with pytest.raises(CyclopsError, match="normal, Laplace, elastic net or no prior"):
        CyclopsModel(
            data, prior=Prior("barupdate", 1.0, lower_bound=0.0)
        ).fit(Control(convergence="gradient"))


def test_lower_bounds_atomic_set_prior_reuse_offset_and_profile():
    X, _, data = _bounded_logistic(seed=9, n=400, p=6)
    variance = 2.0 / (X.shape[0] * 0.005) ** 2
    prior_bounded = Prior("laplace", variance, lower_bound=0.0)
    model = CyclopsModel(data, prior=prior_bounded)
    res_bounded = model.fit(Control(convergence="gap", tolerance=1e-10))
    assert np.all(res_bounded.coefficients[1:] >= 0.0)

    # Rejected set_prior must not mutate model.prior or underlying ccd state
    with pytest.raises(CyclopsError, match="one per estimated coefficient"):
        model.set_prior(Prior("normal", 0.5, lower_bound=[0.0, 0.0]))
    assert model.prior == prior_bounded
    res_still_bounded = model.fit(Control(convergence="gap", tolerance=1e-10))
    np.testing.assert_allclose(
        res_still_bounded.coefficients, res_bounded.coefficients, atol=1e-9
    )

    # Clearing bounds with lower_bound=None or -inf restores unconstrained fits
    model.set_prior(Prior("laplace", variance, lower_bound=None))
    res_free = model.fit(Control(convergence="gap", tolerance=1e-10))
    assert (res_free.coefficients[1:] < 0.0).any()
    model.set_prior(Prior("laplace", variance, lower_bound=-np.inf))
    res_neg_inf = model.fit(Control(convergence="gap", tolerance=1e-10))
    np.testing.assert_allclose(
        res_neg_inf.coefficients, res_free.coefficients, atol=1e-9
    )

    # Offset Poisson model with all negative covariate effects (default control)
    rng = np.random.default_rng(17)
    n = 300
    Xp = rng.normal(size=(n, 3))
    exposure = rng.uniform(0.5, 2.0, size=n)
    yp = rng.poisson(exposure * np.exp(0.1 - Xp @ np.array([0.8, 0.6, 0.5]))).astype(
        float
    )
    pr_data = CyclopsData.from_arrays(
        Xp, yp, "pr", add_intercept=True, offset=exposure
    )
    pr_res = CyclopsModel(
        pr_data, prior=Prior("none", lower_bound=0.0)
    ).fit()
    assert pr_res.return_flag == "SUCCESS"
    assert np.all(pr_res.coefficients[1:] == 0.0)
    assert pr_res.coefficients[0] == pytest.approx(
        np.log(yp.sum() / exposure.sum()), abs=1e-6
    )

    # Profile likelihood & confidence intervals probing below lower_bound=0
    rng2 = np.random.default_rng(31)
    n2 = 300
    X2 = rng2.normal(size=(n2, 2))
    y2 = rng2.binomial(
        1, 1.0 / (1.0 + np.exp(-(-0.2 + 0.05 * X2[:, 0] - 0.6 * X2[:, 1])))
    ).astype(float)
    d2 = CyclopsData.from_arrays(X2, y2, "lr", add_intercept=True)
    m2 = CyclopsModel(
        d2,
        prior=Prior("none", lower_bound=0.0),
        control=Control(convergence="gap", tolerance=1e-10),
    )
    r2 = m2.fit()
    assert r2.converged and r2.coefficients[2] == 0.0
    cid = int(d2.covariate_ids[1])
    grid = np.array([-0.8, -0.4, 0.0, 0.4])
    prof = m2.profile_likelihood(cid, grid)
    assert prof.values[2] - prof.values[0] > 1.0  # concave left tail, not clamped at 0
    ci = m2.confidence_intervals([cid])[0]
    assert np.isfinite(ci.lower) and ci.lower < 0.0
    assert np.isfinite(ci.upper) and ci.upper > r2.coefficients[1]
    at_lower = m2.profile_likelihood(cid, np.array([ci.lower])).values[0]
    assert r2.log_likelihood - at_lower == pytest.approx(1.92072941, abs=1e-4)


def test_lower_bound_default_control_certifies_large_laplace():
    rng = np.random.default_rng(1)
    n, p = 3500, 60
    X = rng.binomial(1, 0.3, size=(n, p)).astype(float)
    beta_true = np.array([-1.0, 0.8, -0.7, 0.6, -0.5, 0.5] + [0.0] * (p - 6))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-1.0 + X @ beta_true)))).astype(float)
    data = CyclopsData.from_arrays(X, y, "lr", add_intercept=True)

    # Default Control() (algorithm="auto" -> "gap"): bounded Laplace certifies via dual
    res = CyclopsModel(data, prior=Prior("laplace", 0.5, lower_bound=0.0)).fit(
        Control()
    )
    assert res.return_flag == "SUCCESS"
    assert res.convergence["algorithm"] == "ccd"
    assert res.convergence["certificate"] == "dual"
    assert res.convergence["certified"] == 1.0
    assert 0.0 <= res.convergence["gapEstimate"] <= res.convergence["tauEff"]
    assert np.all(res.coefficients[1:] >= 0.0)

    # Inactive bound also certifies and matches unconstrained default fit
    free = CyclopsModel(data, prior=Prior("laplace", 0.5)).fit(Control())
    inactive = CyclopsModel(
        data,
        prior=Prior("laplace", 0.5, lower_bound=[-np.inf, -10.0] + [-np.inf] * (p - 1)),
    ).fit(Control())
    assert inactive.convergence["certificate"] == "dual"
    assert inactive.convergence["certified"] == 1.0
    np.testing.assert_allclose(inactive.coefficients, free.coefficients, atol=1e-4)

    # Bounded normal with force_intercept certifies via R under default Control()
    res_r = CyclopsModel(
        data, prior=Prior("normal", 1.0, force_intercept=True, lower_bound=0.0)
    ).fit(Control())
    assert res_r.return_flag == "SUCCESS"
    assert res_r.convergence["certificate"] == "R"
    assert res_r.convergence["certified"] == 1.0
    assert 0.0 <= res_r.convergence["gapEstimate"] <= res_r.convergence["tauEff"]
    assert np.all(res_r.coefficients[1:] >= 0.0)


def test_cv_asymmetric_upstep_presets_and_validation():
    """Non-legacy fitters resolve cv_up_step = sqrt(10); legacy stays 10."""
    import math
    import re

    r_def = _cyclops.resolve_control("default", "lr", 10, False)
    r_sup = _cyclops.resolve_control("super", "lr", 10, False)
    r_leg = _cyclops.resolve_control("legacy", "lr", 10, False)
    assert r_def["cv_up_step"] == pytest.approx(math.sqrt(10.0))
    assert r_sup["cv_up_step"] == pytest.approx(math.sqrt(10.0))
    assert r_leg["cv_up_step"] == pytest.approx(10.0)

    # Verify Control._to_options() sets cv_up_step = sqrt(10) and C++ rejects bad values
    rng = np.random.default_rng(7)
    X = rng.binomial(1, 0.3, size=(400, 12)).astype(float)
    prob = 1.0 / (1.0 + np.exp(-(-0.5 + X[:, 0] - X[:, 1])))
    y = rng.binomial(1, prob, size=400).astype(float)
    data = CyclopsData.from_arrays(X, y, "lr", add_intercept=True)
    prior = Prior("laplace", variance="cv", exclude=[0])
    ctrl_probe = Control(cv_search="auto", fold=3, seed=5, starting_variance=0.01)
    opts_probe = ctrl_probe._to_options("lr", 12, l1_prior=True)
    assert opts_probe.cv_up_step == pytest.approx(math.sqrt(10.0))
    for bad in (0.0, 1.0, -2.0, float("nan"), float("inf")):
        model = CyclopsModel(data, prior=prior, control=ctrl_probe)
        opts = model.control._to_options("lr", 12, l1_prior=True)
        opts.cv_up_step = bad
        with pytest.raises(_cyclops.CyclopsError, match="cv_up_step"):
            model._handle.set_options(opts)

    def _completed_vars(log_chunks: list[str]) -> list[float]:
        text = "\n".join(log_chunks)
        return [float(m) for m in re.findall(r"Completed at ([0-9.eE+-]+)", text)]

    # Multi-decade upward climb uses sqrt(10) end-to-end and is thread-invariant
    m1 = CyclopsModel(
        data,
        prior=prior,
        control=Control(
            cv_search="auto",
            fold=3,
            seed=5,
            starting_variance=0.001,
            threads=1,
            noise="quiet",
        ),
    )
    f1 = m1.fit()
    vars_def = _completed_vars(m1.take_log())
    assert len(vars_def) >= 2
    assert vars_def[0] == pytest.approx(0.001)
    assert vars_def[1] == pytest.approx(0.001 * math.sqrt(10.0), rel=1e-4)

    f3 = CyclopsModel(
        data,
        prior=prior,
        control=Control(
            cv_search="auto", fold=3, seed=5, starting_variance=0.001, threads=3
        ),
    ).fit()
    assert f1.converged and f3.converged
    assert f1.variance == f3.variance
    assert np.array_equal(f1.coefficients, f3.coefficients)

    # Forcing cv_up_step = 10.0 via C++ options restores a 10x first upward step
    m10 = CyclopsModel(
        data,
        prior=prior,
        control=Control(
            cv_search="auto",
            fold=3,
            seed=5,
            starting_variance=0.001,
            threads=1,
            noise="quiet",
        ),
    )
    opts10 = m10.control._to_options("lr", 12, l1_prior=True)
    opts10.cv_up_step = 10.0
    m10._handle.set_options(opts10)
    r10 = m10.fit()
    vars_10 = _completed_vars(m10.take_log())
    assert r10.converged
    assert len(vars_10) >= 2
    assert vars_10[0] == pytest.approx(0.001)
    assert vars_10[1] == pytest.approx(0.01, rel=1e-4)
