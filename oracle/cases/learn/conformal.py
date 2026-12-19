"""Conformal prediction against MAPIE: split conformal regression (absolute and gamma scores), conformalized quantile
regression (symmetric and not), CV+ and the jackknife+ (and jackknife-minmax), Mondrian (per-group) intervals, split
conformal classification with LAC, APS and RAPS scores (randomised with the same uniforms; RAPS tuned on the same rows),
adaptive conformal inference (MAPIE's TimeSeriesRegressor, its scores a rolling window); and weighted split conformal
under covariate shift against numpy's weighted quantile (MAPIE has none)."""

import warnings
from typing import Any

import mapie
import numpy as np
from mapie.classification import SplitConformalClassifier
from mapie.conformity_scores import AbsoluteConformityScore, RAPSConformityScore
from mapie.regression import (
    ConformalizedQuantileRegressor,
    CrossConformalRegressor,
    SplitConformalRegressor,
    TimeSeriesRegressor,
)
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB

REFERENCE: dict[str, str] = {"mapie": mapie.__version__, "numpy": np.__version__}


def bounds(intervals: Any) -> tuple[FloatArray, FloatArray]:  # noqa: ANN401  (MAPIE returns untyped tuples)
    """The lower and upper bounds of MAPIE's (n, 2, 1) interval array."""
    arr = np.asarray(intervals)
    return arr[:, 0, 0], arr[:, 1, 0]


def cases() -> list[Case]:
    g = rng(4342)
    n = 80
    x = g.normal(size=(n, 2))
    y = x @ np.array([1.5, -1.0]) + (0.5 + 0.5 * np.abs(x[:, 0])) * g.normal(size=n)
    xt = g.normal(size=(6, 2))
    tr, cal = np.arange(40), np.arange(40, n)
    out: list[Case] = []
    lr = LinearRegression().fit(x[tr], y[tr])
    for level in [0.8, 0.9]:
        scr = SplitConformalRegressor(lr, confidence_level=level, prefit=True).conformalize(x[cal], y[cal])
        lo, hi = bounds(scr.predict_interval(xt)[1])
        out.append(
            case(
                f"split/absolute/{level}",
                "splitAbsolute",
                [x[tr], y[tr], x[cal], y[cal], xt],
                {"lower": lo, "upper": hi},
                alpha=1 - level,
                rtol=1e-10,
                atol=1e-10,
            )
        )
    ypos = np.exp(0.3 * y)
    lrp = LinearRegression().fit(x[tr], ypos[tr])
    scr = SplitConformalRegressor(lrp, confidence_level=0.9, conformity_score="gamma", prefit=True)
    scr.conformalize(x[cal], ypos[cal])
    xt_pos = xt * 0.2
    lo, hi = bounds(scr.predict_interval(xt_pos)[1])
    out.append(
        case(
            "split/gamma",
            "splitGamma",
            [x[tr], ypos[tr], x[cal], ypos[cal], xt_pos],
            {"lower": lo, "upper": hi},
            alpha=0.1,
            rtol=1e-10,
            atol=1e-10,
        )
    )
    # MAPIE types estimator as one regressor; a prefit [lower, upper, median] list is what it expects here.
    models: Any = [LinearRegression().fit(x[tr], y[tr] - 1.0), LinearRegression().fit(x[tr], y[tr] + 1.0), lr]
    for symmetric in [True, False]:
        cqr = ConformalizedQuantileRegressor(models, confidence_level=0.9, prefit=True).conformalize(x[cal], y[cal])
        lo, hi = bounds(cqr.predict_interval(xt, symmetric_correction=symmetric)[1])
        out.append(
            case(
                f"cqr/{symmetric}",
                "cqr",
                [x[tr], y[tr], x[cal], y[cal], xt],
                {"lower": lo, "upper": hi},
                alpha=0.1,
                symmetric=symmetric,
                rtol=1e-10,
                atol=1e-10,
            )
        )
    cv_settings: list[tuple[str, Any, str]] = [
        ("cv-plus", KFold(5), "plus"),
        ("jackknife-plus", LeaveOneOut(), "plus"),
        ("jackknife-minmax", LeaveOneOut(), "minmax"),
    ]
    for label, cv, method in cv_settings:
        ccr = CrossConformalRegressor(LinearRegression(), confidence_level=0.9, method=method, cv=cv)
        ccr.fit_conformalize(x[:30], y[:30])
        lo, hi = bounds(ccr.predict_interval(xt)[1])
        out.append(
            case(
                f"cross/{label}",
                "cross",
                [x[:30], y[:30], xt],
                {"lower": lo, "upper": hi},
                alpha=0.1,
                method=method,
                loo=label != "cv-plus",
                rtol=1e-10,
                atol=1e-10,
            )
        )
    groups = (x[:, 0] > 0).astype(np.float64)
    lo_all = np.zeros(len(xt))
    hi_all = np.zeros(len(xt))
    gt = (xt[:, 0] > 0).astype(np.float64)
    for grp in [0.0, 1.0]:
        sel = cal[groups[cal] == grp]
        scr = SplitConformalRegressor(lr, confidence_level=0.8, prefit=True).conformalize(x[sel], y[sel])
        lo, hi = bounds(scr.predict_interval(xt)[1])
        lo_all[gt == grp] = lo[gt == grp]
        hi_all[gt == grp] = hi[gt == grp]
    out.append(
        case(
            "mondrian",
            "mondrian",
            [x[tr], y[tr], x[cal], y[cal], xt, groups[cal], gt],
            {"lower": lo_all, "upper": hi_all},
            alpha=0.2,
            rtol=1e-10,
            atol=1e-10,
        )
    )
    yc = np.digitize(x[:, 0] - 0.5 * x[:, 1] + 0.8 * g.normal(size=n), [-0.6, 0.6]).astype(np.float64)
    nb = GaussianNB().fit(x[tr], yc[tr])
    scc = SplitConformalClassifier(nb, confidence_level=0.8, conformity_score="lac", prefit=True)
    scc.conformalize(x[cal], yc[cal])
    sets = np.asarray(scc.predict_set(xt)[1])[:, :, 0].astype(np.float64)
    out.append(
        case(
            "classifier/lac", "classifier", [x[tr], yc[tr], x[cal], yc[cal], xt], {"sets": sets}, alpha=0.2, score="lac"
        )
    )
    seed = 7
    scc = SplitConformalClassifier(nb, confidence_level=0.8, conformity_score="aps", prefit=True, random_state=seed)
    scc.conformalize(x[cal], yc[cal])
    sets = np.asarray(scc.predict_set(xt, conformity_score_params={"include_last_label": True})[1])[:, :, 0]
    u = np.random.RandomState(seed).uniform(size=len(cal))
    out.append(
        case(
            "classifier/aps",
            "classifier",
            [x[tr], yc[tr], x[cal], yc[cal], xt, u],
            {"sets": sets.astype(np.float64)},
            alpha=0.2,
            score="aps",
        )
    )
    out.append(raps_case())
    out.append(aci_case())
    out.append(weighted_case())
    return out


def raps_case() -> Case:
    """RAPS through MAPIE: it tunes kReg and lambda on a stratified share of the calibration rows (which the engine is
    given) and calibrates randomised scores on the rest with the uniforms of its seed. kReg is compared; lambda is
    passed on, not compared: MAPIE's search builds its trial sets with k_star set to lambda (`_add_regularization`
    outside the prediction phase reads `k_star = cast(int, lambda_)`), so it can pick another penalty than the paper's
    search, which the engine follows."""
    g = rng(4343)
    n = 400
    x = g.normal(size=(n, 2))
    yc = np.digitize(x[:, 0] - 0.5 * x[:, 1] + 0.8 * g.normal(size=n), [-0.6, 0.6]).astype(np.float64)
    xt = g.normal(size=(8, 2))
    tr, cal = np.arange(100), np.arange(100, n)
    nb = GaussianNB().fit(x[tr], yc[tr])
    seed = 7
    scc = SplitConformalClassifier(
        nb, confidence_level=0.8, conformity_score=RAPSConformityScore(), prefit=True, random_state=seed
    )
    scc.conformalize(x[cal], yc[cal])
    sets = np.asarray(scc.predict_set(xt, conformity_score_params={"include_last_label": True})[1])[:, :, 0]
    # The rows MAPIE tuned on and what it chose are kept only on its private classifier.
    inner: Any = getattr(scc, "_mapie_classifier")  # noqa: B009
    score: Any = inner.conformity_score_function_
    tuned = np.array([int(np.flatnonzero((x[cal] == r).all(axis=1))[0]) for r in score.X_raps])
    # MAPIE's split (its default share, 0.1), whose shuffled order of the rest is the order of its uniforms.
    split = StratifiedShuffleSplit(n_splits=1, test_size=None, random_state=seed)
    rest, held = next(split.split(x[cal], yc[cal].astype(int)))
    if not np.array_equal(held, tuned):
        raise ValueError("the RAPS split differs from MAPIE's")
    by_row = np.zeros(len(cal))
    by_row[rest] = np.random.RandomState(seed).uniform(size=len(rest))
    u = by_row[np.sort(rest)]
    return case(
        "classifier/raps",
        "raps",
        [x[tr], yc[tr], x[cal], yc[cal], xt, tuned.astype(np.float64), u],
        {"sets": sets.astype(np.float64), "kReg": np.array([float(score.k_star[0])])},
        alpha=0.2,
        penalty=float(score.lambda_star),
    )


def aci_case() -> Case:
    """Adaptive conformal inference through MAPIE's TimeSeriesRegressor (prefit, absolute scores): at each time the
    interval from the current level, then the level updated and the newest score rolled into a window of the
    calibration's size."""
    g = rng(4344)
    n_tr, n_cal, n_te = 60, 60, 40
    t = np.arange(n_tr + n_cal + n_te, dtype=np.float64)
    x = np.column_stack([np.sin(t / 5), np.cos(t / 7)])
    # Noise that grows slowly, so the level moves both ways and stays where a window of 60 scores can reach it.
    y = 2 * x[:, 0] - x[:, 1] + (0.3 + 0.005 * t) * g.normal(size=len(t))
    tr, cal, te = np.arange(n_tr), np.arange(n_tr, n_tr + n_cal), np.arange(n_tr + n_cal, len(t))
    lr = LinearRegression().fit(x[tr], y[tr])
    # Absolute residuals (Gibbs and Candes's score); MAPIE's default for time series is the signed residual.
    ts = TimeSeriesRegressor(lr, method="aci", cv="prefit", conformity_score=AbsoluteConformityScore(sym=True))
    ts.fit(x[cal], y[cal])
    alpha, gamma = 0.1, 0.02
    lows: list[float] = []
    ups: list[float] = []
    for i in te:
        xi, yi = x[i : i + 1], y[i : i + 1]
        b = np.asarray(ts.predict(xi, confidence_level=1 - alpha, allow_infinite_bounds=True)[1])
        lows.append(float(b[0, 0, 0]))
        ups.append(float(b[0, 1, 0]))
        ts.adapt_conformal_inference(xi, yi, gamma=gamma, confidence_level=1 - alpha)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ts.update(xi, yi)
    yhat = lr.predict(x)
    return case(
        "aci",
        "aci",
        [yhat[te], y[te], np.abs(y[cal] - yhat[cal])],
        {"lower": np.array(lows), "upper": np.array(ups)},
        alpha=alpha,
        gamma=gamma,
        window=n_cal,
        rtol=1e-10,
        atol=1e-10,
    )


def weighted_case() -> Case:
    """Weighted split conformal (Tibshirani et al. 2019) with the density ratio exp(x0 / 2): the half-width at a test
    point is numpy's weighted quantile (inverted CDF) of the calibration residuals and +inf, weighted by the ratio at
    the calibration points and at the test point."""
    g = rng(4345)
    n = 120
    x = g.normal(size=(n, 2))
    y = x @ np.array([1.0, -0.5]) + (0.4 + 0.3 * np.abs(x[:, 0])) * g.normal(size=n)
    xt = g.normal(loc=0.8, size=(6, 2))
    tr, cal = np.arange(60), np.arange(60, n)
    lr = LinearRegression().fit(x[tr], y[tr])
    scores = np.abs(y[cal] - lr.predict(x[cal]))
    w_cal = np.exp(0.5 * x[cal, 0])
    half = np.array(
        [
            np.quantile(
                np.append(scores, np.inf),
                0.9,
                weights=np.append(w_cal, np.exp(0.5 * row[0])),
                method="inverted_cdf",
            )
            for row in xt
        ]
    )
    pred = lr.predict(xt)
    return case(
        "weighted",
        "weighted",
        [x[tr], y[tr], x[cal], y[cal], xt],
        {"lower": pred - half, "upper": pred + half},
        alpha=0.1,
        rtol=1e-10,
        atol=1e-10,
    )
