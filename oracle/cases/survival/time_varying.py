"""Survival data with late entry and covariates that change over time, as start-stop rows: the Cox partial likelihood
against statsmodels PHReg with entry times, Kaplan-Meier against SurvfuncRight with entry times, and the baseline
hazard, the martingale residuals, the concordance index, the splitting into rows and the truncated accelerated failure
time likelihood written from their definitions.

A row is at risk over ``(entry, time]``, as in R's ``Surv(start, stop, event)`` and lifelines. SurvfuncRight uses the
same intervals; PHReg also counts a row at the moment it enters, so it is given ``entry + 1e-6``, which is the same
thing for times on a grid of 0.1.
"""

import numpy as np
import scipy
import statsmodels
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from scipy import stats
from scipy.optimize import minimize
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.tools.numdiff import approx_fprime, approx_hess3

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "statsmodels": statsmodels.__version__}

F64 = NDArray[np.float64]
AFTER = 1e-6


def _subjects(seed: int, n: int, grid: float) -> tuple[F64, F64, F64, F64, F64]:
    """Subjects with a fixed covariate and a switch that turns on at a time of its own, some entering late."""
    rng = np.random.default_rng(seed)
    out: list[tuple[float, float, float, float, float]] = []
    while len(out) < n:
        z = float(rng.normal())
        switch = float(rng.exponential(3.0))
        entry = float(rng.uniform(0.0, 3.0)) if rng.random() < 0.5 else 0.0
        hazard = 0.15 * np.exp(0.5 * z)
        # The failure time of a hazard that is multiplied by exp(0.8) after the switch.
        need = float(rng.exponential(1.0))
        failure = (
            need / hazard if need < hazard * switch else switch + (need - hazard * switch) / (hazard * np.exp(0.8))
        )
        censor = entry + float(rng.exponential(9.0))
        time, event = min(failure, censor), float(failure <= censor)
        entry, time, switch = (float(np.round(v / grid) * grid) for v in (entry, time, switch))
        if time <= entry:
            continue
        out.append((entry, time, event, z, switch))
    entry_, time_, event_, z_, switch_ = (np.asarray(column, dtype=np.float64) for column in zip(*out, strict=True))
    return entry_, time_, event_, z_, switch_


def _rows(entry: F64, time: F64, event: F64, z: F64, switch: F64) -> tuple[F64, F64, F64, F64, F64]:
    """Split each subject at its switch: id, start, stop, event and the covariates [z, switched]."""
    rows: list[tuple[float, float, float, float, float, float]] = []
    for i in range(len(time)):
        cuts = [float(entry[i])]
        if entry[i] < switch[i] < time[i]:
            cuts.append(float(switch[i]))
        cuts.append(float(time[i]))
        for k in range(len(cuts) - 1):
            last = k == len(cuts) - 2
            on = float(switch[i] <= cuts[k])
            rows.append((float(i), cuts[k], cuts[k + 1], float(event[i]) if last else 0.0, float(z[i]), on))
    table = np.asarray(rows, dtype=np.float64)
    return table[:, 0], table[:, 1], table[:, 2], table[:, 3], table[:, 4:6]


def _baseline(entry: F64, time: F64, event: F64, eta: F64) -> tuple[F64, F64]:
    """Breslow's cumulative hazard at each event time, and the martingale residual of each row."""
    times = np.unique(time[event == 1])
    risk = np.exp(eta)
    increments = np.asarray(
        [np.sum((time == t) & (event == 1)) / np.sum(risk[(entry < t) & (t <= time)]) for t in times]
    )
    residual = np.asarray(
        [event[i] - risk[i] * np.sum(increments[(entry[i] < times) & (times <= time[i])]) for i in range(len(time))]
    )
    return np.cumsum(increments), residual


def _concordance(entry: F64, time: F64, event: F64, score: F64) -> list[float]:
    """Pairs of an event and a row that outlived it and was at risk when it happened."""
    concordant = discordant = tied = 0
    n = len(time)
    for i in range(n):
        if event[i] != 1:
            continue
        for j in range(n):
            if i == j or entry[j] >= time[i]:
                continue
            if time[i] < time[j] or (time[i] == time[j] and event[j] == 0):
                if score[i] > score[j]:
                    concordant += 1
                elif score[i] < score[j]:
                    discordant += 1
                else:
                    tied += 1
    comparable = concordant + discordant + tied
    return [(concordant + tied / 2) / comparable, concordant, discordant, tied, comparable]


def _aft(dist: str, x: F64, entry: F64, time: F64, event: F64) -> list[float]:
    """Maximum likelihood with each late row conditioned on surviving to its entry."""
    n, p = x.shape
    design = np.column_stack([np.ones(n), x])
    k = p + 1
    law = {"weibull": stats.gumbel_l, "lognormal": stats.norm, "loglogistic": stats.logistic}[dist]
    late = entry > 0

    def loglik(theta: F64) -> float:
        s = float(theta[k])
        location = design @ theta[:k]
        z = (np.log(time) - location) / np.exp(s)
        value = np.sum(event * (law.logpdf(z) - s - np.log(time)) + (1 - event) * law.logsf(z))
        start = (np.log(entry[late]) - location[late]) / np.exp(s)
        return float(value - np.sum(law.logsf(start)))

    def negative(theta: F64) -> float:
        return -loglik(theta)

    theta = np.zeros(k + 1)
    theta[:k] = np.linalg.lstsq(design, np.log(time), rcond=None)[0]
    theta[k] = np.log(np.std(np.log(time) - design @ theta[:k]))
    theta = minimize(negative, theta, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 20000}).x
    for _ in range(40):
        g = approx_fprime(theta, negative, centered=True)
        h = approx_hess3(theta, negative)
        step = np.linalg.solve(h, g)
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(approx_hess3(theta, negative))))
    return [*theta.tolist(), *se.tolist(), loglik(theta)]


def cases() -> list[Case]:
    out: list[Case] = []
    for name, seed, n, grid in [("plain", 31, 90, 0.001), ("ties", 32, 120, 0.5)]:
        entry, time, event, z, switch = _subjects(seed, n, grid)
        ident, start, stop, died, x = _rows(entry, time, event, z, switch)
        out.append(
            case(
                f"rows/{name}",
                "startStopRows",
                [time, event, entry, z, switch],
                np.concatenate([ident, start, stop, died, x.ravel()]),
                rtol=1e-12,
            )
        )
        for tie in ["breslow", "efron"]:
            fit = PHReg(stop, x, status=died, entry=start + AFTER, ties=tie).fit()
            out.append(
                case(
                    f"cox/{name}/{tie}",
                    "coxEntry",
                    [start, stop, died, x],
                    np.concatenate([fit.params, fit.bse, [fit.llf]]),
                    rtol=1e-6,
                    atol=1e-8,
                    ties=tie,
                )
            )
        strata = (ident % 2).astype(np.float64)
        stratified = PHReg(stop, x, status=died, entry=start + AFTER, strata=strata, ties="efron").fit()
        out.append(
            case(
                f"cox/{name}/strata",
                "coxEntryStrata",
                [start, stop, died, x, strata],
                np.concatenate([stratified.params, stratified.bse, [stratified.llf]]),
                rtol=1e-6,
                atol=1e-8,
            )
        )
        beta = np.asarray([0.5, 0.8])
        cumulative, residual = _baseline(start, stop, died, x @ beta)
        out.append(
            case(
                f"cox/{name}/baseline",
                "coxEntryBaseline",
                [start, stop, died, x, beta],
                np.concatenate([cumulative, residual]),
                rtol=1e-10,
                atol=1e-12,
            )
        )
        km = SurvfuncRight(time, event, entry=entry)
        # Where everyone at risk fails, S is 0; statsmodels then has no standard error and omai reports 0.
        error = np.nan_to_num(km.surv_prob_se, nan=0.0)
        out.append(
            case(
                f"km/{name}",
                "kmEntry",
                [entry, time, event],
                np.concatenate([km.surv_times, km.surv_prob, error, km.n_risk, km.n_events]),
                rtol=1e-10,
                atol=1e-12,
            )
        )
        score = x @ np.asarray([0.3, 0.7])
        out.append(
            case(
                f"concordance/{name}",
                "concordanceEntry",
                [start, stop, died, score],
                np.asarray(_concordance(start, stop, died, score)),
                rtol=1e-12,
            )
        )
    entry, time, event, z, _ = _subjects(33, 150, 0.001)
    covariate = z.reshape(-1, 1)
    for dist in ["weibull", "lognormal", "loglogistic"]:
        out.append(
            case(
                f"aft/{dist}",
                "aftEntry",
                [entry, time, event, covariate],
                np.asarray(_aft(dist, covariate, entry, time, event)),
                rtol=1e-5,
                atol=1e-6,
                distribution=dist,
            )
        )
    return out
