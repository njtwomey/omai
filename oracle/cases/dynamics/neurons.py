"""Spiking neuron models against scipy.integrate.solve_ivp (DOP853, rtol 1e-12) and closed forms.

Hodgkin-Huxley and FitzHugh-Nagumo spike times (upward crossings of 0 mV and of 1, located by integration events) and
traces; Izhikevich's neuron with its reset (the integration restarted at each event, a numpy restatement of the
model of the paper) for four firing patterns; and the leaky integrate-and-fire neuron, whose spike times follow from
the logarithm of its exponential approach to the threshold.
"""

from collections.abc import Callable

import numpy as np
import scipy
import scipy.integrate as si
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

type Field = Callable[[float, FloatArray], FloatArray]
type Event = Callable[[float, FloatArray], float]

RTOL = 1e-12
ATOL = 1e-12


def vtrap(x: float, scale: float) -> float:
    return scale if abs(x) < 1e-6 else x / (1.0 - np.exp(-x / scale))


def hh_rates(v: float) -> tuple[float, float, float, float, float, float]:
    return (
        0.1 * vtrap(v + 40.0, 10.0),
        4.0 * np.exp(-(v + 65.0) / 18.0),
        0.07 * np.exp(-(v + 65.0) / 20.0),
        1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0)),
        0.01 * vtrap(v + 55.0, 10.0),
        0.125 * np.exp(-(v + 65.0) / 80.0),
    )


def hh_rest() -> FloatArray:
    am, bm, ah, bh, an, bn = hh_rates(-65.0)
    return np.array([-65.0, am / (am + bm), ah / (ah + bh), an / (an + bn)])


def hh_field(current: float) -> Field:
    def f(_t: float, y: FloatArray) -> FloatArray:
        v, m, h, n = y
        am, bm, ah, bh, an, bn = hh_rates(float(v))
        dv = current - 120.0 * m**3 * h * (v - 50.0) - 36.0 * n**4 * (v + 77.0) - 0.3 * (v + 54.387)
        return np.array([dv, am * (1 - m) - bm * m, ah * (1 - h) - bh * h, an * (1 - n) - bn * n])

    return f


def fhn_field(current: float, a: float = 0.7, b: float = 0.8, tau: float = 12.5) -> Field:
    def f(_t: float, y: FloatArray) -> FloatArray:
        v, w = y
        return np.array([v - v**3 / 3 - w + current, (v + a - b * w) / tau])

    return f


def rising(level: float) -> Event:
    def crossing(_t: float, y: FloatArray) -> float:
        return float(y[0] - level)

    crossing.direction = 1.0  # type: ignore[attr-defined]
    return crossing


def smooth_run(f: Field, y0: FloatArray, level: float, t_end: float, grid: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The spike times (upward crossings of the level) and the states at the grid times."""
    sol = si.solve_ivp(f, (0.0, t_end), y0, method="DOP853", t_eval=grid, events=rising(level), rtol=RTOL, atol=ATOL)
    return np.asarray(sol.t_events[0], dtype=np.float64), np.asarray(sol.y.T, dtype=np.float64)


def izhikevich_field(a: float, b: float, current: float) -> Field:
    def f(_t: float, y: FloatArray) -> FloatArray:
        v, u = y
        return np.array([0.04 * v * v + 5 * v + 140 - u + current, a * (b * v - u)])

    return f


def izhikevich_run(
    a: float, b: float, c: float, d: float, current: float, t_end: float, grid: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Spike times and states at the grid times: integrate to 30 mV, reset, integrate on."""
    f = izhikevich_field(a, b, current)
    event = rising(30.0)
    event.terminal = True  # type: ignore[attr-defined]
    states = np.zeros((len(grid), 2))
    spikes: list[float] = []
    t, y, k = 0.0, np.array([c, b * c]), 0
    while True:
        sol = si.solve_ivp(f, (t, t_end), y, method="DOP853", events=event, dense_output=True, rtol=RTOL, atol=ATOL)
        end = float(sol.t[-1])
        dense = sol.sol
        assert dense is not None
        while k < len(grid) and grid[k] <= end:
            states[k] = dense(grid[k])
            k += 1
        if sol.status != 1:
            break
        t = float(sol.t_events[0][0])
        spikes.append(t)
        y = np.array([c, sol.y_events[0][0][1] + d])
    return np.array(spikes), states


def lif_spikes(current: float, t_end: float) -> FloatArray:
    """The spike times of the leaky integrate-and-fire neuron: tau 10, rest and reset -70, threshold -50, R 10, 2 ms."""
    tau, rest, threshold, reset, resistance, refractory = 10.0, -70.0, -50.0, -70.0, 10.0, 2.0
    target = rest + resistance * current
    first = tau * np.log((target - rest) / (target - threshold))
    gap = refractory + tau * np.log((target - reset) / (target - threshold))
    count = int(np.floor((t_end - first) / gap)) + 1
    return first + gap * np.arange(count)


PRESETS: dict[str, tuple[float, float, float, float]] = {
    "regularSpiking": (0.02, 0.2, -65.0, 8.0),
    "intrinsicallyBursting": (0.02, 0.2, -55.0, 4.0),
    "chattering": (0.02, 0.2, -50.0, 2.0),
    "fastSpiking": (0.1, 0.2, -65.0, 2.0),
}


def cases() -> list[Case]:
    out: list[Case] = []
    grid = np.arange(1.0, 41.0)
    for current in [7.0, 10.0, 20.0]:
        spikes, states = smooth_run(hh_field(current), hh_rest(), 0.0, 40.0, grid)
        out.append(
            case(f"hh/spikes/{current:g}", "hh-spikes", [], spikes, rtol=1e-6, atol=1e-6, current=current, dt=0.01)
        )
        out.append(
            case(f"hh/trace/{current:g}", "hh-trace", [grid], states, rtol=1e-5, atol=1e-4, current=current, dt=0.01)
        )
    grid = np.arange(2.0, 201.0, 2.0)
    for current in [0.4, 0.5, 1.0]:
        spikes, states = smooth_run(fhn_field(current), np.zeros(2), 1.0, 200.0, grid)
        out.append(
            case(f"fhn/spikes/{current:g}", "fhn-spikes", [], spikes, rtol=1e-6, atol=1e-6, current=current, dt=0.05)
        )
        out.append(
            case(f"fhn/trace/{current:g}", "fhn-trace", [grid], states, rtol=1e-6, atol=1e-6, current=current, dt=0.05)
        )
    grid = np.arange(1.0, 301.0)
    for name, (a, b, c, d) in PRESETS.items():
        spikes, states = izhikevich_run(a, b, c, d, 10.0, 300.0, grid)
        params = {"a": a, "b": b, "c": c, "d": d, "current": 10.0, "dt": 0.02}
        out.append(case(f"izhikevich/spikes/{name}", "izhikevich-spikes", [], spikes, rtol=1e-6, atol=1e-5, **params))
        out.append(case(f"izhikevich/trace/{name}", "izhikevich-trace", [grid], states, rtol=1e-4, atol=5e-3, **params))
    for current in [2.5, 4.0]:
        out.append(
            case(
                f"lif/spikes/{current:g}",
                "lif-spikes",
                [],
                lif_spikes(current, 150.0),
                rtol=1e-6,
                atol=1e-6,
                current=current,
                dt=0.25,
            )
        )
    return out
