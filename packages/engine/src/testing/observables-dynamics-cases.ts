/**
 * The table of the observability test of dynamics: one row per indexed algorithm (the domain has no estimators), each a
 * system of a few steps that runs in a few milliseconds: a one-dimensional decay for the integrators, a coarse grid for
 * the PDE solvers, a small board for the automata, a handful of bodies, boids or people, a few pixels for the fractals
 * and a short series for the filters. Not part of the public API: `lib/dynamics/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import * as dynamics from '../lib/dynamics/index.ts'
import { type Key, key, normal } from '../lib/random/index.ts'
import { tf } from '../lib/systems/index.ts'
import {
  add,
  arange,
  asTensor,
  concat,
  linspace,
  mul,
  neg,
  sin,
  sliceAxis,
  square,
  sub,
  sum,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../lib/tensor/index.ts'
import {
  bayesianCase,
  contractCase,
  failureFixture,
  type ObservableCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

const { automata, celestial, control, filtering, fractals, ode, pde } = dynamics

// Why a method has no objective or no stop value, by group of methods: the judgements of the audit.
const rootFinding = 'it solves F(x) = 0: there is no objective, only a residual'
const noObjective = (why: string): Record<string, string> => ({ 'R3.objective': why })
const neither = (why: string): Record<string, string> => ({ R3: why })
const linearSystem = 'it relaxes a linear system A u = f: there is no objective, only a residual'
// A path an algorithm emits only on an event: another row of the table runs the case that emits it.
const conditional = (paths: string, rows: string): Record<string, string> => ({
  'R1.never-emitted': `${paths} is emitted only when its event happens in the run, and ${rows} makes it happen`,
})
const passOnce =
  'a filter passes once over its observations: there is no iterate to be stationary at, and it ends when the series does'

const decay = (_t: number, y: Value): Value => neg(y)
const explode = (_t: number, y: Value): Value => mul(y, 1e6)
const stiff = (_t: number, y: Value): Value => mul(y, -50)
const notANumber = (_t: number, y: Value): Value => mul(y, Number.NaN)
const nan = Number.NaN

// A harmonic oscillator y'' = -y as a first-order system, with y(0) = 0 and y(pi/2) = 1 for the boundary value problems.
const oscillator = (_t: number, y: Value): Value => concat([sliceAxis(y, 0, 1, 2), neg(sliceAxis(y, 0, 0, 1))], 0)
const boundary = (ya: Value, yb: Value): Value => concat([sliceAxis(ya, 0, 0, 1), sub(sliceAxis(yb, 0, 0, 1), 1)], 0)
const bvpField = (_x: Value, y: Value): Value => concat([sliceAxis(y, 0, 1, 2), neg(sliceAxis(y, 0, 0, 1))], 0)

// Linear-Gaussian and nonlinear models of one state observed with unit noise, and a short series of observations.
const linear = { F: [[1]], H: [[1]], Q: [[0.1]], R: [[1]], x0: [0], P0: [[1]] }
const nonlinear = { f: (x: Value): Value => x, h: (x: Value): Value => x, Q: [[0.1]], R: [[1]], x0: [0], P0: [[1]] }
const observations = tensor([[1], [2], [1.5], [2.5], [2]])

// A random walk observed with noise, for the particle filters.
const walk = {
  initial: (k: Key, n: number): Value => normal(k, [n, 1]),
  transition: (k: Key, x: Value): Value => add(x, mul(normal(k, x.shape), 0.1)),
  predict: (x: Value): Value => x,
  logLikelihood: (z: Value, x: Value): Value => mul(sum(square(sub(x, z)), -1), -0.5),
}

// The heat equation on a periodic interval in Fourier space: a diagonal operator and no nonlinear term.
const wavenumbers = asTensor(pde.fourierWavenumbers(8, 2 * Math.PI))
const spectralHeat = {
  linear: { re: toFlat(neg(square(wavenumbers))), im: toFlat(zeros([8])) },
  nonlinear: (): { re: Float64Array; im: Float64Array } => ({ re: zeros([8]).data, im: zeros([8]).data }),
}

// A scalar integrator for iLQR (cost x^2 + u^2), the H-infinity plant, a model-reference loop and a linear MPC.
const integrator = {
  stateSize: 1,
  actionSize: 1,
  dynamics: (x: Value, u: Value): Value => add(x, u),
  cost: (x: Value, u: Value): Value => add(sum(mul(x, x), -1), sum(mul(u, u), -1)),
}
const hinfPlant = { a: [[1]], b1: [[1, 0]], b2: [[1]], c1: [[1], [0]], c2: [[1]], d12: [[0], [1]], d21: [[0, 1]] }
const mrac = {
  plant: { a: 1, k: 2 },
  model: { am: 3, km: 3 },
  gamma: 2,
  dt: 0.05,
  steps: 8,
  reference: (t: number): number => Math.sin(t) + Math.sin(3.7 * t),
}
const mpc = control.linearMpc({
  A: [
    [1, 1],
    [0, 1],
  ],
  B: [[0.5], [1]],
  Q: [
    [1, 0],
    [0, 1],
  ],
  R: [[0.1]],
  horizon: 5,
  uMin: -1,
  uMax: 1,
})

// The random walk with a likelihood that rules every particle out.
const impossible = { ...walk, logLikelihood: (_z: Value, x: Value): Value => mul(sum(x, -1), Number.NEGATIVE_INFINITY) }

// A series with a jump, for the changepoint methods.
const jump = [0, 0, 0, 0, 5, 5, 5, 5]

// A scalar plant for the controllers: a lag, and a window of pixels for the fractals.
const lag = tf([1], [1, 1])
const lqgPlant = { a: [[1.1]], b: [[1]], c: [[1]] }
const lqgWeights = { q: [[1]], r: [[1]], w: [[0.1]], v: [[0.2]] }
const lqgGains = { k: [[0.9]], l: [[0.6]] }
const window = { centre: [0, 0] as [number, number], width: 2, pixels: [4, 4] as [number, number] }

// The two-body problem on a circular orbit, and the restricted three-body problem at rest at L4.
const two = celestial.nBodyHamiltonian([1, 1], 2)
const [l4x, l4y] = celestial.lagrangePoints(0.01).L4

/** The cases of dynamics. */
export const cases: readonly ObservableCase[] = [
  // ode
  simulationCase('flowAlgorithm', () => ode.flowAlgorithm(decay, tensor([1]), { dt: 0.1, steps: 8 }), {
    failure: failureFixture(() => ode.flowAlgorithm(explode, tensor([1]), { dt: 1, steps: 20 })),
  }),
  simulationCase('solveIvpAlgorithm', () => ode.solveIvpAlgorithm(decay, [0, 1], tensor([1])).algorithm, {
    skip: conditional('rejected and event', 'solveIvpAlgorithm:rejects and solveIvpAlgorithm:events'),
    failure: failureFixture(() => ode.solveIvpAlgorithm(notANumber, [0, 1], tensor([1])).algorithm),
  }),
  simulationCase('solveIvpAlgorithm:rejects', () => ode.solveIvpAlgorithm(stiff, [0, 5], tensor([1])).algorithm, {
    skip: conditional('event', 'solveIvpAlgorithm:events'),
  }),
  simulationCase(
    'solveIvpAlgorithm:events',
    () =>
      ode.solveIvpAlgorithm(decay, [0, 3], tensor([1]), {
        events: { fn: (_t, y) => (toFlat(y)[0] ?? 0) - 0.5, terminal: true },
      }).algorithm,
    { skip: conditional('rejectedAttempt', 'solveIvpAlgorithm:rejects') },
  ),
  contractCase(
    'solver',
    'solveBvpAlgorithm',
    () =>
      ode.solveBvpAlgorithm(
        bvpField,
        boundary,
        tensor([0, 0.5, 1, 1.5]),
        tensor([
          [0, 0, 0, 0],
          [1, 1, 1, 1],
        ]),
        { tol: 1e-6 },
      ),
    ode.bvpContract,
    { skip: noObjective(rootFinding) },
  ),
  contractCase(
    'solver',
    'singleShootingAlgorithm',
    () => ode.singleShootingAlgorithm(oscillator, boundary, [0, Math.PI / 2], [0, 0.5]),
    ode.shootContract,
    { skip: noObjective(rootFinding) },
  ),
  contractCase(
    'solver',
    'multipleShootingAlgorithm',
    () =>
      ode.multipleShootingAlgorithm(
        oscillator,
        boundary,
        [0, 0.8, Math.PI / 2],
        [
          [0, 0.5],
          [0.5, 0.5],
        ],
      ),
    ode.shootContract,
    { skip: noObjective(rootFinding) },
  ),
  // pde
  simulationCase(
    'heat1dAlgorithm',
    () =>
      pde.heat1dAlgorithm((x) => x * (1 - x), pde.grid1d(0, 1, 11), {
        dt: 0.01,
        tEnd: 0.05,
        left: pde.dirichlet(),
        right: pde.dirichlet(),
      }),
    {
      failure: failureFixture(() =>
        pde.heat1dAlgorithm(() => nan, pde.grid1d(0, 1, 11), {
          dt: 0.01,
          tEnd: 0.05,
          left: pde.dirichlet(),
          right: pde.dirichlet(),
        }),
      ),
    },
  ),
  simulationCase(
    'meshHeatAlgorithm',
    () => pde.meshHeatAlgorithm([0, 0.1, 0.35, 0.5, 0.8, 1], [0, 1, 1, 1, 1, 0], { diffusivity: 0.1, time: 0.05 }),
    {
      // A step far beyond the stability limit multiplies the values by a huge factor at each step, until they overflow.
      failure: failureFixture(() =>
        pde.meshHeatAlgorithm([0, 0.1, 0.35, 0.5, 0.8, 1], [0, 1, 1, 1, 1, 0], {
          diffusivity: 0.1,
          time: 1e301,
          dt: 1e300,
        }),
      ),
    },
  ),
  simulationCase(
    'wave1dAlgorithm',
    () =>
      pde.wave1dAlgorithm(
        (x) => Math.sin(Math.PI * x),
        () => 0,
        pde.grid1d(0, 1, 11),
        { dt: 0.05, tEnd: 0.25, left: pde.dirichlet(), right: pde.dirichlet() },
      ),
    {
      failure: failureFixture(() =>
        pde.wave1dAlgorithm(
          () => nan,
          () => 0,
          pde.grid1d(0, 1, 11),
          { dt: 0.05, tEnd: 0.25, left: pde.dirichlet(), right: pde.dirichlet() },
        ),
      ),
    },
  ),
  simulationCase(
    'advection1dAlgorithm',
    () =>
      pde.advection1dAlgorithm((x) => Math.sin(2 * Math.PI * x), pde.grid1d(0, 1, 11), {
        velocity: 1,
        dt: 0.05,
        tEnd: 0.25,
      }),
    {
      failure: failureFixture(() =>
        pde.advection1dAlgorithm(() => nan, pde.grid1d(0, 1, 11), { velocity: 1, dt: 0.05, tEnd: 0.25 }),
      ),
    },
  ),
  simulationCase(
    'conservationLawAlgorithm',
    () =>
      pde.conservationLawAlgorithm((x) => (x < 0.5 ? 1 : 0), [0, 1], 10, {
        flux: pde.BURGERS,
        tEnd: 0.05,
        boundary: 'outflow',
      }),
    {
      failure: failureFixture(() =>
        pde.conservationLawAlgorithm(() => nan, [0, 1], 10, { flux: pde.BURGERS, tEnd: 0.05, boundary: 'outflow' }),
      ),
    },
  ),
  simulationCase('fokkerPlanckAlgorithm', () =>
    pde.fokkerPlanckAlgorithm(
      { drift: (x) => -x, sigma: () => 1 },
      (x) => Math.exp(-((x - 1) ** 2) / 0.5),
      [-4, 4],
      20,
      { dt: 0.05, tEnd: 0.25 },
    ),
  ),
  simulationCase(
    'heatFemAlgorithm',
    () =>
      pde.heatFemAlgorithm(pde.assemble1d(Array.from(linspace(0, 1, 11).data)), (x) => Math.sin(Math.PI * x), {
        dt: 0.01,
        tEnd: 0.05,
      }),
    {
      failure: failureFixture(() =>
        pde.heatFemAlgorithm(pde.assemble1d(Array.from(linspace(0, 1, 11).data)), () => nan, { dt: 0.01, tEnd: 0.05 }),
      ),
    },
  ),
  simulationCase(
    'spectralEtdrk4Algorithm',
    () => pde.spectralEtdrk4Algorithm(spectralHeat, toFlat(sin(mul(arange(8), Math.PI / 4))), { dt: 0.1, tEnd: 0.5 }),
    {
      failure: failureFixture(() =>
        pde.spectralEtdrk4Algorithm(spectralHeat, toFlat(mul(arange(8), nan)), { dt: 0.1, tEnd: 0.5 }),
      ),
    },
  ),
  // celestial
  contractCase(
    'solver',
    'keplerAlgorithm',
    () => celestial.keplerAlgorithm({ M: 1, e: 0.5 }),
    celestial.keplerContract,
    { skip: noObjective(rootFinding) },
  ),
  contractCase('simulation', 'lightRayAlgorithm', () => celestial.lightRayAlgorithm(1, 8), celestial.rayContract, {
    steps: 20,
    skip: conditional('ray/captured', 'lightRayAlgorithm:captured'),
    // A step so large that the integration overflows.
    failure: failureFixture(() => celestial.lightRayAlgorithm(1, 8, { dphi: 1e300 })),
  }),
  contractCase(
    'simulation',
    'lightRayAlgorithm:captured',
    () => celestial.lightRayAlgorithm(1, 4, { startRadius: 50, dphi: 0.1 }),
    celestial.rayContract,
  ),
  contractCase(
    'simulation',
    'nBodyAlgorithm',
    () =>
      celestial.nBodyAlgorithm(
        two,
        tensor([
          [-0.5, 0],
          [0.5, 0],
        ]),
        tensor([
          [0, -0.5],
          [0, 0.5],
        ]),
        { dt: 0.05, steps: 8 },
      ),
    celestial.nBodyContract,
    {
      skip: conditional('bodies/close', 'nBodyAlgorithm:close'),
      failure: failureFixture(() =>
        celestial.nBodyAlgorithm(
          two,
          tensor([
            [0, 0],
            [0, 0],
          ]),
          tensor([
            [0, 0],
            [0, 0],
          ]),
          { dt: 0.05, steps: 8 },
        ),
      ),
    },
  ),
  contractCase(
    'simulation',
    'nBodyAlgorithm:close',
    () =>
      celestial.nBodyAlgorithm(
        two,
        tensor([
          [-0.5, 0],
          [0.5, 0],
        ]),
        tensor([
          [0, -0.5],
          [0, 0.5],
        ]),
        { dt: 0.05, steps: 8, closeBelow: 2 },
      ),
    celestial.nBodyContract,
  ),
  contractCase(
    'simulation',
    'restrictedThreeBodyAlgorithm',
    () => celestial.restrictedThreeBodyAlgorithm(0.01, [l4x, l4y, 0, 0], { dt: 0.05, steps: 8 }),
    celestial.threeBodyContract,
    {
      failure: failureFixture(() =>
        celestial.restrictedThreeBodyAlgorithm(0.01, [-0.01, 0, 0, 0], { dt: 0.05, steps: 8 }),
      ),
    },
  ),
  // maps, flocking, epidemics, synchronisation, identification
  simulationCase('boidsAlgorithm', () => dynamics.boidsAlgorithm({ count: 8, width: 20, height: 20, radius: 6 }), {
    randomSteps: true,
  }),
  simulationCase(
    'epidemicAlgorithm',
    () => dynamics.epidemicAlgorithm({ people: 20, width: 20, height: 20, infected: 3 }),
    { randomSteps: true },
  ),
  contractCase(
    'simulation',
    'kuramotoAlgorithm',
    () => dynamics.kuramotoAlgorithm({ omega: [1, 1, 1], K: 1 }, tensor([0, 1, 2]), { dt: 0.05, steps: 8 }),
    dynamics.kuramotoContract,
    {
      failure: failureFixture(() =>
        dynamics.kuramotoAlgorithm({ omega: [1, 1, 1], K: 1 }, tensor([nan, 1, 2]), { dt: 0.05, steps: 8 }),
      ),
    },
  ),
  contractCase(
    'simulation',
    'neuronAlgorithm',
    () => dynamics.neuronAlgorithm(dynamics.leakyIntegrateAndFireNeuron({ current: 2.5 }), { dt: 1, steps: 30 }),
    dynamics.neuronContract,
    {
      failure: failureFixture(() =>
        dynamics.neuronAlgorithm({ ...dynamics.fitzHughNagumoNeuron(), start: [nan, 0] }, { dt: 1, steps: 30 }),
      ),
    },
  ),
  contractCase(
    'online',
    'rlsAlgorithm',
    () => dynamics.rlsAlgorithm({ phi: [[1], [2], [3], [4]], y: [3, 6, 9, 12] }),
    dynamics.rlsContract,
    {
      failure: failureFixture(() => dynamics.rlsAlgorithm({ phi: [[1], [2], [3]], y: [3, nan, 9] })),
    },
  ),
  // automata
  simulationCase('elementaryAutomaton', () => automata.elementaryAutomaton({ rule: 90, width: 9 })),
  simulationCase('forestFire', () => automata.forestFire({ width: 6, height: 6 }), { randomSteps: true }),
  simulationCase('langtonsAnt', () => automata.langtonsAnt({ width: 9, height: 9 })),
  simulationCase('latticeBoltzmann', () => automata.latticeBoltzmann({ width: 6, height: 6 })),
  simulationCase('latticeGas', () => automata.latticeGas({ width: 8, height: 8, block: 4 })),
  simulationCase('lifeAutomaton', () => automata.lifeAutomaton({ start: 'blinker', width: 8, height: 8 })),
  simulationCase('nagelSchreckenberg', () => automata.nagelSchreckenberg({ length: 20, cars: 5 }), {
    randomSteps: true,
  }),
  simulationCase('sandpileAlgorithm', () => automata.sandpileAlgorithm({ width: 3, height: 3 })),
  simulationCase('schelling', () => automata.schelling({ width: 6, height: 6 }), { randomSteps: true }),
  simulationCase('sugarscape', () => automata.sugarscape({ size: 10, agents: 10 }), { randomSteps: true }),
  simulationCase('waTor', () => automata.waTor({ width: 8, height: 8 }), {
    randomSteps: true,
    skip: conditional('world/extinct', 'waTor:extinct'),
  }),
  simulationCase('waTor:extinct', () => automata.waTor({ width: 8, height: 8, fish: 0, sharks: 0.2 })),
  // fractals
  simulationCase('chaosGame', () => fractals.chaosGame({ batch: 20 }), { randomSteps: true }),
  simulationCase('escapeTimeAlgorithm', () => fractals.escapeTimeAlgorithm({ viewport: window })),
  simulationCase('ifsDeterministic', () => fractals.ifsDeterministic({ resolution: 8 })),
  // With its defaults the L-system throws at generation 11 (more than 4 million characters), so the healthy row stops at 4;
  // the guard is the failure fixture: a limit of 100 characters is passed at generation 3, and the run ends failed.
  simulationCase('lSystemAlgorithm', () => fractals.lSystemAlgorithm(), {
    steps: 4,
    failure: failureFixture(() => fractals.lSystemAlgorithm({ maxLength: 100 }), ['failed']),
  }),
  simulationCase('mapCloud', () => fractals.mapCloud(dynamics.henonMap(), { batch: 20 }), {
    failure: failureFixture(() => fractals.mapCloud(dynamics.henonMap(100, 0.3), { batch: 20 })),
  }),
  simulationCase('newtonFractal', () => fractals.newtonFractal({ viewport: window })),
  // control
  contractCase(
    'solver',
    'hinfBisectionAlgorithm',
    () => control.hinfBisectionAlgorithm(hinfPlant),
    control.hinfSearchContract,
    { skip: neither('a bisection on the level gamma: it has no objective and no gradient') },
  ),
  solverCase('ilqrAlgorithm', () => control.ilqrAlgorithm(integrator, [1], { horizon: 5 })),
  contractCase('simulation', 'mracAlgorithm', () => control.mracAlgorithm(mrac), control.mracContract, {
    failure: failureFixture(() => control.mracAlgorithm({ ...mrac, gamma: 1e6, dt: 0.5, steps: 20 })),
  }),
  simulationCase(
    'pidLoopAlgorithm',
    () => control.pidLoopAlgorithm(lag, control.pid({ kp: 2, ki: 2, dt: 0.05 }), { duration: 0.5 }),
    {
      failure: failureFixture(() =>
        control.pidLoopAlgorithm(tf([1], [1, -1]), control.pid({ kp: 1e300, ki: 0, dt: 0.5 }), { duration: 5 }),
      ),
    },
  ),
  simulationCase(
    'lqgLoopAlgorithm',
    () => control.lqgLoopAlgorithm(lqgPlant, lqgWeights, lqgGains, { x0: [1], steps: 8 }),
    {
      randomSteps: true,
      failure: failureFixture(() =>
        control.lqgLoopAlgorithm(
          { ...lqgPlant, a: [[1e200]] },
          lqgWeights,
          { k: [[0]], l: [[0]] },
          { x0: [1], steps: 8 },
        ),
      ),
    },
  ),
  contractCase(
    'solver',
    'placeAlgorithm',
    () =>
      control.placeAlgorithm(
        [
          [0, 1, 0],
          [0, 0, 1],
          [0, 0, 0],
        ],
        [
          [0, 0],
          [1, 0],
          [0, 1],
        ],
        [-1, -2, -3],
      ),
    control.placeContract,
    {
      skip: noObjective(
        'pole placement sweeps over the pole pairs to improve the conditioning of the closed-loop eigenvectors: its figure of merit is |det X|, which it does not log',
      ),
    },
  ),
  contractCase(
    'solver',
    'pontryaginAlgorithm',
    () =>
      control.pontryaginAlgorithm(control.doubleIntegratorEnergy(), {
        x0: [0, 0],
        target: [1, 0],
        horizon: 2,
        lambda0: [0, 0],
        steps: 20,
      }),
    control.shootingContract,
    { skip: noObjective(rootFinding) },
  ),
  simulationCase('recedingHorizonAlgorithm', () =>
    control.recedingHorizonAlgorithm(mpc, undefined, [5, 0], { steps: 3 }),
  ),
  simulationCase('relayAutotuneAlgorithm', () =>
    control.relayAutotuneAlgorithm(tf([1], [1, 3, 3, 1]), { dt: 0.05, duration: 0.5 }),
  ),
  // filtering
  bayesianCase('kalmanFilterAlgorithm', () => filtering.kalmanFilterAlgorithm(linear, observations).algorithm, {
    skip: { 'R3.stop': passOnce },
  }),
  bayesianCase(
    'rtsSmootherAlgorithm',
    () => filtering.rtsSmootherAlgorithm(linear, filtering.kalmanFilter(linear, observations)).algorithm,
    {
      skip: {
        'R3.objective': 'smoothing computes the moments of a fixed model: there is no objective',
        'R3.stop': passOnce,
      },
    },
  ),
  bayesianCase('extendedKalmanAlgorithm', () => filtering.extendedKalmanAlgorithm(nonlinear, observations), {
    skip: { 'R3.stop': passOnce },
  }),
  bayesianCase('unscentedKalmanAlgorithm', () => filtering.unscentedKalmanAlgorithm(nonlinear, observations), {
    skip: { 'R3.stop': passOnce },
  }),
  bayesianCase(
    'ensembleKalmanAlgorithm',
    () => filtering.ensembleKalmanAlgorithm(nonlinear, observations, { size: 8, key: key(0) }),
    { skip: { 'R3.stop': passOnce } },
  ),
  bayesianCase(
    'bootstrapParticleAlgorithm',
    () => filtering.bootstrapParticleAlgorithm(walk, observations, { particles: 20, key: key(1) }),
    {
      skip: { 'R3.stop': passOnce },
      failure: failureFixture(() =>
        filtering.bootstrapParticleAlgorithm(impossible, observations, { particles: 20, key: key(1) }),
      ),
    },
  ),
  bayesianCase(
    'auxiliaryParticleAlgorithm',
    () => filtering.auxiliaryParticleAlgorithm(walk, observations, { particles: 20, key: key(2) }),
    {
      skip: { 'R3.stop': passOnce },
      failure: failureFixture(() =>
        filtering.auxiliaryParticleAlgorithm(impossible, observations, { particles: 20, key: key(2) }),
      ),
    },
  ),
  contractCase(
    'bayesian',
    'bocpdAlgorithm',
    () => filtering.bocpdAlgorithm(jump, { kind: 'normal-known-variance', sigma: 0.5, priorMean: 0, priorStd: 5 }, 0.1),
    filtering.bocpdContract,
    {
      skip: { 'R3.stop': passOnce },
      // A finite series whose squares overflow: no run length gives the third observation a density.
      failure: failureFixture(() =>
        filtering.bocpdAlgorithm(
          [0, 0, 1e200, 1e200, 0, 0],
          { kind: 'normal-known-variance', sigma: 0.5, priorMean: 0, priorStd: 5 },
          0.1,
        ),
      ),
    },
  ),
  contractCase('solver', 'peltAlgorithm', () => filtering.peltAlgorithm(jump, 1), filtering.peltContract, {
    skip: neither('an exact dynamic programme over the end of the series: it has no iterate to be stationary at'),
    // A finite series whose squares overflow (a NaN in the series is invalid input and throws at construction).
    failure: failureFixture(() => filtering.peltAlgorithm([0, 0, 1e200, 1e200, 0, 0], 1)),
  }),
  contractCase(
    'solver',
    'binarySegmentationAlgorithm',
    () => filtering.binarySegmentationAlgorithm(jump, { changepoints: 2 }),
    filtering.binsegContract,
    {
      skip: neither('a greedy splitting of the series: it has no iterate to be stationary at'),
      failure: failureFixture(() =>
        filtering.binarySegmentationAlgorithm([0, 0, 1e200, 1e200, 0, 0, 0, 0], { changepoints: 1 }),
      ),
    },
  ),
  solverCase('emAlgorithm', () => filtering.emAlgorithm(linear, observations)),
  // the algorithms of the folder that the index leaves out
  solverCase(
    'poissonAlgorithm',
    () =>
      pde.poissonAlgorithm(() => 2, pde.grid1d(0, 1, 9), [pde.dirichlet(), pde.dirichlet()], {
        method: 'gauss-seidel',
        tol: 1e-8,
      }),
    { skip: noObjective(linearSystem) },
  ),
  simulationCase('heatAlgorithm', () =>
    pde.heatAlgorithm(
      pde.laplacian1d(pde.grid1d(0, 1, 9), pde.dirichlet(), pde.dirichlet()),
      sin(linspace(0, Math.PI, 9)),
      {
        dt: 0.01,
        tEnd: 0.05,
      },
    ),
  ),
  simulationCase(
    'symplecticAlgorithm',
    () =>
      ode.symplecticAlgorithm(
        ode.separableHamiltonian((q) => mul(sum(square(q)), 0.5)),
        [1],
        [0],
        [0, 1],
        { dt: 0.1 },
      ).algorithm,
  ),
  simulationCase(
    'orbitAlgorithm',
    () => dynamics.orbitAlgorithm(dynamics.logisticMap(3), [0.2], { n: 10, transient: 5 }).algorithm,
  ),
  simulationCase(
    'continuationAlgorithm',
    // Thirty steps of the default length reach the fold at p = 0.
    () => dynamics.continuationAlgorithm((x, p) => add(square(x), p), [-1], -1, { steps: 30 }).algorithm,
  ),
]

/** The indexed algorithms with no case, each with why. */
export const notCovered: Readonly<Record<string, string>> = {}
