import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { type Key, key, normal } from '../random/index.ts'
import { tf } from '../systems/index.ts'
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
} from '../tensor/index.ts'
import { langtonsAntChannels } from './automata/ant.ts'
import { latticeBoltzmannChannels } from './automata/boltzmann.ts'
import { elementaryAutomatonChannels } from './automata/elementary.ts'
import { forestFireChannels } from './automata/forest-fire.ts'
import { latticeGasChannels } from './automata/lattice-gas.ts'
import { lifeAutomatonChannels } from './automata/life.ts'
import { sandpileChannels } from './automata/sandpile.ts'
import { schellingChannels } from './automata/schelling.ts'
import { sugarscapeChannels } from './automata/sugarscape.ts'
import { nagelSchreckenbergChannels } from './automata/traffic.ts'
import { waTorChannels } from './automata/wa-tor.ts'
import { lightRayChannels } from './celestial/geodesics.ts'
import { keplerChannels } from './celestial/kepler.ts'
import { nBodyChannels } from './celestial/nbody.ts'
import { restrictedThreeBodyChannels } from './celestial/three-body.ts'
import { mracChannels } from './control/adaptive.ts'
import { pontryaginChannels } from './control/indirect.ts'
import { lqgLoopChannels } from './control/lqg-loop.ts'
import { pidLoopChannels } from './control/pid.ts'
import { placeChannels } from './control/placement.ts'
import { recedingHorizonChannels } from './control/predictive.ts'
import { hinfBisectionChannels } from './control/robust.ts'
import { ilqrChannels } from './control/trajectory.ts'
import { epidemicChannels } from './epidemics.ts'
import { binarySegmentationChannels, bocpdChannels, peltChannels } from './filtering/changepoint.ts'
import { emChannels } from './filtering/em.ts'
import { ensembleKalmanChannels, extendedKalmanChannels, unscentedKalmanChannels } from './filtering/nonlinear.ts'
import { pfChannels } from './filtering/particle.ts'
import { boidsChannels } from './flocking.ts'
import { mapCloudChannels } from './fractals/attractors.ts'
import { escapeTimeChannels } from './fractals/escape-time.ts'
import { chaosGameChannels, ifsDeterministicChannels } from './fractals/ifs.ts'
import { lSystemChannels } from './fractals/l-systems.ts'
import { newtonFractalChannels } from './fractals/newton.ts'
import { rlsChannels } from './identification.ts'
import * as dynamics from './index.ts'
import { neuronChannels } from './neurons.ts'
import { solveBvpChannels, systemChannels } from './ode/boundary.ts'
import { flowChannels } from './ode/flow.ts'
import { poissonChannels, timeStepChannels } from './pde/finite-difference.ts'
import { heatFemChannels } from './pde/finite-element.ts'
import { conservationLawChannels } from './pde/finite-volume.ts'
import { fokkerPlanckChannels } from './pde/fokker-planck.ts'
import { meshHeatChannels } from './pde/mesh-heat.ts'
import { spectralEtdrk4Channels } from './pde/spectral.ts'
import { kuramotoChannels } from './synchronisation.ts'

const { automata, celestial, control, filtering, fractals, ode, pde } = dynamics
const decay = (_t: number, y: Value): Value => neg(y)
const oscillator = (_t: number, y: Value): Value => concat([sliceAxis(y, 0, 1, 2), neg(sliceAxis(y, 0, 0, 1))], 0)
const boundary = (ya: Value, yb: Value): Value => concat([sliceAxis(ya, 0, 0, 1), sub(sliceAxis(yb, 0, 0, 1), 1)], 0)
const bvpField = (_x: Value, y: Value): Value => concat([sliceAxis(y, 0, 1, 2), neg(sliceAxis(y, 0, 0, 1))], 0)
const linear = { F: [[1]], H: [[1]], Q: [[0.1]], R: [[1]], x0: [0], P0: [[1]] }
const nonlinear = { f: (x: Value): Value => x, h: (x: Value): Value => x, Q: [[0.1]], R: [[1]], x0: [0], P0: [[1]] }
const observations = tensor([[1], [2], [1.5], [2.5], [2]])
const walk = {
  initial: (k: Key, n: number): Value => normal(k, [n, 1]),
  transition: (k: Key, x: Value): Value => add(x, mul(normal(k, x.shape), 0.1)),
  predict: (x: Value): Value => x,
  logLikelihood: (z: Value, x: Value): Value => mul(sum(square(sub(x, z)), -1), -0.5),
}
const wavenumbers = asTensor(pde.fourierWavenumbers(8, 2 * Math.PI))
const spectralHeat = {
  linear: { re: toFlat(neg(square(wavenumbers))), im: toFlat(zeros([8])) },
  nonlinear: (): { re: Float64Array; im: Float64Array } => ({ re: zeros([8]).data, im: zeros([8]).data }),
}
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
const jump = [0, 0, 0, 0, 5, 5, 5, 5]
const lag = tf([1], [1, 1])
const lqgPlant = { a: [[1.1]], b: [[1]], c: [[1]] }
const lqgWeights = { q: [[1]], r: [[1]], w: [[0.1]], v: [[0.2]] }
const lqgGains = { k: [[0.9]], l: [[0.6]] }
const window = { centre: [0, 0] as [number, number], width: 2, pixels: [4, 4] as [number, number] }
const two = celestial.nBodyHamiltonian([1, 1], 2)
const [l4x, l4y] = celestial.lagrangePoints(0.01).L4

describeAlgorithmChannels([
  algorithmRow(
    () => dynamics.epidemicAlgorithm({ people: 20, width: 20, height: 20, infected: 3 }),
    epidemicChannels,
    30,
  ),
  algorithmRow(() => dynamics.boidsAlgorithm({ count: 8, width: 20, height: 20, radius: 6 }), boidsChannels, 30),
  algorithmRow(() => dynamics.rlsAlgorithm({ phi: [[1], [2], [3], [4]], y: [3, 6, 9, 12] }), rlsChannels, 30),
  algorithmRow(
    () => dynamics.kuramotoAlgorithm({ omega: [1, 1, 1], K: 1 }, tensor([0, 1, 2]), { dt: 0.05, steps: 8 }),
    kuramotoChannels,
    30,
  ),
  algorithmRow(
    () => dynamics.neuronAlgorithm(dynamics.leakyIntegrateAndFireNeuron({ current: 2.5 }), { dt: 1, steps: 30 }),
    neuronChannels,
    30,
  ),
  algorithmRow(() => automata.langtonsAnt({ width: 9, height: 9 }), langtonsAntChannels, 30, [
    () => dynamics.automata.langtonsAnt({ width: 64, height: 64, movesPerStep: 500 }),
  ]),
  algorithmRow(() => automata.latticeBoltzmann({ width: 6, height: 6 }), latticeBoltzmannChannels, 30),
  algorithmRow(() => automata.elementaryAutomaton({ rule: 90, width: 9 }), elementaryAutomatonChannels, 30),
  algorithmRow(() => automata.forestFire({ width: 6, height: 6 }), forestFireChannels, 30),
  algorithmRow(() => automata.latticeGas({ width: 8, height: 8, block: 4 }), latticeGasChannels, 30),
  algorithmRow(() => automata.lifeAutomaton({ start: 'blinker', width: 8, height: 8 }), lifeAutomatonChannels, 30),
  algorithmRow(() => automata.sandpileAlgorithm({ width: 3, height: 3 }), sandpileChannels, 30),
  algorithmRow(() => automata.schelling({ width: 6, height: 6 }), schellingChannels, 30),
  algorithmRow(() => automata.sugarscape({ size: 10, agents: 10 }), sugarscapeChannels, 30),
  algorithmRow(() => automata.nagelSchreckenberg({ length: 20, cars: 5 }), nagelSchreckenbergChannels, 30),
  algorithmRow(() => automata.waTor({ width: 8, height: 8 }), waTorChannels, 30, [
    () => automata.waTor({ width: 8, height: 8, fish: 0, sharks: 0.2 }),
  ]),
  algorithmRow(() => celestial.lightRayAlgorithm(1, 8), lightRayChannels, 30, [
    () => celestial.lightRayAlgorithm(1, 4, { startRadius: 50, dphi: 0.1 }),
  ]),
  algorithmRow(() => celestial.keplerAlgorithm({ M: 1, e: 0.5 }), keplerChannels, 30),
  algorithmRow(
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
    nBodyChannels,
    30,
    [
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
    ],
  ),
  algorithmRow(
    () => celestial.restrictedThreeBodyAlgorithm(0.01, [l4x, l4y, 0, 0], { dt: 0.05, steps: 8 }),
    restrictedThreeBodyChannels,
    30,
  ),
  algorithmRow(() => control.mracAlgorithm(mrac), mracChannels, 30),
  algorithmRow(
    () =>
      control.pontryaginAlgorithm(control.doubleIntegratorEnergy(), {
        x0: [0, 0],
        target: [1, 0],
        horizon: 2,
        lambda0: [0, 0],
        steps: 20,
      }),
    pontryaginChannels,
    30,
  ),
  algorithmRow(
    () => control.pidLoopAlgorithm(lag, control.pid({ kp: 2, ki: 2, dt: 0.05 }), { duration: 0.5 }),
    pidLoopChannels,
    30,
  ),
  algorithmRow(
    () => control.lqgLoopAlgorithm(lqgPlant, lqgWeights, lqgGains, { x0: [1], steps: 8 }),
    lqgLoopChannels,
    30,
  ),
  algorithmRow(
    () => control.relayAutotuneAlgorithm(tf([1], [1, 3, 3, 1]), { dt: 0.05, duration: 0.5 }),
    pidLoopChannels,
    30,
  ),
  algorithmRow(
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
    placeChannels,
    30,
  ),
  algorithmRow(
    () => control.recedingHorizonAlgorithm(mpc, undefined, [5, 0], { steps: 3 }),
    recedingHorizonChannels,
    30,
  ),
  algorithmRow(() => control.hinfBisectionAlgorithm(hinfPlant), hinfBisectionChannels, 30),
  algorithmRow(() => control.ilqrAlgorithm(integrator, [1], { horizon: 5 }), ilqrChannels, 30),
  algorithmRow(
    () => filtering.bocpdAlgorithm(jump, { kind: 'normal-known-variance', sigma: 0.5, priorMean: 0, priorStd: 5 }, 0.1),
    bocpdChannels,
    30,
  ),
  algorithmRow(() => filtering.peltAlgorithm(jump, 1), peltChannels, 30),
  algorithmRow(() => filtering.binarySegmentationAlgorithm(jump, { changepoints: 2 }), binarySegmentationChannels, 30),
  algorithmRow(() => filtering.emAlgorithm(linear, observations), emChannels, 30),
  algorithmRow(
    () => filtering.kalmanFilterAlgorithm(linear, observations).algorithm,
    filtering.kalmanFilterChannels,
    30,
  ),
  algorithmRow(
    () => filtering.rtsSmootherAlgorithm(linear, filtering.kalmanFilter(linear, observations)).algorithm,
    filtering.rtsSmootherChannels,
    30,
  ),
  algorithmRow(() => filtering.extendedKalmanAlgorithm(nonlinear, observations), extendedKalmanChannels, 30),
  algorithmRow(() => filtering.unscentedKalmanAlgorithm(nonlinear, observations), unscentedKalmanChannels, 30),
  algorithmRow(
    () => filtering.ensembleKalmanAlgorithm(nonlinear, observations, { size: 8, key: key(0) }),
    ensembleKalmanChannels,
    30,
  ),
  algorithmRow(
    () => filtering.bootstrapParticleAlgorithm(walk, observations, { particles: 20, key: key(1) }),
    pfChannels,
    30,
  ),
  algorithmRow(
    () => filtering.auxiliaryParticleAlgorithm(walk, observations, { particles: 20, key: key(2) }),
    pfChannels,
    30,
  ),
  algorithmRow(() => fractals.mapCloud(dynamics.henonMap(), { batch: 20 }), mapCloudChannels, 30),
  algorithmRow(() => fractals.escapeTimeAlgorithm({ viewport: window }), escapeTimeChannels, 30),
  algorithmRow(() => fractals.chaosGame({ batch: 20 }), chaosGameChannels, 30),
  algorithmRow(() => fractals.ifsDeterministic({ resolution: 8 }), ifsDeterministicChannels, 30),
  algorithmRow(() => fractals.lSystemAlgorithm(), lSystemChannels, 4),
  algorithmRow(() => fractals.newtonFractal({ viewport: window }), newtonFractalChannels, 30),
  algorithmRow(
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
    solveBvpChannels,
    30,
  ),
  algorithmRow(() => ode.singleShootingAlgorithm(oscillator, boundary, [0, Math.PI / 2], [0, 0.5]), systemChannels, 30),
  algorithmRow(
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
    systemChannels,
    30,
  ),
  algorithmRow(() => ode.flowAlgorithm(decay, tensor([1]), { dt: 0.1, steps: 8 }), flowChannels, 30),
  algorithmRow(
    () =>
      pde.heatAlgorithm(
        pde.laplacian1d(pde.grid1d(0, 1, 9), pde.dirichlet(), pde.dirichlet()),
        sin(linspace(0, Math.PI, 9)),
        {
          dt: 0.01,
          tEnd: 0.05,
        },
      ),
    timeStepChannels,
    30,
  ),
  algorithmRow(
    () =>
      pde.heat1dAlgorithm((x) => x * (1 - x), pde.grid1d(0, 1, 11), {
        dt: 0.01,
        tEnd: 0.05,
        left: pde.dirichlet(),
        right: pde.dirichlet(),
      }),
    timeStepChannels,
    30,
  ),
  algorithmRow(
    () =>
      pde.wave1dAlgorithm(
        (x) => Math.sin(Math.PI * x),
        () => 0,
        pde.grid1d(0, 1, 11),
        { dt: 0.05, tEnd: 0.25, left: pde.dirichlet(), right: pde.dirichlet() },
      ),
    timeStepChannels,
    30,
  ),
  algorithmRow(
    () =>
      pde.advection1dAlgorithm((x) => Math.sin(2 * Math.PI * x), pde.grid1d(0, 1, 11), {
        velocity: 1,
        dt: 0.05,
        tEnd: 0.25,
      }),
    timeStepChannels,
    30,
  ),
  algorithmRow(
    () =>
      pde.poissonAlgorithm(() => 2, pde.grid1d(0, 1, 9), [pde.dirichlet(), pde.dirichlet()], {
        method: 'gauss-seidel',
        tol: 1e-8,
      }),
    poissonChannels,
    30,
  ),
  algorithmRow(
    () =>
      pde.heatFemAlgorithm(pde.assemble1d(Array.from(linspace(0, 1, 11).data)), (x) => Math.sin(Math.PI * x), {
        dt: 0.01,
        tEnd: 0.05,
      }),
    heatFemChannels,
    30,
  ),
  algorithmRow(
    () => pde.meshHeatAlgorithm([0, 0.1, 0.35, 0.5, 0.8, 1], [0, 1, 1, 1, 1, 0], { diffusivity: 0.1, time: 0.05 }),
    meshHeatChannels,
    30,
  ),
  algorithmRow(
    () =>
      pde.conservationLawAlgorithm((x) => (x < 0.5 ? 1 : 0), [0, 1], 10, {
        flux: pde.BURGERS,
        tEnd: 0.05,
        boundary: 'outflow',
      }),
    conservationLawChannels,
    30,
  ),
  algorithmRow(
    () =>
      pde.fokkerPlanckAlgorithm(
        { drift: (x) => -x, sigma: () => 1 },
        (x) => Math.exp(-((x - 1) ** 2) / 0.5),
        [-4, 4],
        20,
        { dt: 0.05, tEnd: 0.25 },
      ),
    fokkerPlanckChannels,
    30,
  ),
  algorithmRow(
    () => pde.spectralEtdrk4Algorithm(spectralHeat, toFlat(sin(mul(arange(8), Math.PI / 4))), { dt: 0.1, tEnd: 0.5 }),
    spectralEtdrk4Channels,
    30,
  ),
])
