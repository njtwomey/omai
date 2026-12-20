/**
 * Neural posterior estimation (Papamakarios and Murray 2016; Lueckmann et al. 2017): parameters are drawn from the
 * prior, each is run through the simulator, and a network learns `q(theta | x)` from the pairs by maximising the log
 * density it gives the parameters that made each observation. No likelihood is written anywhere, and once trained the
 * network answers for any observation at once (the inference is amortised). The method steps a minibatch at a time, so
 * the posterior of an observed `x` can be watched as it sharpens; `neuralPosterior` runs it in one call.
 */

import { valueAndGrad } from '../../autodiff/index.ts'
import { type Json, OmaiError, once } from '../../base/index.ts'
import { bijectors, inSupport, type Support } from '../../dists/index.ts'
import { type Module, mlp, type Params, ReLU, SiLU, Tanh } from '../../nn/index.ts'
import {
  applyUpdates,
  chain,
  clipByGlobalNorm,
  type GradientTransformation,
  globalNorm,
  optimisers,
  schedules,
} from '../../optim/index.ts'
import { foldIn, type Key, key as makeKey, randint } from '../../random/index.ts'
import { bool, choice, completeOption, dict, int, real } from '../../space/index.ts'
import {
  add,
  asTensor,
  concat,
  div,
  eye,
  full,
  item,
  log,
  logicalAnd,
  mean,
  mul,
  neg,
  primalOf,
  reshape,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import {
  type ChannelTable,
  type Config,
  type Contract,
  type CountSteps,
  channelSources,
  defineContract,
  defineMethod,
  divergedIfNotFinite,
  Log,
  type Method,
  type ObservableMethod,
  observableMethod,
  onlyWhen,
  type RealSteps,
  type Run,
  type RunStatus,
  session,
  stepChannels,
  type TensorSteps,
} from '../../trace/index.ts'
import { definePosterior, type Posterior } from '../posterior.ts'
import { posteriorHeads } from './heads.ts'
import { type SimulatorPairs, type SimulatorProblem, simulatePairs } from './problem.ts'

/** How parameters and observations are put on a unit scale before the network sees them. */
export interface NpeScaling {
  /** Mean and standard deviation of each parameter on its unbounded scale `[d]`. */
  readonly thetaMean: Tensor
  readonly thetaSd: Tensor
  /** Mean and standard deviation of each feature of the observation `[m]`. */
  readonly xMean: Tensor
  readonly xSd: Tensor
}

/** What the network is, so that a state alone rebuilds it. */
export interface NpeArchitecture {
  readonly inputs: number
  readonly parameters: number
  readonly layers: number
  readonly width: number
  readonly activation: string
  /** The posterior family: a value of `posteriorHeads`. */
  readonly head: Config
}

/** The state of a run of {@link neuralPosteriorMethod}. */
export interface NpeState {
  readonly params: Params
  readonly optState: unknown
  readonly step: number
  /** The mean negative log density of the last minibatch, in the parameters' own units. */
  readonly loss: number
  /** The same on the held-out pairs at the last check (NaN before the first, or without validation). */
  readonly validationLoss: number
  /** The weights with the lowest validation loss so far, their loss and step. */
  readonly best: Params
  readonly bestLoss: number
  readonly bestStep: number
  /** Checks since the validation loss last improved. */
  readonly stale: number
  /** Pairs simulated so far. */
  readonly simulations: number
  readonly scaling: NpeScaling
  readonly architecture: NpeArchitecture
}

/** A trained (or training) posterior `q(theta | x)`, for any observation. */
export interface NeuralPosterior {
  /** The parameters' names, the columns of `theta`. */
  readonly names: readonly string[]
  /** `log q(theta | x)` `[n]` of rows of parameters `[n, d]` (or one row `[d]`) at one observation. */
  logProb(theta: TensorLike, x: TensorLike): Tensor
  /** `n` draws `[n, d]` of the parameters given one observation. */
  sample(key: Key, x: TensorLike, n: number): Tensor
  /** The posterior at one observation as the library's `Posterior`, for summaries and comparisons. */
  at(x: TensorLike): Posterior
}

/** The paths a neural posterior logs. */
export type NpePath =
  | 'npe/loss'
  | 'npe/validation'
  | 'npe/gradNorm'
  | 'npe/learningRate'
  | 'npe/simulations'
  | 'npe/observed/mean'
  | 'npe/observed/sd'
  | 'npe/bank/theta'
  | 'npe/bank/x'

/** What a neural posterior run can report. */
export interface NpeChannels {
  readonly 'npe/loss': RealSteps
  readonly 'npe/validation': RealSteps
  readonly 'npe/gradNorm': RealSteps
  readonly 'npe/learningRate': RealSteps
  readonly 'npe/simulations': CountSteps
  readonly 'npe/observed/mean': TensorSteps
  readonly 'npe/observed/sd': TensorSteps
  readonly 'npe/bank/theta': TensorSteps
  readonly 'npe/bank/x': TensorSteps
}

/** The most simulated pairs the tape holds (the first ones drawn, a uniform subset of the bank). */
const BANK_ON_TAPE = 256

const npeChannels: ChannelTable<NpeChannels> = {
  'npe/loss': stepChannels.real('the mean of -log q(theta | x) over the minibatch', 'lower'),
  'npe/validation': onlyWhen(
    'validation above 0, at the steps that check it',
    stepChannels.real('the mean of -log q(theta | x) over the held-out pairs', 'lower'),
  ),
  'npe/gradNorm': stepChannels.real('the norm of the gradient of the loss before clipping', 'lower'),
  'npe/learningRate': stepChannels.real('the step size the schedule gave'),
  'npe/simulations': stepChannels.integer('the pairs simulated so far'),
  'npe/observed/mean': onlyWhen(
    'an observed x was given',
    stepChannels.float64('the posterior mean of each parameter at the observed x', 'parameters'),
  ),
  'npe/observed/sd': onlyWhen(
    'an observed x was given',
    stepChannels.float64('the posterior standard deviation of each parameter at the observed x', 'parameters'),
  ),
  'npe/bank/theta': onlyWhen(
    'at the first step, once',
    stepChannels.float64(
      `the parameters of up to ${BANK_ON_TAPE} of the simulated pairs, one in each row`,
      'pairs',
      'parameters',
    ),
  ),
  'npe/bank/x': onlyWhen(
    'at the first step, once',
    stepChannels.float64(
      'the observations of the same pairs (their summaries, when there are any), one in each row',
      'pairs',
      'features',
    ),
  ),
}

const npeContract: Contract<NpeState, NpePath> = defineContract(
  channelSources(npeChannels, {
    'npe/loss': { quantity: 'objective' },
    'npe/gradNorm': { quantity: 'stationarity' },
    'npe/learningRate': { quantity: 'step' },
  }),
)

/** What {@link neuralPosteriorMethod} takes besides the problem. */
export interface NeuralPosteriorOptions {
  /** The method's name (default `neuralPosterior`). */
  readonly name?: string
  /** One observation `[m]`: its posterior mean and sd are recorded at every step (on the tape by default). */
  readonly observed?: TensorLike
  /** Summary statistics of observations, `[n, m]` to `[n, k]`, applied before the network (default none). */
  readonly summary?: (x: Tensor) => TensorLike
  /**
   * Pairs simulated already (the rounds of a sequential run so far): the fixed set is these, in place of the
   * `simulations` the method would draw, the held-out ones the last of them (default none: the method simulates).
   */
  readonly pairs?: SimulatorPairs
}

const activations: Readonly<Record<string, () => Module>> = {
  tanh: () => new Tanh(),
  relu: () => new ReLU(),
  silu: () => new SiLU(),
}

function network(a: NpeArchitecture): { readonly module: Module; readonly outputs: number } {
  const outputs = posteriorHeads.make(completeOption(posteriorHeads, a.head)).outputs(a.parameters)
  const widths = [a.inputs, ...toFlat(full([a.layers], a.width)), outputs]
  const activation = activations[a.activation] as () => Module
  return { module: mlp(widths, { activation, key: makeKey(0) }), outputs }
}

const column = (m: Value, j: number): Value => reshape(sliceAxis(m, 1, j, j + 1), [-1])

/** Bounded parameters mapped to the whole line, with the log-Jacobian of the map back summed over each row. */
function unbounded(theta: Tensor, supports: readonly Support[]): { readonly u: Tensor; readonly logJacobian: Tensor } {
  const n = theta.shape[0] ?? 0
  let logJacobian: Value = zeros([n])
  const columns = supports.map((s, j) => {
    const x = column(theta, j)
    if (s.kind === 'real') return reshape(x, [n, 1])
    const b = bijectors.bijectorForSupport(s)
    const u = b.inverse(x)
    logJacobian = add(logJacobian, b.forwardLogDetJacobian(u))
    return reshape(u, [n, 1])
  })
  return { u: primalOf(concat(columns, 1)), logJacobian: primalOf(logJacobian) as Tensor }
}

function bounded(u: Tensor, supports: readonly Support[]): Tensor {
  const n = u.shape[0] ?? 0
  return primalOf(
    concat(
      supports.map((s, j) => {
        const x = column(u, j)
        return reshape(s.kind === 'real' ? x : bijectors.bijectorForSupport(s).forward(x), [n, 1])
      }),
      1,
    ),
  )
}

/** Observations as the network takes them before standardising: the summaries, `[n, k]`. */
function features(x: Tensor, summary: NeuralPosteriorOptions['summary']): Tensor {
  if (summary === undefined) return x
  const s = primalOf(asTensor(summary(x)))
  return reshape(s, [x.shape[0] ?? 0, -1]) as Tensor
}

/** One observation (or a batch of one) as a matrix `[1, m]`. */
function oneRow(x: TensorLike): Tensor {
  return reshape(primalOf(asTensor(x)), [1, -1]) as Tensor
}

function meanAndSd(m: Tensor): { readonly mean: Tensor; readonly sd: Tensor } {
  const n = m.shape[0] ?? 0
  const centre = div(sum(m, 0), n)
  const sd = sqrt(div(sum(square(sub(m, centre)), 0), Math.max(1, n - 1)))
  // A feature that never varies carries nothing: leave it unscaled, not divided by zero.
  return { mean: primalOf(centre) as Tensor, sd: primalOf(where(sd, sd, 1)) as Tensor }
}

interface Batch {
  readonly x: Value
  readonly z: Value
  /** What turns `-log q` of the standardised parameters into `-log q` of the parameters, per row. */
  readonly offset: Tensor
}

function standardise(pairs: SimulatorPairs, problem: SimulatorProblem, scaling: NpeScaling, s: Tensor): Batch {
  const { u, logJacobian } = unbounded(pairs.theta, problem.supports)
  return {
    x: primalOf(div(sub(s, scaling.xMean), scaling.xSd)),
    z: primalOf(div(sub(u, scaling.thetaMean), scaling.thetaSd)),
    offset: primalOf(add(logJacobian, sum(log(scaling.thetaSd)))) as Tensor,
  }
}

const rowsOf = (b: Batch, index: TensorLike): Batch => ({
  x: take(b.x, index, 0),
  z: take(b.z, index, 0),
  offset: primalOf(take(b.offset, index, 0)) as Tensor,
})

/** The mean `-log q(theta | x)` over a batch, on the standardised scale (the offset adds the change of variables). */
function negativeLogProb(a: NpeArchitecture): (params: Params, batch: Batch) => Value {
  const { module } = network(a)
  const head = posteriorHeads.make(completeOption(posteriorHeads, a.head))
  return (params, batch) =>
    neg(mean(head.logProb(module.apply(params, batch.x as never) as Value, batch.z, a.parameters)))
}

/**
 * The posterior a state holds: the weights with the lowest validation loss (the current ones when nothing has been
 * checked yet), ready to answer for any observation.
 *
 * @param problem - The problem the state was trained on (for names and supports).
 * @param state - A state of {@link neuralPosteriorMethod}.
 * @param summary - The summary statistics the method was made with, if any.
 * @param status - How the run that made the state ended, which the posterior of `at` reports (default `completed`).
 * @returns The posterior.
 * @concept simulation-based-inference
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { neuralPosteriorMethod, neuralPosteriorOf, simulatorProblem } from 'omai-engine/probprog/sbi'
 * import { normal as noise } from 'omai-engine/random'
 * import { add } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const problem = simulatorProblem({ priors: { m: normal(0, 1) }, simulate: (t, k) => add(t, noise(k, t.shape)) })
 * const s = session(neuralPosteriorMethod(problem), { mode: 'eager', steps: 2, config: { simulations: 100 } })
 * neuralPosteriorOf(problem, s.state).names // => ['m']
 * ```
 */
export function neuralPosteriorOf(
  problem: SimulatorProblem,
  state: NpeState,
  summary?: NeuralPosteriorOptions['summary'],
  status: RunStatus = 'completed',
): NeuralPosterior {
  const a = state.architecture
  const { module } = network(a)
  const head = posteriorHeads.make(completeOption(posteriorHeads, a.head))
  const params = Number.isFinite(state.bestLoss) ? state.best : state.params
  const { thetaMean, thetaSd, xMean, xSd } = state.scaling
  const d = a.parameters
  const outputsAt = (x: TensorLike): Value => {
    const s = features(oneRow(x), summary)
    if (s.shape[1] !== a.inputs)
      throw new OmaiError('shape', `neuralPosterior: the observation must give ${a.inputs} features`, {
        shape: [...s.shape],
      })
    return module.apply(params, primalOf(div(sub(s, xMean), xSd)) as never) as Value
  }
  const sample = (key: Key, x: TensorLike, n: number): Tensor => {
    const z = head.law(outputsAt(x), d).sample(key, n)
    return bounded(primalOf(add(mul(z, thetaSd), thetaMean)), problem.supports)
  }
  const logProb = (theta: TensorLike, x: TensorLike): Tensor => {
    const t = reshape(primalOf(asTensor(theta)), [-1, d]) as Tensor
    const n = t.shape[0] ?? 0
    let inside: Value = full([n], 1, { dtype: 'bool' })
    for (const [j, s] of problem.supports.entries()) inside = logicalAnd(inside, inSupport(s, column(t, j)))
    const { u, logJacobian } = unbounded(t, problem.supports)
    const z = primalOf(div(sub(u, thetaMean), thetaSd))
    const out = outputsAt(x)
    const tiled = take(out, zeros([n], { dtype: 'int32' }), 0)
    const lp = sub(sub(head.logProb(tiled, z, d), sum(log(thetaSd))), logJacobian)
    return primalOf(where(inside, lp, Number.NEGATIVE_INFINITY))
  }
  const at = (x: TensorLike): Posterior => {
    const observation = oneRow(x)
    const bySite = (draws: Tensor): Record<string, Tensor> =>
      Object.fromEntries(problem.names.map((name, j) => [name, primalOf(column(draws, j))]))
    return definePosterior({
      form: 'variational',
      engine: 'neuralPosterior',
      sites: problem.names,
      status,
      diagnostics: {
        steps: state.step,
        simulations: state.simulations,
        validationLoss: Number.isFinite(state.bestLoss) ? state.bestLoss : null,
      },
      sampler: (key, n) => bySite(sample(key, observation, n)),
      logProb: (values) =>
        item(
          logProb(
            concat(
              problem.names.map((name) => reshape(asTensor(values[name] as TensorLike), [1])),
              0,
            ),
            observation,
          ),
        ),
    })
  }
  return { names: problem.names, logProb, sample, at }
}

/** The posterior mean and sd at one observation: in closed form for unbounded parameters, from draws otherwise. */
function momentsAt(
  problem: SimulatorProblem,
  state: NpeState,
  params: Params,
  observed: Tensor,
  module: Module,
): { readonly mean: Tensor; readonly sd: Tensor } {
  const a = state.architecture
  const head = posteriorHeads.make(completeOption(posteriorHeads, a.head))
  const { thetaMean, thetaSd, xMean, xSd } = state.scaling
  const out = module.apply(params, primalOf(div(sub(observed, xMean), xSd)) as never) as Value
  const law = head.law(out, a.parameters)
  if (problem.supports.every((s) => s.kind === 'real')) {
    const m = law.moments()
    const d = a.parameters
    const variance = sum(mul(m.covariance, eye(d)), 1)
    return {
      mean: primalOf(add(mul(m.mean, thetaSd), thetaMean)),
      sd: primalOf(mul(sqrt(variance), thetaSd)),
    }
  }
  // The same draws of the base noise at every step, so that the curves move only when the network does.
  const draws = bounded(primalOf(add(mul(law.sample(makeKey(1), 1000), thetaSd), thetaMean)), problem.supports)
  return meanAndSd(draws)
}

interface Data {
  readonly scaling: NpeScaling
  readonly train: Batch
  readonly held: Batch
  readonly nTrain: number
  readonly nHeld: number
  /** The first pairs, for the tape: parameters `[k, d]` and features `[k, m]`. */
  readonly bank: { readonly theta: Tensor; readonly x: Tensor }
}

const lossOf = (value: Value, batch: Batch): number => item(add(primalOf(value), mean(batch.offset)))

/**
 * Neural posterior estimation as a steppable method: each step takes the gradient of `-log q(theta | x)` on a
 * minibatch of simulated pairs and moves the network. The loss and the held-out loss are on the tape, and at the first
 * step the first 256 simulated pairs (a uniform subset of the bank); with an observed `x`, so are the posterior mean and
 * sd at it, step by step. `neuralPosteriorOf(problem, state)` is the posterior a state holds. The run stops early
 * (`converged`) once the held-out loss has not improved in `patience` checks. The defaults (4,000 simulations, patience
 * 40) put the posterior sd of a five-observation Gaussian mean within about 15% of the exact one over seeds; fewer
 * simulations or less patience are faster and rougher.
 *
 * Knobs: the network (`layers`, `width`, `activation`), the posterior family (`head`), `simulations` (a fixed set of
 * pairs, or with `online` a fresh batch at every step, the set then only fixing the scaling and the held-out pairs),
 * `batchSize`, `optimiser`, `schedule`, `learningRate`, `clip`, `validation`, `checkEvery` and `patience`.
 *
 * @param problem - The prior and the simulator.
 * @param options - A name, an observation to watch and summary statistics.
 * @returns The method.
 * @concept simulation-based-inference
 * @index estimator Neural posterior estimation: a network learns p(parameters | observation) from simulations.
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { neuralPosteriorMethod, simulatorProblem } from 'omai-engine/probprog/sbi'
 * import { normal as noise } from 'omai-engine/random'
 * import { add } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const problem = simulatorProblem({ priors: { m: normal(0, 1) }, simulate: (t, k) => add(t, noise(k, t.shape)) })
 * const run = session(neuralPosteriorMethod(problem), { mode: 'eager', steps: 3, config: { simulations: 200 } })
 * run.status // => 'completed'
 * run.state.simulations // => 200
 * ```
 */
export function neuralPosteriorMethod(
  problem: SimulatorProblem,
  options: NeuralPosteriorOptions = {},
): ObservableMethod<Method<NpeState, Config, NpePath>, NpeChannels> {
  const d = problem.names.length
  const { summary } = options
  const observed = options.observed === undefined ? undefined : features(oneRow(options.observed), summary)
  const method = defineMethod<NpeState, Config, NpePath>({
    name: options.name ?? 'neuralPosterior',
    config: dict({
      layers: int(1, 8, { default: 2, label: 'hidden layers' }),
      width: int(2, 512, { log: true, default: 32, label: 'width' }),
      activation: choice(['tanh', 'relu', 'silu'], { default: 'tanh', label: 'activation' }),
      head: posteriorHeads.space,
      simulations: int(20, 1_000_000, { log: true, default: 4000, label: 'simulations' }),
      online: bool({ default: false, label: 'fresh simulations each step' }),
      batchSize: int(1, 4096, { log: true, default: 100, label: 'batch size' }),
      optimiser: { ...optimisers.space, default: 'adam' },
      schedule: { ...schedules.space, default: 'constant' },
      learningRate: real(1e-5, 1, { log: true, default: 0.01, label: 'learning rate' }),
      clip: real(0, 1000, { default: 5, label: 'gradient clip', description: '0 leaves the gradient as it is' }),
      validation: real(0, 0.5, { default: 0.1, label: 'held-out share' }),
      checkEvery: int(1, 10_000, { default: 25, label: 'steps between checks' }),
      patience: int(0, 10_000, {
        default: 40,
        label: 'patience',
        description: 'checks without improvement before the run stops; 0 never stops early',
      }),
    }),
    // The bank at the first step, and the posterior at the observation whenever one is given.
    defaults: {
      'npe/loss': Log(),
      'npe/validation': Log(),
      'npe/bank/theta': Log({ detail: 'full' }),
      'npe/bank/x': Log({ detail: 'full' }),
      ...(observed === undefined
        ? {}
        : { 'npe/observed/mean': Log({ detail: 'full' }), 'npe/observed/sd': Log({ detail: 'full' }) }),
    },
    contract: npeContract,
    make: (config, key) => {
      const simulations = config['simulations'] as number
      const online = config['online'] as boolean
      const batchSize = config['batchSize'] as number
      const clip = config['clip'] as number
      const share = config['validation'] as number
      const checkEvery = config['checkEvery'] as number
      const patience = config['patience'] as number
      const head = config['head'] as Config
      const schedule = schedules.make(completeOption(schedules, config['schedule']))(config['learningRate'] as number)
      const base = optimisers.make(completeOption(optimisers, config['optimiser']))(schedule)
      const optimiser = (clip > 0 ? chain(clipByGlobalNorm(clip), base) : base) as GradientTransformation<unknown>
      const given = options.pairs
      const total = given?.theta.shape[0] ?? simulations
      const nHeld = share > 0 ? Math.max(2, Math.floor(share * total)) : 0
      const nTrain = total - nHeld

      // The fixed pairs come from the method's key, so a state restored elsewhere trains on the same ones.
      const data = once((): Data => {
        const pairs = given ?? simulatePairs(problem, foldIn(key, 0), simulations)
        const s = features(pairs.x, summary)
        const thetaScale = meanAndSd(unbounded(pairs.theta, problem.supports).u)
        const xScale = meanAndSd(s)
        const scaling = { thetaMean: thetaScale.mean, thetaSd: thetaScale.sd, xMean: xScale.mean, xSd: xScale.sd }
        const all = standardise(pairs, problem, scaling, s)
        const part = (from: number, to: number): Batch => ({
          x: primalOf(sliceAxis(all.x, 0, from, to)),
          z: primalOf(sliceAxis(all.z, 0, from, to)),
          offset: primalOf(sliceAxis(all.offset, 0, from, to)) as Tensor,
        })
        const shown = Math.min(BANK_ON_TAPE, total)
        const bank = {
          theta: primalOf(sliceAxis(pairs.theta, 0, 0, shown)) as Tensor,
          x: primalOf(sliceAxis(s, 0, 0, shown)) as Tensor,
        }
        return { scaling, train: part(0, nTrain), held: part(nTrain, total), nTrain, nHeld, bank }
      })
      const fresh = (k: Key, scaling: NpeScaling): Batch => {
        const pairs = simulatePairs(problem, k, batchSize)
        return standardise(pairs, problem, scaling, features(pairs.x, summary))
      }

      return {
        name: 'neuralPosterior',
        config: config as unknown as Json,
        init: (k) => {
          const { scaling } = data()
          const architecture: NpeArchitecture = {
            inputs: scaling.xMean.shape[0] ?? 0,
            parameters: d,
            layers: config['layers'] as number,
            width: config['width'] as number,
            activation: config['activation'] as string,
            head,
          }
          const params = network(architecture).module.initParams(foldIn(k, 0))
          return {
            params,
            optState: optimiser.init(params),
            step: 0,
            loss: Number.NaN,
            validationLoss: Number.NaN,
            best: params,
            bestLoss: Number.POSITIVE_INFINITY,
            bestStep: 0,
            stale: 0,
            simulations: given === undefined ? simulations : 0,
            scaling,
            architecture,
          }
        },
        step: (s, ctx) => {
          const set = data()
          if (s.step === 0) {
            ctx.log('npe/bank/theta', set.bank.theta)
            ctx.log('npe/bank/x', set.bank.x)
          }
          const batch = online
            ? fresh(ctx.key, s.scaling)
            : rowsOf(set.train, randint(ctx.key, [Math.min(batchSize, set.nTrain)], 0, set.nTrain))
          const objective = negativeLogProb(s.architecture)
          const { value, grad } = valueAndGrad((p: Params) => objective(p, batch))(s.params)
          const update = optimiser.update(grad as Params, s.optState, s.params)
          const params = applyUpdates(s.params, update.updates) as Params
          const step = s.step + 1
          const loss = lossOf(value, batch)
          let { validationLoss, best, bestLoss, bestStep, stale } = s
          ctx.log('npe/loss', loss)
          if (ctx.wants('npe/gradNorm')) ctx.log('npe/gradNorm', item(globalNorm(grad as Params)))
          if (ctx.wants('npe/learningRate')) ctx.log('npe/learningRate', schedule(s.step))
          if (set.nHeld > 0 && step % checkEvery === 0) {
            validationLoss = lossOf(objective(params, set.held), set.held)
            ctx.log('npe/validation', validationLoss)
            if (validationLoss < bestLoss) {
              best = params
              bestLoss = validationLoss
              bestStep = step
              stale = 0
            } else stale += 1
          }
          const simulated = s.simulations + (online ? batchSize : 0)
          ctx.log('npe/simulations', simulated)
          const next = {
            ...s,
            params,
            optState: update.state,
            step,
            loss,
            validationLoss,
            best,
            bestLoss,
            bestStep,
            stale,
            simulations: simulated,
          }
          if (observed !== undefined && (ctx.wants('npe/observed/mean') || ctx.wants('npe/observed/sd'))) {
            const at = momentsAt(problem, next, params, observed, network(next.architecture).module)
            ctx.log('npe/observed/mean', at.mean)
            ctx.log('npe/observed/sd', at.sd)
          }
          return next
        },
        done: (s) => {
          if (s.step === 0) return undefined
          return divergedIfNotFinite(s.loss) ?? (patience > 0 && s.stale >= patience ? 'converged' : undefined)
        },
        reason: (_s, _t, status: RunStatus) =>
          status === 'converged' ? `the held-out loss has not improved in ${patience} checks` : undefined,
      }
    },
  })
  return observableMethod(method, npeChannels)
}

/** The options of {@link neuralPosterior}. */
export interface NeuralPosteriorFitOptions extends NeuralPosteriorOptions {
  /** Knobs of {@link neuralPosteriorMethod} over its defaults. */
  readonly config?: Partial<Config>
  /** The most steps to take (default 3000); the run stops sooner once the held-out loss stops improving. */
  readonly steps?: number
  /** The seed of the run (default 0). */
  readonly seed?: number
}

/** The slots given in part (`{ kind: 'gaussian' }`) with the rest of their knobs at the defaults. */
function completeSlots(config: Partial<Config>): Partial<Config> {
  const out: Record<string, Config[string]> = { ...(config as Config) }
  const { head, optimiser, schedule } = out
  if (head !== undefined) out['head'] = completeOption(posteriorHeads, head)
  if (optimiser !== undefined) out['optimiser'] = completeOption(optimisers, optimiser)
  if (schedule !== undefined) out['schedule'] = completeOption(schedules, schedule)
  return out
}

/** What {@link neuralPosterior} returns: the trained posterior and the run that made it. */
export interface NeuralPosteriorFit extends NeuralPosterior {
  readonly state: NpeState
  readonly status: RunStatus
  /** The tape of the fit. */
  readonly run: Run
}

/**
 * Train a neural posterior and return it: `q(theta | x)` for any observation.
 *
 * @param problem - The prior and the simulator.
 * @param options - Knobs, the step budget, the seed, an observation to watch and summary statistics.
 * @returns The posterior, the final state, the status and the run.
 * @concept simulation-based-inference
 * @index function Train a neural posterior on a simulator and sample it for any observation.
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { neuralPosterior, simulatorProblem } from 'omai-engine/probprog/sbi'
 * import { key, normal as noise } from 'omai-engine/random'
 * import { add } from 'omai-engine/tensor'
 * const problem = simulatorProblem({ priors: { m: normal(0, 1) }, simulate: (t, k) => add(t, noise(k, t.shape)) })
 * const fit = neuralPosterior(problem, { steps: 3, config: { simulations: 200 } })
 * fit.sample(key(0), [1], 5).shape // => [5, 1]
 * ```
 */
export function neuralPosterior(
  problem: SimulatorProblem,
  options: NeuralPosteriorFitOptions = {},
): NeuralPosteriorFit {
  const method = neuralPosteriorMethod(problem, options)
  const s = session(method, {
    mode: 'eager',
    steps: options.steps ?? 3000,
    ...(options.seed === undefined ? {} : { seed: options.seed }),
    ...(options.config === undefined ? {} : { config: completeSlots(options.config) }),
  })
  return {
    ...neuralPosteriorOf(problem, s.state, options.summary, s.status as RunStatus),
    state: s.state,
    status: s.status as RunStatus,
    run: s.run(),
  }
}
