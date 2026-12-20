/**
 * Truncated sequential neural posterior estimation (TSNPE; Deistler, Goncalves and Macke 2022): neural posterior
 * estimation in rounds, aimed at one observation. The first round trains on pairs drawn from the prior. Each later round
 * draws its parameters from the prior truncated to the region where the last round's posterior at the observation is
 * highest (the region that holds all but a `truncation` share of it), simulates them, and trains a new network on every
 * pair simulated so far (the paper's algorithm 1). Inside the region the truncated prior, and so the mixture of every
 * round's draws, is the prior up to a constant, so the network learns the posterior at the observation there and needs
 * no density-ratio correction; the simulations go where the observation is.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import { foldIn, key as makeKey } from '../../random/index.ts'
import { dict, int, real } from '../../space/index.ts'
import { quantile } from '../../stats/index.ts'
import {
  asTensor,
  concat,
  greaterEqual,
  item,
  mean,
  nonzero,
  primalOf,
  sliceAxis,
  std,
  type Tensor,
  type TensorLike,
  take,
} from '../../tensor/index.ts'
import {
  type ChannelTable,
  type Config,
  type Contract,
  type CountSteps,
  channelSources,
  defineContract,
  defineMethod,
  Log,
  type Method,
  type ObservableMethod,
  observableMethod,
  type RealSteps,
  type RunStatus,
  session,
  stepChannels,
  type TensorSteps,
} from '../../trace/index.ts'
import {
  type NeuralPosterior,
  type NeuralPosteriorOptions,
  type NpeState,
  neuralPosteriorMethod,
  neuralPosteriorOf,
} from './npe.ts'
import { type SimulatorPairs, type SimulatorProblem, simulatePairs } from './problem.ts'

/** The state of a sequential run: the rounds done and the last round's network. */
export interface SequentialNpeState {
  /** Rounds trained so far. */
  readonly round: number
  /** The last round's neural posterior state (none before the first round). */
  readonly npe?: NpeState
  /** Every pair simulated so far, over all rounds: each round trains on all of them. */
  readonly pairs?: SimulatorPairs
  /** The log density at the observation above which a parameter is kept for the next round. */
  readonly threshold: number
  /** The share of prior draws that fell inside the last truncation (1 in the first round). */
  readonly acceptance: number
  /** Pairs simulated over all rounds. */
  readonly simulations: number
  /** How the last round's training ended. */
  readonly roundStatus: RunStatus
  /** Why the run cannot go on (a round that diverged, a region too small to sample), once it cannot. */
  readonly failure?: string
}

/** The paths a sequential neural posterior logs. */
export type SequentialNpePath =
  | 'tsnpe/observed/mean'
  | 'tsnpe/observed/sd'
  | 'tsnpe/bank/theta'
  | 'tsnpe/acceptance'
  | 'tsnpe/validation'
  | 'tsnpe/simulations'

/** What a sequential neural posterior run can report. */
export interface SequentialNpeChannels {
  readonly 'tsnpe/observed/mean': TensorSteps
  readonly 'tsnpe/observed/sd': TensorSteps
  readonly 'tsnpe/bank/theta': TensorSteps
  readonly 'tsnpe/acceptance': RealSteps
  readonly 'tsnpe/validation': RealSteps
  readonly 'tsnpe/simulations': CountSteps
}

/** The most parameters of a round the tape holds (the first ones drawn, a uniform subset of the round). */
const BANK_ON_TAPE = 256
/** Draws of the posterior that place the truncation, and of the prior that measure its share. */
const PROBE_DRAWS = 4000
/** The smallest share of the prior a truncation may keep: below it, rejection costs too many draws. */
const MIN_ACCEPTANCE = 1e-3

const tsnpeChannels: ChannelTable<SequentialNpeChannels> = {
  'tsnpe/observed/mean': stepChannels.float64('the posterior mean of each parameter at the observation', 'parameters'),
  'tsnpe/observed/sd': stepChannels.float64(
    'the posterior standard deviation of each parameter at the observation',
    'parameters',
  ),
  'tsnpe/bank/theta': stepChannels.float64(
    `the parameters of up to ${BANK_ON_TAPE} of the round's simulated pairs, one in each row`,
    'pairs',
    'parameters',
  ),
  'tsnpe/acceptance': stepChannels.real("the share of the prior inside the round's truncation"),
  'tsnpe/validation': stepChannels.real('the best held-out loss of the round', 'lower'),
  'tsnpe/simulations': stepChannels.integer('the pairs simulated over all rounds'),
}

const tsnpeContract: Contract<SequentialNpeState, SequentialNpePath> = defineContract(
  channelSources(tsnpeChannels, { 'tsnpe/validation': { quantity: 'objective' } }),
)

/** What {@link sequentialNeuralPosteriorMethod} takes besides the problem. */
export interface SequentialNeuralPosteriorOptions {
  /** The method's name (default `sequentialNeuralPosterior`). */
  readonly name?: string
  /** The observation `[m]` the rounds aim at. */
  readonly observed: TensorLike
  /** Summary statistics of observations, `[n, m]` to `[n, k]`, applied before the network (default none). */
  readonly summary?: NeuralPosteriorOptions['summary']
}

/** The rows of a matrix whose entry in `mask` is true. */
const rowsWhere = (m: Tensor, mask: Tensor): Tensor => take(m, nonzero(mask)[0] ?? [], 0) as Tensor

/**
 * The prior truncated to where the posterior at `observed` has a log density of at least `threshold`, by rejection: each
 * try draws enough for `n` at the share measured, and the draws kept are stacked until there are `n`.
 */
function truncated(
  problem: SimulatorProblem,
  posterior: NeuralPosterior,
  observed: Tensor,
  threshold: number,
  acceptance: number,
): SimulatorProblem {
  const { joint: _drawnTogether, ...rest } = problem
  return {
    ...rest,
    samplePrior: (key, n) => {
      const kept: Tensor[] = []
      let have = 0
      for (let attempt = 0; have < n; attempt++) {
        if (attempt >= 50)
          throw new OmaiError('value', 'sequentialNeuralPosterior: the truncated prior gave too few draws in 50 tries')
        const draws = problem.samplePrior(foldIn(key, attempt), Math.ceil((1.2 * (n - have)) / acceptance) + 16)
        const inside = primalOf(greaterEqual(posterior.logProb(draws, observed), threshold)) as Tensor
        const rows = rowsWhere(draws, inside)
        kept.push(rows)
        have += rows.shape[0] ?? 0
      }
      return sliceAxis(concat(kept, 0), 0, 0, n) as Tensor
    },
  }
}

/**
 * Truncated sequential neural posterior estimation as a steppable method: each step is one round. A round draws its
 * parameters from the prior (the first) or from the prior truncated to the highest-density region of the last round's
 * posterior at the observation (the region that holds all but `truncation` of it), simulates `simulations` pairs and
 * trains a neural posterior on them and on the pairs of every round before to its end (at most `steps` steps, with the early stop of the neural posterior).
 * The tape holds, per round, the posterior mean and sd at the observation, up to 256 of the round's parameters, the share
 * of the prior the truncation keeps, the round's best held-out loss and the simulations so far. The run ends
 * `completed` after `rounds` rounds, and `diverged` when a round diverges or the truncation keeps less than a thousandth
 * of the prior (rejection would cost too many draws). `sequentialNeuralPosteriorOf(problem, state)` is the posterior a
 * state holds: unlike a single round's, it is meant for the observation the rounds aimed at, not for any `x`.
 *
 * Knobs: `rounds`, `simulations` (per round), `truncation`, `steps` (per round), and the knobs of
 * {@link neuralPosteriorMethod} for the network of each round.
 *
 * @param problem - The prior and the simulator.
 * @param options - The observation, a name and summary statistics.
 * @returns The method.
 * @concept simulation-based-inference
 * @index estimator Sequential neural posterior estimation: rounds of simulations aimed at one observation (TSNPE).
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { sequentialNeuralPosteriorMethod, simulatorProblem } from 'omai-engine/probprog/sbi'
 * import { normal as noise } from 'omai-engine/random'
 * import { add } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const problem = simulatorProblem({ priors: { m: normal(0, 1) }, simulate: (t, k) => add(t, noise(k, t.shape)) })
 * const method = sequentialNeuralPosteriorMethod(problem, { observed: [0.5] })
 * const run = session(method, { mode: 'eager', steps: 2, config: { rounds: 2, simulations: 200, steps: 20 } })
 * run.status // => 'completed'
 * run.state.simulations // => 400
 * ```
 */
export function sequentialNeuralPosteriorMethod(
  problem: SimulatorProblem,
  options: SequentialNeuralPosteriorOptions,
): ObservableMethod<Method<SequentialNpeState, Config, SequentialNpePath>, SequentialNpeChannels> {
  const { summary } = options
  const observed = primalOf(asTensor(options.observed)) as Tensor
  const npeOptions = { observed, ...(summary === undefined ? {} : { summary }) }
  const network = neuralPosteriorMethod(problem, npeOptions).config.spaces
  const own = ['rounds', 'truncation', 'steps']
  const method = defineMethod<SequentialNpeState, Config, SequentialNpePath>({
    name: options.name ?? 'sequentialNeuralPosterior',
    config: dict({
      ...network,
      simulations: int(20, 1_000_000, { log: true, default: 1000, label: 'simulations per round' }),
      rounds: int(1, 100, { default: 4, label: 'rounds' }),
      truncation: real(1e-8, 0.5, {
        log: true,
        default: 1e-4,
        label: 'truncation',
        description: "the share of the last round's posterior left outside the region the next round draws from",
      }),
      steps: int(1, 1_000_000, { log: true, default: 3000, label: 'steps per round' }),
    }),
    defaults: {
      'tsnpe/observed/mean': Log({ detail: 'full' }),
      'tsnpe/observed/sd': Log({ detail: 'full' }),
      'tsnpe/bank/theta': Log({ detail: 'full' }),
      'tsnpe/acceptance': Log(),
      'tsnpe/validation': Log(),
      'tsnpe/simulations': Log(),
    },
    contract: tsnpeContract,
    make: (config) => {
      const rounds = config['rounds'] as number
      const truncation = config['truncation'] as number
      const steps = config['steps'] as number
      const inner = Object.fromEntries(Object.entries(config).filter(([k]) => !own.includes(k))) as Config
      return {
        name: 'sequentialNeuralPosterior',
        config: config as unknown as Json,
        init: () => ({
          round: 0,
          threshold: Number.NEGATIVE_INFINITY,
          acceptance: 1,
          simulations: 0,
          roundStatus: 'completed',
        }),
        step: (s, ctx) => {
          // The region of the last round's posterior, and the share of the prior inside it.
          let threshold = Number.NEGATIVE_INFINITY
          let acceptance = 1
          let roundProblem = problem
          if (s.npe !== undefined) {
            const last = neuralPosteriorOf(problem, s.npe, summary)
            const lp = last.logProb(last.sample(foldIn(ctx.key, 1), observed, PROBE_DRAWS), observed)
            threshold = quantile(lp, truncation)
            const prior = problem.samplePrior(foldIn(ctx.key, 2), PROBE_DRAWS)
            acceptance = item(mean(greaterEqual(last.logProb(prior, observed), threshold)))
            ctx.log('tsnpe/acceptance', acceptance)
            if (acceptance < MIN_ACCEPTANCE)
              return {
                ...s,
                threshold,
                acceptance,
                failure: `the truncation keeps ${acceptance} of the prior, below ${MIN_ACCEPTANCE}: rejection would take too many draws`,
              }
            roundProblem = truncated(problem, last, observed, threshold, acceptance)
          } else ctx.log('tsnpe/acceptance', 1)
          // The round's pairs join those of the rounds before, and the network learns from all of them (the paper's
          // algorithm 1): inside the region every round's draws are the prior up to a constant.
          const n = config['simulations'] as number
          const fresh = simulatePairs(roundProblem, foldIn(ctx.key, 3), n)
          const pairs =
            s.pairs === undefined
              ? fresh
              : {
                  theta: primalOf(concat([s.pairs.theta, fresh.theta], 0)) as Tensor,
                  x: primalOf(concat([s.pairs.x, fresh.x], 0)) as Tensor,
                }
          ctx.log('tsnpe/bank/theta', sliceAxis(fresh.theta, 0, 0, Math.min(BANK_ON_TAPE, n)) as Tensor)
          const run = session(neuralPosteriorMethod(roundProblem, { ...npeOptions, pairs }), {
            mode: 'eager',
            steps,
            key: foldIn(ctx.key, 0),
            config: inner,
          })
          const npe = run.state
          const roundStatus = run.status as RunStatus
          const simulations = s.simulations + n + npe.simulations
          ctx.log('tsnpe/validation', npe.bestLoss)
          ctx.log('tsnpe/simulations', simulations)
          const next = { round: s.round + 1, npe, pairs, threshold, acceptance, simulations, roundStatus }
          if (roundStatus === 'diverged' || roundStatus === 'failed')
            return { ...next, failure: `round ${s.round + 1} ended ${roundStatus}` }
          const posterior = neuralPosteriorOf(problem, npe, summary)
          // The same draws of the network's noise every round, so the curves move only when the posterior does.
          const draws = posterior.sample(makeKey(1), observed, 1000)
          ctx.log('tsnpe/observed/mean', primalOf(mean(draws, 0)) as Tensor)
          ctx.log('tsnpe/observed/sd', primalOf(std(draws, 0)) as Tensor)
          return next
        },
        done: (s) => (s.failure !== undefined ? 'diverged' : s.round >= rounds ? 'completed' : undefined),
        reason: (s, _t, status: RunStatus) =>
          s.failure ?? (status === 'completed' && s.round >= rounds ? `all ${rounds} rounds ran` : undefined),
      }
    },
  })
  return observableMethod(method, tsnpeChannels)
}

/**
 * The posterior a sequential run's state holds, at the observation it aimed at (its last round's network).
 *
 * @param problem - The prior and the simulator the run was made over.
 * @param state - A state of the run after at least one round.
 * @param summary - The summary statistics the run used, if any.
 * @returns The posterior.
 * @throws OmaiError with code `value` for a state before the first round.
 * @concept simulation-based-inference
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { sequentialNeuralPosteriorMethod, sequentialNeuralPosteriorOf, simulatorProblem } from 'omai-engine/probprog/sbi'
 * import { key, normal as noise } from 'omai-engine/random'
 * import { add } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const problem = simulatorProblem({ priors: { m: normal(0, 1) }, simulate: (t, k) => add(t, noise(k, t.shape)) })
 * const method = sequentialNeuralPosteriorMethod(problem, { observed: [0.5] })
 * const run = session(method, { mode: 'eager', steps: 1, config: { rounds: 1, simulations: 200, steps: 20 } })
 * sequentialNeuralPosteriorOf(problem, run.state).sample(key(0), [0.5], 5).shape // => [5, 1]
 * ```
 */
export function sequentialNeuralPosteriorOf(
  problem: SimulatorProblem,
  state: SequentialNpeState,
  summary?: NeuralPosteriorOptions['summary'],
): NeuralPosterior {
  if (state.npe === undefined) throw new OmaiError('value', 'sequentialNeuralPosteriorOf: no round has run yet')
  return neuralPosteriorOf(problem, state.npe, summary, state.failure === undefined ? state.roundStatus : 'diverged')
}
