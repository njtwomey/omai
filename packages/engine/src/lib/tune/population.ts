/**
 * Population-based training (Jaderberg et al. 2017) as a steppable algorithm: a population of members trained side by
 * side, each with its own hyperparameters, where every few steps the weaker members copy a stronger one (exploit) and
 * then change their hyperparameters (explore). The hyperparameters are found while the parameters are trained, so a run
 * is a training schedule rather than a single setting. Every state holds the parameters, the hyperparameters and the
 * scores of all members, the ranking the exploit saw, where each member's parameters come from, and the exploit and
 * explore events of the step. Also the toy problem of the paper's Figure 2, whose optimum and whose failure under grid
 * search are known.
 */

import { beats, type Json, OmaiError } from '../base/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import {
  add,
  arange,
  item,
  maximum,
  mean,
  mul,
  reshape,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  toFlat,
  unstack,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  tallyOf,
  valueTypes,
} from '../trace/index.ts'
import type { StudyDirection } from './study.ts'

/**
 * What a population is trained on: the parameters every member starts from, one training step of a member under its
 * hyperparameters, the score that exploit ranks by, and how hyperparameters are drawn and changed. Members are
 * single tensors: the parameters of any shape, the hyperparameters a vector.
 *
 * @index structure A problem for population-based training: parameters, a training step, a score, hyperparameters.
 */
export interface PbtProblem {
  /** The parameters every member starts from. */
  readonly theta: Tensor
  /** Whether a higher score is better (the default) or a lower one. */
  readonly direction?: StudyDirection
  /** One training step of a member: its next parameters from its parameters, its hyperparameters and a key. */
  readonly train: (theta: Tensor, h: Tensor, key: Key) => Tensor
  /** The score of a member's parameters, the evaluation that exploit ranks by (NaN for a member that failed). */
  readonly score: (theta: Tensor, key: Key) => number
  /** What training itself climbs, shown beside the score when the problem has one. */
  readonly surrogate?: (theta: Tensor, h: Tensor) => number
  /** The hyperparameters of member `member` of a population of `size` at the start. */
  readonly initial: (member: number, size: number, key: Key) => Tensor
  /** A draw from the prior of the hyperparameters, for `explore: 'resample'`. */
  readonly sample: (key: Key) => Tensor
  /** A perturbation of hyperparameters, for `explore: 'perturb'`. */
  readonly perturb: (h: Tensor, key: Key) => Tensor
}

/** Options of {@link pbtToyProblem}. */
export interface PbtToyOptions {
  /** The gradient step size alpha (default 0.05). */
  readonly stepSize?: number
  /** The standard deviation of the perturbation of each hyperparameter (default 0.1). */
  readonly noise?: number
}

/**
 * The toy problem of Jaderberg et al. (2017), Figure 2: maximise Q(theta) = 1.2 - theta_0^2 - theta_1^2 when training
 * can only climb the surrogate Qhat(theta | h) = 1.2 - h_0 theta_0^2 - h_1 theta_1^2 by gradient steps
 * theta <- theta + alpha grad Qhat, with h the hyperparameters. Two members start at theta = (0.9, 0.9) with h = (1, 0)
 * and (0, 1) (a larger population starts from draws of the prior, uniform on the unit square): trained apart, each can
 * move one coordinate only and stalls at Q = 1.2 - 0.81 = 0.39, while with exploit they take turns, each copying the
 * other's solution and moving the coordinate its own h allows, and reach the optimum Q = 1.2. Explore perturbs each
 * h_j by normal noise, kept at or above 0.
 *
 * @param options - The step size and the standard deviation of the perturbation.
 * @returns The problem.
 * @throws OmaiError with code `value` for a step size that is not positive or a negative noise.
 * @concept population-based-training
 * @reference Jaderberg et al. (2017), Population based training of neural networks, Figure 2.
 * @index function The toy problem of the PBT paper's Figure 2.
 * @example
 * ```ts
 * import { pbtToyProblem } from 'omai-engine/tune'
 * import { key } from 'omai-engine/random'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const problem = pbtToyProblem()
 * const next = problem.train(tensor([0.9, 0.9]), tensor([1, 0]), key(0))
 * toFlat(next) // => [0.81, 0.9]
 * Math.abs(problem.score(next, key(0)) + 0.2661) < 1e-12 // => true
 * ```
 */
export function pbtToyProblem(options: PbtToyOptions = {}): PbtProblem {
  const stepSize = options.stepSize ?? 0.05
  const noise = options.noise ?? 0.1
  if (!(stepSize > 0)) throw new OmaiError('value', 'pbtToyProblem: stepSize must be positive')
  if (!(noise >= 0)) throw new OmaiError('value', 'pbtToyProblem: noise must not be negative')
  return {
    theta: tensor([0.9, 0.9]),
    direction: 'maximize',
    // The gradient of the surrogate is (-2 h_0 theta_0, -2 h_1 theta_1), so a step multiplies theta by 1 - 2 alpha h.
    train: (theta, h) => mul(theta, sub(1, mul(h, 2 * stepSize))) as Tensor,
    score: (theta) => item(sub(1.2, sum(square(theta)))),
    surrogate: (theta, h) => item(sub(1.2, sum(mul(h, square(theta))))),
    initial: (member, size, key) =>
      size === 2 ? tensor(member === 0 ? [1, 0] : [0, 1]) : (uniform(key, [2]) as Tensor),
    sample: (key) => uniform(key, [2]) as Tensor,
    perturb: (h, key) => maximum(add(h, mul(normal(key, h.shape), noise)), 0) as Tensor,
  }
}

/** Options of {@link populationBasedTrainingAlgorithm}. */
export interface PbtOptions {
  /** The number of members (default 2). */
  readonly population?: number
  /**
   * How members exploit: `'truncation'` (default), each member of the bottom fraction copies one drawn uniformly from
   * the top fraction; `'tournament'`, each member meets another drawn at random and copies it if it scores better;
   * `'none'`, never (with `explore: 'none'` too the members are trained apart).
   */
  readonly exploit?: 'truncation' | 'tournament' | 'none'
  /**
   * How a member that exploited explores: `'perturb'` (default) through the problem's perturbation, `'resample'` from
   * its prior, `'none'` not at all. With `exploit: 'none'` every member explores when it is ready.
   */
  readonly explore?: 'perturb' | 'resample' | 'none'
  /** The training steps between exploit and explore, the paper's ready criterion (default 4). */
  readonly readyInterval?: number
  /** The fraction of the population in the top and in the bottom for truncation, at most half (default 0.2). */
  readonly fraction?: number
  /**
   * What a member copies when it exploits: only its source's parameters (`'weights'`, default: the toy of Figure 2,
   * where the weaker worker copies the solution of the better one and keeps its own update direction), or the
   * parameters and the hyperparameters (`'all'`, as in the experiments of the paper).
   */
  readonly inherit?: 'weights' | 'all'
}

/**
 * One exploit or explore event: the member it happened to, whom it copied, the scores the ranking saw and its
 * hyperparameters before and after.
 *
 * @index structure A population-based training event: a member copied another or changed its hyperparameters.
 */
export interface PbtEvent {
  readonly member: number
  /** `'exploit'`: the member copied `source`; `'explore'`: its hyperparameters changed. */
  readonly kind: 'exploit' | 'explore'
  /** The member copied from (exploit only). */
  readonly source?: number
  /** The member's score when the ranking saw it. */
  readonly score: number
  /** The source's score (exploit only). */
  readonly sourceScore?: number
  readonly before: readonly number[]
  readonly after: readonly number[]
}

/** A state of {@link populationBasedTrainingAlgorithm}. */
export interface PbtState {
  /** Training steps taken. */
  readonly t: number
  /** The parameters of the members, one row each (the rows have the shape of the problem's parameters). */
  readonly theta: Tensor
  /** The hyperparameters of the members, one row each. */
  readonly h: Tensor
  /** The members' scores after this step's exploit (a copy has its source's score). */
  readonly scores: Tensor
  /** What training climbs, for each member under its own hyperparameters (NaN for a problem without one). */
  readonly surrogates: Tensor
  /** The members from best to worst by the scores the ranking saw (a NaN score is last, ties go to the lower member). */
  readonly ranking: readonly number[]
  /** For each member, the member of the start whose parameters it descends from, through the copies. */
  readonly lineage: readonly number[]
  /** The best score and the member that has it (an infinity and -1 while no score is a number). */
  readonly best: number
  readonly bestMember: number
  /** Whether this step ended with exploit and explore. */
  readonly ready: boolean
  /** This step's events, in the order they happened. */
  readonly events: readonly PbtEvent[]
  /** Exploits and explores since the start. */
  readonly exploits: number
  readonly explores: number
  /** The scores computed so far, by whether they were numbers. */
  readonly tally: CandidateTally
}

/** What {@link populationBasedTrainingAlgorithm} writes. */
export interface PbtChannels {
  readonly best: RealSteps
  readonly mean: RealSteps
  readonly exploits: CountSteps
  readonly explores: CountSteps
  readonly scores: TensorSteps<'float64'>
  readonly theta: TensorSteps<'float64'>
  readonly h: TensorSteps<'float64'>
  readonly surrogates: TensorSteps<'float64'>
  /** The exploit and explore events of a step, as JSON. */
  readonly events: Stepped<readonly Json[]>
}

/**
 * The channels of {@link populationBasedTrainingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pbtChannels } from 'omai-engine/tune'
 * Object.keys(pbtChannels) // => ['best', 'mean', 'exploits', 'explores', 'scores', 'theta', 'h', 'surrogates', 'events']
 * ```
 */
export const pbtChannels: ChannelTable<PbtChannels> = {
  best: stepChannels.real('the best score in the population'),
  mean: stepChannels.real('the mean of the scores that are numbers'),
  exploits: stepChannels.integer('members that copied another since the start'),
  explores: stepChannels.integer('changes of hyperparameters since the start'),
  scores: stepChannels.float64('the score of each member', 'members'),
  theta: stepChannels.float64('the parameters of each member, one row each', 'members', 'parameters'),
  h: stepChannels.float64('the hyperparameters of each member, one row each', 'members', 'hyperparameters'),
  surrogates: stepChannels.float64('what training climbs, for each member under its own hyperparameters', 'members'),
  events: stepChannel('the exploit and explore events of a step', valueTypes.json()),
}

/** The score as a number to maximise: NaN stays NaN, a minimised score changes sign. */
function directed(score: number, direction: StudyDirection): number {
  return direction === 'maximize' ? score : -score
}

/**
 * Population-based training (Jaderberg et al. 2017) as an `Algorithm`. Each step trains every member one step under
 * its own hyperparameters and scores it. Every `readyInterval` steps the members are ready together: with
 * `exploit: 'truncation'` each member of the bottom fraction by score copies a member drawn uniformly from the top
 * fraction (its parameters, and with `inherit: 'all'` its hyperparameters too) and then explores, perturbing its
 * hyperparameters or resampling them from the prior. A member whose score is NaN ranks below every number, so it is
 * the first to be replaced and never the source of a copy; a source with no score is not copied. A state holds the
 * parameters, hyperparameters and scores of every member, the ranking, the lineage of each member's parameters and the
 * events of the step, so a trace draws the trajectories and the copies. Keys: step t trains member i with
 * `foldIn(foldIn(stepKey, 0), i)`, scores it with `foldIn(foldIn(stepKey, 1), i)`, draws its source with
 * `foldIn(foldIn(stepKey, 2), i)` and explores with `foldIn(foldIn(stepKey, 3), i)`; the initial hyperparameters
 * of member i come from `foldIn(key, i)`.
 *
 * @param problem - The problem (the toy of the paper's Figure 2 is {@link pbtToyProblem}).
 * @param options - Population, exploit, explore, ready interval, fraction and what a copy inherits.
 * @returns The algorithm; it has no end of its own, so give it a step budget.
 * @throws OmaiError with code `value` for a population below 2, a ready interval that is not a positive whole number
 *   or a fraction outside (0, 0.5].
 * @concept population-based-training
 * @reference Jaderberg et al. (2017), Population based training of neural networks.
 * @index algorithm Population-based training: members copy stronger ones, then perturb their hyperparameters.
 * @example
 * ```ts
 * import { populationBasedTrainingAlgorithm, pbtToyProblem } from 'omai-engine/tune'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const { state } = runAlgorithm(populationBasedTrainingAlgorithm(pbtToyProblem()), { maxSteps: 100, seed: 0 })
 * state.best > 1.199 // => true
 * state.exploits > 0 // => true
 * ```
 */
export function populationBasedTrainingAlgorithm(
  problem: PbtProblem,
  options: PbtOptions = {},
): Algorithm<PbtState, keyof PbtChannels> {
  const population = options.population ?? 2
  const exploit = options.exploit ?? 'truncation'
  const explore = options.explore ?? 'perturb'
  const readyInterval = options.readyInterval ?? 4
  const fraction = options.fraction ?? 0.2
  const inherit = options.inherit ?? 'weights'
  const direction = problem.direction ?? 'maximize'
  const where = 'populationBasedTrainingAlgorithm'
  if (!(Number.isInteger(population) && population >= 2))
    throw new OmaiError('value', `${where}: the population needs at least 2 members`)
  if (!(Number.isInteger(readyInterval) && readyInterval >= 1))
    throw new OmaiError('value', `${where}: readyInterval must be a positive whole number`)
  if (!(fraction > 0 && fraction <= 0.5)) throw new OmaiError('value', `${where}: fraction must lie in (0, 0.5]`)
  const group = Math.min(Math.floor(population / 2), Math.ceil(fraction * population - 1e-12))
  const size = problem.theta.shape.reduce((a, n) => a * n, 1)
  const members = toFlat(arange(population))

  const surrogatesOf = (theta: readonly Tensor[], h: readonly Tensor[]): Tensor =>
    tensor(theta.map((th, i) => (problem.surrogate === undefined ? Number.NaN : problem.surrogate(th, h[i] as Tensor))))

  const summary = (scores: readonly number[]): { best: number; bestMember: number } => {
    let bestMember = -1
    for (const [i, v] of scores.entries())
      if (
        !Number.isNaN(v) &&
        (bestMember < 0 || beats(directed(v, direction), directed(scores[bestMember] as number, direction)))
      )
        bestMember = i
    const none = direction === 'maximize' ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY
    return { best: bestMember < 0 ? none : (scores[bestMember] as number), bestMember }
  }

  const stateOf = (
    t: number,
    theta: readonly Tensor[],
    h: readonly Tensor[],
    scores: readonly number[],
    rest: Pick<PbtState, 'ranking' | 'lineage' | 'ready' | 'events' | 'exploits' | 'explores' | 'tally'>,
  ): PbtState => ({
    t,
    theta: stack(theta) as Tensor,
    h: stack(h) as Tensor,
    scores: tensor(scores),
    surrogates: surrogatesOf(theta, h),
    ...summary(scores),
    ...rest,
  })

  return {
    name: 'population-based-training',
    config: { population, exploit, explore, readyInterval, fraction, inherit, direction },
    schema: channels({
      metrics: {
        best: {
          description: pbtChannels.best.description,
          direction: direction === 'maximize' ? 'higher' : 'lower',
          quantity: 'objective',
        },
        mean: { description: pbtChannels.mean.description },
        exploits: { description: pbtChannels.exploits.description },
        explores: { description: pbtChannels.explores.description },
      },
      tensors: {
        scores: { role: 'state', description: pbtChannels.scores.description, shape: [population] },
        theta: { role: 'state', description: pbtChannels.theta.description, shape: [population, size] },
        h: { role: 'state', description: pbtChannels.h.description, shape: [population, 'hyperparameters'] },
        surrogates: { role: 'state', description: pbtChannels.surrogates.description, shape: [population] },
      },
      messages: { events: { description: pbtChannels.events.description } },
    }),
    init: (key) => {
      const h = members.map((i) => problem.initial(i, population, foldIn(key, i)))
      const theta = members.map(() => problem.theta)
      const scores = theta.map((th, i) => problem.score(th, foldIn(foldIn(key, population), i)))
      return stateOf(0, theta, h, scores, {
        ranking: rankOf(scores),
        lineage: members,
        ready: false,
        events: [],
        exploits: 0,
        explores: 0,
        tally: tallyOf(scores),
      })
    },
    step: (s, ctx) => {
      const t = s.t + 1
      const ready = t % readyInterval === 0
      const rows = unstack(s.h) as Tensor[]
      const trained = (unstack(s.theta) as Tensor[]).map((th, i) =>
        problem.train(th, rows[i] as Tensor, foldIn(foldIn(ctx.key, 0), i)),
      )
      const scored = trained.map((th, i) => problem.score(th, foldIn(foldIn(ctx.key, 1), i)))
      const ranking = rankOf(scored)
      const exploits = new Map<number, PbtEvent>()
      // The members that act when the population is ready, in the order they act.
      let acting: readonly number[] = []
      if (ready && exploit === 'none') acting = members
      if (ready && exploit !== 'none') {
        const pick = (i: number): number => {
          const u = toFlat(uniform(foldIn(foldIn(ctx.key, 2), i), [1]))[0] ?? 0
          if (exploit === 'truncation') return ranking[Math.min(group - 1, Math.floor(u * group))] as number
          const other = Math.min(population - 2, Math.floor(u * (population - 1)))
          return other >= i ? other + 1 : other
        }
        const copying = exploit === 'truncation' ? ranking.slice(population - group) : members
        const exploiting: number[] = []
        for (const i of copying) {
          const j = pick(i)
          const [mine, theirs] = [scored[i] as number, scored[j] as number]
          // Truncation copies from the top whatever the scores (ties included), a tournament a better member, and a
          // source with no score is never copied.
          if (
            Number.isNaN(theirs) ||
            (exploit === 'tournament' && !beats(directed(theirs, direction), directed(mine, direction)))
          )
            continue
          exploiting.push(i)
          exploits.set(i, {
            member: i,
            kind: 'exploit',
            source: j,
            score: mine,
            sourceScore: theirs,
            before: toFlat(rows[i] as Tensor),
            after: toFlat(inherit === 'all' ? (rows[j] as Tensor) : (rows[i] as Tensor)),
          })
        }
        acting = exploiting
      }
      const from = members.map((i) => exploits.get(i)?.source ?? i)
      const h = (inherit === 'all' ? from : members).map((j) => rows[j] as Tensor)
      const explores = new Map<number, PbtEvent>()
      if (explore !== 'none') {
        for (const i of acting) {
          const k = foldIn(foldIn(ctx.key, 3), i)
          const before = toFlat(h[i] as Tensor)
          h[i] = explore === 'perturb' ? problem.perturb(h[i] as Tensor, k) : problem.sample(k)
          explores.set(i, {
            member: i,
            kind: 'explore',
            score: scored[i] as number,
            before,
            after: toFlat(h[i] as Tensor),
          })
        }
      }
      const events = acting.flatMap((i) => [exploits.get(i), explores.get(i)].filter((e) => e !== undefined))
      return stateOf(
        t,
        unstack(take(stack(trained), from, 0)) as Tensor[],
        h,
        members.map((i) => scored[from[i] as number] as number),
        {
          ranking,
          lineage: members.map((i) => s.lineage[from[i] as number] as number),
          ready,
          events,
          exploits: s.exploits + exploits.size,
          explores: s.explores + explores.size,
          tally: tallyOf(scored, s.tally),
        },
      )
    },
    tally: (s) => s.tally,
    observe: (s): ObservationOf<PbtChannels> => {
      const finite = toFlat(s.scores).filter((v) => !Number.isNaN(v))
      return {
        metrics: {
          best: s.best,
          mean: finite.length === 0 ? Number.NaN : item(mean(tensor(finite))),
          exploits: s.exploits,
          explores: s.explores,
        },
        tensors: {
          scores: { role: 'state', value: s.scores },
          theta: { role: 'state', value: reshape(s.theta, [population, size]) as Tensor },
          h: { role: 'state', value: s.h },
          surrogates: { role: 'state', value: s.surrogates },
        },
        ...(s.events.length === 0 ? {} : { messages: [{ kind: 'events', payload: stateToJson(s.events) as Json }] }),
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as PbtState,
  }

  function rankOf(scores: readonly number[]): number[] {
    return members.slice().sort((a, b) => {
      const sa = directed(scores[a] as number, direction)
      const sb = directed(scores[b] as number, direction)
      if (beats(sa, sb)) return -1
      if (beats(sb, sa)) return 1
      return a - b
    })
  }
}
