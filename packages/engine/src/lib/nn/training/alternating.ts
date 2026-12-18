/**
 * Training several modules against one another: `alternatingAlgorithm` steps any list of players (a module, its
 * optimiser and its loss, which may read every player's parameters) through a schedule of rounds, with each player's
 * loss and gradient norm on the tape; `ganAlgorithm` is the generator and discriminator (or critic) pair on top of it,
 * with the discriminator stepped `nCritic` times per generator step, the objectives of `losses/generative` (minimax,
 * non-saturating, Wasserstein, hinge, least squares), the gradient penalty of WGAN-GP, the zero-centred R1 and R2
 * penalties (lazily if asked), conditional GANs (concatenated label, projection or auxiliary classifier) and the
 * discriminator's accuracy, the Wasserstein estimate and generated samples as tracks; `modeCoverage` measures how many modes of a known mixture
 * the samples reach. One round is one session step. The single-module trainer of the learn base is
 * `training/fit.ts`; this is its counterpart for alternating objectives.
 */

import { valueAndGrad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import {
  crossEntropy,
  discriminatorLoss,
  type GanObjective,
  generatorLoss,
  gradientPenalty,
  r1Penalty,
} from '../../losses/index.ts'
import {
  modeCoverage as densityModeCoverage,
  type ModeCoverageOptions,
  type ModeCoverageTruth,
} from '../../metrics/index.ts'
import { applyUpdates, type GradientTransformation, globalNorm } from '../../optim/index.ts'
import { foldIn, type Key, normal } from '../../random/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  concat,
  greater,
  item,
  less,
  mean,
  mod,
  mul,
  oneHot,
  primalOf,
  reshape,
  retain,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  treeLeaves,
  treeMap,
  type Value,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type MetricChannel,
  onlyWhen,
  type RealSteps,
  type ScalarSource,
  type StepContext,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  type TraceSchema,
  tensor as tensorSource,
  valueTypes,
  withContract,
} from '../../trace/index.ts'
import { concreteTree, type Module, type Params } from '../module/module.ts'

/** What a player's loss may use besides its own parameters: applying any player's module with its buffers and a key. */
export interface PlayerScope {
  /** Apply the module of a player to an input with the given parameters (training mode, the step's key, the buffers). */
  apply(name: string, params: Params, x: Value): Value
  /** A key for this player's step (interpolation points, noise). */
  readonly key: Key
  /** The updates this player has taken before this one (0 at its first), for a term applied every k-th update. */
  readonly updates: number
}

/** One participant: a module, the optimiser that trains it, and the loss it minimises. */
export interface Player<B> {
  readonly name: string
  readonly module: Module<Value, Value>
  readonly optimizer: GradientTransformation
  /**
   * The loss of this player's parameters `own` given the current parameters of every player (`all`, with `own` in its
   * place, so a loss differentiates through its own parameters only) and the batch of this substep.
   */
  loss(own: Params, all: Readonly<Record<string, Params>>, batch: B, scope: PlayerScope): Value
}

/** One entry of the schedule: a player and how many consecutive updates it takes in the round. */
export interface ScheduleEntry {
  readonly player: string
  readonly times?: number
}

const hasTrainable = (mask: Params): boolean => treeLeaves(mask).some((m) => item(m) !== 0)

/** The state of an alternating run. */
export interface AlternatingState {
  readonly params: Readonly<Record<string, Params>>
  readonly buffers: Readonly<Record<string, Params>>
  readonly optStates: Readonly<Record<string, unknown>>
  /** Rounds completed. */
  readonly round: number
  /** Updates taken by each player. */
  readonly updates: Readonly<Record<string, number>>
  /** Each player's loss and gradient norm at its last update. */
  readonly losses: Readonly<Record<string, number>>
  readonly gradNorms: Readonly<Record<string, number>>
}

/** The paths every alternating run logs for players `N`. */
export type AlternatingPath<N extends string> = `player/${N}/loss` | `player/${N}/gradNorm` | 'schedule/round'

/** What an {@link alternatingAlgorithm} run writes for players `N`, a value per round. */
export type AlternatingChannels<N extends string> = Readonly<Record<AlternatingPath<N>, RealSteps>>

/**
 * The channels of an {@link alternatingAlgorithm} run over players of these names, for `observedRun`. A player with
 * nothing to train writes none of its own. Spread a table of the `extra` tracks beside it.
 *
 * @param players - The names of the players.
 * @returns The table.
 * @example
 * ```ts
 * import { alternatingChannels } from 'omai-engine/nn'
 * Object.keys(alternatingChannels(['a'])) // => ['player/a/loss', 'player/a/gradNorm', 'schedule/round']
 * ```
 */
export function alternatingChannels<const N extends string>(
  players: readonly N[],
): ChannelTable<AlternatingChannels<N>> {
  const own = players.flatMap((n) => [
    [`player/${n}/loss`, stepChannels.real(`the loss of player ${n} at its last update`, 'lower')] as const,
    [`player/${n}/gradNorm`, stepChannels.real(`the norm of the gradient of player ${n}`)] as const,
  ])
  const round = ['schedule/round', stepChannels.real('rounds completed')] as const
  // The names are the players', which `fromEntries` forgets.
  return Object.fromEntries([...own, round]) as ChannelTable<AlternatingChannels<N>>
}

/** Options of {@link alternatingAlgorithm}. */
export interface AlternatingOptions<B, N extends string, K extends string> {
  readonly name?: string
  readonly players: readonly (Player<B> & { readonly name: N })[]
  /** What each round does, in order (default: every player once, in the order given). */
  readonly schedule?: readonly ScheduleEntry[]
  /** A fresh batch for a substep, from a key. */
  readonly batch: (key: Key) => B
  readonly rounds: number
  /** Extra tracks computed from the state after each round. */
  readonly extra?: (state: AlternatingState, ctx: StepContext<AlternatingPath<N> | K>) => void
}

/** What {@link ganAlgorithm} writes. */
export interface GanChannels {
  readonly 'player/discriminator/loss': RealSteps
  readonly 'player/discriminator/gradNorm': RealSteps
  readonly 'player/generator/loss': RealSteps
  readonly 'player/generator/gradNorm': RealSteps
  readonly 'schedule/round': RealSteps
  readonly 'gan/discriminatorAccuracy': RealSteps
  readonly 'gan/wasserstein': RealSteps
  readonly 'gan/penalty': RealSteps
  readonly 'gan/r1': RealSteps
  readonly 'gan/r2': RealSteps
  readonly 'gan/modesHit': RealSteps
  readonly 'gan/highQuality': RealSteps
  readonly 'gan/modeCounts': TensorSteps<'float64'>
  readonly 'gan/samples': TensorSteps<'float64'>
}

const MODE_COUNTS = 'the high-quality generated samples at each mode'

/**
 * The channels of {@link ganAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ganChannels } from 'omai-engine/nn/training'
 * Object.keys(ganChannels).length // => 14
 * ```
 */
export const ganChannels: ChannelTable<GanChannels> = {
  'player/discriminator/loss': stepChannels.real(
    'the discriminator’s (critic’s) loss at its last update, penalty included',
  ),
  'player/discriminator/gradNorm': stepChannels.real('the norm of the discriminator’s gradient'),
  'player/generator/loss': stepChannels.real('the generator’s loss at its last update'),
  'player/generator/gradNorm': stepChannels.real('the norm of the generator’s gradient'),
  'schedule/round': stepChannels.real('rounds completed'),
  'gan/discriminatorAccuracy': stepChannels.real('the discriminator’s accuracy on a fresh real and generated batch'),
  'gan/wasserstein': stepChannels.real('the critic’s estimate of the Wasserstein distance, E D(real) - E D(fake)'),
  'gan/penalty': stepChannels.real('the gradient penalty (weight included) on a fresh batch'),
  'gan/r1': stepChannels.real('the R1 penalty (gamma / 2) E |grad D(x)|^2 on a fresh batch of real samples'),
  'gan/r2': stepChannels.real('the R2 penalty (gamma / 2) E |grad D(x)|^2 on a fresh batch of generated samples'),
  'gan/modesHit': stepChannels.real('the modes of the data that the generated samples reach', 'higher'),
  'gan/highQuality': stepChannels.real('the share of generated samples that are likely under the data', 'higher'),
  'gan/modeCounts': stepChannels.float64(MODE_COUNTS, 'modes'),
  'gan/samples': stepChannels.float64(
    'generated samples from a fixed noise batch (a conditional GAN: row i has class i mod classes)',
    'n',
    '...',
  ),
}

/**
 * Train a list of modules in a schedule (the multi-module trainer): each round runs the schedule's entries in order, a
 * player taking `times` updates, each on a fresh batch and with a fresh key, on its own loss, which sees every player's
 * current parameters. Frozen parameters (`requiresGrad(false)`) stay put. The state serialises. A GAN is two players
 * with the discriminator stepped several times per generator step; actor-critic, a teacher and a student, or an
 * adversary and a defender fit the same shape.
 *
 * @param options - Players, schedule, batch source, rounds and extra tracks.
 * @returns The algorithm; one step is one round.
 * @concept alternating-optimisation
 * @index algorithm Train modules in an alternating schedule.
 * @example
 * ```ts
 * import { alternatingAlgorithm, Linear } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { sum, square } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const a = new Linear(1, 1)
 * const alg = alternatingAlgorithm({
 *   players: [{ name: 'a', module: a, optimizer: sgd({ learningRate: 0.1 }), loss: (own, _all, _b, scope) => sum(square(scope.apply('a', own, [[1]] as never))) }],
 *   batch: () => 0,
 *   rounds: 3,
 * })
 * runAlgorithm(alg, { maxSteps: 10 }).state.round // => 3
 * ```
 */
export function alternatingAlgorithm<B, N extends string, K extends string = never>(
  options: AlternatingOptions<B, N, K>,
): Algorithm<AlternatingState, keyof AlternatingChannels<N> | K> {
  const players = new Map<string, Player<B>>(options.players.map((p) => [p.name, p]))
  const schedule: readonly ScheduleEntry[] = options.schedule ?? options.players.map((p) => ({ player: p.name }))
  for (const e of schedule)
    if (!players.has(e.player)) throw new OmaiError('value', `alternatingAlgorithm: no player ${e.player}`)
  const modules = new Map<string, Module<Value, Value>>(options.players.map((p) => [p.name, p.module]))
  const names = [...players.keys()]
  const masks = new Map<string, Params>(options.players.map((p) => [p.name, p.module.trainableMask()]))
  // A player with nothing to train takes no updates (a frozen generator while a critic is fitted to it).
  const frozen = new Set<string>(
    options.players.filter((p) => !hasTrainable(masks.get(p.name) as Params)).map((p) => p.name),
  )

  // What a player has measured: its loss and gradient norm at its last update (nothing before its first one).
  const measured = (s: AlternatingState, name: string): number[] =>
    (s.updates[name] ?? 0) > 0 ? [s.losses[name] as number, s.gradNorms[name] as number] : []

  const update = (s: AlternatingState, player: Player<B>, key: Key): AlternatingState => {
    if (frozen.has(player.name)) return s
    const batch = options.batch(foldIn(key, 0))
    const captured: Record<string, Params> = {}
    const scope: PlayerScope = {
      key: foldIn(key, 1),
      updates: s.updates[player.name] ?? 0,
      apply: (name, params, x) => {
        const m = modules.get(name)
        if (m === undefined) throw new OmaiError('value', `no player ${name}`)
        return m.apply(params, x, {
          train: true,
          key: foldIn(key, 2 + names.indexOf(name)),
          buffers: captured[name] ?? s.buffers[name] ?? {},
          // The buffers outlive the differentiated call: copy out of its arena before it ends.
          onBuffers: (b) => {
            captured[name] = retain(b)
          },
        })
      },
    }
    const own = s.params[player.name] as Params
    const { value, grad } = valueAndGrad((p: Params) =>
      player.loss(p, { ...s.params, [player.name]: p }, batch, scope),
    )(own)
    const r = player.optimizer.update(grad, s.optStates[player.name], own)
    const masked = treeMap((u, m) => mul(u, m), r.updates as Params, masks.get(player.name) as Params)
    return {
      ...s,
      params: { ...s.params, [player.name]: applyUpdates(own, masked) as Params },
      buffers: { ...s.buffers, ...Object.fromEntries(Object.entries(captured).map(([k, v]) => [k, concreteTree(v)])) },
      optStates: { ...s.optStates, [player.name]: r.state },
      updates: { ...s.updates, [player.name]: (s.updates[player.name] ?? 0) + 1 },
      losses: { ...s.losses, [player.name]: item(primalOf(value)) },
      gradNorms: { ...s.gradNorms, [player.name]: item(globalNorm(grad)) },
    }
  }

  return {
    name: options.name ?? 'alternating',
    config: {
      players: names,
      schedule: schedule.map((e) => ({ player: e.player, times: e.times ?? 1 })),
      rounds: options.rounds,
    },
    init: () => ({
      params: Object.fromEntries(options.players.map((p) => [p.name, p.module.params])),
      buffers: Object.fromEntries(options.players.map((p) => [p.name, p.module.buffers])),
      optStates: Object.fromEntries(options.players.map((p) => [p.name, p.optimizer.init(p.module.params)])),
      round: 0,
      updates: Object.fromEntries(names.map((n) => [n, 0])),
      losses: Object.fromEntries(names.map((n) => [n, Number.NaN])),
      gradNorms: Object.fromEntries(names.map((n) => [n, Number.NaN])),
    }),
    step: (s, ctx) => {
      let state = s
      let sub = 0
      for (const entry of schedule) {
        const player = players.get(entry.player) as Player<B>
        for (let t = 0; t < (entry.times ?? 1); t++) state = update(state, player, foldIn(ctx.key, sub++))
      }
      state = { ...state, round: s.round + 1 }
      for (const n of names) {
        if (frozen.has(n)) continue
        ctx.log(`player/${n}/loss` as never, state.losses[n] as number)
        ctx.log(`player/${n}/gradNorm` as never, state.gradNorms[n] as number)
      }
      ctx.log('schedule/round', state.round)
      options.extra?.(state, ctx)
      return state
    },
    done: (s) =>
      divergedIfNotFinite(...names.map((n) => measured(s, n))) ?? (s.round >= options.rounds ? 'completed' : undefined),
    reason: (s, _t, status) => {
      if (status === 'completed') return `all ${options.rounds} rounds done`
      const lost =
        status === 'diverged' ? names.find((n) => divergedIfNotFinite(measured(s, n)) !== undefined) : undefined
      return lost === undefined ? undefined : `the loss or gradient norm of player ${lost} is not finite`
    },
    // A player with nothing to train writes nothing.
    schema: channels({
      metrics: {
        ...Object.fromEntries(
          names
            .filter((n) => !frozen.has(n))
            .flatMap((n): [string, MetricChannel][] => [
              [`player/${n}/loss`, { description: `the loss of player ${n} at its last update`, direction: 'lower' }],
              [`player/${n}/gradNorm`, { description: `the norm of the gradient of player ${n}`, direction: 'lower' }],
            ]),
        ),
        'schedule/round': { description: ganChannels['schedule/round'].description, quantity: 'progress' },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as AlternatingState,
  }
}

/** The players of a GAN. */
export type GanPlayer = 'generator' | 'discriminator'

/** The paths a GAN run logs besides the per-player ones. */
export type GanPath =
  | 'gan/discriminatorAccuracy'
  | 'gan/wasserstein'
  | 'gan/penalty'
  | 'gan/r1'
  | 'gan/r2'
  | 'gan/modesHit'
  | 'gan/highQuality'
  | 'gan/modeCounts'
  | 'gan/samples'

/** The paths of {@link ganAlgorithm}. */
export type GanRunPath = AlternatingPath<GanPlayer> | GanPath

// A track that only a GAN with its penalty on writes.
const penaltyTrack = (description: string, when: string): ScalarSource =>
  scalar({ description, declared: onlyWhen(when, stepChannel(description, valueTypes.real())) })

// A track that only a GAN asked for mode coverage writes.
const coverageTrack = (path: 'gan/modesHit' | 'gan/highQuality'): ScalarSource =>
  scalar({
    description: ganChannels[path].description,
    declared: onlyWhen('coverage is set', stepChannel(ganChannels[path].description, valueTypes.real())),
  })

/** What a GAN run logs. */
export const ganContract: Contract<AlternatingState, GanRunPath> = defineContract({
  'player/generator/loss': scalar({ description: ganChannels['player/generator/loss'].description }),
  'player/generator/gradNorm': scalar({ description: ganChannels['player/generator/gradNorm'].description }),
  'player/discriminator/loss': scalar({
    description: ganChannels['player/discriminator/loss'].description,
  }),
  'player/discriminator/gradNorm': scalar({ description: ganChannels['player/discriminator/gradNorm'].description }),
  'schedule/round': scalar({ description: ganChannels['schedule/round'].description, quantity: 'progress' }),
  'gan/discriminatorAccuracy': scalar({
    description: ganChannels['gan/discriminatorAccuracy'].description,
  }),
  'gan/wasserstein': scalar({
    description: ganChannels['gan/wasserstein'].description,
  }),
  'gan/penalty': penaltyTrack('the gradient penalty (weight included) on a fresh batch', 'the gradient penalty is on'),
  'gan/r1': penaltyTrack(
    'the R1 penalty (gamma / 2) E |grad D(x)|^2 on a fresh batch of real samples',
    'r1 is positive',
  ),
  'gan/r2': penaltyTrack(
    'the R2 penalty (gamma / 2) E |grad D(x)|^2 on a fresh batch of generated samples',
    'r2 is positive',
  ),
  'gan/modesHit': coverageTrack('gan/modesHit'),
  'gan/highQuality': coverageTrack('gan/highQuality'),
  'gan/modeCounts': tensorSource({
    role: 'state',
    description: MODE_COUNTS,
    shape: ['modes'],
    declared: onlyWhen('coverage is set', stepChannel(MODE_COUNTS, valueTypes.float64(['modes']))),
  }),
  'gan/samples': tensorSource({
    role: 'state',
    description: ganChannels['gan/samples'].description,
    shape: ['n', '...'],
  }),
})

/** Real samples with their class labels, what a conditional GAN's `sampleReal` returns. */
export interface LabelledSamples {
  /** The samples `[n, d]`. */
  readonly x: Value
  /** The class of each sample `[n]`, integers in `0..classes - 1`. */
  readonly y: Value
}

/** How a conditional GAN's discriminator sees the label. */
export type GanConditioning = 'concatenate' | 'projection' | 'auxiliary'

/** Options of {@link ganAlgorithm}. */
export interface GanOptions {
  /** The generator; a conditional GAN's takes `noiseDim + classes` inputs: the noise and the one-hot label. */
  readonly generator: Module<Value, Value>
  /**
   * The discriminator. Unconditional: `d` inputs, one output. Conditional, by `conditioning`: 'concatenate' takes `d +
   * classes` inputs (the sample and the one-hot label) and gives one output; 'projection' takes `d` inputs and gives
   * `1 + classes` outputs, the logit being output 0 plus output `1 + y` (the projection e_y . phi(x) of Miyato and
   * Koyama, 2018, with the label embedding the last layer's weights); 'auxiliary' takes `d` inputs and gives `1 +
   * classes` outputs, output 0 the logit and the rest the class logits of AC-GAN (Odena et al., 2017).
   */
  readonly discriminator: Module<Value, Value>
  readonly generatorOptimizer: GradientTransformation
  readonly discriminatorOptimizer: GradientTransformation
  /** The noise dimension. */
  readonly noiseDim: number
  /** Real samples `[n, ...]` from a key; for a conditional GAN, `{ x, y }` with the class of each sample. */
  readonly sampleReal: (n: number, key: Key) => Value | LabelledSamples
  readonly batchSize: number
  readonly rounds: number
  /** Default Wasserstein. */
  readonly objective?: GanObjective
  /** Discriminator updates per generator update (default 5 for Wasserstein, else 1). */
  readonly nCritic?: number
  /** Weight of the WGAN-GP gradient penalty (default 10 for Wasserstein, else 0). */
  readonly gradientPenalty?: number
  /** Weight gamma of the R1 penalty (gamma / 2) E |grad D|^2 on real samples (Mescheder et al., 2018; default 0). */
  readonly r1?: number
  /** Weight gamma of the R2 penalty, the same on generated samples (default 0). */
  readonly r2?: number
  /**
   * Lazy regularisation (StyleGAN2): apply R1 and R2 only on every k-th discriminator update, with their weights times k,
   * so the penalty costs a k-th as much and acts as strongly on average (default 1). On those updates the penalty is
   * added to the adversarial loss.
   */
  readonly regulariseEvery?: number
  /** The number of classes of a conditional GAN (default: unconditional). */
  readonly classes?: number
  /** How the discriminator sees the label of a conditional GAN (default 'concatenate'). */
  readonly conditioning?: GanConditioning
  /**
   * The labels of the generated samples of a step, `[n]` integers (default: the labels of the real batch, so every class
   * is generated as often as the data holds it). The gradient penalty is taken at interpolates carrying the real labels.
   */
  readonly sampleLabels?: (n: number, key: Key) => Value
  /** Samples used for the tracks (default 256). */
  readonly evalBatch?: number
  /** Generated samples kept per tracked round (default 256). */
  readonly sampleCount?: number
  /** Compute the tracks (accuracy, Wasserstein estimate, penalty, samples) every this many rounds (default 1). */
  readonly trackEvery?: number
  /**
   * Measure mode coverage of each tracked round's generated samples against the exact density of the data:
   * `modeCoverage` of `omai-engine/metrics`, given a generated dataset's `truth` and real points as `reference` (default:
   * not measured).
   */
  readonly coverage?: ModeCoverageOptions & { readonly truth: ModeCoverageTruth; readonly reference: TensorLike }
}

interface GanBatch {
  readonly real: Value
  /** The classes of the real samples (a conditional GAN). */
  readonly realY: Value | undefined
  readonly z: Value
  /** The classes of the generated samples (a conditional GAN). */
  readonly fakeY: Value | undefined
}

/** A sample draw with its labels, if it has any. */
interface Drawn {
  readonly x: Value
  readonly y: Value | undefined
}

const isLabelled = (r: Value | LabelledSamples): r is LabelledSamples => !('shape' in r)

/** The first output of each row, `[n]`. */
const firstColumn = (out: Value): Value => reshape(sliceAxis(out, 1, 0, 1), [-1])

/**
 * A GAN as an alternating run: the discriminator (a critic for the Wasserstein objective) takes `nCritic` updates on
 * fresh real and generated batches, with the gradient penalty at interpolates (WGAN-GP) and the zero-centred R1 and R2
 * penalties (lazily if asked) when set, then the generator takes one on the discriminator's current opinion. A conditional
 * GAN (`classes`) generates from the noise and a one-hot label and shows the discriminator the label by concatenation, by
 * projection or by an auxiliary classifier head. Logs both losses and gradient norms, the discriminator's accuracy, the
 * critic's Wasserstein estimate E D(real) - E D(fake), the penalties, generated samples from fixed noise and, with
 * `coverage`, how many modes of the data those samples reach (the check for mode collapse). Wrap the
 * discriminator's layers in `SpectralNorm` for the spectrally normalised alternative to the penalty.
 *
 * @param options - Modules, optimisers, data, objective, penalties, conditioning and schedule knobs.
 * @returns The algorithm; one step is one round.
 * @throws OmaiError with code `value` when `classes` is set and `sampleReal` returns no labels.
 * @concept generative-adversarial-networks
 * @index algorithm A GAN as an alternating run: critics, penalties (GP, R1, R2), conditioning, tracks.
 * @example
 * ```ts
 * import { ganAlgorithm, mlp } from 'omai-engine/nn'
 * import { adam } from 'omai-engine/optim'
 * import { key, normal } from 'omai-engine/random'
 * ganAlgorithm({
 *   generator: mlp([2, 8, 2], { key: key(0) }), discriminator: mlp([2, 8, 1], { key: key(1) }),
 *   generatorOptimizer: adam({ learningRate: 1e-3 }), discriminatorOptimizer: adam({ learningRate: 1e-3 }),
 *   noiseDim: 2, sampleReal: (n, k) => normal(k, [n, 2]), batchSize: 16, rounds: 1,
 * }).name // => 'gan'
 * ```
 */
export function ganAlgorithm(options: GanOptions): Algorithm<AlternatingState, keyof GanChannels> {
  const objective = options.objective ?? 'wasserstein'
  const wasserstein = objective === 'wasserstein'
  const nCritic = options.nCritic ?? (wasserstein ? 5 : 1)
  const penalty = options.gradientPenalty ?? (wasserstein ? 10 : 0)
  const [r1, r2] = [options.r1 ?? 0, options.r2 ?? 0]
  const every = Math.max(1, Math.round(options.regulariseEvery ?? 1))
  const evalN = options.evalBatch ?? 256
  const sampleN = options.sampleCount ?? 256
  const trackEvery = Math.max(1, options.trackEvery ?? 1)
  const classes = options.classes
  const conditioning = options.conditioning ?? 'concatenate'
  const code = (y: Value | undefined): Value => oneHot(y as Value, classes as number)
  const draw = (n: number, key: Key): Drawn => {
    const r = options.sampleReal(n, key)
    if (isLabelled(r)) return { x: r.x, y: classes === undefined ? undefined : r.y }
    if (classes !== undefined)
      throw new OmaiError('value', 'ganAlgorithm: classes is set, so sampleReal must return { x, y }')
    return { x: r, y: undefined }
  }
  const labelsFor = (n: number, key: Key, real: Value | undefined): Value | undefined =>
    classes === undefined ? undefined : options.sampleLabels === undefined ? real : options.sampleLabels(n, key)
  /** The generator's input: the noise, with the one-hot label of a conditional GAN. */
  const noiseOf = (z: Value, y: Value | undefined): Value => (classes === undefined ? z : concat([z, code(y)], 1))
  /** The discriminator's output at samples with labels, through an `apply` of its module. */
  const outputs = (apply: (x: Value) => Value, x: Value, y: Value | undefined): Value =>
    apply(classes !== undefined && conditioning === 'concatenate' ? concat([x, code(y)], 1) : x)
  /** The logit of the outputs of samples with labels. */
  const logit = (out: Value, y: Value | undefined): Value => {
    if (classes === undefined) return reshape(out, [-1])
    if (conditioning === 'projection')
      return add(firstColumn(out), sum(mul(sliceAxis(out, 1, 1, 1 + classes), code(y)), 1))
    return firstColumn(out)
  }
  const criticOf =
    (apply: (x: Value) => Value, y: Value | undefined) =>
    (x: Value): Value =>
      logit(outputs(apply, x, y), y)
  const classLoss = (out: Value, y: Value | undefined): Value =>
    crossEntropy(sliceAxis(out, 1, 1, 1 + (classes as number)), y as Value)
  const auxiliary = classes !== undefined && conditioning === 'auxiliary'

  const discriminator: Player<GanBatch> & { name: 'discriminator' } = {
    name: 'discriminator',
    module: options.discriminator,
    optimizer: options.discriminatorOptimizer,
    loss: (own, all, batch, scope) => {
      const apply = (x: Value): Value => scope.apply('discriminator', own, x)
      const fake = scope.apply('generator', all['generator'] as Params, noiseOf(batch.z, batch.fakeY))
      const outReal = outputs(apply, batch.real, batch.realY)
      const outFake = outputs(apply, fake, batch.fakeY)
      let l = discriminatorLoss(logit(outReal, batch.realY), logit(outFake, batch.fakeY), { objective })
      if (penalty > 0)
        l = add(l, gradientPenalty(criticOf(apply, batch.realY), batch.real, fake, { weight: penalty, key: scope.key }))
      if ((r1 > 0 || r2 > 0) && (scope.updates + 1) % every === 0) {
        if (r1 > 0) l = add(l, r1Penalty(criticOf(apply, batch.realY), batch.real, { gamma: r1 * every }))
        if (r2 > 0) l = add(l, r1Penalty(criticOf(apply, batch.fakeY), fake, { gamma: r2 * every }))
      }
      if (auxiliary) l = add(l, add(classLoss(outReal, batch.realY), classLoss(outFake, batch.fakeY)))
      return l
    },
  }
  const generator: Player<GanBatch> & { name: 'generator' } = {
    name: 'generator',
    module: options.generator,
    optimizer: options.generatorOptimizer,
    loss: (own, all, batch, scope) => {
      const fake = scope.apply('generator', own, noiseOf(batch.z, batch.fakeY))
      const out = outputs((x) => scope.apply('discriminator', all['discriminator'] as Params, x), fake, batch.fakeY)
      const l = generatorLoss(logit(out, batch.fakeY), { objective })
      return auxiliary ? add(l, classLoss(out, batch.fakeY)) : l
    },
  }
  const run = alternatingAlgorithm<GanBatch, GanPlayer, GanPath>({
    name: 'gan',
    players: [discriminator, generator],
    schedule: [{ player: 'discriminator', times: nCritic }, { player: 'generator' }],
    batch: (key) => {
      const real = draw(options.batchSize, foldIn(key, 0))
      return {
        real: real.x,
        realY: real.y,
        z: normal(foldIn(key, 1), [options.batchSize, options.noiseDim]),
        fakeY: labelsFor(options.batchSize, foldIn(key, 2), real.y),
      }
    },
    rounds: options.rounds,
    extra: (s, ctx) => {
      if (s.round % trackEvery !== 0) return
      const evalKey = foldIn(ctx.key, 1 << 20)
      const real = draw(evalN, foldIn(evalKey, 0))
      const fakeY = labelsFor(evalN, foldIn(evalKey, 3), real.y)
      const g = options.generator
      const d = options.discriminator
      const generate = (z: Value, y: Value | undefined): Value =>
        g.apply(s.params['generator'] as Params, noiseOf(z, y), {
          train: false,
          buffers: s.buffers['generator'] ?? {},
        })
      const apply = (x: Value): Value =>
        d.apply(s.params['discriminator'] as Params, x, { train: false, buffers: s.buffers['discriminator'] ?? {} })
      const fake = generate(normal(foldIn(evalKey, 1), [evalN, options.noiseDim]), fakeY)
      const dr = logit(outputs(apply, real.x, real.y), real.y)
      const df = logit(outputs(apply, fake, fakeY), fakeY)
      const midpoint = wasserstein ? (item(mean(dr)) + item(mean(df))) / 2 : 0
      ctx.log(
        'gan/discriminatorAccuracy',
        0.5 * (item(mean(cast(greater(dr, midpoint), 'float64'))) + item(mean(cast(less(df, midpoint), 'float64')))),
      )
      ctx.log('gan/wasserstein', item(sub(mean(dr), mean(df))))
      if (penalty > 0 && ctx.wants('gan/penalty')) {
        ctx.log(
          'gan/penalty',
          item(gradientPenalty(criticOf(apply, real.y), real.x, fake, { weight: penalty, key: foldIn(evalKey, 2) })),
        )
      }
      if (r1 > 0 && ctx.wants('gan/r1'))
        ctx.log('gan/r1', item(r1Penalty(criticOf(apply, real.y), real.x, { gamma: r1 })))
      if (r2 > 0 && ctx.wants('gan/r2')) ctx.log('gan/r2', item(r1Penalty(criticOf(apply, fakeY), fake, { gamma: r2 })))
      const coverage = options.coverage
      const measure =
        coverage !== undefined &&
        (ctx.wants('gan/modesHit') || ctx.wants('gan/highQuality') || ctx.wants('gan/modeCounts'))
      if (ctx.wants('gan/samples') || measure) {
        const labels = classes === undefined ? undefined : mod(arange(0, sampleN, 1, { dtype: 'int32' }), classes)
        const samples = generate(normal(foldIn(ctx.key, 0xfeed), [sampleN, options.noiseDim]), labels) as Tensor
        if (ctx.wants('gan/samples')) ctx.log('gan/samples', samples)
        if (measure) {
          const r = densityModeCoverage(samples, coverage.truth, coverage.reference, coverage)
          ctx.log('gan/modesHit', r.hit)
          ctx.log('gan/highQuality', r.precision)
          ctx.log('gan/modeCounts', r.counts)
        }
      }
    },
  })
  // The penalties that are off and coverage that was not asked for are never written, so the run does not declare them.
  const off = new Set([
    ...Object.entries({ 'gan/penalty': penalty, 'gan/r1': r1, 'gan/r2': r2 }).flatMap(([path, w]) =>
      w > 0 ? [] : [path],
    ),
    ...(options.coverage === undefined ? ['gan/modesHit', 'gan/highQuality', 'gan/modeCounts'] : []),
  ])
  const schema = withContract(run.schema as TraceSchema, ganContract)
  const declared = <T>(table: Readonly<Record<string, T>>): Record<string, T> =>
    Object.fromEntries(Object.entries(table).filter(([p]) => !off.has(p)))
  return {
    ...run,
    schema: { ...schema, metrics: declared(schema.metrics), tensors: declared(schema.tensors) },
  }
}

/** How a generated sample set covers a known mixture. */
export interface ModeCoverage {
  /** Modes with at least `minShare` of the samples assigned to them. */
  readonly covered: number
  /** Samples assigned to each mode (within `radius` of it). */
  readonly counts: readonly number[]
  /** The share of samples within `radius` of some mode. */
  readonly highQuality: number
}

/**
 * Mode coverage of generated samples against the means of a known mixture: each sample within `radius` of its nearest
 * mean is assigned to it; a mode is covered when at least `minShare` of all samples are. High-quality samples are
 * those near some mode. The standard check for mode collapse on a mixture of Gaussians.
 *
 * @param samples - Generated samples `[n, d]`.
 * @param means - The mixture's means.
 * @param radius - The distance within which a sample counts as at a mode (for example three standard deviations).
 * @param minShare - The share of samples that makes a mode covered (default 0.5 / number of modes).
 * @returns Modes covered, per-mode counts and the high-quality share.
 * @concept generative-adversarial-networks
 * @example
 * ```ts
 * import { modeCoverage } from 'omai-engine/nn'
 * modeCoverage([[0, 0], [0.1, 0], [5, 5]], [[0, 0], [5, 5]], 0.5).covered // => 2
 * ```
 */
export function modeCoverage(
  samples: Tensor | readonly (readonly number[])[],
  means: readonly (readonly number[])[],
  radius: number,
  minShare: number = 0.5 / means.length,
): ModeCoverage {
  const t = asTensor(samples as never) as Tensor
  const n = t.shape[0] ?? 0
  const d = t.shape[1] ?? 0
  const counts = means.map(() => 0)
  let near = 0
  for (let i = 0; i < n; i++) {
    let best = -1
    let bestDistance = Number.POSITIVE_INFINITY
    means.forEach((m, j) => {
      let s = 0
      for (let k = 0; k < d; k++) s += ((t.data[i * d + k] as number) - (m[k] as number)) ** 2
      if (s < bestDistance) {
        bestDistance = s
        best = j
      }
    })
    if (Math.sqrt(bestDistance) <= radius) {
      counts[best] = (counts[best] ?? 0) + 1
      near++
    }
  }
  return {
    covered: counts.filter((c) => c / Math.max(1, n) >= minShare).length,
    counts,
    highQuality: near / Math.max(1, n),
  }
}
