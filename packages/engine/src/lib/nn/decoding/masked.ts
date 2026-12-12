/**
 * Decoding of a sequence in parallel by unmasking: a decoder (MaskGIT, absorbing-state discrete diffusion) starts from
 * a fully masked sequence and reveals some positions each round, as many as the schedule says. `maskSchedule` gives the
 * schedule as the number of positions still masked after each round; `maskedDecode` runs the loop around any model
 * that predicts every position from the sequence so far.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, gumbel, type Key, uniform } from '../../random/index.ts'
import {
  add,
  arange,
  argmax,
  argsort,
  asTensor,
  cast,
  ceil,
  clip,
  cos,
  div,
  exp,
  floor,
  full,
  item,
  less,
  log,
  logicalAnd,
  logicalNot,
  logSoftmax,
  maximum,
  min,
  mul,
  nonzero,
  oneHot,
  pow,
  reshape,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  tri,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'

/**
 * How the share of positions still masked falls with the share decoded so far, gamma(r) for r in [0, 1], with
 * gamma(0) = 1 and gamma(1) = 0: 'cosine' cos(pi r / 2) (MaskGIT's default), 'linear' 1 - r, 'square' 1 - r^2, 'cube'
 * 1 - r^3, or a function.
 */
export type MaskFraction = 'cosine' | 'linear' | 'square' | 'cube' | ((r: number) => number)

/** How {@link maskSchedule} turns a share still masked into a count: rounded up, or to the nearest (halves up). */
export type MaskRounding = 'ceil' | 'nearest'

/**
 * The number of positions still masked after each round of a parallel decoder: ceil(gamma(t / T) n) after round t of T,
 * made to fall by at least one every round (when T is at most n) and to end at zero, so every round reveals something
 * and the last reveals the rest. With more rounds than positions it only never rises.
 *
 * @param schedule - gamma, by name or as a function of the decoded share.
 * @param n - The number of positions.
 * @param rounds - The number of rounds T.
 * @param options - `rounding` of gamma(t / T) n: `'ceil'` (default, MaskGIT's) or `'nearest'`.
 * @returns The masked count after each round, an int32 tensor `[T]` ending in 0.
 * @throws OmaiError with code `value` unless `n` and `rounds` are positive integers.
 * @concept parallel-decoding
 * @index function Masked positions left after each round of a MaskGIT-style parallel decoder.
 * @example
 * ```ts
 * import { maskSchedule } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(maskSchedule('linear', 10, 5)) // => [8, 6, 4, 2, 0]
 * toArray(maskSchedule('cosine', 16, 4)) // => [15, 12, 7, 0]
 * toArray(maskSchedule('cosine', 12, 6, { rounding: 'nearest' })) // => [11, 10, 8, 6, 3, 0]
 * ```
 */
export function maskSchedule(
  schedule: MaskFraction,
  n: number,
  rounds: number,
  options: { readonly rounding?: MaskRounding } = {},
): Value {
  if (!Number.isInteger(n) || n < 1 || !Number.isInteger(rounds) || rounds < 1)
    throw new OmaiError('value', `maskSchedule: need positive integers, got n = ${n} and rounds = ${rounds}`)
  const k = arange(1, rounds + 1)
  const r = div(k, rounds)
  const gamma =
    typeof schedule === 'function'
      ? tensor(toFlat(r).map(schedule))
      : schedule === 'cosine'
        ? cos(mul(r, Math.PI / 2))
        : schedule === 'linear'
          ? sub(1, r)
          : schedule === 'square'
            ? sub(1, pow(r, 2))
            : schedule === 'cube'
              ? sub(1, pow(r, 3))
              : (() => {
                  throw new OmaiError('value', `maskSchedule: unknown schedule ${String(schedule)}`)
                })()
  // Targets as counts (the epsilon keeps cos(pi / 2) = 6e-17 from rounding up to one; the other keeps a half going up).
  const share = mul(gamma, n)
  const target = clip(options.rounding === 'nearest' ? floor(add(share, 0.5 + 1e-9)) : ceil(sub(share, 1e-9)), 0, n)
  // m_t = max(d (T - t), min(m_{t-1} - d, target_t)) with d = 1 when every round can reveal one. With u_t = m_t + d t
  // this is u_t = max(d T, min(u_{t-1}, target_t + d t)), a running minimum: the minimum over the rounds up to t.
  const d = rounds <= n ? 1 : 0
  const shifted = reshape(add(target, mul(k, d)), [1, rounds])
  const upTo = min(where(tri(rounds), shifted, n), 1)
  return cast(sub(maximum(upTo, d * rounds), mul(k, d)), 'int32')
}

/** Which positions a round of {@link maskedDecode} keeps: the most confident ones, or random ones. */
export type MaskedSelection = 'confidence' | 'random'

/** Options of {@link maskedDecode}. */
export interface MaskedDecodeOptions {
  /** The number of positions. */
  readonly length: number
  /** The number of rounds T. */
  readonly rounds: number
  /** The share still masked as a function of the share decoded (default 'cosine'). */
  readonly schedule?: MaskFraction
  /** Keep the most confident drawn tokens (MaskGIT, default) or random ones (absorbing-state discrete diffusion). */
  readonly selection?: MaskedSelection
  /**
   * The scale of the Gumbel noise added to the log-confidence when ranking, annealed as `temperature (1 - t / T)` so the
   * last round is exact (default 0: pure ranking by confidence).
   */
  readonly temperature?: number
  /** Randomness for the draws, the noise and the random selection. */
  readonly key: Key
  /** What `predict` returns: 'probabilities' (default) or 'logits' (any real scores; softmax is taken). */
  readonly output?: 'probabilities' | 'logits'
  /** The token that stands for a masked position in what `predict` is given (default -1). */
  readonly maskToken?: number
}

/** One round of a masked decode: the sequence after it, the positions it fixed and the confidence of the tokens it fixed. */
export interface MaskedDecodeRound {
  /** The tokens after the round, `[length]`, the mask token at positions still masked. */
  readonly tokens: Tensor<'int32'>
  /** The positions fixed in this round, ascending. */
  readonly fixed: Tensor<'int32'>
  /** The probability the model gave the token drawn at each fixed position, in the order of `fixed`. */
  readonly confidence: Tensor
}

/** A masked decode: round 0 (all masked) and then each round, and the finished sequence. */
export interface MaskedDecoding {
  readonly rounds: readonly MaskedDecodeRound[]
  /** The tokens after the last round. */
  readonly tokens: Tensor<'int32'>
}

/**
 * Decode a sequence in parallel by unmasking (MaskGIT, Chang et al., 2022). Starting from every position masked, each
 * round asks `predict` for the distribution at every position given the tokens fixed so far, draws a token at each
 * masked position, scores the draws by the log-probability of the drawn token (plus Gumbel noise of scale
 * `temperature (1 - t / T)`), keeps the best so that `maskSchedule` many positions stay masked, and masks the rest again.
 * With `selection: 'random'` the kept positions are chosen at random, which is the reverse process of absorbing-state
 * discrete diffusion. The number of positions fixed in each round depends on the schedule alone.
 *
 * @param predict - Maps the tokens `[length]` (int32, the mask token where masked) and a bool tensor of the masked
 *   positions to a `[length, vocabulary]` tensor of probabilities (or logits, by `output`) for every position.
 * @param options - Length, rounds, schedule, selection rule, noise temperature, key and mask token.
 * @returns Round 0 and then one entry per round (tokens, positions fixed, their confidence), and the final tokens.
 * @throws OmaiError with code `value` unless `length` and `rounds` are positive integers, and with code `shape` when
 *   `predict` does not return `[length, vocabulary]`.
 * @concept parallel-decoding
 * @index function MaskGIT-style parallel decoding by unmasking: schedule, confidence or random selection.
 * @example
 * ```ts
 * import { maskedDecode } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { toArray, tensor } from 'omai-engine/tensor'
 * // A model that is sure of token 1 at every position.
 * const sure = () => tensor([[0, 1], [0, 1], [0, 1], [0, 1]])
 * const out = maskedDecode(sure, { length: 4, rounds: 2, schedule: 'linear', key: key(0) })
 * toArray(out.tokens) // => [1, 1, 1, 1]
 * out.rounds.length // => 3
 * ```
 */
export function maskedDecode(
  predict: (tokens: Tensor<'int32'>, masked: Tensor<'bool'>) => TensorLike,
  options: MaskedDecodeOptions,
): MaskedDecoding {
  const n = options.length
  const rounds = options.rounds
  if (!Number.isInteger(n) || n < 1 || !Number.isInteger(rounds) || rounds < 1)
    throw new OmaiError('value', `maskedDecode: length and rounds must be positive integers, got ${n} and ${rounds}`)
  const selection = options.selection ?? 'confidence'
  const temperature = options.temperature ?? 0
  const maskToken = options.maskToken ?? -1
  const left = toFlat(maskSchedule(options.schedule ?? 'cosine', n, rounds))
  let tokens = cast(full([n], maskToken), 'int32') as Tensor<'int32'>
  let masked = cast(full([n], 1), 'bool') as Tensor<'bool'>
  const history: MaskedDecodeRound[] = [
    { tokens, fixed: cast(zeros([0]), 'int32') as Tensor<'int32'>, confidence: zeros([0]) },
  ]
  for (let t = 1; t <= rounds; t++) {
    const k = foldIn(options.key, t)
    const raw = asTensor(predict(tokens, masked) as never) as Tensor
    if (raw.shape.length !== 2 || raw.shape[0] !== n)
      throw new OmaiError(
        'shape',
        `maskedDecode: predict must return [${n}, vocabulary], got [${raw.shape.join(', ')}]`,
      )
    const vocabulary = raw.shape[1] as number
    const logp = options.output === 'logits' ? logSoftmax(raw) : log(maximum(raw, 1e-12))
    // The draw at every position, by the Gumbel-max trick, and the log-probability of the drawn token.
    const draw = argmax(add(logp, gumbel(foldIn(k, 0), [n, vocabulary])), 1)
    const logConfidence = sum(mul(logp, oneHot(draw, vocabulary)), 1)
    const scale = temperature * (1 - t / rounds)
    const score =
      selection === 'random'
        ? uniform(foldIn(k, 2), [n])
        : scale > 0
          ? add(logConfidence, mul(gumbel(foldIn(k, 1), [n]), scale))
          : logConfidence
    // Only masked positions compete; the `keep` best of them are fixed.
    const keep = item(sum(cast(masked, 'float64'))) - (left[t - 1] as number)
    const order = argsort(where(masked, score, Number.NEGATIVE_INFINITY), 0, true)
    const chosen = logicalAnd(masked, less(argsort(order), keep)) as Tensor<'bool'>
    tokens = where(chosen, draw, tokens) as unknown as Tensor<'int32'>
    masked = logicalAnd(masked, logicalNot(chosen)) as Tensor<'bool'>
    const [fixed] = nonzero(chosen) as [Tensor<'int32'>]
    history.push({ tokens, fixed, confidence: take(exp(logConfidence), fixed, 0) as Tensor })
  }
  return { rounds: history, tokens }
}
