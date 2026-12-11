/**
 * A two-layer transformer language model with a known induction circuit, built by hand from `TransformerLM` beside
 * `plantedCopyCircuit`, to test and teach circuit analysis against: a previous-token head in block 0 and an induction head
 * in block 1 that completes a repeated sequence.
 *
 * The stream has labelled subspaces: the identity of the current token (the ordinary tokens and a beginning-of-sequence
 * token), a constant coordinate, the identity of the previous token, and the identity of the token the model predicts.
 * Block 0's head 0 is a previous-token head: its query and key read the constant coordinate on the two fastest rotary
 * pairs, so the rotary positions alone make it attend one position back, and it copies that token's identity into the
 * previous-token subspace. Block 1's head 0 is an induction head: its query reads the current token and its key the
 * previous-token subspace on slow rotary pairs, so it attends to the position just after an earlier copy of the current
 * token and writes that position's token into the output subspace; with no match it attends to the beginning-of-sequence
 * token, whose value is zero. The other head of each block and both feed-forward layers write nothing, and the unembedding
 * reads only the output subspace.
 */
import { OmaiError } from '../base/index.ts'
import { blocks, type Params } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { scatter, type Value, zeros } from '../tensor/index.ts'
import { type ResidualModel, residualModel } from './residual.ts'

/** The scores of the circuit's attention patterns and readout, before the softmax. */
export interface InductionScores {
  /** Previous-token head: weights of the two fastest rotary pairs (their sum peaks one position back). Default [20, 20]. */
  readonly previous?: readonly [number, number]
  /** Induction head: score of a key whose previous token matches the query's token (default 12). */
  readonly match?: number
  /** Induction head: score of the beginning-of-sequence token, where it looks when nothing matches (default 5). */
  readonly sink?: number
  /** Gain of the unembedding on the output subspace (default 3). */
  readonly readout?: number
}

/** Options of {@link plantedInductionCircuit}. */
export interface PlantedInductionOptions {
  /** Ordinary tokens, numbered from 0; the beginning-of-sequence token is `vocab` (default 8). */
  readonly vocab?: number
  /** Width of the residual stream, at least `3 vocab + 2`, even, with `dim / 4 >= 4 + vocab / 2` (default 32). */
  readonly dim?: number
  /** The rotary base: slow pairs barely turn over a short prompt, so they can carry content (default 1e6). */
  readonly ropeBase?: number
  readonly scores?: InductionScores
}

/** What the planted model computes. */
export interface PlantedInductionTruth {
  readonly previousTokenHead: { readonly layer: 0; readonly head: 0 }
  readonly inductionHead: { readonly layer: 1; readonly head: 0 }
  /** The beginning-of-sequence token (a prompt should start with it). */
  readonly bos: number
  /** Ordinary tokens. */
  readonly vocab: number
}

/** The planted model, its residual-stream view and its truth. */
export interface PlantedInduction {
  readonly lm: blocks.TransformerLM
  readonly model: ResidualModel
  readonly truth: PlantedInductionTruth
}

type Entry = readonly [row: number, col: number, value: number]

/** A matrix of zeros with the given entries set, built by scatter. */
const matrix = (rows: number, cols: number, entries: readonly Entry[]): Value =>
  scatter(
    zeros([rows, cols]),
    entries.map(([r, c]) => [r, c]),
    entries.map(([, , v]) => v),
  )

/**
 * The induction circuit: block 0 head 0 attends one position back and copies the token it finds, block 1 head 0 matches
 * the current token against those copies and writes the token that followed the match. Tied to nothing: the unembedding
 * is its own matrix. Weights are set by hand as the module comment describes, with the sizes of an RMS normalisation
 * with unit gains accounted for so the scores are the ones asked for.
 *
 * @param options - Vocabulary, width, rotary base and the scores of the patterns.
 * @returns The model, its residual-stream view and the heads that form the circuit.
 * @throws OmaiError with code `value` when the width cannot hold the subspaces or the content pairs.
 * @concept mechanistic-interpretability
 * @index function Hand-built two-layer transformer with a previous-token head and an induction head.
 * @example
 * ```ts
 * import { plantedInductionCircuit } from 'omai-engine/explain'
 * import { argmax, toFlat } from 'omai-engine/tensor'
 * const { model, truth } = plantedInductionCircuit()
 * // BOS A B C then A B: after the second A it predicts B, after the second B it predicts C.
 * const prompt = [truth.bos, 0, 1, 2, 0, 1]
 * toFlat(argmax(model.run([prompt]).logits, -1)).slice(4) // => [1, 2]
 * ```
 */
export function plantedInductionCircuit(options: PlantedInductionOptions = {}): PlantedInduction {
  const vocab = options.vocab ?? 8
  const dim = options.dim ?? 32
  const base = options.ropeBase ?? 1e6
  const previous = options.scores?.previous ?? [20, 20]
  const matchScore = options.scores?.match ?? 12
  const sinkScore = options.scores?.sink ?? 5
  const readout = options.scores?.readout ?? 3
  const heads = 2
  if (dim % (2 * heads) !== 0 || dim < 3 * vocab + 2)
    throw new OmaiError(
      'value',
      `plantedInductionCircuit: dim ${dim} must be a multiple of 4 and at least 3 * vocab + 2`,
    )
  const headDim = dim / heads
  const pairs = headDim / 2
  if (vocab < 1 || 4 + Math.ceil(vocab / 2) > pairs)
    throw new OmaiError(
      'value',
      `plantedInductionCircuit: ${vocab} tokens need pairs 4 to ${3 + Math.ceil(vocab / 2)} of ${pairs}`,
    )
  const bos = vocab
  const tok = 0
  const cst = vocab + 1
  const prev = vocab + 2
  const out = 2 * vocab + 2
  const ids = Array.from({ length: vocab }, (_, t) => t)
  // The rotary dimension of the slow pairs that carries token t in the induction head (cosine half, then sine half).
  const contentDim = (t: number): number => (t % 2 === 0 ? 4 + t / 2 : pairs + 4 + (t - 1) / 2)
  // Normalised size of a coordinate when the stream holds n unit coordinates (RMS normalisation, unit gains).
  const normalised = (n: number): number => Math.sqrt(dim / n)

  const lm = new blocks.TransformerLM(vocab + 1, dim, 2, heads, {
    gated: false,
    hidden: 4,
    rope: base,
    tieEmbeddings: false,
    key: key(0),
  })
  const p = lm.params
  const stack = p['stack'] as Params
  const blocksIn = stack['blocks'] as Params

  const embed = matrix(
    vocab + 1,
    dim,
    Array.from({ length: vocab + 1 }, (_, t): Entry[] => [
      [t, tok + t, 1],
      [t, cst, 1],
    ]).flat(),
  )
  // Block 0 sees two unit coordinates per token, so each normalised coordinate is sqrt(dim / 2).
  const n0 = normalised(2)
  const scale0 = Math.sqrt(headDim)
  const prevQ: Entry[] = []
  const prevK: Entry[] = []
  previous.forEach((c, i) => {
    const theta = base ** ((-2 * i) / headDim)
    // Score c cos((j - i + 1) theta): the query is (a, 0), the key is (a, 0) turned by theta, a^2 n0^2 / sqrt(d) = c.
    const a = Math.sqrt((c * scale0) / (n0 * n0))
    prevQ.push([i, cst, a])
    prevK.push([i, cst, a * Math.cos(theta)], [i + pairs, cst, a * Math.sin(theta)])
  })
  const copy = (to: number, gain: number): Entry[] => ids.map((t): Entry => [to + t, t, gain])
  const layer0 = {
    q: matrix(dim, dim, prevQ),
    k: matrix(dim, dim, prevK),
    v: matrix(
      dim,
      dim,
      ids.map((t): Entry => [t, tok + t, 1]),
    ),
    o: matrix(dim, dim, copy(prev, 1 / n0)),
  }
  // Block 1 sees three unit coordinates per token (token, constant, previous token).
  const n1 = normalised(3)
  const match = Math.sqrt((matchScore * scale0) / (n1 * n1))
  // The sink key sits at position 0, where the stream holds two unit coordinates.
  const sink = Math.sqrt((sinkScore * scale0) / (n1 * n0))
  const layer1 = {
    q: matrix(dim, dim, [...ids.map((t): Entry => [contentDim(t), tok + t, match]), [3, cst, sink]]),
    k: matrix(dim, dim, [...ids.map((t): Entry => [contentDim(t), prev + t, match]), [3, tok + bos, sink]]),
    v: matrix(
      dim,
      dim,
      ids.map((t): Entry => [t, tok + t, 1]),
    ),
    o: matrix(dim, dim, copy(out, 1 / n1)),
  }
  const blockWith = (i: number, w: { q: Value; k: Value; v: Value; o: Value }): Params => {
    const b = blocksIn[String(i)] as Params
    const ffn = b['ffn'] as Params
    const fc1 = (ffn['fc1'] as Params)['weight'] as Value
    const fc2 = (ffn['fc2'] as Params)['weight'] as Value
    return {
      ...b,
      attn: {
        q_proj: { weight: w.q },
        k_proj: { weight: w.k },
        v_proj: { weight: w.v },
        o_proj: { weight: w.o },
      },
      ffn: { fc1: { weight: zeros(fc1.shape) }, fc2: { weight: zeros(fc2.shape) } },
    }
  }
  // Unembedding: ordinary tokens read the output subspace; the beginning-of-sequence token is never predicted.
  const nFinal = normalised(4)
  const head = matrix(vocab + 1, dim, [
    ...ids.map((t): Entry => [t, out + t, readout]),
    [bos, cst, -readout * (nFinal / n0)],
  ])
  lm.setParams({
    ...p,
    embed: { weight: embed },
    stack: { ...stack, blocks: { '0': blockWith(0, layer0), '1': blockWith(1, layer1) } },
    lm_head: { weight: head },
  })
  return {
    lm,
    model: residualModel(lm),
    truth: { previousTokenHead: { layer: 0, head: 0 }, inductionHead: { layer: 1, head: 0 }, bos, vocab },
  }
}
