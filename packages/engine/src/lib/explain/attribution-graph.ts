/**
 * Attribution graphs of a transformer with transcoders (Ameisen et al. 2025): the local replacement model of one prompt
 * and the graph of what feeds what in it. The feed-forward blocks are replaced by transcoders (their features are nodes), what
 * a transcoder misses is kept as an error node at each block and position, and the attention patterns and normalisation
 * scales of the prompt's own run are frozen, so the computation from one node's write to a later node's read is linear
 * and the edge between them is exact: the source's activation times the dot product of its decoder with the gradient of
 * the target's pre-activation (a feature) or logit (an output) along the residual stream and the frozen attention
 * circuits. The edges into any node sum to its pre-activation (the encoder bias aside) or its logit. `pruneAttributionGraph`
 * keeps the nodes and edges that account for most of the influence on the outputs.
 */
import { OmaiError } from '../base/index.ts'
import { inv } from '../numerics/linalg/index.ts'
import {
  abs,
  add,
  div,
  equal,
  eye,
  matmul,
  mean,
  mul,
  oneHot,
  reshape,
  scatter,
  sliceAxis,
  softmax,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  toVector,
  transpose,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import type { LayerReadout, NormParts, ResidualModel } from './residual.ts'
import { type TranscoderCode, type TranscoderParams, transcoderEncode } from './transcoder.ts'

/** One node of an attribution graph. */
export interface AttributionNode {
  /** `embed:<position>`, `feature:<layer>:<position>:<index>`, `error:<layer>:<position>` or `logit:<token>`. */
  readonly id: string
  readonly kind: 'embedding' | 'feature' | 'error' | 'logit'
  /** The block whose feed-forward layer it belongs to; `-1` for an embedding and the number of blocks for a logit. */
  readonly layer: number
  /** The position in the prompt (the last one for a logit). */
  readonly position: number
  /** A feature's activation, a logit's value, the length of an embedding or of an error vector. */
  readonly activation: number
  /** The index of a feature in its dictionary. */
  readonly feature?: number
  /** The token of an embedding or a logit. */
  readonly token?: number
  /** The probability of a logit. */
  readonly probability?: number
}

/** A direct effect of one node on another. */
export interface AttributionEdge {
  readonly from: string
  readonly to: string
  /** The change in the target's pre-activation (or logit) that the source accounts for. */
  readonly weight: number
}

/** The attribution graph of one prompt. */
export interface AttributionGraph {
  readonly tokens: readonly number[]
  readonly numLayers: number
  readonly nodes: readonly AttributionNode[]
  readonly edges: readonly AttributionEdge[]
}

/** Options of {@link attributionGraph}. */
export interface AttributionGraphOptions extends TranscoderCode {
  /** The output tokens to explain (default: the most likely ones covering `mass` of the probability at the last position). */
  readonly outputs?: readonly number[]
  /** The probability mass the default outputs cover (default 0.95). */
  readonly mass?: number
}

/** The scale a normalisation divides by, per row `[T, 1]`. */
function scaleOf(x: Value, norm: NormParts): Value {
  const centred = norm.centre ? sub(x, mean(x, -1, true)) : x
  return sqrt(add(mean(square(centred), -1, true), norm.eps))
}

/** The gradient with respect to a stream row of the dot product of its frozen normalisation with a vector: `C (g * weight) / scale`. */
function normBack(g: Value, norm: NormParts, scale: Value): Value {
  const weighted = norm.weight === undefined ? g : mul(g, norm.weight)
  const centred = norm.centre ? sub(weighted, mean(weighted, -1, true)) : weighted
  return div(centred, scale)
}

const rowsOf = (v: Value): Value => reshape(v, [v.shape[1] ?? 1, v.shape[2] ?? 1])

/**
 * The attribution graph of one prompt through a model whose feed-forward blocks are replaced by transcoders.
 *
 * Nodes: the embedding at each position, each active feature (at each position and block), an error node for each block
 * and position (what the block's true output has beyond its features: the decoder bias and the reconstruction error) and
 * one node per explained logit at the last position. Edges (only the non-zero ones) run from every node to every later
 * feature in a later block and to the logits: the weight is the source's activation times the dot product of its write
 * (the decoder row, the error vector or the embedding) with the gradient of the target's pre-activation along the
 * frozen linear model (the residual stream, the attention value-output circuits of the prompt's own attention
 * patterns, normalisation scales held fixed). So the weights into a feature sum to its pre-activation minus the
 * encoder bias, and those into a logit to the logit (less the final normalisation's bias), exactly.
 *
 * @param model - A model opened with `residualModel` (pre-norm blocks).
 * @param transcoders - One transcoder per block, trained on that block's feed-forward input and output.
 * @param tokens - One prompt.
 * @param options - The outputs to explain, the probability mass the default outputs cover, and the transcoder code (`sparsity`, `k`).
 * @returns The nodes and edges.
 * @throws OmaiError with code `shape` when there are not as many transcoders as blocks, `value` for an empty prompt.
 * @concept mechanistic-interpretability
 * @index function Attribution graph of a prompt through a transcoder replacement model.
 * @reference Ameisen et al. (2025), Circuit tracing: revealing computational graphs in language models.
 * @example
 * ```ts
 * import { attributionGraph, residualModel } from 'omai-engine/explain'
 * import { blocks } from 'omai-engine/nn'
 * import { key, normal } from 'omai-engine/random'
 * import { mul, zeros } from 'omai-engine/tensor'
 * const m = residualModel(new blocks.TransformerLM(5, 4, 1, 1, { key: key(0) }))
 * // A transcoder with random weights: the error nodes make up for whatever it gets wrong.
 * const tc = {
 *   encoder: mul(normal(key(1), [4, 6]), 0.5),
 *   encoderBias: zeros([6]),
 *   decoder: normal(key(2), [6, 4]),
 *   decoderBias: zeros([4]),
 * }
 * const g = attributionGraph(m, [tc], [1, 2, 3])
 * g.nodes.some((n) => n.kind === 'logit') // => true
 * ```
 */
export function attributionGraph(
  model: ResidualModel,
  transcoders: readonly TranscoderParams[],
  tokens: TensorLike,
  options: AttributionGraphOptions = {},
): AttributionGraph {
  const tokensFlat = toVector(tokens, 'attributionGraph')
  const L = model.numLayers
  if (transcoders.length !== L)
    throw new OmaiError('shape', `attributionGraph: give one transcoder per block (${L}), got ${transcoders.length}`)
  if (tokensFlat.length === 0) throw new OmaiError('value', 'attributionGraph: the prompt is empty')
  const T = tokensFlat.length
  const code: TranscoderCode = {
    ...(options.sparsity === undefined ? {} : { sparsity: options.sparsity }),
    ...(options.k === undefined ? {} : { k: options.k }),
  }
  const run = model.run([tokensFlat], undefined, { readouts: true })
  const circuit = model.circuit()
  const site = (name: string): Value => rowsOf(run.sites.get(name) as Value)
  const embedding = site('embed')
  const stream = (l: number): Value => rowsOf(run.residual[l] as Value)

  // The frozen pieces of each block: attention rows per head and the normalisation scales it divides by.
  const attnScale = circuit.blocks.map((b, l) => scaleOf(stream(l), b.attnNorm))
  const ffnScale = circuit.blocks.map((b, l) => scaleOf(site(`layer${l}.mid`), b.ffnNorm))
  const readouts = run.heads as readonly LayerReadout[]
  const pattern = (l: number, h: number): Value =>
    reshape(sliceAxis((readouts[l] as LayerReadout).weights, 1, h, h + 1), [T, T])

  /** The gradient with respect to the stream entering block `l` of a gradient with respect to the stream after its attention. */
  const pull = (g: Value, l: number): Value => {
    const block = circuit.blocks[l] as (typeof circuit.blocks)[number]
    let out = g
    for (let h = 0; h < model.numHeads; h++) {
      const m = reshape(sliceAxis(block.ov, 0, h, h + 1), [model.dim, model.dim])
      const back = matmul(transpose(pattern(l, h)), matmul(g, transpose(m)))
      out = add(out, normBack(back, block.attnNorm, attnScale[l] as Value))
    }
    return out
  }

  // The nodes: embeddings, the active features of each block, an error node per block and position.
  const nodes: AttributionNode[] = []
  const edges: AttributionEdge[] = []
  const lengths = (v: Value): ArrayLike<number> => toFlat(sqrt(sum(square(v), -1)))
  const embedLength = lengths(embedding)
  tokensFlat.forEach((token, p) => {
    nodes.push({
      id: `embed:${p}`,
      kind: 'embedding',
      layer: -1,
      position: p,
      activation: embedLength[p] as number,
      token,
    })
  })
  const codes: Tensor[] = []
  const errors: Value[] = []
  transcoders.forEach((tc, l) => {
    const f = transcoderEncode(tc, site(`layer${l}.mlpin`), code)
    codes.push(f)
    const error = sub(site(`layer${l}.mlp`), matmul(f, tc.decoder))
    errors.push(error)
    const len = lengths(error)
    const act = toFlat(f)
    const h = f.shape[1] ?? 1
    for (let p = 0; p < T; p++) {
      nodes.push({ id: `error:${l}:${p}`, kind: 'error', layer: l, position: p, activation: len[p] as number })
      for (let j = 0; j < h; j++) {
        const a = act[p * h + j] as number
        if (a !== 0)
          nodes.push({
            id: `feature:${l}:${p}:${j}`,
            kind: 'feature',
            layer: l,
            position: p,
            activation: a,
            feature: j,
          })
      }
    }
  })

  /** The edges into `target` from every node that writes into the stream after block `layer` (`-1`: the embeddings), given the gradient `g` with respect to that stream. */
  const sources = (target: string, layer: number, g: Value): void => {
    if (layer < 0) {
      const w = toFlat(sum(mul(embedding, g), -1))
      for (let p = 0; p < T; p++) if (w[p] !== 0) edges.push({ from: `embed:${p}`, to: target, weight: w[p] as number })
      return
    }
    const tc = transcoders[layer] as TranscoderParams
    const f = codes[layer] as Tensor
    const h = f.shape[1] ?? 1
    const act = toFlat(f)
    // Feature j at position p writes a (j, p) times its decoder row: its weight is that row dotted with the gradient there.
    const dots = toFlat(matmul(tc.decoder, transpose(g)))
    const err = toFlat(sum(mul(errors[layer] as Value, g), -1))
    for (let p = 0; p < T; p++) {
      if (err[p] !== 0) edges.push({ from: `error:${layer}:${p}`, to: target, weight: err[p] as number })
      for (let j = 0; j < h; j++) {
        const a = act[p * h + j] as number
        const w = a * (dots[j * T + p] as number)
        if (a !== 0 && w !== 0) edges.push({ from: `feature:${layer}:${p}:${j}`, to: target, weight: w })
      }
    }
  }

  /** Pull a gradient on the stream after attention in block `from` back to the embeddings, collecting the edges of every block it passes. */
  const trace = (target: string, start: Value, from: number): void => {
    let g = start
    for (let l = from; l >= 0; l--) {
      g = pull(g, l)
      sources(target, l - 1, g)
    }
  }

  const placed = (row: number, v: Value): Value => matmul(transpose(oneHot([row], T)), reshape(v, [1, model.dim]))

  // Feature targets: the gradient of the pre-activation at the block's feed-forward input.
  for (const n of [...nodes]) {
    if (n.kind !== 'feature') continue
    const tc = transcoders[n.layer] as TranscoderParams
    const column = reshape(matmul(tc.encoder, transpose(oneHot([n.feature as number], tc.encoder.shape[1] ?? 1))), [
      model.dim,
    ])
    const block = circuit.blocks[n.layer] as (typeof circuit.blocks)[number]
    trace(n.id, normBack(placed(n.position, column), block.ffnNorm, ffnScale[n.layer] as Value), n.layer)
  }

  // Logit targets at the last position.
  const final = stream(L)
  const lastLogitsValue = reshape(sliceAxis(sliceAxis(run.logits, 1, T - 1, T), 0, 0, 1), [model.vocabSize])
  const lastLogits = toFlat(lastLogitsValue)
  const probabilities = toFlat(softmax(lastLogitsValue, -1))
  let outputs: readonly number[]
  if (options.outputs !== undefined) outputs = options.outputs
  else {
    const order = Array.from(probabilities.keys()).sort(
      (a, b) => (probabilities[b] as number) - (probabilities[a] as number) || a - b,
    )
    const chosen: number[] = []
    let covered = 0
    for (const v of order) {
      chosen.push(v)
      covered += probabilities[v] as number
      if (covered >= (options.mass ?? 0.95)) break
    }
    outputs = chosen
  }
  const finalNorm = circuit.finalNorm
  const finalScale = finalNorm === undefined ? undefined : scaleOf(final, finalNorm)
  for (const v of outputs) {
    if (!Number.isInteger(v) || v < 0 || v >= model.vocabSize)
      throw new OmaiError('value', `attributionGraph: no output token ${v}`)
    const id = `logit:${v}`
    nodes.push({
      id,
      kind: 'logit',
      layer: L,
      position: T - 1,
      activation: lastLogits[v] as number,
      token: v,
      probability: probabilities[v] as number,
    })
    const row = reshape(sliceAxis(model.unembedding, 0, v, v + 1), [model.dim])
    const g =
      finalNorm === undefined || finalScale === undefined
        ? placed(T - 1, row)
        : normBack(placed(T - 1, row), finalNorm, finalScale)
    sources(id, L - 1, g)
    trace(id, g, L - 1)
  }
  return { tokens: tokensFlat, numLayers: L, nodes, edges }
}

/** Options of {@link pruneAttributionGraph}. */
export interface PruneOptions {
  /** Keep the non-output nodes that account for this share of the total influence on the outputs (default 0.8). */
  readonly nodeThreshold?: number
  /** Keep the edges between kept nodes that account for this share of the total edge importance (default 0.98). */
  readonly edgeThreshold?: number
}

/** A node of a pruned graph, with its influence on the outputs. */
export interface InfluentialNode extends AttributionNode {
  /** The summed influence of the node on the outputs (probability-weighted) over all paths; for an output, its probability. */
  readonly influence: number
}

/** An edge of a pruned graph, with its importance. */
export interface InfluentialEdge extends AttributionEdge {
  /** The edge's share of its target's input times the target's influence on the outputs. */
  readonly score: number
}

/** A pruned attribution graph. */
export interface PrunedAttributionGraph extends AttributionGraph {
  readonly nodes: readonly InfluentialNode[]
  readonly edges: readonly InfluentialEdge[]
}

/**
 * Prune an attribution graph to what matters for the outputs (Ameisen et al. 2025). The unsigned adjacency `A` holds
 * `|weight|` normalised by the total `|weight|` into each target; the indirect influence of one node on another over all
 * paths is `(I - A)^-1 - I`; a node's influence is its total influence on the output nodes, each weighted by its
 * probability. Non-output nodes are kept in order of influence until they hold `nodeThreshold` of the total, an edge's
 * importance is its entry in `A` times its target's influence (an output counting as its probability), and edges between
 * kept nodes are kept in order of importance until they hold `edgeThreshold` of the total. Nodes left without an edge are
 * dropped; the outputs stay.
 *
 * @param graph - The full graph (outputs carry their probabilities).
 * @param options - The two thresholds, each in (0, 1].
 * @returns The kept nodes with their influence and the kept edges with their importance.
 * @throws OmaiError with code `value` for a threshold outside (0, 1].
 * @concept mechanistic-interpretability
 * @reference Ameisen et al. (2025), Circuit tracing: revealing computational graphs in language models.
 * @index function Prune an attribution graph to what matters for the outputs.
 * @example
 * ```ts
 * import { pruneAttributionGraph } from 'omai-engine/explain'
 * const graph = {
 *   tokens: [0],
 *   numLayers: 1,
 *   nodes: [
 *     { id: 'embed:0', kind: 'embedding' as const, layer: -1, position: 0, activation: 1 },
 *     { id: 'feature:0:0:0', kind: 'feature' as const, layer: 0, position: 0, activation: 1 },
 *     { id: 'logit:1', kind: 'logit' as const, layer: 1, position: 0, activation: 1, probability: 1 },
 *   ],
 *   edges: [
 *     { from: 'embed:0', to: 'feature:0:0:0', weight: 2 },
 *     { from: 'feature:0:0:0', to: 'logit:1', weight: 1 },
 *   ],
 * }
 * pruneAttributionGraph(graph).nodes.map((n) => n.influence) // => [1, 1, 1]
 * ```
 */
export function pruneAttributionGraph(graph: AttributionGraph, options: PruneOptions = {}): PrunedAttributionGraph {
  const nodeThreshold = options.nodeThreshold ?? 0.8
  const edgeThreshold = options.edgeThreshold ?? 0.98
  for (const t of [nodeThreshold, edgeThreshold])
    if (!(t > 0 && t <= 1))
      throw new OmaiError('value', `pruneAttributionGraph: thresholds must be in (0, 1], got ${t}`)
  const nodes = graph.nodes
  const N = nodes.length
  const index = new Map(nodes.map((n, i) => [n.id, i]))
  const coords = graph.edges.map((e) => [index.get(e.to) as number, index.get(e.from) as number])
  const unsigned =
    graph.edges.length === 0
      ? zeros([N, N])
      : scatter(zeros([N, N]), coords, abs(tensor(graph.edges.map((e) => e.weight))), 'add')
  const into = sum(unsigned, 1, true)
  const A = div(unsigned, where(equal(into, 0), 1, into))
  const indirect = sub(inv(sub(eye(N), A)), eye(N))
  const logits = nodes.map((n) => (n.kind === 'logit' ? (n.probability ?? 0) : 0))
  const mass = logits.reduce((a, b) => a + b, 0) || 1
  const p = tensor([logits.map((v) => v / mass)])
  // reach[s] = sum over outputs t of p_t * influence of s on t.
  const reach = toFlat(matmul(p, indirect))
  const own = logits.map((v) => v / mass)
  const influence = nodes.map((_, i) => (reach[i] as number) + (own[i] as number))
  const ranked = nodes
    .map((n, i) => ({ n, i }))
    .filter(({ n }) => n.kind !== 'logit')
    .sort((a, b) => (influence[b.i] as number) - (influence[a.i] as number) || a.i - b.i)
  const total = ranked.reduce((s, r) => s + (influence[r.i] as number), 0)
  const kept = new Set<number>(nodes.flatMap((n, i) => (n.kind === 'logit' ? [i] : [])))
  let held = 0
  for (const r of ranked) {
    if (total > 0 && held >= nodeThreshold * total) break
    kept.add(r.i)
    held += influence[r.i] as number
  }
  const share = toFlat(A)
  const candidates = graph.edges
    .map((e) => {
      const t = index.get(e.to) as number
      const s = index.get(e.from) as number
      return { e, t, s, score: (share[t * N + s] as number) * (influence[t] as number) }
    })
    .filter((c) => kept.has(c.t) && kept.has(c.s))
  const order = [...candidates.keys()].sort(
    (a, b) => (candidates[b] as { score: number }).score - (candidates[a] as { score: number }).score || a - b,
  )
  const edgeTotal = candidates.reduce((s, c) => s + c.score, 0)
  const chosen: typeof candidates = []
  let edgeHeld = 0
  for (const k of order) {
    if (edgeTotal > 0 && edgeHeld >= edgeThreshold * edgeTotal) break
    const c = candidates[k] as (typeof candidates)[number]
    chosen.push(c)
    edgeHeld += c.score
  }
  const touched = new Set<number>()
  for (const c of chosen) {
    touched.add(c.t)
    touched.add(c.s)
  }
  const outNodes = nodes.flatMap((n, i): InfluentialNode[] =>
    kept.has(i) && (n.kind === 'logit' || touched.has(i)) ? [{ ...n, influence: influence[i] as number }] : [],
  )
  const outEdges = chosen
    .sort((a, b) => a.t - b.t || a.s - b.s)
    .map((c): InfluentialEdge => ({ ...c.e, score: c.score }))
  return { tokens: graph.tokens, numLayers: graph.numLayers, nodes: outNodes, edges: outEdges }
}
