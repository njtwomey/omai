/**
 * The tensor-field (NequIP, e3nn) interaction layer for point clouds: node features laid out by O(3) irreps (scalars,
 * vectors, higher tensors with parity), messages along the edges from the tensor product of the sender's features with the
 * spherical harmonics of the relative position, weighted per path by a radial network of the distance, summed at the
 * receiver, with an equivariant self-interaction and a norm-gate nonlinearity. Rotating or reflecting the coordinates and
 * the input features rotates or reflects the output features by the Wigner matrices of their irreps; translating the
 * coordinates changes nothing.
 */

import { OmaiError } from '../../base/index.ts'
import {
  type IrrepBlock,
  type Irreps,
  parseIrreps,
  sphericalHarmonics,
  tensorProduct,
} from '../../numerics/geometry/index.ts'
import { foldIn, type Key, normal } from '../../random/index.ts'
import {
  add,
  arange,
  asTensor,
  concat,
  cos,
  einsum,
  exp,
  fromStorage,
  less,
  mul,
  norm,
  reshape,
  sigmoid,
  sliceAxis,
  sqrt,
  sub,
  sum,
  type TensorLike,
  take,
  tanh,
  toFlat,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { aggregate, edgeList } from '../functional/graph.ts'
import { SiLU } from '../module/activations.ts'
import { Composite, mlp } from '../module/containers.ts'
import { type ApplyContext, initKey, type Params } from '../module/module.ts'

/** The input of a {@link TensorFieldLayer}: node features, coordinates and directed edges. */
export interface TensorFieldInput {
  /** Node features `[N, irrepsIn.dim]`. */
  readonly h: TensorLike
  /** Coordinates `[N, 3]`. */
  readonly x: TensorLike
  /** Edges `[2, E]` (source, target): the message goes from the source to the target. */
  readonly edgeIndex: TensorLike
}

/** Options of {@link TensorFieldLayer}. */
export interface TensorFieldOptions {
  /** The highest degree of the spherical harmonics of the relative position (default 2). */
  readonly lMax?: number
  /** The number of radial basis functions (default 8). */
  readonly radialBasis?: number
  /** The hidden width of the radial network (default 16). */
  readonly radialHidden?: number
  /** The distance beyond which an edge sends nothing (default 5). */
  readonly cutoff?: number
  /** Add an equivariant linear map of the node's own features (default true). */
  readonly selfInteraction?: boolean
  /** `'norm'` (default) gates each block by a learned function of its norm (SiLU on even scalars, tanh on odd ones); `'none'` leaves the sum as it is. */
  readonly gate?: 'norm' | 'none'
  /** The messages are divided by the square root of this (the typical number of neighbours; default 1). */
  readonly averageNeighbours?: number
  readonly key?: Key
}

const parse = (irreps: Irreps | string): Irreps => (typeof irreps === 'string' ? parseIrreps(irreps) : irreps)
const label = (b: IrrepBlock): string => `${b.mul}x${b.l}${b.parity === 1 ? 'e' : 'o'}`
const sameKind = (a: IrrepBlock, b: IrrepBlock): boolean => a.l === b.l && a.parity === b.parity
const widthOf = (b: IrrepBlock): number => b.mul * (2 * b.l + 1)
const offsetsOf = (irreps: Irreps): number[] => {
  let at = 0
  return irreps.blocks.map((b) => {
    const start = at
    at += widthOf(b)
    return start
  })
}

/**
 * A tensor-field interaction layer (Thomas et al. 2018; Batzner et al. 2022): for every edge from j to i the message is the
 * equivariant tensor product of the features of j with the spherical harmonics of the relative position, each path (a pair
 * of an input block, a degree of the harmonics and an output block of the same degree and parity) mixed over multiplicities
 * by weights that a radial network computes from the distance; the messages are summed at i, added to a learned equivariant
 * linear map of i's own features and passed through a norm gate. `irrepsIn` and `irrepsOut` are irrep lists such as
 * `'8x0e + 4x1o + 2x2e'`.
 *
 * @throws OmaiError with code `value` for a bad option, or an output block that neither a path nor the self-interaction can fill.
 * @concept equivariance
 * @reference Thomas et al. (2018), Tensor field networks; Batzner et al. (2022), E(3)-equivariant graph neural networks for
 *   data-efficient and accurate interatomic potentials.
 * @index module Tensor-field interaction layer: irrep features, spherical-harmonic messages, radial weights.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * const layer = new blocks.TensorFieldLayer('2x0e + 1x1o', '4x0e + 2x1o', { lMax: 1 })
 * layer.forward({ h: zeros([3, 5]), x: zeros([3, 3]), edgeIndex: [[0, 1], [1, 2]] }).shape // => [3, 10]
 * ```
 */
export class TensorFieldLayer extends Composite<TensorFieldInput, Value> {
  readonly kind = 'TensorFieldLayer'
  readonly irrepsIn: Irreps
  readonly irrepsOut: Irreps
  readonly lMax: number
  readonly cutoff: number
  readonly radialBasis: number
  readonly selfInteraction: boolean
  readonly gate: 'norm' | 'none'
  readonly averageNeighbours: number
  private readonly harmonics: Irreps
  private readonly product: Irreps
  /** The paths: which product block feeds which output block, and where their weights sit in the radial network's output. */
  private readonly paths: {
    readonly from: number
    readonly to: number
    readonly offset: number
    readonly size: number
  }[]
  /** Pairs of an output block and an input block of the same kind, for the self-interaction. */
  private readonly selves: { readonly to: number; readonly from: number }[]
  private readonly shapes: Record<string, readonly number[]>

  constructor(irrepsIn: Irreps | string, irrepsOut: Irreps | string, options: TensorFieldOptions = {}) {
    const inn = parse(irrepsIn)
    const out = parse(irrepsOut)
    const lMax = options.lMax ?? 2
    const basis = options.radialBasis ?? 8
    const hidden = options.radialHidden ?? 16
    const cutoff = options.cutoff ?? 5
    const self = options.selfInteraction ?? true
    const gate = options.gate ?? 'norm'
    const neighbours = options.averageNeighbours ?? 1
    if (!(Number.isInteger(lMax) && lMax >= 0))
      throw new OmaiError('value', 'TensorFieldLayer: lMax must be a non-negative integer')
    if (!(Number.isInteger(basis) && basis >= 1 && Number.isInteger(hidden) && hidden >= 1))
      throw new OmaiError('value', 'TensorFieldLayer: radialBasis and radialHidden must be positive integers')
    if (!(cutoff > 0 && neighbours > 0))
      throw new OmaiError('value', 'TensorFieldLayer: cutoff and averageNeighbours must be positive')
    const harmonics = parseIrreps(
      Array.from(toFlat(arange(lMax + 1)), (l) => `1x${l}${l % 2 === 0 ? 'e' : 'o'}`).join(' + '),
    )
    const product = tensorProduct(zeros([1, inn.dim]), zeros([1, harmonics.dim]), inn, harmonics).irreps
    const paths: { from: number; to: number; offset: number; size: number }[] = []
    let total = 0
    product.blocks.forEach((t, from) => {
      out.blocks.forEach((o, to) => {
        if (!sameKind(t, o)) return
        const size = o.mul * t.mul
        paths.push({ from, to, offset: total, size })
        total += size
      })
    })
    const selves: { to: number; from: number }[] = []
    if (self)
      for (const [to, o] of out.blocks.entries())
        for (const [from, i] of inn.blocks.entries()) if (sameKind(o, i)) selves.push({ to, from })
    out.blocks.forEach((o, to) => {
      if (!paths.some((p) => p.to === to) && !selves.some((s) => s.to === to))
        throw new OmaiError('value', `TensorFieldLayer: nothing produces the output block ${label(o)}`)
    })
    const k = initKey('TensorFieldLayer', options.key)
    const shapes: Record<string, readonly number[]> = {}
    for (const [r, s] of selves.entries())
      shapes[`self_${r}`] = [(out.blocks[s.to] as IrrepBlock).mul, (inn.blocks[s.from] as IrrepBlock).mul]
    if (gate === 'norm')
      out.blocks.forEach((o, to) => {
        if (o.l > 0) {
          shapes[`gain_${to}`] = [o.mul]
          shapes[`bias_${to}`] = [o.mul]
        }
      })
    super(
      total === 0 ? {} : { radial: mlp([basis, hidden, total], { activation: () => new SiLU(), key: foldIn(k, 0) }) },
      TensorFieldLayer.own(shapes, selves, inn, k),
    )
    this.irrepsIn = inn
    this.irrepsOut = out
    this.lMax = lMax
    this.cutoff = cutoff
    this.radialBasis = basis
    this.selfInteraction = self
    this.gate = gate
    this.averageNeighbours = neighbours
    this.harmonics = harmonics
    this.product = product
    this.paths = paths
    this.selves = selves
    this.shapes = shapes
  }

  /** The learned arrays of the layer itself: the self-interaction maps (scaled by the fan-in) and the gate's gains and biases. */
  private static own(
    shapes: Record<string, readonly number[]>,
    selves: readonly { to: number; from: number }[],
    inn: Irreps,
    key: Key,
  ): Params {
    const params: Record<string, Value> = {}
    let i = 0
    for (const [name, shape] of Object.entries(shapes)) {
      i++
      if (name.startsWith('self_')) {
        const s = selves[Number(name.slice(5))] as { to: number; from: number }
        const fan = (inn.blocks[s.from] as IrrepBlock).mul
        params[name] = mul(normal(foldIn(key, 100 + i), [...shape]), 1 / Math.sqrt(fan))
      } else params[name] = name.startsWith('gain_') ? add(zeros([...shape]), 1) : zeros([...shape])
    }
    return params
  }

  override initParams(key: Key): Params {
    return { ...super.initParams(key), ...TensorFieldLayer.own(this.shapes, this.selves, this.irrepsIn, key) }
  }

  protected override prepare(x: unknown): unknown {
    return x
  }

  /** The Gaussian radial basis of the distances `[E]` on `[0, cutoff]`, `[E, radialBasis]` (the input of the radial network). */
  radial(distance: Value): Value {
    const width = this.cutoff / this.radialBasis
    const centres = mul(arange(this.radialBasis), this.cutoff / Math.max(this.radialBasis - 1, 1))
    const d = sub(reshape(distance, [-1, 1]), reshape(centres, [1, -1]))
    return exp(mul(mul(d, d), -1 / (2 * width * width)))
  }

  /** The smooth cutoff of the distances `[E]`: `(1 + cos(pi r / cutoff)) / 2` inside the cutoff and 0 beyond, which scales the weights of an edge. */
  envelope(distance: Value): Value {
    return where(less(distance, this.cutoff), mul(add(cos(mul(distance, Math.PI / this.cutoff)), 1), 0.5), 0)
  }

  apply(params: Params, input: TensorFieldInput, ctx: ApplyContext = {}): Value {
    const h = asTensor(input.h)
    const x = asTensor(input.x)
    const n = h.shape[0] ?? 0
    if (h.shape.length !== 2 || h.shape[1] !== this.irrepsIn.dim)
      throw new OmaiError(
        'shape',
        `TensorFieldLayer: features must be [N, ${this.irrepsIn.dim}], got [${h.shape.join(', ')}]`,
      )
    if (x.shape.length !== 2 || x.shape[0] !== n || x.shape[1] !== 3)
      throw new OmaiError('shape', `TensorFieldLayer: coordinates must be [${n}, 3], got [${x.shape.join(', ')}]`)
    const { source, target } = edgeList(input.edgeIndex)
    const edges = source.length
    const index = (xs: readonly number[]) => fromStorage(Int32Array.from(xs), [xs.length], 'int32')
    const p = this.parts(params, ctx)
    const productOffsets = offsetsOf(this.product)
    const pieces: Value[] = this.irrepsOut.blocks.map((o) => zeros([n, widthOf(o)]))
    if (edges > 0 && this.paths.length > 0) {
      const relative = sub(take(x, index(source), 0), take(x, index(target), 0))
      const distance = norm(relative, 2, -1)
      const y = sphericalHarmonics(this.lMax, relative, { normalization: 'component' })
      const sent = take(h, index(source), 0)
      const { features } = tensorProduct(sent, y, this.irrepsIn, this.harmonics)
      const weights = mul(
        p.run<Value, Value>('radial', this.radial(distance)),
        reshape(this.envelope(distance), [-1, 1]),
      )
      const messages: Value[] = this.irrepsOut.blocks.map((o) => zeros([edges, widthOf(o)]))
      for (const path of this.paths) {
        const t = this.product.blocks[path.from] as IrrepBlock
        const o = this.irrepsOut.blocks[path.to] as IrrepBlock
        const start = productOffsets[path.from] as number
        const f = reshape(sliceAxis(features, -1, start, start + widthOf(t)), [edges, t.mul, 2 * t.l + 1])
        const w = reshape(sliceAxis(weights, -1, path.offset, path.offset + path.size), [edges, o.mul, t.mul])
        const into = this.paths
          .filter((q) => q.to === path.to)
          .reduce((total, q) => total + (this.product.blocks[q.from] as IrrepBlock).mul, 0)
        const piece = mul(reshape(einsum('eou,euk->eok', w, f), [edges, widthOf(o)]), 1 / Math.sqrt(into))
        messages[path.to] = add(messages[path.to] as Value, piece)
      }
      const scale = 1 / Math.sqrt(this.averageNeighbours)
      messages.forEach((m, to) => {
        pieces[to] = mul(aggregate(m, target, n, 'sum'), scale)
      })
    }
    for (const [r, s] of this.selves.entries()) {
      const i = this.irrepsIn.blocks[s.from] as IrrepBlock
      const o = this.irrepsOut.blocks[s.to] as IrrepBlock
      const at = offsetsOf(this.irrepsIn)[s.from] as number
      const f = reshape(sliceAxis(h, -1, at, at + widthOf(i)), [n, i.mul, 2 * i.l + 1])
      const mixed = reshape(einsum('ou,nuk->nok', (params[`self_${r}`] ?? zeros([o.mul, i.mul])) as Value, f), [
        n,
        widthOf(o),
      ])
      pieces[s.to] = add(pieces[s.to] as Value, mixed)
    }
    if (this.gate === 'norm')
      this.irrepsOut.blocks.forEach((o, to) => {
        const piece = pieces[to] as Value
        if (o.l === 0) {
          pieces[to] = o.parity === 1 ? mul(piece, sigmoid(piece)) : tanh(piece)
          return
        }
        const v = reshape(piece, [n, o.mul, 2 * o.l + 1])
        const size = sqrt(add(sum(mul(v, v), -1, true), 1e-12))
        const gain = reshape((params[`gain_${to}`] ?? zeros([o.mul])) as Value, [1, o.mul, 1])
        const bias = reshape((params[`bias_${to}`] ?? zeros([o.mul])) as Value, [1, o.mul, 1])
        pieces[to] = reshape(mul(v, sigmoid(add(mul(gain, size), bias))), [n, widthOf(o)])
      })
    p.done()
    return concat(pieces, -1)
  }

  outputShape(s: readonly number[]): number[] {
    return [s[0] ?? 0, this.irrepsOut.dim]
  }

  override extraRepr(): string {
    return `${this.irrepsIn.blocks.map(label).join(' + ')} -> ${this.irrepsOut.blocks.map(label).join(' + ')}, lMax=${this.lMax}`
  }
}
