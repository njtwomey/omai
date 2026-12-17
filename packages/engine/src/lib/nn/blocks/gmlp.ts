/**
 * The gMLP (Liu et al. 2021): a block that mixes tokens with a spatial gating unit in place of attention. Half of the
 * channels gate the other half, after a linear map across the token positions, which is the only place where one token
 * sees another and can be read as a fixed (input-independent) attention matrix.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key, uniform } from '../../random/index.ts'
import { add, mul, ones, sliceAxis, transpose, type Value } from '../../tensor/index.ts'
import { GELU } from '../module/activations.ts'
import { Composite } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { type ApplyContext, initKey, type Params, tapOutput } from '../module/module.ts'
import { LayerNorm } from '../module/normalisation.ts'

/**
 * The spatial gating unit of gMLP: the input's channels are cut in two halves `u` and `v`; `v` is normalised and put
 * through a linear map across the token positions (`proj`, a `[tokens, tokens]` matrix that starts near zero with a
 * bias of one, so the unit starts by passing `u` through), and the output is `u * v`. `[B, tokens, dim]` to
 * `[B, tokens, dim / 2]`. `proj.weight` after training is the mixing the block learnt.
 *
 * @concept gating
 * @reference Liu, Dai, So and Le (2021), Pay attention to MLPs.
 * @index module gMLP's spatial gating unit: channels gate a mix across positions.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.SpatialGatingUnit(8, 5, { key: key(0) }).forward(zeros([2, 5, 8])).shape // => [2, 5, 4]
 * ```
 */
export class SpatialGatingUnit extends Composite {
  readonly kind = 'SpatialGatingUnit'
  readonly dim: number
  readonly tokens: number

  constructor(dim: number, tokens: number, options: { readonly key?: Key } = {}) {
    if (dim % 2 !== 0) throw new OmaiError('value', `SpatialGatingUnit: the dimension must be even, got ${dim}`)
    const k = initKey('SpatialGatingUnit', options.key)
    super({ norm: new LayerNorm(dim / 2), proj: new Linear(tokens, tokens, { key: foldIn(k, 1) }) })
    this.dim = dim
    this.tokens = tokens
    this.params = this.initParams(k)
  }

  override initParams(key: Key): Params {
    const small = 1e-3 / this.tokens
    return {
      norm: this.part('norm').initParams(foldIn(key, 0)),
      proj: {
        weight: uniform(foldIn(key, 1), [this.tokens, this.tokens], { low: -small, high: small }),
        bias: ones([this.tokens]),
      },
    }
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const p = this.parts(params, ctx)
    const half = this.dim / 2
    const u = sliceAxis(x, 2, 0, half)
    const v = p.run<Value, Value>('norm', sliceAxis(x, 2, half, this.dim))
    // The linear map acts on the last axis, so the positions go there and come back.
    const mixed = transpose(p.run<Value, Value>('proj', transpose(v, [0, 2, 1])), [0, 2, 1])
    p.done()
    return tapOutput(ctx, mul(u, mixed))
  }

  protected override ownTaps(): readonly string[] {
    return ['output']
  }

  outputShape(s: readonly number[]): number[] {
    return [...s.slice(0, -1), this.dim / 2]
  }

  override extraRepr(): string {
    return `dim=${this.dim}, tokens=${this.tokens}`
  }
}

/**
 * A gMLP block: layer normalisation, a linear layer out to `ffDim` channels, GELU, the spatial gating unit (which
 * halves them) and a linear layer back, plus the input. `[B, tokens, dim]` in and out.
 *
 * @concept gating
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.GatedMlpBlock(8, 16, 5, { key: key(0) }).forward(zeros([2, 5, 8])).shape // => [2, 5, 8]
 * ```
 */
export class GatedMlpBlock extends Composite {
  readonly kind = 'GatedMlpBlock'
  readonly dim: number

  constructor(dim: number, ffDim: number, tokens: number, options: { readonly key?: Key } = {}) {
    const k = initKey('GatedMlpBlock', options.key)
    super({
      norm: new LayerNorm(dim),
      proj_in: new Linear(dim, ffDim, { key: foldIn(k, 1) }),
      act: new GELU(),
      sgu: new SpatialGatingUnit(ffDim, tokens, { key: foldIn(k, 3) }),
      proj_out: new Linear(ffDim / 2, dim, { key: foldIn(k, 4) }),
    })
    this.dim = dim
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const p = this.parts(params, ctx)
    const r = (name: string, v: Value): Value => p.run<Value, Value>(name, v)
    const y = add(x, r('proj_out', r('sgu', r('act', r('proj_in', r('norm', x))))))
    p.done()
    return tapOutput(ctx, y)
  }

  protected override ownTaps(): readonly string[] {
    return ['output']
  }

  outputShape(s: readonly number[]): number[] {
    return [...s]
  }
}
