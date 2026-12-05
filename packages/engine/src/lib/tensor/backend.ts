/**
 * The backend contract: the kernel vocabulary (elementwise, comparison, predicate and reduction kernels) that a backend
 * implements for tensors to run on it.
 */

import type { DType, Storage } from './dtype.ts'
import type { Shape } from './shape.ts'
import type { Tensor } from './tensor.ts'

/** Elementwise functions of one float tensor. */
export type UnaryKernel =
  | 'neg'
  | 'abs'
  | 'sign'
  | 'exp'
  | 'expm1'
  | 'log'
  | 'log1p'
  | 'log2'
  | 'log10'
  | 'sqrt'
  | 'sin'
  | 'cos'
  | 'tan'
  | 'asin'
  | 'acos'
  | 'atan'
  | 'sinh'
  | 'cosh'
  | 'tanh'
  | 'asinh'
  | 'acosh'
  | 'atanh'
  | 'sigmoid'
  | 'floor'
  | 'ceil'
  | 'round'
  | 'trunc'
  // Fused composites and derivative kernels: `softplus` (`x + log1p(e^-x)` for x > 0, `log1p(e^x)` otherwise), `relu`
  // (`max(x, 0)`, NaN kept) and `sigmoidSlope` (`sigmoid(x) sigmoid(-x)`), each rounded to the dtype after every step of
  // its composition, so it equals the composition of the other kernels bit for bit.
  | 'softplus'
  | 'relu'
  | 'sigmoidSlope'

/**
 * Elementwise functions of two broadcast-compatible tensors of one dtype. `maxShare` is the part of the derivative of
 * `max(a, b)` that goes to `a`: 1 where `a > b`, 1/2 where they are equal, 0 elsewhere (NaN included). `tanhSlope` is the
 * slope of tanh at `a` given `b = tanh(a)`: `1 - b^2`, and `4 sigmoid(2a) sigmoid(-2a)` beyond |a| = 8 (4 in float32),
 * where `1 - b^2` cancels; each step rounded to the dtype, as the composition of the other kernels was.
 */
export type BinaryKernel =
  | 'add'
  | 'sub'
  | 'mul'
  | 'div'
  | 'pow'
  | 'max'
  | 'min'
  | 'atan2'
  | 'floorDiv'
  | 'mod'
  | 'maxShare'
  | 'tanhSlope'

/**
 * The fused element-wise updates of the optimisers (see {@link Backend.fusedUpdate}), each the one-pass form of a chain of
 * elementwise operations. For each: the operand tensors, the plain numbers and the outputs, in order (`om` is one minus).
 *
 * - `adam`: g, m, v; b1, om b1, b2, om b2, c1, c2, eps; mu, nu, update. With `adamMax` (AMSGrad) a fourth operand, the running
 *   maximum of nu, and its new value as a third output before the update.
 * - `adamax`: g, m, u; b1, om b1, b2, eps, c; mu, nu, update.
 * - `nadam`: g, m, v; om b1, b2, om b2, c2, eps, a, b; mu, nu, update.
 * - `radam` (rectified): g, m, v; om b1, b2, om b2, c1, sqrt(c2), eps, rect; mu, nu, update. `radamWarm` (before the variance is
 *   tractable): the same operands; om b1, b2, om b2, c1; mu, nu, update.
 * - `rms`: g, v; decay, om decay, eps; nu, update. With `rmsCentred` a third operand, the running mean m; mu in the outputs
 *   (nu, mu, update).
 * - `adagrad`: g, s; eps; the new sum, update.
 * - `adadelta`: g, v, u; rho, om rho, eps; the new v, update, the new u.
 * - `lion`: g, m; b1, om b1, b2, om b2; update, mu.
 * - `momentum`: g, t; keep, decay; trace. With `nesterov` the update as a second output.
 * - `advi`: g, v; alpha, om alpha, tau; nu, update.
 * - `decay`: g, p; the coefficient; g + p w.
 *
 * The formulas are those of `optim/transform.ts`, `adaptive.ts` and `first-order.ts`; each operation is evaluated in the order
 * of that composition, so a fused result equals it bit for bit.
 */
export type FusedUpdate =
  | 'adam'
  | 'adamMax'
  | 'adamax'
  | 'nadam'
  | 'radam'
  | 'radamWarm'
  | 'rms'
  | 'rmsCentred'
  | 'adagrad'
  | 'adadelta'
  | 'lion'
  | 'momentum'
  | 'nesterov'
  | 'advi'
  | 'decay'

/**
 * Where the lanes of a fused normalisation lie (see {@link Backend.normalise}); a lane is the set of elements that share
 * their mean and variance. `rows`: `rows` contiguous lanes of `n` elements (layer, RMS, group and instance
 * normalisation); the affine parameters, of length `rps * n / chunk`, are indexed by `((r % rps) * n + j) / chunk` for the
 * element `j` of row `r` (`rps` rows to a sample, `chunk` elements to a parameter). `channels`: x is
 * `[groups, outer, channels, inner]` and a lane is the `outer * inner` elements of one channel of one group (batch
 * normalisation: `groups` is 1, or the size of a `vmap` batch); the affine parameters have one entry per channel.
 */
export type NormLayout =
  | { readonly kind: 'rows'; readonly rows: number; readonly n: number; readonly rps: number; readonly chunk: number }
  | {
      readonly kind: 'channels'
      readonly groups: number
      readonly outer: number
      readonly channels: number
      readonly inner: number
    }

/**
 * A fused normalisation (see {@link Backend.normalise}): the layout of its lanes, whether it centres (without: the lane is
 * divided by the root of the mean of its squares, RMS normalisation) and the `eps` added to the variance.
 */
export interface NormSpec {
  readonly layout: NormLayout
  readonly center: boolean
  readonly eps: number
}

/** Which gradients {@link Backend.normaliseGrad} computes (the others are left out of its result). */
export interface NormWants {
  readonly x: boolean
  readonly weight: boolean
  readonly bias: boolean
}

/**
 * The activation functions with a fused kernel of their own (see {@link Backend.activation}), each with the plain numbers it
 * takes, in order: `silu` (x sigmoid(x)), `mish` (x tanh(softplus(x))), `elu` (alpha), `selu` (alpha, scale), `celu` (alpha),
 * `leakyRelu` (slope), `hardswish` (x relu6(x + 3) / 6), `softsign` (x / (1 + |x|)), `logsigmoid` (-softplus(-x)),
 * `softplusBeta` (beta, threshold: softplus(beta x) / beta, the identity above the threshold) and `geluTanh`
 * (0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))).
 */
export type ActivationKernel =
  | 'silu'
  | 'mish'
  | 'elu'
  | 'selu'
  | 'celu'
  | 'leakyRelu'
  | 'hardswish'
  | 'softsign'
  | 'logsigmoid'
  | 'softplusBeta'
  | 'geluTanh'

/**
 * The kernels that slide windows over the spatial axes of a `[B, C, *S]` array (see {@link Backend.window}), for convolution
 * and pooling. The input of each is the array already padded, so a window never leaves it, and a window is a kernel of
 * `kernel[i]` elements spaced by `dilation[i]` along axis `i`, placed every `stride[i]` elements. With `nk` the number of
 * elements of a window and `L` the number of windows (the windows are numbered, and a window's elements, in row-major order),
 * each kernel is, with the inputs in the order listed:
 *
 * - `patches` (`x`): `[B, C, *S]` to `[B, C nk, L]`, the elements of every window of every channel (`im2col`).
 * - `unpatches` (`cols`, `size`): its adjoint, `[B, C nk, L]` to `[B, C, *size]`, adding where windows overlap (`col2im`).
 * - `depthwise` (`x`, `w`): `[B, C, *S]` and `[C m, 1, *kernel]` to `[B, C m, *O]`, every channel with its own `m` filters.
 * - `depthwiseInput` (`g`, `w`, `size`, `channels`): its adjoint in `x`, `[B, C m, *O]` to `[B, C, *size]`.
 * - `depthwiseWeight` (`g`, `x`): its adjoint in `w`, to `[C m, 1, *kernel]`.
 * - `maxPool` (`x`): the maximum of every window, `[B, C, *O]`.
 * - `maxPoolGrad` (`g`, `x`, `y`): the cotangent `g` of `y = maxPool(x)` taken back to the shape of `x`; each window's `g` is shared
 *   equally by the elements equal to the maximum (every one of them if the window holds a NaN, or `g` is not finite).
 * - `maxPoolShare` (`t`, `x`, `y`): its adjoint in `g`: the same shares applied to a tangent `t` of `x`'s shape.
 * - `avgPool` (`x`, `divisor`): the sum of every window divided by its divisor.
 * - `avgPoolAdjoint` (`g`, `divisor`, `size`): its adjoint, to `[B, C, *size]`.
 */
export type WindowKernel =
  | 'patches'
  | 'unpatches'
  | 'depthwise'
  | 'depthwiseInput'
  | 'depthwiseWeight'
  | 'maxPool'
  | 'maxPoolGrad'
  | 'maxPoolShare'
  | 'avgPool'
  | 'avgPoolAdjoint'

/** The geometry of a window kernel (see {@link WindowKernel}): the windows, and what the kernels that need more are given. */
export interface WindowSpec {
  readonly kernel: readonly number[]
  readonly stride: readonly number[]
  readonly dilation: readonly number[]
  /** The spatial size of the array the windows slide over, for the kernels whose result is that array. */
  readonly size?: readonly number[]
  /** The channels of the array the windows slide over (`depthwiseInput`, which cannot tell them from the filters). */
  readonly channels?: number
  /** What `avgPool` divides a window's sum by: one number for every window, or a tensor with one entry for each window in storage order. */
  readonly divisor?: number | Tensor
}

/** Elementwise comparisons; results are bool. */
export type CompareKernel = 'eq' | 'ne' | 'lt' | 'le' | 'gt' | 'ge'

/** Elementwise tests; results are bool. */
export type PredicateKernel = 'isnan' | 'isfinite' | 'isinf'

/** Reductions over axes. */
export type ReduceKernel = 'sum' | 'prod' | 'max' | 'min'

/**
 * The kernel vocabulary a backend implements. Primitives call these on concrete tensors; transformations never see them.
 * A new backend (WASM, WebGPU) implements this interface, and may fall back to the CPU backend for kernels it lacks.
 *
 * @concept tensor-backend
 */
export interface Backend {
  readonly name: string
  wrap<D extends DType>(dtype: D, shape: Shape, data: Storage<D>): Tensor<D>
  unary<D extends DType>(op: UnaryKernel, x: Tensor<D>): Tensor<D>
  predicate(op: PredicateKernel, x: Tensor): Tensor<'bool'>
  binary<D extends DType>(op: BinaryKernel, a: Tensor<D>, b: Tensor<D>): Tensor<D>
  compare(op: CompareKernel, a: Tensor, b: Tensor): Tensor<'bool'>
  map<D extends DType>(x: Tensor, fn: (v: number) => number, dtype: D): Tensor<D>
  map2<D extends DType>(a: Tensor, b: Tensor, fn: (x: number, y: number) => number, dtype: D): Tensor<D>
  reduce<D extends DType>(op: ReduceKernel, x: Tensor<D>, axes: readonly number[], keepDims: boolean): Tensor<D>
  argReduce(op: 'max' | 'min', x: Tensor, axis: number, keepDims: boolean): Tensor<'int32'>
  /**
   * A fused `logsumexp` of a concrete tensor over the given axes (optional: a backend without it gets the composition of
   * `max`, `exp`, `sum` and `log`). Returns `undefined` for the cases it does not take; where it returns, it must equal the
   * composition bit for bit.
   */
  logsumexp?(x: Tensor, axes: readonly number[], keepDims: boolean): Tensor | undefined
  /**
   * A fused `softmax` of a concrete tensor along one axis (optional, like {@link Backend.logsumexp}): the shift by the
   * maximum where it is finite (else 0), `exp(x - shift)`, the sum along the axis in storage order from zero and the
   * division. Returns `undefined` for the cases it does not take; where it returns, it must equal the composition bit for bit.
   */
  softmax?(x: Tensor, axis: number): Tensor | undefined
  /**
   * The gradient of `logsumexp` over the given axes for a cotangent `g` (the reduced axes kept), fused (optional): per lane
   * the shift (the maximum where it is finite, else 0), `e = exp(x - shift)`, its sum `s` in storage order from zero, and
   * `(g / s) e`; on a lane holding +Infinity the limit of the softmax (`g / k` at its k infinite entries, `g` at a NaN, 0
   * elsewhere). Returns `undefined` for the cases it does not take; where it returns, it must equal the composition bit for bit.
   */
  logsumexpGrad?(x: Tensor, g: Tensor, axes: readonly number[]): Tensor | undefined
  /**
   * A fused optimiser update of concrete float64 tensors of one shape (optional, like {@link Backend.softmax}): the outputs of
   * the kind, allocated, with no operand written to. Returns `undefined` for the cases it does not take (another dtype,
   * shapes that differ); where it returns, it must equal the composition of the elementwise kernels bit for bit. A wrong
   * number of operands or plain numbers is an error.
   */
  fusedUpdate?(kind: FusedUpdate, inputs: readonly Tensor[], scalars: readonly number[]): readonly Tensor[] | undefined
  /**
   * A fused activation function of a concrete float64 tensor (optional, like {@link Backend.softmax}): one pass computing, for
   * each element, what the chain of elementwise kernels of the function computes, step for step (see {@link ActivationKernel}
   * for the functions and their plain numbers). Returns `undefined` for the cases it does not take (another dtype); where it
   * returns, it must equal the chain bit for bit.
   */
  activation?(kind: ActivationKernel, x: Tensor, scalars: readonly number[]): Tensor | undefined
  /**
   * The cotangent of {@link Backend.activation} for a cotangent `g` (or the tangent for a tangent), fused (optional): `g` times
   * the slope of the function at `x` in one pass. Returns `undefined` for the cases it does not take.
   */
  activationGrad?(kind: ActivationKernel, x: Tensor, g: Tensor, scalars: readonly number[]): Tensor | undefined
  /**
   * A fused normalisation of a concrete float64 tensor (optional, like {@link Backend.softmax}): per lane the mean (the sum in
   * storage order from zero, divided by the lane size) and the variance of the centred values (the same sum of squares divided
   * by the lane size; without `center` the mean of the squares), then `(x - mean) / sqrt(variance + eps)` (`x / ...` without
   * `center`), times `weight` and plus `bias` where given. The outputs are `[y]`, or with `stats` `[y, mean, variance]` (per
   * lane; `center` only). Returns `undefined` for the cases it does not take (another dtype, an empty lane, parameters of
   * another size); where it returns, it must equal the composition of `mean`, `variance`, `sub`, `sqrt`, `div`, `mul` and
   * `add` bit for bit.
   */
  normalise?(
    spec: NormSpec,
    x: Tensor,
    weight: Tensor | undefined,
    bias: Tensor | undefined,
    stats: boolean,
  ): readonly Tensor[] | undefined
  /**
   * A fused normalisation by given statistics (optional, like {@link Backend.normalise}; `channels` layouts that centre): for
   * the lanes of each channel, `(x - mean) / sqrt(variance + eps)` times `weight` and plus `bias` where given, with the `mean`
   * and `variance` of each channel as vectors (batch normalisation in evaluation). Returns `undefined` for the cases it does
   * not take; where it returns, it must equal the composition bit for bit.
   */
  normaliseFixed?(
    spec: NormSpec,
    x: Tensor,
    mean: Tensor,
    variance: Tensor,
    weight: Tensor | undefined,
    bias: Tensor | undefined,
  ): Tensor | undefined
  /**
   * The gradient of {@link Backend.normalise} for a cotangent `g` of its output, fused (optional): with `xhat` the normalised
   * value and `sd` the root of the variance plus eps of each lane, and `gh = g weight`, `dx = (gh - mean(gh) - xhat
   * mean(gh xhat)) / sd` (without the `mean(gh)` term when not centring), `dweight = sum(g xhat)` and `dbias = sum(g)` over the
   * elements that share a parameter, each sum in storage order. The result holds `[dx, dweight, dbias]`, an entry `undefined`
   * for a gradient that `wants` leaves out. Returns `undefined` for the cases it does not take, as {@link Backend.normalise}.
   */
  normaliseGrad?(
    spec: NormSpec,
    x: Tensor,
    g: Tensor,
    weight: Tensor | undefined,
    wants: NormWants,
  ): readonly (Tensor | undefined)[] | undefined
  /**
   * A window kernel of concrete float64 tensors (optional, like {@link Backend.softmax}; see {@link WindowKernel} for the kernels,
   * their inputs and results): the elements of every window are read in place, with no table of indices and no copy of the
   * windows. A window's sum is taken in ascending order from zero, and where windows overlap a result entry takes the
   * contributions of the windows in the order of the kernel's offsets and then of the windows, which is the order of the gather and
   * scatter chain, the product of `matmul` and the reductions that the kernels stand for, so each equals that chain bit for bit.
   * Returns `undefined` for the cases it does not take (another dtype); the caller then composes the chain.
   */
  window?(kind: WindowKernel, spec: WindowSpec, inputs: readonly Tensor[]): Tensor | undefined
  /**
   * One stage of adaptive average pooling of a concrete float64 tensor along `axis` (optional): window `i` of `size` spans
   * `[floor(i n / size), ceil((i + 1) n / size))` of the `n` entries and its entries are scaled by `1 / width` and added in
   * ascending order, as the product with the averaging matrix did, and with `adjoint` the transpose of that stage (`x` has the
   * `size` pooled entries along the axis and the result the `n` of the original). Returns `undefined` for the cases it does not
   * take; where it returns, it equals the product with the matrix bit for bit, Infinity and NaN included.
   */
  adaptiveAvg?(x: Tensor, axis: number, size: number, adjoint: boolean): Tensor | undefined
  /**
   * A fused LSTM step of float64 tensors (optional, like {@link Backend.softmax}): from the input part `xi` and the hidden part
   * `hp` of the gate pre-activations (both `[..., 4H]`, the gates in the order input, forget, cell, output along the last axis)
   * and the cell state `c` (`[..., H]`), one pass for `z = xi + hp`, the gates `sigmoid(z_i)`, `sigmoid(z_f)`, `tanh(z_g)`,
   * `sigmoid(z_o)`, the new cell state `f c + i g` and the new hidden state `o tanh(c')`. The result is `[h', c']`, and with
   * `keep` (a gradient will follow) a third tensor `[..., 5H]` of residuals for {@link Backend.lstmStepGrad} (what the kernel
   * computed with a library call, so that the gradient need not: its layout is the backend's own). Returns `undefined` for the cases
   * it does not take (another dtype, shapes that do not line up); where it returns, `h'` and `c'` must equal the chain of `add`,
   * `split`, `sigmoid`, `tanh`, `mul` and `add` bit for bit.
   */
  lstmStep?(xi: Tensor, hp: Tensor, c: Tensor, keep: boolean): readonly Tensor[] | undefined
  /**
   * The gradient of {@link Backend.lstmStep} for the cotangents `gh` of `h'` and `gc` of `c'` (at least one is given), fused
   * (optional), from the residuals of the forward pass: the cotangent of `z` (the gradient of both `xi` and `hp`) and that of
   * `c`, each entry what the reverse sweep of the chain computes, in the same order of operations (with the slopes of `sigmoid`
   * and `tanh` of their kernels). A cotangent that is not given counts as a symbolic zero: the output gate's entry is +0 without
   * `gh`, and `c'` takes no share through `tanh`. Returns `undefined` for the cases it does not take.
   */
  lstmStepGrad?(
    xi: Tensor,
    hp: Tensor,
    c: Tensor,
    gh: Tensor | undefined,
    gc: Tensor | undefined,
    residuals: Tensor,
  ): readonly [Tensor, Tensor] | undefined
  /**
   * A fused GRU step of float64 tensors (optional, like {@link Backend.lstmStep}): from the input part `xi` and the hidden part
   * `hp` (both `[..., 3H]`, the gates reset, update, new along the last axis) and the hidden state `h` (`[..., H]`), one pass
   * for `r = sigmoid(xi_r + hp_r)`, `z = sigmoid(xi_z + hp_z)`, `n = tanh(xi_n + r hp_n)` and `h' = n + z (h - n)`. Returns
   * `[h']`, with `keep` (a gradient will follow) and a tensor `[..., 3H]` of residuals for {@link Backend.gruStepGrad} after it, or
   * `undefined` for the cases it does not take; where it returns, `h'` must equal the chain bit for bit.
   */
  gruStep?(xi: Tensor, hp: Tensor, h: Tensor, keep: boolean): readonly Tensor[] | undefined
  /**
   * The gradient of {@link Backend.gruStep} for the cotangent `g` of `h'`, fused (optional), from the residuals of the forward pass:
   * `[dxi, dhp, dh]`, each what the reverse sweep of the chain computes. Returns `undefined` for the cases it does not take.
   */
  gruStepGrad?(
    xi: Tensor,
    hp: Tensor,
    h: Tensor,
    g: Tensor,
    residuals: Tensor,
  ): readonly [Tensor, Tensor, Tensor] | undefined
  scan<D extends DType>(op: 'sum' | 'prod', x: Tensor<D>, axis: number, reverse: boolean): Tensor<D>
  /**
   * The batched product of the last two axes, each operand read transposed when its flag is set (`A^T B`, `A B^T`)
   * without a transposed copy, every entry accumulated over the contracted axis in ascending order.
   */
  matmul<D extends DType>(a: Tensor<D>, b: Tensor<D>, transA?: boolean, transB?: boolean): Tensor<D>
  transpose<D extends DType>(x: Tensor<D>, perm: readonly number[]): Tensor<D>
  broadcastTo<D extends DType>(x: Tensor<D>, shape: Shape): Tensor<D>
  slice<D extends DType>(
    x: Tensor<D>,
    starts: readonly number[],
    stops: readonly number[],
    steps: readonly number[],
  ): Tensor<D>
  sliceScatter<D extends DType>(
    values: Tensor<D>,
    shape: Shape,
    starts: readonly number[],
    steps: readonly number[],
  ): Tensor<D>
  concat<D extends DType>(xs: readonly Tensor<D>[], axis: number): Tensor<D>
  pad<D extends DType>(x: Tensor<D>, widths: readonly (readonly [number, number])[], value: number): Tensor<D>
  take<D extends DType>(x: Tensor<D>, indices: Int32Array, axis: number): Tensor<D>
  takeScatter<D extends DType>(updates: Tensor<D>, indices: Int32Array, axis: number, size: number): Tensor<D>
  takeAlongAxis<D extends DType>(x: Tensor<D>, indices: Tensor<'int32'>, axis: number): Tensor<D>
  putAlongAxisAdd<D extends DType>(updates: Tensor<D>, indices: Tensor<'int32'>, axis: number, shape: Shape): Tensor<D>
  where<D extends DType>(condition: Tensor<'bool'>, a: Tensor<D>, b: Tensor<D>): Tensor<D>
  cast<D extends DType>(x: Tensor, dtype: D): Tensor<D>
  argsort(x: Tensor, axis: number, descending: boolean): Tensor<'int32'>
  /**
   * The first `k` indices along an axis in the order of {@link Backend.argsort} (`largest`: descending), without sorting the
   * whole axis (optional: a backend without it gets `argsort` and a slice). The axis of the result has `min(k, n)` entries,
   * and they must equal the first ones of `argsort` exactly, ties and NaN included.
   */
  argtopk?(x: Tensor, k: number, axis: number, largest: boolean): Tensor<'int32'>
}
