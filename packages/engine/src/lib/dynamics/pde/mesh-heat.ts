/**
 * The heat equation u_t = D u_xx on an irregular one-dimensional mesh written as message passing, the computation a graph or
 * mesh neural operator learns: each interior node i receives w_ij (u_j - u_i) from its two neighbours j. Geometric weights
 * (2 / (h (h_left + h_right)) with h the length of the edge) are the second difference on a non-uniform grid; uniform weights
 * (1 / mean(h)^2) ignore the edge lengths, as a message function without relative positions would, and are wrong on an
 * irregular mesh. The two ends are held at 0 and time stepping is explicit Euler inside its stability limit.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  all,
  arange,
  asFloat,
  asTensor,
  concat,
  div,
  eye,
  greater,
  item,
  matmul,
  max,
  mul,
  neg,
  reshape,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  zeros,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../../trace/index.ts'

/** How messages are weighted: by the edge lengths (`geometric`), or the same for every edge (`uniform`). */
export type MessageWeights = 'geometric' | 'uniform'

/** The weights of the messages a node receives from the neighbour on its left and on its right (0 at the two ends). */
export interface MessageWeightTensors {
  /** The weight of the message from the left neighbour, `[n]`. */
  readonly left: Tensor
  /** The weight of the message from the right neighbour, `[n]`. */
  readonly right: Tensor
}

function mesh(x: TensorLike, name: string): Tensor {
  const t = reshape(asFloat(asTensor(x)), [-1]) as Tensor
  const n = t.shape[0] ?? 0
  if (n < 3) throw new OmaiError('shape', `${name}: a mesh needs at least three nodes`)
  if (item(all(greater(sub(sliceAxis(t, 0, 1, n), sliceAxis(t, 0, 0, n - 1)), 0))) === 0)
    throw new OmaiError('value', `${name}: the nodes must be strictly increasing`)
  return t
}

/**
 * The two message weights of each interior node of a 1-D mesh. With `'geometric'`, from the lengths h- and h+ of its two
 * edges, w- = 2 / (h- (h- + h+)) and w+ = 2 / (h+ (h- + h+)), so that sum_j w_j (u_j - u_i) is the second difference of u on
 * the non-uniform grid; with `'uniform'` both are 1 / mean(h)^2, blind to the edge lengths. The ends have weight 0.
 *
 * @param x - The nodes, strictly increasing, ends included.
 * @param weights - The rule.
 * @returns The left and right weights of every node.
 * @throws OmaiError with code `shape` for fewer than three nodes and `value` for nodes that do not increase.
 * @concept graph-neural-operator
 * @index function Message weights of the heat equation on an irregular 1-D mesh.
 * @example
 * ```ts
 * import { messageWeights } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(messageWeights([0, 0.5, 1], 'geometric').left) // => [0, 4, 0]
 * ```
 */
export function messageWeights(x: TensorLike, weights: MessageWeights): MessageWeightTensors {
  const t = mesh(x, 'messageWeights')
  const n = t.shape[0] ?? 0
  const h = sub(sliceAxis(t, 0, 1, n), sliceAxis(t, 0, 0, n - 1))
  const hl = sliceAxis(h, 0, 0, n - 2)
  const hr = sliceAxis(h, 0, 1, n - 1)
  let left: Tensor
  let right: Tensor
  if (weights === 'geometric') {
    const span = add(hl, hr)
    left = div(2, mul(hl, span)) as Tensor
    right = div(2, mul(hr, span)) as Tensor
  } else if (weights === 'uniform') {
    const flat = div(1, square(div(sub(sliceAxis(t, 0, n - 1, n), sliceAxis(t, 0, 0, 1)), n - 1))) as Tensor
    left = mul(flat, add(mul(hl, 0), 1)) as Tensor
    right = left
  } else throw new OmaiError('value', `messageWeights: unknown weights ${String(weights)}`)
  const end = zeros([1])
  return { left: concat([end, left, end], 0) as Tensor, right: concat([end, right, end], 0) as Tensor }
}

/** The message-passing operator as a matrix: row i adds w(i, i-1) (u_{i-1} - u_i) + w(i, i+1) (u_{i+1} - u_i). */
function messageOperator(w: MessageWeightTensors): Tensor {
  const n = w.left.shape[0] ?? 0
  const column = (v: Tensor): Tensor => reshape(v, [n, 1]) as Tensor
  return add(
    add(mul(column(w.left), eye(n, n, -1)), mul(column(w.right), eye(n, n, 1))),
    mul(column(neg(add(w.left, w.right)) as Tensor), eye(n)),
  ) as Tensor
}

/** The largest step that keeps explicit Euler stable by a margin: 0.4 / (D max_i (w-_i + w+_i)). */
function stableStep(w: MessageWeightTensors, diffusivity: number): number {
  return 0.4 / (diffusivity * (item(max(add(w.left, w.right))) as number))
}

function startOf(u0: TensorLike, n: number, name: string): Tensor {
  const u = reshape(asFloat(asTensor(u0)), [-1]) as Tensor
  if (u.shape[0] !== n) throw new OmaiError('shape', `${name}: u0 needs ${n} values, one for each node`)
  // The ends are held at 0.
  const interior = sliceAxis(u, 0, 1, n - 1)
  return concat([zeros([1]), interior, zeros([1])], 0) as Tensor
}

function checkRun(diffusivity: number, time: number, name: string): void {
  if (!(diffusivity > 0) || !(time > 0)) throw new OmaiError('value', `${name}: diffusivity and time must be positive`)
}

/** The result of {@link meshHeatRollout}. */
export interface MeshHeatRollout {
  /** The times of the frames, `[frames]`. */
  readonly times: Tensor
  /** The solution at each frame, `[frames, n]`. */
  readonly states: Tensor
  /** The explicit Euler steps taken in all. */
  readonly steps: number
}

/**
 * The heat equation on a 1-D mesh by explicit message passing, from the values u0 (the ends held at 0), over equal frames of
 * time. The step is the largest that is at most 0.4 / (D max_i (w-_i + w+_i)) and divides the time between frames evenly.
 * Geometric weights converge to the solution of the equation as the mesh is refined; uniform weights do not on an irregular
 * mesh, because they treat every edge as the same length.
 *
 * @param x - The mesh nodes, strictly increasing, ends included.
 * @param u0 - The values at the nodes.
 * @param options - Diffusivity D, the final time, the number of frames (at least 2) and the weights.
 * @returns The times, the states at each of them and the number of steps.
 * @throws OmaiError with code `shape` for a mesh of fewer than three nodes or values that do not match it, and `value` for
 *   nodes that do not increase, a non-positive diffusivity or time and fewer than two frames.
 * @concept graph-neural-operator
 * @index function Heat equation on an irregular mesh as explicit message passing.
 * @example
 * ```ts
 * import { meshHeatRollout } from 'omai-engine/dynamics/pde'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [0, 0.25, 0.5, 0.75, 1]
 * const run = meshHeatRollout(x, [0, 1, 1, 1, 0], { diffusivity: 0.1, time: 0.1, frames: 3, weights: 'geometric' })
 * toFlat(run.times) // => [0, 0.05, 0.1]
 * run.states.shape // => [3, 5]
 * ```
 */
export function meshHeatRollout(
  x: TensorLike,
  u0: TensorLike,
  options: {
    readonly diffusivity: number
    readonly time: number
    readonly frames: number
    readonly weights: MessageWeights
  },
): MeshHeatRollout {
  const { diffusivity, time, frames, weights } = options
  checkRun(diffusivity, time, 'meshHeatRollout')
  if (!(Number.isInteger(frames) && frames >= 2))
    throw new OmaiError('value', 'meshHeatRollout: frames must be an integer of at least 2')
  const nodes = mesh(x, 'meshHeatRollout')
  const n = nodes.shape[0] ?? 0
  const w = messageWeights(nodes, weights)
  const operator = mul(messageOperator(w), diffusivity)
  const gap = time / (frames - 1)
  const perFrame = Math.max(1, Math.ceil(gap / stableStep(w, diffusivity)))
  const dt = gap / perFrame
  let u = startOf(u0, n, 'meshHeatRollout')
  const states: Tensor[] = [u]
  for (let f = 1; f < frames; f++) {
    for (let s = 0; s < perFrame; s++) u = add(u, mul(reshape(matmul(operator, reshape(u, [n, 1])), [n]), dt)) as Tensor
    states.push(u)
  }
  return {
    times: mul(arange(0, frames), gap) as Tensor,
    states: stack(states, 0) as Tensor,
    steps: perFrame * (frames - 1),
  }
}

/** The state of {@link meshHeatAlgorithm}. */
export interface MeshHeatState {
  /** Euler steps taken. */
  readonly step: number
  /** The time reached. */
  readonly time: number
  /** The values at the nodes. */
  readonly u: Tensor
}

/** Options of {@link meshHeatAlgorithm}. */
export interface MeshHeatOptions {
  readonly diffusivity: number
  /** The final time. */
  readonly time: number
  /** Default `'geometric'`. */
  readonly weights?: MessageWeights
  /** The largest step (default 0.4 / (D max w), inside the stability limit 2 / (D max w)); the steps divide the time evenly. */
  readonly dt?: number
  readonly name?: string
}

/** The paths {@link meshHeatAlgorithm} logs, as a type. */
export type MeshHeatPath = 'mesh/u' | 'mesh/time' | 'mesh/norm'

/** What the mesh heat solver logs, by path: the values at the nodes, the time and their Euclidean norm. */
export const meshHeatContract: Contract<MeshHeatState, MeshHeatPath> = defineContract({
  'mesh/u': tensor({ role: 'state', shape: ['node'], description: 'the values at the mesh nodes after the step' }),
  'mesh/time': scalar({ description: 'the time reached' }),
  'mesh/norm': scalar({
    description: 'the Euclidean norm of the values, which the heat equation shrinks',
    direction: 'lower',
  }),
})

/** What {@link meshHeatAlgorithm} writes. */
export interface MeshHeatChannels {
  readonly 'mesh/u': TensorSteps<'float64'>
  readonly 'mesh/time': RealSteps
  readonly 'mesh/norm': RealSteps
}

/**
 * The channels of {@link meshHeatAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { meshHeatChannels } from 'omai-engine/dynamics/pde'
 * Object.keys(meshHeatChannels).length // => 3
 * ```
 */
export const meshHeatChannels: ChannelTable<MeshHeatChannels> = {
  'mesh/u': stepChannels.float64(meshHeatContract['mesh/u'].description, 'node'),
  'mesh/time': stepChannels.real(meshHeatContract['mesh/time'].description),
  'mesh/norm': stepChannels.real(meshHeatContract['mesh/norm'].description, 'lower'),
}

/**
 * The heat equation on a 1-D mesh as a steppable simulation: one explicit Euler step of message passing a step, logging the
 * values at the nodes, the time and the norm of the values. The steps are equal and end exactly at the final time; the step
 * is the largest allowed (or less). Run it with a larger `dt` than the stability limit to watch the scheme blow up. The state
 * serialises and resumes.
 *
 * @param x - The mesh nodes, strictly increasing, ends included.
 * @param u0 - The values at the nodes (the ends are set to 0).
 * @param options - Diffusivity, final time, weights and the largest step.
 * @returns The algorithm; it logs the paths of {@link meshHeatContract}.
 * @throws OmaiError with code `shape` for a mesh of fewer than three nodes or values that do not match it, and `value` for
 *   nodes that do not increase and a non-positive diffusivity, time or step.
 * @concept graph-neural-operator
 * @index algorithm Explicit message-passing heat equation on an irregular 1-D mesh, one Euler step a step.
 * @example
 * ```ts
 * import { meshHeatAlgorithm } from 'omai-engine/dynamics/pde'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const heat = meshHeatAlgorithm([0, 0.25, 0.5, 0.75, 1], [0, 1, 1, 1, 0], { diffusivity: 0.1, time: 0.1 })
 * runAlgorithm(heat, { maxSteps: 1000 }).state.time // => 0.1
 * ```
 */
export function meshHeatAlgorithm(
  x: TensorLike,
  u0: TensorLike,
  options: MeshHeatOptions,
): Algorithm<MeshHeatState, MeshHeatPath> {
  const { diffusivity, time } = options
  checkRun(diffusivity, time, 'meshHeatAlgorithm')
  const nodes = mesh(x, 'meshHeatAlgorithm')
  const n = nodes.shape[0] ?? 0
  const w = messageWeights(nodes, options.weights ?? 'geometric')
  const operator = mul(messageOperator(w), diffusivity)
  const largest = options.dt ?? stableStep(w, diffusivity)
  if (!(largest > 0)) throw new OmaiError('value', 'meshHeatAlgorithm: dt must be positive')
  const steps = Math.ceil(time / largest)
  const dt = time / steps
  const start = startOf(u0, n, 'meshHeatAlgorithm')
  return {
    name: options.name ?? 'mesh-heat',
    config: { nodes: n, diffusivity, time, steps, dt, weights: options.weights ?? 'geometric' },
    schema: withContract(channels({}), meshHeatContract),
    init: () => ({ step: 0, time: 0, u: start }),
    step: (s, ctx) => {
      const u = add(s.u, mul(reshape(matmul(operator, reshape(s.u, [n, 1])), [n]), dt)) as Tensor
      const now = (s.step + 1) * dt
      if (ctx.wants('mesh/u')) ctx.log('mesh/u', u)
      if (ctx.wants('mesh/time')) ctx.log('mesh/time', now)
      if (ctx.wants('mesh/norm')) ctx.log('mesh/norm', item(sqrt(sum(square(u)))) as number)
      return { step: s.step + 1, time: now, u }
    },
    done: (s) => divergedIfNotFinite(toFlat(s.u)) ?? (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${steps} steps were taken` : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as MeshHeatState,
  }
}
