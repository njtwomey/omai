/**
 * The neural-network workloads, each forward and with its gradient: max and average pooling and a depthwise convolution on a batch
 * of 8 images of 16 channels of 32 x 32, layer, batch and group normalisation and SiLU, GELU and ELU on the same batch, and the LSTM
 * and GRU over 200 steps (batch 8, input 16, hidden 32). The gradient workloads differentiate the sum of the output times a fixed
 * random weight, with respect to the input (and to the weights where there are any).
 */
import type { Value } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Use, Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'nn'

type Params = Record<string, Value>

/** One input of a case by name. */
const at = (p: Params, name: string): Value => p[name] as Value

/** What a case builds: its inputs (the differentiated ones) and the function of them. */
interface Built {
  readonly params: Params
  readonly run: (p: Params) => Value
}

/** The note of a decided change, for the forward and for the gradient. */
interface Notes {
  readonly forward?: string
  readonly gradient?: string
}

const times = (n: number): string => (n > 1 ? `, x ${n}` : '')

/** The forward workload and the gradient workload of one case. */
function pair(
  slug: string,
  what: string,
  build: (use: Use) => Promise<Built>,
  repeats: { readonly forward: number; readonly gradient: number },
  notes: Notes = {},
): Workload[] {
  return [
    {
      id: `nn/${slug}-forward`,
      group: g,
      title: `${what}, forward${times(repeats.forward)}`,
      setup: async (use) => {
        const { params, run } = await build(use)
        return () => repeat(repeats.forward, () => run(params))
      },
      ...(notes.forward === undefined ? {} : { changes: notes.forward }),
    },
    {
      id: `nn/${slug}-gradient`,
      group: g,
      title: `${what}, forward and gradient${times(repeats.gradient)}`,
      setup: async (use) => {
        const { params, run } = await build(use)
        const { grad } = await use('autodiff')
        const { mul, sum } = await use('tensor')
        const { key, normal } = await use('random')
        const weight = normal(key(99), [...run(params).shape])
        const f = grad((p: Params): Value => sum(mul(run(p), weight)))
        return () => repeat(repeats.gradient, () => f(params))
      },
      ...(notes.gradient === undefined ? {} : { changes: notes.gradient }),
    },
  ]
}

/** A batch of 8 images of 16 channels of 32 x 32. */
const images = async (use: Use): Promise<Value> => {
  const { key, normal } = await use('random')
  return normal(key(1), [8, 16, 32, 32])
}

const pairwiseNorm = 'the row statistics add in the pairwise order of the tensor sums (last bits)'
const fusedGradient = 'fused backward pass (input gradient within 3e-16 of the largest entry)'
const cellGradient = 'fused cell: the hidden-weight gradient moves in the last bits (3.4e-16 of the largest entry)'

const pooling: Workload[] = [
  ...pair(
    'max-pool-2x2',
    'maxPool 2 x 2 of 8 x 16 x 32 x 32',
    async (use) => {
      const { maxPool } = await use('nn/functional')
      return { params: { x: await images(use) }, run: (p) => maxPool(at(p, 'x'), 2) }
    },
    { forward: 20, gradient: 5 },
  ),
  ...pair(
    'avg-pool-2x2',
    'avgPool 2 x 2 of 8 x 16 x 32 x 32',
    async (use) => {
      const { avgPool } = await use('nn/functional')
      return { params: { x: await images(use) }, run: (p) => avgPool(at(p, 'x'), 2) }
    },
    { forward: 10, gradient: 5 },
  ),
  ...pair(
    'avg-pool-global',
    'avgPool over the whole 32 x 32 map (one window of 1,024 values a channel) of 8 x 16 x 32 x 32',
    async (use) => {
      const { avgPool } = await use('nn/functional')
      return { params: { x: await images(use) }, run: (p) => avgPool(at(p, 'x'), 32) }
    },
    { forward: 20, gradient: 10 },
    { forward: 'a window of eight values or more along a contiguous axis adds in the pairwise order (last bits)' },
  ),
  ...pair(
    'depthwise-conv2d',
    'depthwise conv2d (16 groups, 3 x 3, padding 1) of 8 x 16 x 32 x 32',
    async (use) => {
      const { conv2d } = await use('nn/functional')
      const { key, normal } = await use('random')
      const w = normal(key(2), [16, 1, 3, 3], { scale: 0.3 })
      return {
        params: { x: await images(use), w },
        run: (p) => conv2d(at(p, 'x'), at(p, 'w'), { groups: 16, padding: 1 }),
      }
    },
    { forward: 2, gradient: 1 },
  ),
]

const normalisation: Workload[] = [
  ...pair(
    'layer-norm',
    'layerNorm over the last two axes (32 x 32, with scale and shift) of 8 x 16 x 32 x 32',
    async (use) => {
      const { layerNorm } = await use('nn/functional')
      const { key, normal } = await use('random')
      const weight = normal(key(2), [32, 32])
      const bias = normal(key(3), [32, 32])
      return {
        params: { x: await images(use), weight, bias },
        run: (p) => layerNorm(at(p, 'x'), [32, 32], { weight: at(p, 'weight'), bias: at(p, 'bias') }),
      }
    },
    { forward: 5, gradient: 2 },
    { forward: pairwiseNorm, gradient: `${pairwiseNorm}; ${fusedGradient}` },
  ),
  ...pair(
    'batch-norm',
    'batchNorm (training, with scale and shift) of 8 x 16 x 32 x 32',
    async (use) => {
      const { batchNorm } = await use('nn/functional')
      const { key, normal } = await use('random')
      const weight = normal(key(2), [16])
      const bias = normal(key(3), [16])
      return {
        params: { x: await images(use), weight, bias },
        run: (p) => batchNorm(at(p, 'x'), { weight: at(p, 'weight'), bias: at(p, 'bias') }).output,
      }
    },
    { forward: 10, gradient: 3 },
    { gradient: fusedGradient },
  ),
  ...pair(
    'group-norm',
    'groupNorm with 4 groups (with scale and shift) of 8 x 16 x 32 x 32',
    async (use) => {
      const { groupNorm } = await use('nn/functional')
      const { key, normal } = await use('random')
      const weight = normal(key(2), [16])
      const bias = normal(key(3), [16])
      return {
        params: { x: await images(use), weight, bias },
        run: (p) => groupNorm(at(p, 'x'), 4, { weight: at(p, 'weight'), bias: at(p, 'bias') }),
      }
    },
    { forward: 8, gradient: 3 },
    { forward: pairwiseNorm, gradient: `${pairwiseNorm}; ${fusedGradient}` },
  ),
]

const activations: Workload[] = [
  ...pair(
    'silu',
    'silu of 8 x 16 x 32 x 32',
    async (use) => {
      const { silu } = await use('nn/functional')
      return { params: { x: await images(use) }, run: (p) => silu(at(p, 'x')) }
    },
    { forward: 5, gradient: 2 },
    { gradient: fusedGradient },
  ),
  ...pair(
    'gelu',
    'gelu (the erf form) of 8 x 16 x 32 x 32',
    async (use) => {
      const { gelu } = await use('nn/functional')
      return { params: { x: await images(use) }, run: (p) => gelu(at(p, 'x')) }
    },
    { forward: 3, gradient: 2 },
    {
      forward: 'FDLIBM rational forms of erf (last bits)',
      gradient: `FDLIBM rational forms of erf (last bits); ${fusedGradient}`,
    },
  ),
  ...pair(
    'elu',
    'elu of 8 x 16 x 32 x 32',
    async (use) => {
      const { elu } = await use('nn/functional')
      return { params: { x: await images(use) }, run: (p) => elu(at(p, 'x')) }
    },
    { forward: 5, gradient: 2 },
    { gradient: fusedGradient },
  ),
]

/** A recurrent network of one layer over 200 steps. */
const recurrentCase =
  (mode: 'LSTM' | 'GRU') =>
  async (use: Use): Promise<Built> => {
    const { recurrent } = await use('nn/functional')
    const { key, normal } = await use('random')
    const { mul } = await use('tensor')
    const gates = mode === 'LSTM' ? 4 : 3
    const scaled = (seed: number, shape: number[], scale: number): Value => mul(normal(key(seed), shape), scale)
    const x = scaled(5, [200, 8, 16], 1)
    return {
      params: {
        weightIh: scaled(1, [gates * 32, 16], 0.3),
        weightHh: scaled(2, [gates * 32, 32], 0.3),
        biasIh: scaled(3, [gates * 32], 0.1),
        biasHh: scaled(4, [gates * 32], 0.1),
      },
      run: (p) => recurrent(x, [[p as never]], { mode }).output,
    }
  }

const recurrentWorkloads: Workload[] = [
  ...pair(
    'lstm-200',
    'LSTM over 200 steps (batch 8, input 16, hidden 32)',
    recurrentCase('LSTM'),
    { forward: 1, gradient: 1 },
    {
      gradient: cellGradient,
    },
  ),
  ...pair(
    'gru-200',
    'GRU over 200 steps (batch 8, input 16, hidden 32)',
    recurrentCase('GRU'),
    { forward: 1, gradient: 1 },
    {
      gradient: cellGradient,
    },
  ),
]

export const nnWorkloads: readonly Workload[] = [...pooling, ...normalisation, ...activations, ...recurrentWorkloads]
