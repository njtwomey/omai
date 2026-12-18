/**
 * The typed channels of the kernel methods (`mcmcMethodOf` and `nutsMethod`): what a run of chains can report at
 * every step. The methods' contracts are built from this table, `withObservables` switches channels on beside the
 * defaults, and `observed` reads them back.
 */

import type { Tensor } from '../../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../../trace/index.ts'

/** What a chain reports when a slow warm-up window closes. */
export interface McmcWindow {
  readonly chain: number
  readonly stepSize: number
  readonly inverseMassMatrix: readonly number[]
}

/** What one column of `mcmc/position` holds: a chain's (or a walker's) value of one unconstrained coordinate. */
export interface McmcColumn {
  readonly chain: number
  readonly site: string
}

/**
 * What a kernel method can report. Each name is a path of the method's contract. A position of `[chains, dim]` is read
 * as the log holds it: one flat tensor, row-major, whose columns `init/columns` names.
 */
export interface McmcChannels {
  readonly 'init/tries': Tensor<'int32'>
  readonly 'init/potential': Tensor<'float64'>
  readonly 'init/columns': readonly McmcColumn[]
  readonly 'mcmc/stage': CountSteps
  readonly 'mcmc/logDensity': TensorSteps
  readonly 'mcmc/stepSize': TensorSteps
  readonly 'mcmc/accept': TensorSteps
  readonly 'mcmc/accepted': TensorSteps<'int32'>
  readonly 'mcmc/numSteps': TensorSteps<'int32'>
  readonly 'mcmc/divergent': TensorSteps<'int32'>
  readonly 'mcmc/treeDepth': TensorSteps<'int32'>
  readonly 'mcmc/energy': TensorSteps
  readonly 'mcmc/position': TensorSteps
  readonly 'mcmc/divergences': CountSteps
  readonly 'mcmc/kept': CountSteps
  readonly 'mcmc/windowEnd': Stepped<readonly McmcWindow[]>
  readonly 'mcmc/site': CountSteps
}

const hamiltonian = 'a Hamiltonian kernel'

/**
 * The channels of a kernel method. A tensor `[chains]` has one entry per chain (per ensemble for an ensemble method).
 *
 * @index table Typed channels of the kernel (MCMC) methods.
 * @example
 * ```ts
 * import { mcmcChannels } from 'omai-engine/probprog/inference'
 * mcmcChannels['mcmc/accept'].type.kind // => 'tensor'
 * ```
 */
export const mcmcChannels: ChannelTable<McmcChannels> = {
  'init/tries': onceChannel("tries the search for each chain's start made", valueTypes.int32(['chains'])),
  'init/potential': onceChannel("the potential energy at each chain's starting point", valueTypes.float64(['chains'])),
  'init/columns': onceChannel(
    'the chain and coordinate of each column of mcmc/position, in order',
    valueTypes.list(valueTypes.record({ chain: valueTypes.integer(), site: valueTypes.text() })),
  ),
  'mcmc/stage': stepChannels.integer('1 while adapting, 2 while drawing, 3 while recovering enumerated sites'),
  'mcmc/logDensity': stepChannels.float64('the log density of each chain now', 'chains'),
  'mcmc/stepSize': onlyWhen(
    'a kernel with a step size',
    stepChannels.float64('the step size, proposal scale or friction-scaled step each chain used', 'chains'),
  ),
  'mcmc/accept': stepChannels.float64("the acceptance probability of each chain's transition", 'chains'),
  'mcmc/accepted': stepChannels.int32('1 for each chain whose transition took a new point', 'chains'),
  'mcmc/numSteps': onlyWhen(
    'a kernel that counts the work of a transition',
    stepChannels.int32(
      "each chain's work in its transition: leapfrog or integrator steps, or density evaluations for slice moves",
      'chains',
    ),
  ),
  'mcmc/divergent': onlyWhen(hamiltonian, stepChannels.int32('1 for each chain whose transition diverged', 'chains')),
  'mcmc/treeDepth': onlyWhen(
    'a kernel that builds trees',
    stepChannels.int32('the NUTS tree depth of each chain', 'chains'),
  ),
  'mcmc/energy': onlyWhen(hamiltonian, stepChannels.float64('the Hamiltonian of each chain now', 'chains')),
  'mcmc/position': stepChannels.float64("every chain's position on the unconstrained scale", 'chains * dim'),
  'mcmc/divergences': stepChannels.integer('divergent transitions after warm-up, all chains, so far', 'lower'),
  'mcmc/kept': stepChannels.integer('draws kept per chain so far'),
  'mcmc/windowEnd': onlyWhen(
    'a family that adapts in windows, with a warm-up long enough to have them',
    stepChannel(
      'a chain finished a slow warm-up window: its new step size and inverse mass matrix',
      valueTypes.record({
        chain: valueTypes.integer(),
        stepSize: valueTypes.real(),
        inverseMassMatrix: valueTypes.list(valueTypes.real()),
      }),
    ),
  ),
  'mcmc/site': onlyWhen(
    'a model with enumerated discrete sites',
    stepChannels.integer('the draw whose enumerated discrete sites are being recovered'),
  ),
}
