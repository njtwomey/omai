// The channels of the inference methods: each method lists the paths it declares, records nothing beyond its defaults
// until a channel is switched on, and gives every channel back with its type without changing the run.

import { describeMethodChannels, type MethodRow } from '../../../testing/method-channels.ts'
import { DISCRETE, MODELS } from '../../../testing/probprog.ts'
import { cheesMethod } from './chees-method.ts'
import { aiesMethod, ensembleSliceMethod } from './ensemble-methods.ts'
import {
  barkerMethod,
  ellipticalSliceMethod,
  hmcMethod,
  malaMethod,
  mclmcMethod,
  rwmMethod,
  sghmcMethod,
  sgldMethod,
  sliceMethod,
} from './mcmc-methods.ts'
import { nutsMethod } from './nuts-method.ts'
import { temperingMethod } from './tempering-method.ts'

const model = MODELS['normalMean'] as never
const small = { numChains: 2, numWarmup: 40, numDraws: 10 }
/** Long enough for the slow windows of the warm-up. */
const windowed = { numChains: 2, numWarmup: 120, numDraws: 10 }

const kernels: readonly MethodRow[] = (
  [
    ['rwm', rwmMethod],
    ['mala', malaMethod],
    ['barker', barkerMethod],
    ['hmc', hmcMethod],
    ['slice', sliceMethod],
    ['elliptical slice', ellipticalSliceMethod],
    ['sgld', sgldMethod],
    ['sghmc', sghmcMethod],
  ] as const
).map(([name, make]) => ({ name, make: () => make(model), config: windowed }))

describeMethodChannels([
  ...kernels,
  { name: 'mclmc', make: () => mclmcMethod(MODELS['mvn'] as never), config: small },
  { name: 'aies', make: () => aiesMethod(model), config: { ...small, numWalkers: 6 } },
  { name: 'ensemble slice', make: () => ensembleSliceMethod(model), config: { ...small, numWalkers: 6 } },
  { name: 'chees', make: () => cheesMethod(model), config: { ...small, numWalkers: 4 } },
  { name: 'tempering', make: () => temperingMethod(model), config: { ...windowed, numTemperatures: 3, minBeta: 0.3 } },
  { name: 'nuts', make: () => nutsMethod(model), config: windowed },
  { name: 'nuts with a discrete site', make: () => nutsMethod(DISCRETE['mixture'] as never), config: small },
])
