import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { bernoulli, categorical, normal } from '../dists/index.ts'
import { key } from '../random/index.ts'
import { add, mul, take, type Value } from '../tensor/index.ts'
import { initialParamsChannels } from './density.ts'
import { abcSmcRunChannels } from './engines/abc.ts'
import { emRunChannels } from './engines/em.ts'
import { gibbsRunChannels } from './engines/gibbs.ts'
import { inferDiscreteChannels, mcmcRunChannels } from './engines/nuts.ts'
import { particleFilterRunChannels } from './engines/smc.ts'
import * as pp from './index.ts'
import { boostedRunChannels } from './variational/engines/boosted.ts'
import { mixtureChannels } from './variational/engines/collapsed.ts'
import { pathfinderRunChannels } from './variational/engines/pathfinder.ts'
import { svgdProgramChannels } from './variational/engines/svgd.ts'
import { conjugateNaturalGradientChannels } from './variational/engines/svi-natural.ts'

const unit = () => {
  pp.sample('x', normal(0, 1))
}
const Y = [0.3, -1.2, 2.1, 0.8]
const mean = (first: number) => () => {
  const mu = pp.sample('mu', normal(0, 2))
  pp.plate('data', 4, () => pp.observe('y', normal(mu, 1.5), [first, ...Y.slice(1)]))
}
const groups = (first: number) => () => {
  const mu = pp.param('mu', [-1, 1])
  pp.plate('n', 6, () => {
    const z = pp.sample('z', categorical({ probs: [0.5, 0.5] }))
    pp.observe('y', normal(take(mu, z), 0.5), [first, -1.9, -2.2, 2.0, 1.8, 2.3])
  })
}
const coin = (first: number) => () => {
  const c = pp.sample('c', bernoulli({ probs: 0.4 }))
  pp.observe('y', normal(mul(c, 3), 1), first)
}
const walk = (first: number) => () =>
  pp.markov(
    't',
    4,
    (t, x: Value | number) => {
      const z = pp.sample(`x${t}`, normal(x, 1))
      pp.observe(`y${t}`, normal(z, 1), t === 0 ? first : t)
      return z
    },
    0,
  )
const switched = (first: number) => () => {
  const mu = pp.sample('mu', normal(0, 2))
  const c = pp.sample('c', bernoulli({ probs: 0.4 }))
  pp.observe('y', normal(add(mu, mul(c, 3)), 1), first)
}
const chains = { key: key(0), numChains: 2, numWarmup: 20, numDraws: 3 }
const sound = mean(0.3)
const mixtureModel = { components: 2, alpha: 1, emission: { kind: 'gaussian' as const, sd: 1 } }
const points = (first: number) => ({ x: [first, -1.8, 2, 2.1] })

describeAlgorithmChannels([
  algorithmRow(
    () => pp.initialParamsAlgorithm(pp.potentialEnergy(unit, undefined), unit, undefined, { key: key(0) }),
    initialParamsChannels,
    5,
    [],
    ['init/tries', 'init/potential', 'init/valid'],
  ),
  algorithmRow(() => pp.abcSmcAlgorithm(mean(0.3), undefined, { numParticles: 30 }), abcSmcRunChannels, 4),
  algorithmRow(() => pp.emAlgorithm(groups(-2.1), undefined), emRunChannels, 30),
  algorithmRow(() => pp.gibbsAlgorithm(mean(0.3), undefined), gibbsRunChannels, 5),
  algorithmRow(() => pp.inferDiscreteAlgorithm(coin(2), undefined, {}, key(0)), inferDiscreteChannels, 30),
  algorithmRow(() => pp.mcmcAlgorithm(switched(2), undefined, chains), mcmcRunChannels, 30),
  algorithmRow(
    () => pp.particleFilterAlgorithm(walk(0), undefined, { numParticles: 20 }),
    particleFilterRunChannels,
    30,
  ),
  algorithmRow(() => pp.boostedAlgorithm(sound, { components: 2, inner: 5, elboDraws: 20 }), boostedRunChannels, 3),
  algorithmRow(() => pp.meanFieldMixtureAlgorithm(mixtureModel, points(-2)), mixtureChannels, 30),
  algorithmRow(() => pp.collapsedMixtureAlgorithm(mixtureModel, points(-2)), mixtureChannels, 30),
  algorithmRow(
    () => pp.pathfinderAlgorithm(sound, undefined, { elboDraws: 5, numDraws: 30 }),
    pathfinderRunChannels,
    60,
  ),
  algorithmRow(() => pp.svgdProgramAlgorithm(sound, { particles: 4 }), svgdProgramChannels, 4),
  algorithmRow(() => pp.conjugateNaturalGradientAlgorithm(sound, undefined), conjugateNaturalGradientChannels, 4),
])
