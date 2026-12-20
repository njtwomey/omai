import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { arange, cos, mul, sin, stack, toFlat } from '../tensor/index.ts'
import { type ChannelTable, type CountSteps, stepChannels } from '../trace/index.ts'
import { type AveragingFitChannels, EMBEDDING_FIT } from './channels.ts'
import * as E from './index.ts'

const i = arange(24)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const unlabelled = { x }
const target = Float64Array.from(toFlat(mul(i, 0.1)))
const own: ChannelTable<AveragingFitChannels & { readonly 'own/members': CountSteps }> = {
  ...E.averagingChannels(false),
  'own/members': stepChannels.integer('members'),
}

const forest = E.extraTreesRegressor({ nEstimators: 3, maxDepth: 2 }).fit({ x, y: target }, { key: key(0) })
const boosted = E.gradientBoostingRegressor({ nEstimators: 4, maxDepth: 2 }).fit({ x, y: target }, { key: key(0) })

describeAlgorithmChannels([
  algorithmRow(() => E.refitForestAlgorithm(forest, { x, y: target }), E.refitForestChannels, 4),
  algorithmRow(() => E.refreshBoostingAlgorithm(boosted, { x, y: target }), E.refreshBoostingChannels, 5),
  // Two chains, so that R-hat and the effective sample size are written.
  algorithmRow(() => E.bartAlgorithm({ x, y: target }, { trees: 4, burn: 2, draws: 4, chains: 2 }), E.bartChannels, 6),
  algorithmRow(
    () => E.randomTreesEmbeddingAlgorithm(unlabelled, { nEstimators: 3, maxDepth: 2, minSamplesSplit: 2 }),
    EMBEDDING_FIT,
    30,
  ),
  // The caller's own paths, logged after each member, stand in the table beside the ensemble's.
  algorithmRow(
    () =>
      E.averagingAlgorithm<number, 'own/members'>(
        'averaging',
        { y: target, k: 0 },
        { nEstimators: 3, bootstrap: true },
        {
          fit: (counts) => counts.length,
          outputs: () => target,
          after: (members, ctx) => ctx.log('own/members', members.length),
        },
      ),
    own,
    10,
    [],
    ['own/members'],
  ),
])
