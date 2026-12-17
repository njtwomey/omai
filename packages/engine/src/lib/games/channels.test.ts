import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { sampledShapleyChannels } from './cooperative.ts'
import { projectedReplicatorDynamicsChannels, replicatorChannels } from './evolutionary.ts'
import { cfrChannels } from './extensive-form/cfr.ts'
import { mccfrChannels } from './extensive-form/mccfr.ts'
import * as games from './index.ts'
import { bestResponseDynamicsChannels, fictitiousPlayChannels } from './learning.ts'
import { noRegretChannels } from './no-regret.ts'
import { iteratedEliminationChannels } from './normal-form/dominance.ts'
import { lemkeHowsonChannels } from './normal-form/lemke-howson.ts'
import { psroChannels } from './psro.ts'

const pennies = () => games.matchingPennies()
const dilemma = () => games.prisonersDilemma()
const rps = () => games.rockPaperScissors()
const hawk = [
  [-1, 2],
  [0, 1],
]
const times = { timepoints: [0, 0.5, 1, 1.5, 2] }
const left = { x0: [0.9, 0.1] }
const kuhn = () => games.kuhnPoker()
const glove = games.gloveGame(1, 2)

describeAlgorithmChannels([
  algorithmRow(() => games.sampledShapleyAlgorithm(3, glove, { samples: 20 }), sampledShapleyChannels, 30),
  algorithmRow(() => games.replicatorDynamicsAlgorithm(hawk, { ...times, ...left }), replicatorChannels, 30),
  algorithmRow(() => games.asymmetricReplicatorDynamicsAlgorithm(dilemma(), times), replicatorChannels, 30),
  algorithmRow(() => games.projectedReplicatorDynamicsAlgorithm(rps()), projectedReplicatorDynamicsChannels, 30),
  algorithmRow(() => games.fictitiousPlayAlgorithm(rps()), fictitiousPlayChannels, 30),
  algorithmRow(() => games.stochasticFictitiousPlayAlgorithm(rps()), fictitiousPlayChannels, 30),
  algorithmRow(() => games.bestResponseDynamicsAlgorithm(dilemma()), bestResponseDynamicsChannels, 30),
  algorithmRow(() => games.regretMatchingAlgorithm(pennies()), noRegretChannels, 30),
  algorithmRow(() => games.multiplicativeWeightsAlgorithm(pennies()), noRegretChannels, 30),
  algorithmRow(() => games.psroAlgorithm(rps()), psroChannels, 30),
  algorithmRow(() => games.cfrAlgorithm(kuhn()), cfrChannels, 30),
  algorithmRow(() => games.mccfrAlgorithm(kuhn()), mccfrChannels, 30),
  algorithmRow(() => games.iteratedEliminationAlgorithm(dilemma()), iteratedEliminationChannels, 30),
  algorithmRow(() => games.lemkeHowsonAlgorithm(pennies()), lemkeHowsonChannels, 30),
])
