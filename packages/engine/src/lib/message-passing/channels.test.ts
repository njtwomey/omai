import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { factor, factorGraph } from '../pgm/index.ts'
import { alphaEpChannels } from './algorithms/alpha.ts'
import { ampChannels } from './algorithms/amp.ts'
import { ecChannels } from './algorithms/consistent.ts'
import { mpChannels, vmpChannels } from './algorithms/named.ts'
import { numericEpChannels } from './algorithms/numerical.ts'
import { powerEpChannels } from './algorithms/power.ts'
import { regionBpChannels } from './algorithms/regions.ts'
import { skillHistoryChannels } from './algorithms/skills.ts'
import { stochasticEpChannels } from './algorithms/stochastic.ts'
import { stochasticVmpChannels } from './algorithms/stochastic-vmp.ts'
import { structuredVmpChannels } from './algorithms/structured.ts'
import { messagePassingChannels } from './engine/run.ts'
import * as mp from './index.ts'

const operators = mp.defaultOperators()
const probit = (observed: number) =>
  mp.compileGraph(
    {
      variables: [
        { name: 'x', family: { kind: 'gaussian' } },
        { name: 'y', family: { kind: 'bernoulli' }, observed },
      ],
      factors: [mp.gaussianPrior('x', 0, 1), { operator: 'probit', args: ['y', 'x'] }],
    },
    operators,
  )
const table = (weight: number) =>
  mp.compileGraph(
    {
      variables: [
        { name: 'a', family: { kind: 'discrete', size: 2 } },
        { name: 'b', family: { kind: 'discrete', size: 2 } },
      ],
      factors: [
        mp.discretePrior('a', [0.3, 0.7]),
        {
          operator: 'table',
          args: ['a', 'b'],
          params: { states: [2, 2], values: [0.9, 0.1, 0.2, 0.8].map((v) => v * weight) },
        },
      ],
    },
    operators,
  )
const bell = mp.numericOperator({
  name: 'bell',
  arity: 2,
  logDensity: ([x, y]) => -0.5 * ((x as number) - (y as number)) ** 2,
})
const curved = (observed: number) =>
  mp.compileGraph(
    {
      variables: [
        { name: 'x', family: { kind: 'gaussian' } },
        { name: 'y', family: { kind: 'gaussian' }, observed },
      ],
      factors: [mp.gaussianPrior('x', 0, 1), { operator: 'bell', args: ['x', 'y'] }],
    },
    { ...operators, bell },
  )
const spins = (diagonal: number, between = -0.1) =>
  mp.expectationConsistentGraph({
    precision: [diagonal, between, between, diagonal],
    sites: [{ kind: 'spin', field: 0.8 }, { kind: 'spin' }],
  })
const probitRows = (first: number) => {
  const rows = [
    [1, 0.5],
    [1, -1.2],
    [1, 0.8],
    [1, 1.5],
  ]
  return mp.compileGraph(
    {
      variables: [
        { name: 'w', family: { kind: 'gaussian-mv', size: 2 } },
        ...rows.map((_, i) => ({
          name: `y${i}`,
          family: { kind: 'bernoulli' as const },
          observed: i === 0 ? first : i % 2,
        })),
      ],
      factors: [
        { operator: 'prior', args: ['w'], params: { eta: [0, 0, 0.25, 0, 0, 0.25] } },
        ...rows.map((a, i) => ({ operator: 'probit-row', args: [`y${i}`, 'w'], params: { a } })),
      ],
    },
    operators,
  )
}
const hierarchy = (first: number) => {
  const names = ['a', 'b', 'c', 'd']
  return mp.compileGraph(
    {
      variables: [
        { name: 'mu', family: { kind: 'gaussian' } },
        ...names.map((n) => ({ name: n, family: { kind: 'gaussian' as const } })),
        ...names.map((n, i) => ({
          name: `y${n}`,
          family: { kind: 'gaussian' as const },
          observed: i === 0 ? first : i - 1.5,
        })),
      ],
      factors: [
        { operator: 'prior', args: ['mu'], params: { eta: [0, 0.1] } },
        ...names.flatMap((n) => [
          { operator: 'gaussian', args: [n, 'mu'], params: { precision: 1 } },
          { operator: 'gaussian', args: [`y${n}`, n], params: { precision: 4 } },
        ]),
      ],
    },
    operators,
  )
}
const states = ['0', '1']
const chain = (p: number) =>
  mp.regionGraph(
    factorGraph(
      [
        { name: 'a', states },
        { name: 'b', states },
        { name: 'c', states },
      ],
      [
        factor(['a'], [2], [p, 0.7]),
        factor(['a', 'b'], [2, 2], [0.9, 0.1, 0.2, 0.8]),
        factor(['b', 'c'], [2, 2], [0.7, 0.3, 0.4, 0.6]),
      ],
    ),
    { kind: 'bethe' },
  )
const measurements = (y: number) => ({ matrix: [1, 0, 0, 1], rows: 2, columns: 2, y: [y, -1] })
const shrink = { prior: { kind: 'gaussian' as const, variance: 1 } }
const settings: mp.EngineSettings = {
  projection: mp.momentProjection,
  schedule: 'serial',
  granularity: 'sweep',
  damping: 0,
  improper: 'skip',
  tol: 1e-9,
  maxSweeps: 10,
}
const once = { maxSweeps: 1 }

describeAlgorithmChannels([
  algorithmRow(
    () => mp.trueskillThroughTimeAlgorithm([{ teams: [0, 1] }, { teams: [0, 1] }]),
    skillHistoryChannels,
    200,
  ),
  algorithmRow(() => mp.alphaEpAlgorithm(probit(1), { alpha: 0.5, ...once }), alphaEpChannels, 30),
  algorithmRow(() => mp.ampAlgorithm(measurements(1), shrink), ampChannels, 30),
  algorithmRow(() => mp.ecAlgorithm(spins(2), once), ecChannels, 60),
  algorithmRow(() => mp.epAlgorithm(probit(1), once), mpChannels, 30),
  algorithmRow(() => mp.bpAlgorithm(table(1), once), mpChannels, 30),
  algorithmRow(() => mp.vmpAlgorithm(hierarchy(-1.5), once), vmpChannels, 30),
  algorithmRow(
    () => mp.numericEpAlgorithm(curved(1), { rule: mp.gaussHermiteRule(16), ...once }),
    numericEpChannels,
    30,
  ),
  algorithmRow(() => mp.powerEpAlgorithm(probit(1), { power: 0.5, ...once }), powerEpChannels, 30),
  algorithmRow(() => mp.regionBpAlgorithm(chain(0.3)), regionBpChannels, 30),
  algorithmRow(
    () => mp.stochasticVmpAlgorithm(hierarchy(-1.5), { globals: ['mu'], batch: 2, localSweeps: 1, elboEvery: 1 }),
    stochasticVmpChannels,
    30,
  ),
  algorithmRow(() => mp.stochasticEpAlgorithm(probitRows(1), { order: 'sequential' }), stochasticEpChannels, 20),
  algorithmRow(() => mp.structuredVmpAlgorithm(hierarchy(-1.5), once), structuredVmpChannels, 30),
  algorithmRow(() => mp.messagePassingAlgorithm(probit(1), { ...settings, ...once }), messagePassingChannels, 30),
])
