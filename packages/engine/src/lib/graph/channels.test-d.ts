import { test } from 'vitest'
import {
  type Algorithm,
  type ChannelTable,
  type ObservationOf,
  observedRun,
  type RealSteps,
  stepChannels,
} from '../trace/index.ts'
import {
  bfsAlgorithm,
  bfsChannels,
  type Graph,
  type PowerChannels,
  pagerankAlgorithm,
  powerChannels,
  type SpanningTreeChannels,
  topologicalSortAlgorithm,
} from './index.ts'

declare const g: Graph

test('a chosen channel has its type, and nothing else is there', () => {
  const out = observedRun(pagerankAlgorithm(g), powerChannels, { error: true }, { maxSteps: 9 })
  const error: RealSteps = out.observed.error
  // @ts-expect-error: a channel that was not switched on
  void out.observed.x
  void error
})

test('a name the table does not have cannot be chosen', () => {
  // @ts-expect-error: no channel 'eror'
  observedRun(pagerankAlgorithm(g), powerChannels, { eror: true }, { maxSteps: 9 })
})

test('a table fits only the algorithm that writes its names', () => {
  // @ts-expect-error: breadth-first search writes other names
  observedRun(bfsAlgorithm(g, 0), powerChannels, {}, { maxSteps: 9 })
  // @ts-expect-error: PageRank writes other names
  observedRun(pagerankAlgorithm(g), bfsChannels, {}, { maxSteps: 9 })
  const fewer: ChannelTable<{ readonly error: RealSteps }> = { error: powerChannels.error }
  // @ts-expect-error: 'x' is written and not in the table
  observedRun(pagerankAlgorithm(g), fewer, {}, { maxSteps: 9 })
  // An algorithm with no table yet declares other names (here the paths of its contract) or none.
  // @ts-expect-error: the names differ
  observedRun(topologicalSortAlgorithm(g), powerChannels, {}, { maxSteps: 9 })
  const undeclared: Algorithm<number> = { name: 'u', config: {}, init: () => 0, step: (s) => s }
  // @ts-expect-error: an algorithm that declares no names fits no table
  observedRun(undeclared, powerChannels, {}, { maxSteps: 9 })
})

test('a table has every name of its type, with the declared kind', () => {
  // @ts-expect-error: 'x' is missing
  const missing: ChannelTable<PowerChannels> = { error: powerChannels.error }
  // @ts-expect-error: an int32 number where a float64 number is declared
  const wrong: ChannelTable<PowerChannels> = { ...powerChannels, error: stepChannels.integer('e') }
  void [missing, wrong]
})

test('an annotated observe reports only the names of the channels, each as what it is', () => {
  // @ts-expect-error: a name the channels do not have
  const typo = (e: number): ObservationOf<PowerChannels> => ({ metrics: { error: e, eror: e } })
  // @ts-expect-error: a number reported as a tensor
  const kind = (e: number): ObservationOf<PowerChannels> => ({ tensors: { error: { role: 'state', value: [e] } } })
  void [typo, kind]
})

test('an algorithm cannot log a name it does not declare', () => {
  const step: Algorithm<number, keyof SpanningTreeChannels>['step'] = (s, ctx) => {
    ctx.log('mst/weight', s)
    // @ts-expect-error: not a path of the spanning trees
    ctx.log('mst/wieght', s)
    return s
  }
  void step
})
