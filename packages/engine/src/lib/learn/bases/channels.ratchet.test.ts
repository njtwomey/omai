/**
 * The ratchet of typed channels: every estimator of the agent index either lists its channels or is named in
 * `testing/untyped-estimators.ts`, and that list only shrinks. A new estimator without channels fails here; a converted
 * one fails until its name is taken off. Run with `OMAI_OBSERVABLES=shrink` to take the converted names off. When the
 * list is empty, it, this test and the untyped bases go, and channels become required by the types
 * (`docs/observability/channels.md`, "Making channels mandatory").
 */

import { readFileSync, writeFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { MODELS } from '../../../testing/probprog.ts'
import { untyped } from '../../../testing/untyped-estimators.ts'
import { filtering } from '../../dynamics/index.ts'
import { ar1CoefficientFamily, ar1Observations } from '../../probprog/models/ar1-parameters.ts'
import { bayesianGam } from '../../probprog/models/bayesian-gam.ts'
import { linspace, toFlat } from '../../tensor/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../../trees/index.ts'

/** How many names the list holds: lower it when a name goes; it never rises. */
const CEILING = 40

interface Entry {
  readonly kind: string
  readonly name: string
  readonly level: string
  readonly folder: string
}

const index = JSON.parse(readFileSync(new URL('../../../../index/index.json', import.meta.url), 'utf8')) as {
  readonly entries: readonly Entry[]
}
const estimators = index.entries.filter((e) => e.kind === 'estimator' && e.level === 'symbol')

/** What the factories that cannot be called bare are called with, so that one with channels is seen to have them. */
const searched = (): readonly unknown[] => [decisionTreeClassifier(), { maxDepth: [1, 2] }]
const wrapped = (): readonly unknown[] => [{ estimator: decisionTreeClassifier() }]
const based = (): readonly unknown[] => [decisionTreeClassifier()]
const regressed = (): readonly unknown[] => [decisionTreeRegressor()]

const linearParticles = () =>
  filtering.gaussianParticleModel({ f: (x) => x, h: (x) => x, Q: [[1]], R: [[1]], x0: [0], P0: [[1]] })

/** An inference method is bound to a model. */
const programmed = (): readonly unknown[] => [MODELS['normalMean']]

/** The methods of `probprog/inference` that are made from a model alone. */
const onModels = [
  'abcRejection',
  'abcSmc',
  'aies',
  'barker',
  'bpSpec',
  'bridgeSampling',
  'chain',
  'chees',
  'conjugate',
  'ellipticalSlice',
  'em',
  'ensembleSlice',
  'enumeration',
  'epGrid',
  'epMultiStart',
  'epSpec',
  'gaussian',
  'gibbs',
  'hmc',
  'importance',
  'importanceEvidence',
  'mala',
  'mclmc',
  'nested',
  'nuts',
  'particleFilter',
  'rwm',
  'sghmc',
  'sgld',
  'slice',
  'steppingStone',
  'temperedSmc',
  'tempering',
  'thermodynamicIntegration',
  'vmpSpec',
]

const ARGUMENTS: Readonly<Record<string, () => readonly unknown[]>> = {
  ...Object.fromEntries(onModels.map((name) => [`probprog/inference/${name}Method`, programmed])),
  'probprog/variational/methods/amortisedSviMethod': () => [MODELS['normalMean'], { sites: ['mu'], input: () => 0 }],
  'probprog/variational/methods/collapsedSviMethod': programmed,
  'probprog/variational/methods/graphSviMethod': programmed,
  'probprog/models/bayesianGamMethod': () => [
    'laplace',
    bayesianGam(toFlat(linspace(0, 1, 8)), toFlat(linspace(1, 2, 8)), { k: 5 }),
  ],
  'probprog/validation/sbcMethod': () => [{ numRanks: 1, simulate: () => ({ data: 0, truth: {} }), fit: () => ({}) }],
  'probprog/inference/hybridMethod': () => [MODELS['normalMean'], { blocks: [] }],
  'probprog/inference/particleGibbsMethod': () => [ar1CoefficientFamily, ar1Observations],
  'probprog/inference/pmmhMethod': () => [ar1CoefficientFamily, ar1Observations],
  'probprog/inference/stateSpaceFilterMethod': () => [linearParticles(), [0]],
  'ensembles/stackingClassifier': () => [{ estimators: [['tree', decisionTreeClassifier()]] }],
  'ensembles/stackingRegressor': () => [{ estimators: [['tree', decisionTreeRegressor()]] }],
  'ensembles/votingClassifier': () => [{ estimators: [['tree', decisionTreeClassifier()]] }],
  'ensembles/votingRegressor': () => [{ estimators: [['tree', decisionTreeRegressor()]] }],
  'learn/attributeClassifier': () => [{ attributes: [[0], [1]], estimator: decisionTreeClassifier() }],
  'learn/coTeaching': based,
  'learn/coTraining': based,
  'learn/elkanNoto': based,
  'learn/multipleInstanceSvm': based,
  'learn/s3vm': based,
  'learn/selfTraining': based,
  'learn/triTraining': based,
  'learn/sequenceModelTrainer': () => [],
  'learn/binaryRelevance': based,
  'learn/calibratedClassifierCV': wrapped,
  'learn/classifierChain': based,
  'learn/ensembleOfChains': based,
  'learn/independentOutputs': () => ['outputs', decisionTreeClassifier(), 'classification'],
  'learn/labelPowerset': based,
  'learn/multiOutputClassifier': based,
  'learn/multiOutputRegressor': regressed,
  'learn/nestedDichotomies': based,
  'learn/oneVsOne': based,
  'learn/oneVsRest': based,
  'learn/outputCode': based,
  'learn/rakel': based,
  'learn/regressorChain': regressed,
  'learn/makePipeline': () => [decisionTreeClassifier()],
  'learn/model-selection/fixedThresholdClassifier': wrapped,
  'learn/model-selection/tunedThresholdClassifierCV': wrapped,
  'learn/pipeline': () => [[['tree', decisionTreeClassifier()]]],
  'learn/rfe': wrapped,
  'learn/rfecv': wrapped,
  'learn/sequentialFeatureSelector': wrapped,
  'learn/transformedTargetRegressor': () => [{ regressor: decisionTreeRegressor() }],
  'tune/gridSearchCv': searched,
  'tune/halvingGridSearchCv': searched,
  'tune/halvingRandomSearchCv': searched,
  'tune/randomizedSearchCv': searched,
}

/** Whether what an export makes (or is) lists typed channels. A factory that needs arguments not given counts as not. */
function typed(exported: unknown, given?: () => readonly unknown[]): boolean {
  let made = exported
  if (typeof exported === 'function') {
    const isClass = /^class\b/.test(Function.prototype.toString.call(exported))
    try {
      made = isClass
        ? new (exported as new () => unknown)()
        : (exported as (...args: readonly unknown[]) => unknown)(...(given?.() ?? []))
    } catch {
      return false
    }
  }
  const model = made as { readonly channels?: unknown; readonly withObservables?: unknown } | null | undefined
  return model?.channels !== undefined && typeof model.withObservables === 'function'
}

const folders = [...new Set(estimators.map((e) => e.folder))]
const modules = new Map<string, Readonly<Record<string, unknown>>>(
  await Promise.all(
    folders.map(async (folder) => {
      const url = new URL(`../../${folder}/index.ts`, import.meta.url)
      return [folder, (await import(/* @vite-ignore */ url.pathname)) as Readonly<Record<string, unknown>>] as const
    }),
  ),
)

const without = estimators
  .filter((e) => !typed(modules.get(e.folder)?.[e.name], ARGUMENTS[`${e.folder}/${e.name}`]))
  .map((e) => `${e.folder}/${e.name}`)
  .sort()

/** The list as its file holds it. */
function write(names: readonly string[]): void {
  const file = new URL('../../../testing/untyped-estimators.ts', import.meta.url)
  const head = readFileSync(file, 'utf8').split('export const untyped')[0] as string
  const body = names.map((name) => `  '${name}',\n`).join('')
  writeFileSync(file, `${head}export const untyped: readonly string[] = [\n${body}]\n`)
}

describe('the ratchet of typed channels', () => {
  it('finds every indexed estimator', () => {
    const missing = estimators.filter((e) => modules.get(e.folder)?.[e.name] === undefined)
    expect(missing.map((e) => `${e.folder}/${e.name}`)).toEqual([])
  })

  it('has no estimator without channels but the listed ones', () => {
    const listed = new Set(untyped)
    expect(
      without.filter((name) => !listed.has(name)),
      'a new estimator lists its channels: build it on observable(), observableEstimator() or observableExplained()',
    ).toEqual([])
  })

  it('lists no estimator that has them, or that is gone', () => {
    const still = new Set(without)
    const done = untyped.filter((name) => !still.has(name))
    if (process.env['OMAI_OBSERVABLES'] === 'shrink' && done.length > 0) {
      write(untyped.filter((name) => still.has(name)))
      return
    }
    expect(done, 'take these off testing/untyped-estimators.ts (OMAI_OBSERVABLES=shrink) and lower CEILING').toEqual([])
  })

  it('has a list that only shrinks', () => {
    expect(untyped.length).toBe(CEILING)
  })
})
