import { expectTypeOf, it } from 'vitest'
import { type DatasetEntry, generatorEntry, loadDataset, seasonalSeries, survivalData } from '../datasets/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { type DatasetGenerator, generate, type TruthOf } from './generator.ts'
import type { Truth } from './truth.ts'

it('hands a generator its truth type back through generate', () => {
  const { truth } = generate(seasonalSeries)
  expectTypeOf(truth.latents?.trend).toEqualTypeOf<Tensor | undefined>()
  expectTypeOf(truth.extra?.period).toEqualTypeOf<number | undefined>()
  expectTypeOf(generate(survivalData).truth.extra?.coefficients).toEqualTypeOf<readonly number[] | undefined>()
  // @ts-expect-error a component the generator does not make
  truth.latents?.level
})

it('names the truth of a generator, and keeps it on a registry entry made from it', () => {
  expectTypeOf<TruthOf<typeof survivalData>['latents']>().toEqualTypeOf<
    { readonly eventTimes: Tensor; readonly censoringTimes: Tensor; readonly entryTimes: Tensor } | undefined
  >()
  const entry = generatorEntry(survivalData, { title: 'Survival', modality: 'tabular' })
  expectTypeOf(loadDataset(entry).truth).toEqualTypeOf<TruthOf<typeof survivalData>>()
  // a typed generator is still a generator of the open truth, so catalogues and registries hold it
  expectTypeOf(survivalData).toMatchTypeOf<DatasetGenerator>()
  expectTypeOf(entry).toMatchTypeOf<DatasetEntry>()
  expectTypeOf<TruthOf<DatasetGenerator>>().toEqualTypeOf<Truth>()
})
