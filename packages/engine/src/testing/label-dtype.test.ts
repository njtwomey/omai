// One label dtype across the estimators (D6): every classifier, clusterer and outlier detector of the observability
// tables predicts its labels as `float64` (LABEL_DTYPE), whatever base it is built on. Node only; not published.
import { readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { LABEL_DTYPE } from '../lib/estimator/index.ts'
import { key } from '../lib/random/index.ts'
import type { Tensor, TensorLike } from '../lib/tensor/index.ts'
import type { ObservableCase } from '../lib/trace/index.ts'

const here = fileURLToPath(new URL('.', import.meta.url))
const domains = readdirSync(here)
  .filter((f) => f.startsWith('observables-') && f.endsWith('-cases.ts'))
  .map((f) => f.slice('observables-'.length, -'-cases.ts'.length))
  .sort()

interface Labelling {
  readonly kind?: string
  fit(data: unknown, options: object): { predict?(x: TensorLike): Tensor }
}

describe('the dtype of predicted labels', () => {
  for (const domain of domains)
    it(domain, async () => {
      const module = (await import(`./observables-${domain}-cases.ts`)) as { readonly cases: readonly ObservableCase[] }
      const found: Record<string, string> = {}
      for (const c of module.cases) {
        if (c.subject.type !== 'estimator') continue
        const estimator = c.subject.make() as unknown as Labelling
        if (!['classifier', 'clusterer', 'outlier'].includes(estimator.kind ?? '')) continue
        const fitted = estimator.fit(c.subject.data, { key: key(0) })
        if (fitted.predict === undefined) continue
        found[c.id] = fitted.predict((c.subject.data as { readonly x: TensorLike }).x).dtype
      }
      expect(Object.entries(found).filter(([, dtype]) => dtype !== LABEL_DTYPE)).toEqual([])
    }, 600_000)
})
