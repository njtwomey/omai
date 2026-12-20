/**
 * Example "A one-class SVM draws the edge of the data": a one-class support vector machine with a Gaussian kernel fitted
 * to two blobs with scattered outliers, with a small and a large nu (the most the model may leave outside, as a share).
 * The heat map is the score the model gives the plane, orange outside its region and blue inside; the solid line is its
 * edge. The rows are coloured by the truth, and the ones the model flags are ringed.
 */
import { generate } from 'omai-engine/data'
import { blobsWithOutliers } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { oneClassSvm } from 'omai-engine/svm'
import { neg, toArray, toFlat } from 'omai-engine/tensor'
import type { ExampleModule, Outcome, Tape, Values } from '../../_shared/contract.ts'
import { Row } from '../../_shared/figure.tsx'
import { axesOf, classMap, gridOfValues, gridRows, windowOf } from '../../_shared/maps.ts'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'A one-class SVM draws the edge of the data',
  summary:
    'A one-class support vector machine with a small and a large nu on blobs with outliers: its region, its edge and the rows it flags.',
  readme: false,
  task: 'anomaly',
  render: ['fields/decision-regions', 'layouts/figure-panels'],
  alt: 'Two one-class support vector machines on blobs with scattered outliers: the score as a heat map with the edge of the region as a contour, and the flagged rows ringed',
}

interface Panel {
  readonly title: string
  readonly rows: number[][]
  readonly labels: number[]
  readonly score: number[][]
  readonly flagged: number[]
}
interface Result {
  readonly panels: readonly Panel[]
}

const GRID = 60

type Hyper = NonNullable<Parameters<typeof oneClassSvm>[0]>

/** The kernel and its scale, from the one-class machine's own option table. */
export const options: ExampleModule['options'] = optionsOf(
  oneClassSvm({ gamma: 0.5 }).hyperSpace,
  ['kernel', 'gamma'],
  {
    kernel: 'rbf',
    gamma: 0.5,
  },
)

export function run(values: Values = {}): Outcome<Result> {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const kernel = chosen['kernel'] as NonNullable<Hyper['kernel']>
  const gamma = (chosen['gamma'] as number | undefined) ?? 0.5
  const { data } = generate(blobsWithOutliers, { knobs: { n: 150, contamination: 0.1 }, key: key(0) })
  const rows = toArray(data.x) as number[][]
  const labels = toFlat(data.y)
  const window = windowOf(rows)
  const axes = axesOf(window, GRID)
  const panels: Panel[] = []
  const tapes: Record<string, Tape> = {}
  const notes: string[] = []
  for (const [name, nu] of [
    ['small-nu', 0.05],
    ['large-nu', 0.3],
  ] as const) {
    const fit = oneClassSvm({ kernel, gamma, nu }).session({ x: data.x }, { key: key(1) })
    fit.advance()
    const model = fit.fittedAt(fit.t)
    const flagged = toFlat(model.predict(data.x)).flatMap((v, i) => (v < 0 ? [i] : []))
    const caught = flagged.filter((i) => labels[i] === 1).length
    const score = gridOfValues(toFlat(neg(model.decisionFunction(gridRows(axes)))), GRID)
    panels.push({
      title: `nu = ${nu}: ${flagged.length} rows flagged, ${caught} of them outliers`,
      rows,
      labels,
      score,
      flagged,
    })
    tapes[name] = fit
    notes.push(`nu = ${nu}: ${fit.t} steps, ${flagged.length} flagged, ${caught} true outliers among them`)
  }
  return { result: { panels }, tapes, notes }
}

/** A range symmetric about zero that holds the whole field. */
function rangeOf(field: readonly (readonly number[])[]): [number, number] {
  const top = Math.max(...field.flat().map(Math.abs), 1e-9)
  return [-top, top]
}

export function View({ result, mode = 'light' }: { result: Result; mode?: 'light' | 'dark' }) {
  const window = windowOf(result.panels[0]?.rows ?? [])
  return (
    <Row
      alt={meta.alt}
      width={440}
      height={380}
      mode={mode}
      panels={result.panels.map((p) => ({
        title: p.title,
        still: classMap({
          window,
          field: p.score,
          centre: 0,
          range: rangeOf(p.score),
          label: 'outside score',
          boundary: 0,
          rows: p.rows,
          labels: p.labels,
          classNames: ['inlier', 'outlier'],
          ringed: p.flagged,
          ringName: 'flagged',
          width: 440,
          height: 380,
          xLabel: 'x1',
          yLabel: 'x2',
          mode,
        }),
      }))}
    />
  )
}
