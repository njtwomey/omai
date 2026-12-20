/**
 * Example "Support vector regression and its tube": a support vector regressor with a Gaussian kernel fitted twice to
 * the same noisy sine, with a narrow and a wide tube (epsilon). Points inside the tube cost nothing; the ones on or
 * outside it are the support vectors (ringed), and only they decide the curve. A wide tube needs few of them.
 */
import { generate } from 'omai-engine/data'
import { sineCurve } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { svr } from 'omai-engine/svm'
import { abs, add, linspace, reshape, sub, toFlat } from 'omai-engine/tensor'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { ExampleModule, Outcome, Tape, Values } from '../../_shared/contract.ts'
import { panelFigure, Row } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Support vector regression and its tube',
  summary:
    'A kernel support vector regressor with a narrow and a wide tube: the fit, the tube, and the support vectors on or outside it.',
  readme: false,
  task: 'regression',
  render: ['charts/lines-and-bands', 'layouts/figure-panels'],
  alt: 'Two support vector regressions of a noisy sine: the fitted curve inside its tube, the true sine dashed, and the support vectors ringed',
}

interface Panel {
  readonly title: string
  readonly x: number[]
  readonly y: number[]
  readonly grid: number[]
  readonly fit: number[]
  readonly truth: number[]
  readonly epsilon: number
  readonly support: number[]
}
interface Result {
  readonly panels: readonly Panel[]
}

type Hyper = NonNullable<Parameters<typeof svr>[0]>

/** The kernel, its scale and the penalty, from the regressor's own option table. */
export const options: ExampleModule['options'] = optionsOf(svr({ gamma: 10 }).hyperSpace, ['kernel', 'gamma', 'C'], {
  kernel: 'rbf',
  gamma: 10,
  C: 10,
})

export function run(values: Values = {}): Outcome<Result> {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const kernel = chosen['kernel'] as NonNullable<Hyper['kernel']>
  const gamma = (chosen['gamma'] as number | undefined) ?? 10
  const C = (chosen['C'] as number | undefined) ?? 10
  const { data, truth } = generate(sineCurve, { knobs: { n: 60, noise: 0.15 }, key: key(0) })
  const gridX = reshape(linspace(0, 1, 200), [200, 1])
  const x = toFlat(data.x)
  const y = toFlat(data.y)
  const panels: Panel[] = []
  const tapes: Record<string, Tape> = {}
  const notes: string[] = []
  for (const [name, epsilon] of [
    ['narrow', 0.05],
    ['wide', 0.3],
  ] as const) {
    const fit = svr({ kernel, gamma, C, epsilon }).session(data, { key: key(1) })
    fit.advance()
    const model = fit.fittedAt(fit.t)
    const residual = toFlat(abs(sub(data.y, model.predict(data.x))))
    const support = residual.flatMap((r, i) => (r >= epsilon - 1e-3 ? [i] : []))
    panels.push({
      title: `epsilon = ${epsilon}: ${support.length} support vectors`,
      x,
      y,
      grid: toFlat(gridX),
      fit: toFlat(model.predict(gridX)),
      truth: toFlat(truth.regressionFunction?.(gridX) ?? add(gridX, 0)),
      epsilon,
      support,
    })
    tapes[name] = fit
    notes.push(
      `epsilon = ${epsilon}: ${fit.t} steps, ${support.length} support vectors, R^2 ${model.score(data).toFixed(3)}`,
    )
  }
  return { result: { panels }, tapes, notes }
}

export function View({ result, mode = 'light' }: { result: Result; mode?: 'light' | 'dark' }) {
  return (
    <Row
      alt={meta.alt}
      width={460}
      height={340}
      mode={mode}
      panels={result.panels.map((p) => ({
        title: p.title,
        still: cartesian(
          [
            band([{ x: p.grid, lower: p.fit.map((v) => v - p.epsilon), upper: p.fit.map((v) => v + p.epsilon) }], {
              mode,
            }),
            lines(
              [
                { x: p.grid, y: p.fit, name: 'fit' },
                { x: p.grid, y: p.truth, name: 'true sine', dash: 'dashed', colour: 'muted' },
              ],
              { mode },
            ),
            points([{ x: p.x, y: p.y, name: 'data', colour: 'tab0', size: 5 }], { mode }),
            points(
              [
                {
                  x: p.support.map((i) => p.x[i] ?? 0),
                  y: p.support.map((i) => p.y[i] ?? 0),
                  name: 'support vector',
                  colour: 'none',
                  size: 11,
                },
              ],
              { mode, outline: { colour: 'fg', width: 1.2 } },
            ),
          ],
          { mode, figure: panelFigure(460, 340, mode), x: { label: 'x' }, y: { label: 'y' } },
        ),
      }))}
    />
  )
}
