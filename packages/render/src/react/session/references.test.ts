import { dict } from 'omai-engine/space'
import { arange, toFlat } from 'omai-engine/tensor'
import { defineMethod, scalar, session } from 'omai-engine/trace'
import { describe, expect, it } from 'vitest'
import { figure } from '../../figure/figure.ts'
import { specToScene } from '../../spec/scene.ts'
import { figureSpec, lineMark, pointMark, ruleMark } from '../../spec/spec.ts'
import { sceneToSvg } from '../../svg/svg.ts'
import { pageSvg } from './export.ts'
import { drawableSpec, type FigureView, panelFigureClock } from './figures.ts'
import { layoutParts, partsPage } from './stills.ts'

// The reference pictures of the session layer (R7): the generic figure panel played at a few steps, and a page
// exported headless in the site's dark theme. A change to them is a change to what pages look like: look at the new
// SVG before updating it with `vitest -u`.
const REFERENCES = '../../../fixtures/spec'

// A method that counts its steps and logs a falling loss.
const count = defineMethod({
  name: 'count',
  config: dict({}),
  make: () => ({
    name: 'count',
    config: {},
    init: () => 0,
    step: (s: number, ctx: { log(path: string, value: unknown): void }) => {
      ctx.log('loss', 1 / (s + 1))
      return s + 1
    },
  }),
  contract: { loss: scalar() },
})

const fig = figure({ width: 320, height: 200, mode: 'dark' })
// A figure built from the session at each step: the losses so far as points on a curve, the step marked.
const losses = (view: FigureView) => {
  const n = Math.max(1, view.state() as number)
  const x = toFlat(arange(n))
  const y = x.map((k) => 1 / (k + 1))
  return figureSpec({
    figure: view.figure,
    panels: [
      {
        id: 'p',
        title: `loss to step ${view.t}`,
        marks: [
          lineMark({ x, y, key: 'loss' }),
          pointMark({ x, y, size: 6 }),
          ruleMark({ x: view.t, colour: 'muted' }),
        ],
      },
    ],
    scales: { x: { kind: 'linear', domain: [0, 8] }, y: { kind: 'linear', domain: [0, 1] } },
  })
}

describe('reference pictures of the generic figure panel', () => {
  const s = session(count, { steps: 8, mode: 'eager', logs: 'all' })
  const clock = panelFigureClock(losses, { session: s, figure: fig })
  for (const t of [1, 4, 8])
    it(`a builder over the session at step ${t}`, async () => {
      const spec = drawableSpec(clock.at(t), fig)
      await expect(sceneToSvg(specToScene(spec))).toMatchFileSnapshot(`${REFERENCES}/panel-figure-t${t}.scene.svg`)
    })
})

describe('reference picture of a page exported headless', () => {
  it('a layout drawn dark at a step, under its title and over its caption', async () => {
    const s = session(count, { steps: 8, mode: 'eager', logs: 'all' })
    const small = figure({ width: 260, height: 170, mode: 'dark' })
    const parts = layoutParts(
      [
        { kind: 'curves', paths: ['loss'] },
        { kind: 'figure', name: 'losses', title: 'the generic panel' },
      ],
      { sessions: [{ session: s }], head: 8, figure: small, figures: { losses } } as never,
      5,
    )
    expect(parts).toHaveLength(2)
    const page = partsPage(parts, { mode: 'dark' })
    const framed = pageSvg(page.svg, page.width, page.height, {
      mode: 'dark',
      title: 'A page at step 5',
      caption: 'Every panel drawn from the session alone.',
    })
    await expect(framed.svg).toMatchFileSnapshot(`${REFERENCES}/page-dark.svg`)
  })
})
