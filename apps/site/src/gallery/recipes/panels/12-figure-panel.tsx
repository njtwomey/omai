import { defaults } from 'omai-engine/space'
import { cos, linspace, sin, toFlat } from 'omai-engine/tensor'
import type { Config } from 'omai-engine/trace'
import {
  ControlPanel,
  type FigureView,
  type Panel,
  type PanelFigure,
  SessionPanels,
  SessionPlayer,
  SpaceControls,
  useSession,
  useSessionPreferences,
} from 'omai-render/react'
import { figureSpec, lineMark, pointMark } from 'omai-render/spec'
import { type ReactNode, useState } from 'react'
import type { Recipe } from '../../recipe.ts'
import { ORBIT_STEPS, orbit, type Walk } from '../../toys/orbit.ts'

export const recipe: Recipe = {
  title: 'A figure panel of your own',
  question: 'How does a session page show a figure no panel kind draws, played with the rest of the page?',
  explain:
    "A `figure` panel names a figure the page registers in `figures`: a builder from what the viewed step shows (the step, the run so far, the state at the step, probes, the page's figure and colour mode) to a figure spec, or a clock of its own. It plays on the page's step with the other panels, seeks and links through the page's store, and exports headless with the page. Here the walker of a toy method is drawn as an arrow turned along its path, beside the curve of its radius. The panel kinds of the layout that draw a single model's record are frozen: a new picture is a figure panel. Toy data.",
}

const RING = toFlat(linspace(0, 2 * Math.PI, 65))
const RX = toFlat(cos(RING))
const RY = toFlat(sin(RING))
const ARROW = 'path://M0,-10 L7,8 L0,3 L-7,8 Z'

// The walker at the viewed step, an arrow turned to where it heads.
const heading = (view: FigureView<Walk>) => {
  const s = view.state()
  const a = Math.atan2(s.y, s.x)
  return figureSpec({
    figure: view.figure,
    scales: { x: { kind: 'linear', domain: [-1.5, 1.5] }, y: { kind: 'linear', domain: [-1.5, 1.5] } },
    panels: [
      {
        id: 'p',
        marks: [
          lineMark({ x: RX, y: RY, colour: 'grid' }),
          pointMark({
            x: [s.x],
            y: [s.y],
            symbol: ARROW,
            rotate: -(a * 180) / Math.PI,
            size: 22,
            labels: [`step ${view.t}`],
            label: { position: 'right', offset: [8, 0] },
          }),
        ],
      },
    ],
  })
}

const FIGURES: Readonly<Record<string, PanelFigure>> = { heading }
const LAYOUT: readonly Panel[] = [
  { kind: 'figure', name: 'heading', title: 'the walker, turned along its path' },
  { kind: 'curves', paths: ['radius'], title: 'radius' },
]

export default function FigurePanelRecipe(): ReactNode {
  const [params, setParams] = useState<Config>(() => defaults(orbit.config) as Config)
  const [at, setAt] = useState<number | null>(null)
  const prefs = useSessionPreferences()
  const live = useSession(orbit, { config: params, mode: prefs.mode, steps: ORBIT_STEPS }, [JSON.stringify(params)], {
    hold: prefs.hold,
  })
  return (
    <div className="flex flex-col gap-3">
      <ControlPanel columns={2}>
        <SpaceControls space={orbit.config} value={params} onChange={(p) => setParams(p as Config)} />
      </ControlPanel>
      <SessionPlayer
        live={live}
        at={at}
        onScrub={setAt}
        pageExport={{ title: 'A walker', filename: 'walker', layout: LAYOUT, figures: FIGURES }}
      />
      <SessionPanels id="gallery/figure-panel" live={live} at={at} onScrub={setAt} layout={LAYOUT} figures={FIGURES} />
    </div>
  )
}
