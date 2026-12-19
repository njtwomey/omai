import { type Scene, type SceneNode, structure } from 'omai-engine/scene'
import { arange, toFlat } from 'omai-engine/tensor'
import { figure, linkStore } from 'omai-render/figure'
import { FigureFrame, Player, SpecChart, useClockPlayback, useColourMode } from 'omai-render/react'
import { clockGif, figureClock, figureSpec, lineMark, pageClock, ruleMark } from 'omai-render/spec'
import { diagram } from 'omai-render/structures'
import { type ReactNode, useMemo, useState } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'A chart and a scene in one figure',
  question: 'How do I put a diagram beside a chart in one figure, play both on one clock, and save it as a GIF?',
  explain:
    'A figure spec takes `scenes` beside its `panels`: any engine `Scene` (a diagram, a tree, a gridworld) placed on the same grid, at its own aspect, under a title like a panel. Here a toy binary tree grows one node per step beside a chart of its size; the tree is laid out once in full so it never moves. `pageClock` frames the clock with a title and caption, and `clockGif` draws its frames headless through the scene backend (text in stroke glyphs), the same in a browser and in Node.',
}

const N = 15
const STEPS = toFlat(arange(N))

// The nodes of a scene kept by id: node k joins at step k, the edge into it with it.
function grown(full: Scene, t: number): Scene {
  const keep = (id: string): boolean => (id.startsWith('edge:') ? Number(id.slice(5)) < t : Number(id.slice(1)) <= t)
  const prune = (nodes: readonly SceneNode[]): SceneNode[] =>
    nodes.flatMap((n): SceneNode[] =>
      n.id !== undefined && !keep(n.id) ? [] : n.kind === 'group' ? [{ ...n, children: prune(n.children) }] : [n],
    )
  return { ...full, children: prune(full.children) }
}

function treeClock(mode: 'light' | 'dark') {
  const ids = STEPS.map((k) => `n${k}`)
  const nodes = ids.map((id, k) => ({ id, label: String(k), role: 'block' as const }))
  const edges = ids.slice(1).map((id, k) => ({ from: `n${Math.floor(k / 2)}`, to: id }))
  const full = diagram(structure('tree', nodes, edges), { layout: 'tree' })
  return figureClock(N - 1, (t) =>
    figureSpec({
      figure: figure({ width: 720, height: 320, mode }),
      scales: {
        x: { kind: 'linear', domain: [0, N - 1], label: 'step' },
        y: { kind: 'linear', domain: [0, N], label: 'nodes' },
      },
      panels: [
        {
          id: 'size',
          title: 'Nodes',
          marks: [
            lineMark({ x: STEPS.slice(0, t + 1), y: STEPS.slice(0, t + 1).map((k) => k + 1), markers: true }),
            ruleMark({ x: t, dash: 'dashed', colour: 'muted' }),
          ],
        },
      ],
      scenes: [{ id: 'tree', col: 1, title: 'Tree', scene: grown(full, t) }],
    }),
  )
}

export default function ChartAndSceneRecipe(): ReactNode {
  const mode = useColourMode()
  const link = useMemo(() => linkStore({ step: 0 }), [])
  const clock = useMemo(() => treeClock(mode), [mode])
  const controller = useClockPlayback(link, clock, { fps: 4 })
  const [gif, setGif] = useState<string | undefined>()
  const save = async (): Promise<void> => {
    const page = pageClock([clock], { title: 'A tree growing', caption: 'One node a step.', columns: 1 })
    const bytes = await clockGif(page, STEPS, { fps: 4 })
    setGif(URL.createObjectURL(new Blob([bytes as BlobPart], { type: 'image/gif' })))
  }
  return (
    <div className="flex flex-col gap-3">
      <FigureFrame figure={clock.at(0).figure} filename="tree" title="Tree and its size">
        <SpecChart clock={clock} link={link} seekScale="x" />
      </FigureFrame>
      <Player controller={controller} stamp={(f) => `step ${f}`} />
      <div className="flex items-center gap-3">
        <button type="button" className="rounded border px-2 py-1 text-sm" onClick={() => void save()}>
          Make the GIF
        </button>
        {gif === undefined ? null : <img src={gif} alt="The tree growing, as a GIF" width={360} />}
      </div>
    </div>
  )
}
