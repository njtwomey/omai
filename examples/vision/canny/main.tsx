/**
 * Example "Finding edges, stage by stage": the Canny detector (`cannyAlgorithm`) as an algorithm whose steps are its
 * stages: smooth the image, take the gradient, keep the local maxima across each edge, split them by two thresholds,
 * then grow the strong edges into the weak ones, one round a step. Left, the image (a few shapes from the `shapes`
 * dataset, with noise); middle, the image of the stage at the step shown; right, the edges found so far over the image.
 * The detector's own options (`cannyKnobs`: the smoothing and the two thresholds) are the controls.
 */
import { generate } from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { reshape, toArray } from 'omai-engine/tensor'
import { iterate, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { type CannyState, cannyAlgorithm, cannyKnobs } from 'omai-engine/vision'
import { cartesian, image, points } from 'omai-render/charts'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Finding edges, stage by stage',
  summary: 'The Canny detector one stage a step: smoothing, gradient, thinning, thresholds and the edges growing.',
  readme: false,
  task: 'vision',
  alt: 'An image of shapes, the image of each Canny stage in turn, and the edge pixels found drawn over the image',
}

/** The side of the image in pixels, its pixel noise and the shapes in it. */
const SIDE = 64
const NOISE = 0.1
const SHAPES = 3

interface Stage {
  readonly stage: string
  readonly round: number
  /** The image of the stage, rows top first. */
  readonly image: number[][]
  readonly edgePixels: number
}

interface Result {
  readonly picture: number[][]
  readonly stages: readonly Stage[]
}

/** The smoothing and the two thresholds, from the detector's option space. */
export const options: ExampleModule['options'] = optionsOf(cannyKnobs, ['sigma', 'lowThreshold', 'highThreshold'], {
  sigma: 1.4,
})

/** The image and the detector on it. */
function problem(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const knobs = { n: 1, size: SIDE, noise: NOISE, perImage: SHAPES }
  const { data } = generate(shapes, { knobs, key: key(1) })
  // The one image, as a grey tensor of [side, side].
  const picture = reshape(data.images, [SIDE, SIDE])
  const sigma = chosen['sigma'] as number
  const highThreshold = chosen['highThreshold'] as number
  // The detector refuses a low threshold above the high one: a reader's low threshold stops at the high one.
  const lowThreshold = Math.min(chosen['lowThreshold'] as number, highThreshold)
  const algorithm = cannyAlgorithm(picture, { sigma, lowThreshold, highThreshold })
  return { picture: toArray(picture) as number[][], algorithm }
}

/** What a state of the run shows. */
function read(s: CannyState): Stage {
  return { stage: s.stage, round: s.round, image: toArray(s.image) as number[][], edgePixels: s.edgePixels }
}

export function run(values: Values = {}): Outcome<Result> {
  const { picture, algorithm } = problem(values)
  const stages = Array.from(iterate(algorithm, { seed: 0, maxSteps: 100 }), ({ state }) => read(state))
  const tape = recorder()
  runAlgorithm(algorithm, { seed: 0, maxSteps: 100, tracer: tape, policy: policies.teaching })
  const last = stages.at(-1)
  const notes = [`${stages.length - 1} steps, ${last?.round} hysteresis rounds; ${last?.edgePixels} edge pixels`]
  return { result: { picture, stages }, tapes: { run: tape.run() }, notes }
}

/** Run live, as it is watched: each step is one step of the same detector. */
export function live(values: Values = {}): Live<Result> {
  const { picture, algorithm } = problem(values)
  const states = iterate(algorithm, { seed: 0, maxSteps: 100 })
  const stages: Stage[] = []
  const step = (): boolean => {
    const next = states.next()
    if (next.done === true) return false
    stages.push(read(next.value.state))
    return next.value.status === undefined
  }
  step() // the input, so there is always something to draw
  return { step, result: () => ({ picture, stages }) }
}

/** Played in the browser: one frame per step of the detector. */
export const frames = (result: Result): number => result.stages.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.stages.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const now = result.stages[i]
  if (now === undefined) throw new Error('canny: no step to draw')
  // The latest edge map: hysteresis images are 0/1 edges; before it, no edges yet.
  const edges = result.stages
    .slice(0, i + 1)
    .filter((s) => s.stage === 'hysteresis')
    .at(-1)
  const pixels = (edges?.image ?? []).flatMap((row, r) =>
    row.flatMap((v, c) => (v > 0 ? [[c + 0.5, SIDE - r - 0.5]] : [])),
  )
  const frame = { x: [0, SIDE] as const, y: [0, SIDE] as const }
  const plain = {
    mode,
    figure: panelFigure(320, 320, mode),
    x: { show: false, limits: [0, SIDE] as const },
    y: { show: false, limits: [0, SIDE] as const },
    aspect: 'equal' as const,
    legend: false,
  }
  const what = now.stage === 'hysteresis' ? `hysteresis, round ${now.round}` : now.stage
  return (
    <Figure width={980} height={350} title={meta.alt} mode={mode}>
      <Panel
        x={0}
        width={320}
        height={320}
        title="the image"
        still={cartesian([image(result.picture, frame)], plain)}
      />
      <Panel
        x={330}
        width={320}
        height={320}
        title={`step ${i}: ${what}`}
        still={cartesian([image(now.image, frame)], plain)}
      />
      <Panel
        x={660}
        width={320}
        height={320}
        title={`${edges?.edgePixels ?? 0} edge pixels`}
        still={cartesian(
          [image(result.picture, frame), points([{ x: pixels, name: 'edge', colour: 'tab1', size: 3 }], { mode })],
          plain,
        )}
      />
    </Figure>
  )
}
