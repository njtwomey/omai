// The observability cases of `graphics`: the three renderers that run step by step, their one-call forms, and a
// render of each whose background (or view direction) is not a number.

import {
  areaLight,
  castColumns,
  material,
  pathTrace,
  pathTracerAlgorithm,
  pinholeCamera,
  progressiveRender,
  raycastAlgorithm,
  rayScene,
  renderWhitted,
  sphere,
  whittedAlgorithm,
} from '../lib/graphics/index.ts'
import { key } from '../lib/random/index.ts'
import { failureFixture, type ObservableCase, pathCase, simulationCase } from '../lib/trace/index.ts'
import { fromAscii } from '../lib/worlds/index.ts'

const camera = pinholeCamera()
const sceneOf = (background: readonly [number, number, number]) =>
  rayScene(
    [
      { shape: sphere([0, 0, 0], 1), material: material({ mirror: 0.5 }) },
      { shape: sphere([1.5, 0, 0], 0.5), material: material({ albedo: [0.5, 0.2, 0.2] }) },
    ],
    { lights: [areaLight([0, 3, 0], [1, 0, 0], [0, 0, 1], [5, 5, 5], { samples: 2 })], background },
  )
const scene = sceneOf([1, 1, 1])
const broken = sceneOf([Number.NaN, 1, 1])
const room = fromAscii(['#####', '#...#', '#####'])
const pose = { x: 1.5, y: 1.5, heading: 0 }

export const cases: readonly ObservableCase[] = [
  simulationCase('pathTracerAlgorithm', () => pathTracerAlgorithm(scene, camera, 4, 4, { samples: 3 }), {
    randomSteps: true,
    steps: 3,
    failure: failureFixture(() => pathTracerAlgorithm(broken, camera, 4, 4, { samples: 3 })),
  }),
  simulationCase('raycastAlgorithm', () => raycastAlgorithm(room, pose, { width: 4 }), {
    steps: 4,
    failure: failureFixture(() => raycastAlgorithm(room, { ...pose, heading: Number.NaN }, { width: 4 })),
  }),
  simulationCase('whittedAlgorithm', () => whittedAlgorithm(scene, camera, 4, 3), {
    steps: 8,
    failure: failureFixture(() => whittedAlgorithm(broken, camera, 4, 3)),
  }),
  pathCase('pathTrace', (tracer, policy) =>
    pathTrace(scene, camera, 4, 4, { key: key(0), samples: 3, tracer, policy }),
  ),
  pathCase('castColumns', (tracer, policy) => castColumns(room, pose, { width: 4, tracer, policy })),
  pathCase('renderWhitted', (tracer, policy) => renderWhitted(scene, camera, 4, 3, { tracer, policy })),
  pathCase('progressiveRender', (tracer, policy) => {
    const options = { key: key(0), samples: 5, tracer, policy }
    return progressiveRender(scene, camera, 4, 4, options)
  }),
]

export const notCovered: Readonly<Record<string, string>> = {}
