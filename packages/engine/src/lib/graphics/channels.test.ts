import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { fromAscii } from '../worlds/index.ts'
import {
  areaLight,
  material,
  pathTracerAlgorithm,
  pinholeCamera,
  raycastAlgorithm,
  rayScene,
  sphere,
  whittedAlgorithm,
} from './index.ts'
import { pathTracerChannels } from './pathtracing.ts'
import { raycastChannels } from './raycasting.ts'
import { whittedChannels } from './raytracing.ts'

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
const room = fromAscii(['#####', '#...#', '#####'])
const pose = { x: 1.5, y: 1.5, heading: 0 }

describeAlgorithmChannels([
  algorithmRow(() => pathTracerAlgorithm(scene, camera, 4, 4, { samples: 3 }), pathTracerChannels, 3),
  algorithmRow(() => raycastAlgorithm(room, pose, { width: 4 }), raycastChannels, 4),
  algorithmRow(() => whittedAlgorithm(scene, camera, 4, 3), whittedChannels, 8),
])
