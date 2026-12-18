import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { add, arange, div, equal, reshape, sin, toFlat, where } from '../tensor/index.ts'
import { adaptiveFilterChannels } from './adaptive.ts'
import { ceemdanChannels, eemdChannels, emdChannels, vmdChannels } from './decompositions.ts'
import { hornSchunckChannels } from './image/motion.ts'
import { felzenszwalbChannels, watershedChannels } from './image/segmentation.ts'
import * as S from './index.ts'
import { lttbChannels } from './line-decimation.ts'
import { dtwChannels } from './similarity.ts'

const i = arange(64)
const x = toFlat(add(sin(div(i, 2)), sin(div(i, 11))))
const d = toFlat(sin(div(i, 2)))
const frame = (shift: number) => reshape(sin(div(add(arange(64), shift), 3)), [8, 8])
const corners = arange(64)
const markers = reshape(add(where(equal(corners, 0), 1, 0), where(equal(corners, 63), 2, 0)), [8, 8])

describeAlgorithmChannels([
  algorithmRow(() => S.lttbAlgorithm(i, x, 12), lttbChannels, 12),
  algorithmRow(() => S.adaptiveFilterAlgorithm('lms', x, d, { taps: 4 }), adaptiveFilterChannels, 60),
  algorithmRow(() => S.emdAlgorithm(x, { maxImfs: 2 }), emdChannels, 60),
  algorithmRow(() => S.eemdAlgorithm(x, { key: key(1), trials: 3, maxImfs: 2 }), eemdChannels, 3),
  algorithmRow(() => S.ceemdanAlgorithm(x, { key: key(1), trials: 3, maxImfs: 2 }), ceemdanChannels, 3),
  algorithmRow(() => S.vmdAlgorithm(x, { k: 2 }), vmdChannels, 60),
  algorithmRow(() => S.dtwAlgorithm(x, d), dtwChannels, 60, [() => S.dtwAlgorithm([1, 2, 3, 2], [1, 3, 3])]),
  algorithmRow(() => S.image.hornSchunckAlgorithm(frame(0), frame(0.3)), hornSchunckChannels, 60),
  algorithmRow(() => S.image.watershedAlgorithm(frame(0), markers, { levels: 4 }), watershedChannels, 4),
  algorithmRow(() => S.image.felzenszwalbAlgorithm(frame(0), { minSize: 4 }), felzenszwalbChannels, 60),
])
