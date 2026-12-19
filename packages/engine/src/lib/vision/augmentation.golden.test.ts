import { goldenSuite } from '../../testing/suite.ts'
import { tensor } from '../tensor/index.ts'
import * as V from './index.ts'

const STRENGTHS = [
  'shearX',
  'shearY',
  'translateX',
  'translateY',
  'rotate',
  'brightness',
  'color',
  'contrast',
  'sharpness',
  'posterize',
  'solarize',
] as const

const warpOptions = (o: Record<string, unknown>): V.AffineOptions => ({
  angle: o['angle'] as number,
  translate: o['translate'] as [number, number],
  scale: o['scale'] as number,
  shear: o['shear'] as [number, number],
})

goldenSuite('image augmentations against torchvision', 'vision/augmentation', {
  affineMatrix: (_, o) => V.affineMatrix(o['size'] as [number, number], warpOptions(o)),
  warpImage: ([x], o) => {
    const [h = 0, w = 0] = (x as { shape: readonly number[] }).shape
    return V.warpImage(x as never, V.affineMatrix([h, w], warpOptions(o)))
  },
  augmentImage: ([x], o) =>
    V.augmentImage(x as never, o['operation'] as V.AugmentOperation, o['magnitude'] as number).image,
  posterize: ([x], o) => V.posterize(x as never, o['bits'] as number),
  magnitudes: (_, o) =>
    tensor(STRENGTHS.map((name) => V.augmentOperations[name].magnitude(o['level'] as number, 31, [32, 40]))),
  wideMagnitudes: (_, o) =>
    tensor(STRENGTHS.map((name) => V.trivialAugmentOperations[name].magnitude(o['level'] as number, 31, [32, 40]))),
})
