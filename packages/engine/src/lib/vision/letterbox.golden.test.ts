import { goldenSuite } from '../../testing/suite.ts'
import * as V from './index.ts'

const options = (o: Record<string, unknown>): V.LetterboxOptions => ({
  ...(o['method'] === undefined ? {} : { method: o['method'] as 'bicubic' }),
  ...(o['centering'] === undefined ? {} : { centering: o['centering'] as [number, number] }),
  ...(o['fill'] === undefined ? {} : { fill: o['fill'] as number }),
})

goldenSuite('pictures brought to a shape against Pillow and torchvision', 'vision/letterbox', {
  letterbox: ([x], o) => V.letterbox(x as never, o['size'] as [number, number], options(o)).image,
  coverCrop: ([x], o) => V.coverCrop(x as never, o['size'] as [number, number], options(o)).image,
  cropToShape: ([x], o) => V.cropToShape(x as never, o['size'] as [number, number], options(o)).image,
})
