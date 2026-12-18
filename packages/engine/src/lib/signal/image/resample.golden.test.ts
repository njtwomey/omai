import { goldenSuite } from '../../../testing/suite.ts'
import * as I from './resample.ts'

goldenSuite('image resampling against Pillow and OpenCV', 'signal/image/resample', {
  resample: ([x], o) =>
    I.resample(x as never, o['size'] as [number, number], {
      method: o['method'] as I.ResampleMethod,
      ...(o['box'] === undefined ? {} : { box: o['box'] as [number, number, number, number] }),
    }),
})
