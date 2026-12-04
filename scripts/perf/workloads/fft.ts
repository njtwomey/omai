/** The Fourier transform workloads: real and complex input at lengths that are a power of two, a multiple of ten and neither. */
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'fft'

/** One transform workload: real input through `rfft` or complex input through `fft`, at one length. */
const transform = (n: number, complexInput: boolean, inner: number): Workload => ({
  id: `fft/${complexInput ? 'complex' : 'real'}-${n}`,
  group: g,
  title: `${complexInput ? 'fft of complex' : 'rfft of real'} input of length ${n.toLocaleString('en-US')}, x ${inner}`,
  changes: 'mixed-radix transforms, real input at half length (last bits)',
  setup: async (use) => {
    const { fft, rfft } = await use('numerics/fourier')
    const { complex } = await use('tensor')
    const { key, normal } = await use('random')
    const re = normal(key(1), [n])
    const im = normal(key(2), [n])
    const z = complex(re, im)
    return complexInput ? () => repeat(inner, () => fft(z)) : () => repeat(inner, () => rfft(re))
  },
})

export const fftWorkloads: readonly Workload[] = [
  ...[1000, 1024, 4096, 10000].flatMap((n) => [
    transform(n, false, Math.ceil(2e5 / n)),
    transform(n, true, Math.ceil(2e5 / n)),
  ]),
]
