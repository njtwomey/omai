// The compile-time behaviour of a probe table and the typed `probe` of a session over it.

import { describe, expectTypeOf, it } from 'vitest'
import type { Json } from '../base/index.ts'
import { int, real } from '../space/index.ts'
import type { Derived } from './contract.ts'
import { type ProbeArgsIn, type ProbeResult, probe, type TypedProbes } from './probes.ts'

const table = {
  'model/grid': probe({
    description: 'a grid',
    args: { resolution: int(2, 9, { default: 3 }), padding: real(0, 1) },
    compute: (_s: number, { resolution, padding }) => ({ resolution, padding }),
  }),
  'model/size': probe({ description: 'a size', compute: (s: number) => s }),
}

describe('a probe table', () => {
  it('types the arguments from their spaces and the result from compute', () => {
    expectTypeOf<ProbeArgsIn<(typeof table)['model/grid']>>().toEqualTypeOf<
      Partial<{ readonly resolution: number; readonly padding: number }>
    >()
    expectTypeOf<ProbeResult<(typeof table)['model/grid']>>().toEqualTypeOf<{ resolution: number; padding: number }>()
    expectTypeOf<ProbeResult<(typeof table)['model/size']>>().toEqualTypeOf<number>()
  })

  it('types the probe of a session over it, and leaves its other derived paths as they were', () => {
    const s = {} as TypedProbes<typeof table, 'model/grid' | 'model/size' | 'model/other'>
    expectTypeOf(s.probe(0, 'model/grid', { resolution: 4 })).toEqualTypeOf<{ resolution: number; padding: number }>()
    expectTypeOf(s.probe(0, 'model/size')).toEqualTypeOf<number>()
    expectTypeOf(s.probe(0, 'model/other', { anything: 1 } as Json)).toEqualTypeOf<Derived>()
    // @ts-expect-error misspelt
    s.probe(0, 'model/grid', { resolutoin: 4 })
    // @ts-expect-error takes none
    s.probe(0, 'model/size', { resolution: 4 })
    // @ts-expect-error not a path
    s.probe(0, 'model/nothing')
  })
})
