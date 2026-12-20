import { describe, expect, it } from 'vitest'
import { bool, choice, int, multiDiscrete } from '../space/index.ts'
import { probe, probeArgs, probeInfo, probeSources } from './probes.ts'

describe('probe arguments', () => {
  const args = {
    resolution: int(2, 400, { default: 30 }),
    features: multiDiscrete([10, 10], { default: [0, 1] }),
    rows: bool({ default: true }),
    shade: choice(['light', 'dark'], { default: 'light' }),
  }

  it('fills in the defaults of the arguments not given', () => {
    expect(probeArgs(args, undefined, 'p')).toEqual({ resolution: 30, features: [0, 1], rows: true, shade: 'light' })
    expect(probeArgs(args, { features: [2, 3] }, 'p')).toEqual({
      resolution: 30,
      features: [2, 3],
      rows: true,
      shade: 'light',
    })
  })

  it('refuses a name it does not take, a value outside its space, and arguments that are not a record', () => {
    expect(() => probeArgs(args, { resolutoin: 5 }, 'p')).toThrow(
      /p: unknown option 'resolutoin' \(did you mean 'resolution'\?\)/,
    )
    expect(() => probeArgs(args, { resolution: 1 }, 'p')).toThrow(
      /resolution = 1 is outside its range \(an integer in \[2, 400\]\)/,
    )
    expect(() => probeArgs(args, { resolution: 2.5 }, 'p')).toThrow(/outside its range/)
    expect(() => probeArgs(args, { shade: 'grey' }, 'p')).toThrow(/one of "light", "dark"/)
    expect(() => probeArgs(args, [1, 2], 'p')).toThrow(/a record of names and values/)
  })
})

describe('probe tables', () => {
  const table = {
    'model/top': probe({
      description: 'the k largest values',
      cost: 'dear',
      args: { k: int(1, 5, { default: 2 }) },
      compute: (s: readonly number[], { k }, scale: number) =>
        [...s]
          .sort((a, b) => b - a)
          .slice(0, k)
          .map((v) => v * scale),
    }),
    'model/size': probe({
      description: 'how many values',
      compute: (s: readonly number[], _args, _scale: number) => s.length,
    }),
  }

  it('become derived paths that check their arguments and compute with the context', () => {
    const sources = probeSources(table, 10, 'demo')
    expect(sources['model/top'].kind).toBe('derived')
    expect(sources['model/top'].cost).toBe('dear')
    expect(sources['model/top'].compute([1, 3, 2])).toEqual([30, 20])
    expect(sources['model/top'].compute([1, 3, 2], { k: 1 })).toEqual([30])
    expect(() => sources['model/size'].compute([1], { k: 1 })).toThrow(/demo: probe 'model\/size': unknown option 'k'/)
    expect(Object.keys(sources['model/top'].args ?? {})).toEqual(['k'])
  })

  it('are listed with description, cost and argument spaces', () => {
    const info = probeInfo(table)
    expect(Object.keys(info)).toEqual(['model/top', 'model/size'])
    expect(info['model/size']).toEqual({ name: 'model/size', description: 'how many values', cost: 'cheap', args: {} })
  })
})
