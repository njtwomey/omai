// Why a run ended, as the player shows it: the words of the end event on the stamp's tooltip and as a muted line in
// the statistics row, only once the run has ended and only when it gave a reason.
import { dict, int } from 'omai-engine/space'
import {
  type Config,
  defineMethod,
  Log,
  type Method,
  scalar,
  session,
  stateFromJson,
  stateToJson,
} from 'omai-engine/trace'
import { renderToString } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { SessionPlayer } from './SessionPlayer.tsx'
import { type LiveSession, type LiveSessions, STILL_HANDLE } from './useSession.ts'

interface S {
  readonly k: number
}

// A counter that converges at its length, and says why when given the words.
const counter = (name: string, reason?: (k: number) => string): Method<S, Config> =>
  defineMethod<S, Config>({
    name,
    config: dict({ len: int(1, 100, { default: 3 }) }),
    make: (c) => ({
      name,
      config: c,
      init: () => ({ k: 0 }),
      step: (s, ctx) => {
        ctx.log('n', s.k + 1)
        return { k: s.k + 1 }
      },
      done: (s) => (s.k >= (c['len'] as number) ? 'converged' : undefined),
      ...(reason === undefined ? {} : { reason: (s: S) => reason(s.k) }),
      serialise: (s) => stateToJson(s),
      deserialise: (j) => stateFromJson(j) as S,
    }),
    contract: { n: scalar() },
    defaults: { n: Log() },
  })

function liveOf(
  method: Method<S, Config>,
  len: number,
  over: Partial<LiveSession<S, Config>> = {},
): LiveSession<S, Config> {
  const s = session(method, { mode: 'eager', steps: 10, config: { len } })
  return {
    session: s,
    madeWith: { config: s.config, seed: s.seed },
    version: 0,
    head: s.t,
    done: s.status !== undefined,
    computing: false,
    compute: () => undefined,
    halt: () => undefined,
    advance: () => undefined,
    lastMs: 0,
    stale: false,
    held: false,
    ...STILL_HANDLE,
    apply: () => s,
    ...over,
  }
}

function comparisonOf(variants: readonly { label: string; live: LiveSession<S, Config> }[]): LiveSessions<S, Config> {
  return {
    variants,
    version: 0,
    head: Math.max(...variants.map((v) => v.live.head)),
    done: variants.every((v) => v.live.done),
    computing: false,
    compute: () => undefined,
    halt: () => undefined,
    advance: () => undefined,
    lastMs: 0,
    stale: false,
    held: false,
    ...STILL_HANDLE,
    apply: () => variants.map((v) => v.live.session),
  }
}

const player = (live: LiveSession<S, Config> | LiveSessions<S, Config>): string =>
  renderToString(<SessionPlayer live={live} at={null} onScrub={() => undefined} />)

// The span that holds the stamp ("step 3 of 3 · converged").
const stamp = (html: string): string => /<span[^>]*tabular-nums[^>]*>/.exec(html)?.[0] ?? ''

describe('the player says why the run ended', () => {
  const why = (k: number): string => `counter reached its length of ${k}`

  it('puts the reason on the stamp as a tooltip and in the muted row, once the run has ended', () => {
    const html = player(liveOf(counter('counter', why), 3))
    expect(html).toContain('converged')
    expect(stamp(html)).toContain('title="counter reached its length of 3"')
    expect(html).toContain('<span>counter reached its length of 3</span>')
  })

  it('says nothing for a run that gave no reason, so the player reads as it did', () => {
    const html = player(liveOf(counter('plain'), 3))
    expect(html).toContain('converged')
    expect(stamp(html)).not.toContain('title=')
    expect(html).not.toContain('counter reached')
  })

  it('says nothing while the run has not ended, or when the changes are held or the run failed', () => {
    const running = player(liveOf(counter('counter', why), 3, { done: false }))
    expect(running).not.toContain('counter reached')
    const held = player(liveOf(counter('counter', why), 3, { held: true }))
    expect(held).not.toContain('counter reached')
    const failed = player(liveOf(counter('counter', why), 3, { error: 'boom' }))
    expect(failed).not.toContain('counter reached')
  })

  it('gives one reason once for variants that share it and each variant its own otherwise', () => {
    const same = comparisonOf([
      {
        label: 'a',
        live: liveOf(
          counter('counter', () => 'tolerance met'),
          3,
        ),
      },
      {
        label: 'b',
        live: liveOf(
          counter('counter', () => 'tolerance met'),
          4,
        ),
      },
    ])
    expect(player(same)).toContain('<span>tolerance met</span>')
    const differ = comparisonOf([
      { label: 'slow', live: liveOf(counter('counter', why), 4) },
      { label: 'fast', live: liveOf(counter('counter', why), 2) },
    ])
    expect(player(differ)).toContain(
      '<span>slow: counter reached its length of 4; fast: counter reached its length of 2</span>',
    )
  })
})
