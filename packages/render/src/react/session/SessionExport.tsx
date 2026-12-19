/**
 * The export menu of a method page: the whole page (every figure at the viewed step, under its title and over its
 * caption) as one PNG or SVG, the page played from step a to step b as a GIF or a WebM, and the tape as a JSON file
 * (the recorded events and the probes the layout reads) that the same menu loads back, so a page can be reproduced from
 * a file with nothing recomputed. The menu sits in the session player.
 *
 * Every page is exported headless, with no cursor moved and nothing read from the DOM, so a recording does not depend
 * on render timing and leaves the player where it was: a page that gives its figures as a clock (`page`, a
 * `pageClock` of figure specs and scenes) from the clock, a session layout from its panels drawn at each step from the
 * session alone (`layoutParts`).
 */

import type { Scene } from 'omai-engine/scene'
import type { Tensor } from 'omai-engine/tensor'
import { nonFiniteReplacer } from 'omai-engine/trace'
import { type ReactElement, type RefObject, useEffect, useRef, useState } from 'react'
import { encodeGif } from '../../animation/gif.ts'
import { canEncodeVideo, encodeWebm } from '../../animation/video.ts'
import type { MethodRegistry } from '../../producer/registry.ts'
import { canProbeAsync } from '../../producer/remote.ts'
import { parseTape, type TapeFile, tapeOf } from '../../producer/tape.ts'
import { clockFrames, type Drawable } from '../../spec/animate.ts'
import type { FigureClock } from '../../spec/clock.ts'
import { pageClock } from '../../spec/page.ts'
import { svgDataUrl, svgToPixels, svgToPng } from '../../svg/export.ts'
import { sceneToSvg } from '../../svg/svg.ts'
import { tokens } from '../../theme/tokens.ts'
import { saveBlob, saveUrl } from '../_download.ts'
import { useMathMacros } from '../_math-settings.ts'
import { cx, iconButtonClass, menuClass, menuItemClass } from '../controls/classes.ts'
import { Popover } from '../controls/Popover.tsx'
import { useColourMode } from '../theme.tsx'
import { framesBetween, pageSvg, probeRequestsOf } from './export.ts'
import type { PanelFigure } from './figures.ts'
import type { InnerSessionSpec } from './InnerPanel.tsx'
import type { Narrative, Panel } from './layout.ts'
import { FIG } from './RowsPanel.tsx'
import { layoutParts, partsPage } from './stills.ts'
import { type LiveSession, type LiveSessions, variantsOf } from './useSession.ts'

/** Props of {@link SessionExport}. */
export interface SessionExportProps {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any> | LiveSessions<any, any>
  readonly at: number | null
  readonly onScrub: (t: number | null) => void
  /**
   * The element holding the page's figures. Unused: the page is drawn headless from `layout` or `page` (kept so
   * existing callers compile).
   */
  readonly root?: RefObject<HTMLElement | null>
  /** The training rows the layout's rows panels draw over. */
  readonly x?: Tensor
  readonly y?: Tensor
  /** The figures of the layout's `figure` panels, by name (as `SessionPanels` takes them). */
  readonly figures?: Readonly<Record<string, PanelFigure>>
  /** The inner sessions of the layout's `inner` panels, by name (as `SessionPanels` takes them). */
  readonly inner?: Readonly<Record<string, InnerSessionSpec>>
  /** The page's title and caption, set above and under the figures. */
  readonly title?: string
  readonly caption?: string
  /** The name exported files start with (default `page`). */
  readonly filename?: string
  /** The layout (or narrative) the page shows, so a tape file stores the probes it reads. */
  readonly layout?: readonly Panel[] | Narrative
  /** Called with a tape file chosen from disk; the page plays it back (see `useTape`). Without it, no load item. */
  readonly onLoadTape?: (file: TapeFile) => void
  /**
   * The methods the page can replay (the registry it gives `useTape`). Given, a file naming another method is refused
   * with a note in the menu instead of being handed to `onLoadTape` and failing when the page renders.
   */
  readonly registry?: MethodRegistry
  /**
   * The page's figures as a clock (one figure, or a `pageClock` of several): given, the stills and recordings are drawn
   * from it headless, the page at each step, with no cursor moved and nothing read from the DOM.
   */
  readonly page?: FigureClock<Drawable>
}

/** The most frames of a recording. */
const MAX_FRAMES = 200

/**
 * The export menu of a method page.
 *
 * @param props - The session, the cursor, the element to capture, the title and caption, and what to do with a loaded
 *   tape file.
 * @returns The menu button.
 * @index function React component: page export menu: PNG, SVG, GIF, WebM, tape JSON: `<SessionExport live={live} ... />`
 */
export function SessionExport(props: SessionExportProps): ReactElement {
  const { live, at } = props
  const mode = useColourMode()
  const anchor = useRef<HTMLButtonElement>(null)
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const head = live.head
  const viewed = at === null ? head : Math.min(at, head)
  const [from, setFrom] = useState(0)
  const [to, setTo] = useState<number | null>(null)
  const last = to ?? head
  const name = props.filename ?? 'page'
  const macros = useMathMacros()
  const frame = {
    macros,
    ...(props.title === undefined ? {} : { title: props.title }),
    ...(props.caption === undefined ? {} : { caption: props.caption }),
  }
  const requests = props.layout === undefined ? [] : probeRequestsOf(props.layout)
  // A recording stops when the menu goes (it would go on moving the page's cursor for up to 200 frames).
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  // The page from its clock, under the title and over the caption, at a step.
  const framed = props.page === undefined ? undefined : pageClock([props.page], { ...frame, mode, columns: 1 })
  const fromClock = (step: number): Scene | undefined =>
    framed?.at(Math.min(Math.max(step, framed.start), framed.end()))

  // The layout's panels drawn at a step from the sessions, set in a page under the title and over the caption.
  const fromLayout = (
    step: number,
  ): { readonly svg: string; readonly width: number; readonly height: number } | undefined => {
    if (props.layout === undefined) return undefined
    const parts = layoutParts(
      props.layout,
      {
        sessions: variantsOf(live).map((v) => ({ session: v.live.session, label: v.label })),
        head,
        figure: { ...FIG, mode },
        ...(props.x === undefined ? {} : { x: props.x }),
        ...(props.y === undefined ? {} : { y: props.y }),
        ...(props.figures === undefined ? {} : { figures: props.figures }),
        ...(props.inner === undefined ? {} : { inner: props.inner }),
      },
      step,
    )
    if (parts.length === 0) return undefined
    const inner = partsPage(parts, { mode })
    return pageSvg(inner.svg, inner.width, inner.height, { ...frame, mode })
  }

  const still = (format: 'png' | 'svg'): void => {
    const scene = fromClock(viewed)
    const page =
      scene !== undefined
        ? { svg: sceneToSvg(scene, { mode, macros }), width: scene.width, height: scene.height }
        : fromLayout(viewed)
    if (page === undefined) {
      setNote('nothing to export yet')
      return
    }
    setOpen(false)
    if (format === 'svg') {
      saveUrl(svgDataUrl(page.svg), `${name}.svg`)
      return
    }
    svgToPng(page.svg, page.width, page.height, { background: tokens(mode).bg })
      .then((url) => saveUrl(url, `${name}.png`))
      .catch(() => setNote('the browser could not rasterise the page'))
  }

  // A recording draws the page headless at each step and rasterises it; the player and the cursor stay as they are.
  // Sessions in a worker are asked for the step's probes first, so the page draws complete.
  const record = async (format: 'gif' | 'webm'): Promise<void> => {
    const steps = framesBetween(from, last, MAX_FRAMES)
    const fps = Math.min(30, Math.max(4, Math.round(steps.length / 6)))
    // A page with a clock: every frame drawn headless from it; the player and the cursor stay as they are.
    if (framed !== undefined) {
      if (busy !== null) return
      setOpen(false)
      setNote(null)
      try {
        setBusy(`drawing ${steps.length} frames`)
        const pixels = await clockFrames(framed, steps, { mode })
        if (!mounted.current) return
        setBusy('encoding')
        if (format === 'gif') saveBlob(encodeGif(pixels, { fps }) as BlobPart, 'image/gif', `${name}.gif`)
        else saveBlob((await encodeWebm(pixels, { fps })) as BlobPart, 'video/webm', `${name}.webm`)
      } catch (e) {
        setNote(e instanceof Error ? e.message : String(e))
      } finally {
        if (mounted.current) setBusy(null)
      }
      return
    }
    if (props.layout === undefined || busy !== null) return
    setOpen(false)
    setNote(null)
    try {
      const bg = tokens(mode).bg
      const pixels = []
      for (const [i, step] of steps.entries()) {
        if (!mounted.current) return
        setBusy(`recording ${i + 1} / ${steps.length}`)
        await Promise.all(
          variantsOf(live).flatMap((v) => {
            const s = v.live.session
            if (!canProbeAsync(s)) return []
            return requests
              .filter((r) => s.contract[r.path]?.kind === 'derived')
              .map((r) => s.probeAsync(step, r.path, r.args).catch(() => undefined))
          }),
        )
        if (!mounted.current) return
        const page = fromLayout(step)
        if (page === undefined) break
        pixels.push(await svgToPixels(page.svg, page.width, page.height, { background: bg }))
      }
      if (!mounted.current) return
      setBusy('encoding')
      if (format === 'gif') saveBlob(encodeGif(pixels, { fps }) as BlobPart, 'image/gif', `${name}.gif`)
      else saveBlob((await encodeWebm(pixels, { fps })) as BlobPart, 'video/webm', `${name}.webm`)
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e))
    } finally {
      if (mounted.current) setBusy(null)
    }
  }

  const saveTape = async (): Promise<void> => {
    const sessions = variantsOf(live).map((v) => ({ label: v.label, session: v.live.session }))
    const first = sessions[0]
    if (first === undefined || busy !== null) return
    setOpen(false)
    setNote(null)
    setBusy('writing the tape')
    try {
      const file = await tapeOf(first.session.method.name, sessions, {
        requests,
        at: viewed,
        ...(props.title === undefined ? {} : { title: props.title }),
        ...(props.layout === undefined ? {} : { layout: props.layout as never }),
      })
      saveBlob(JSON.stringify(file, nonFiniteReplacer), 'application/json', `${name}.tape.json`)
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const loadTape = (file: File | undefined): void => {
    if (file === undefined || props.onLoadTape === undefined) return
    setOpen(false)
    file
      .text()
      .then((text) => {
        const tape = parseTape(text)
        props.registry?.need(tape.method)
        props.onLoadTape?.(tape)
        setNote(null)
      })
      .catch((e: unknown) => setNote(e instanceof Error ? e.message : String(e)))
  }

  const small = 'h-7 w-16 rounded border border-(--wb-grid) bg-(--wb-bg) px-1 text-xs tabular-nums text-(--wb-fg)'
  return (
    <div className="flex items-center gap-2">
      <button
        ref={anchor}
        type="button"
        aria-label="Export the page"
        aria-haspopup="dialog"
        aria-expanded={open}
        className={cx(iconButtonClass, 'w-auto gap-1 rounded-md px-2 text-xs')}
        disabled={busy !== null}
        onClick={() => setOpen((o) => !o)}
      >
        export
      </button>
      {busy !== null ? <span className="font-mono text-xs text-(--wb-muted)">{busy}</span> : null}
      {note !== null ? <span className="text-xs text-(--wb-danger,#cf222e)">{note}</span> : null}
      <Popover anchor={anchor} open={open} onClose={() => setOpen(false)} align="start" role="dialog" label="Export">
        <div className={cx(menuClass, 'flex w-64 flex-col gap-1 p-2')} data-testid="export-menu">
          <div className="px-1 text-[11px] font-medium text-(--wb-muted)">the page at step {viewed}</div>
          <div className="flex gap-1">
            <button
              type="button"
              className={cx(menuItemClass, 'justify-center rounded border border-(--wb-grid)')}
              onClick={() => still('png')}
            >
              PNG
            </button>
            <button
              type="button"
              className={cx(menuItemClass, 'justify-center rounded border border-(--wb-grid)')}
              onClick={() => still('svg')}
            >
              SVG
            </button>
          </div>
          <div className="mt-1 px-1 text-[11px] font-medium text-(--wb-muted)">the page played from a to b</div>
          <div className="flex items-center gap-1 px-1 text-xs">
            <input
              aria-label="from step"
              type="number"
              className={small}
              min={0}
              max={head}
              value={Math.min(from, head)}
              onChange={(e) => setFrom(Math.max(0, Math.round(Number(e.target.value))))}
            />
            to
            <input
              aria-label="to step"
              type="number"
              className={small}
              min={0}
              max={head}
              value={Math.min(last, head)}
              onChange={(e) => setTo(Math.max(0, Math.round(Number(e.target.value))))}
            />
          </div>
          <div className="flex gap-1">
            <button
              type="button"
              className={cx(menuItemClass, 'justify-center rounded border border-(--wb-grid)')}
              onClick={() => void record('gif')}
            >
              GIF
            </button>
            {canEncodeVideo() ? (
              <button
                type="button"
                className={cx(menuItemClass, 'justify-center rounded border border-(--wb-grid)')}
                onClick={() => void record('webm')}
              >
                WebM
              </button>
            ) : null}
          </div>
          <div className="mt-1 px-1 text-[11px] font-medium text-(--wb-muted)">the tape</div>
          <div className="flex gap-1">
            <button
              type="button"
              className={cx(menuItemClass, 'justify-center rounded border border-(--wb-grid)')}
              onClick={() => void saveTape()}
            >
              save JSON
            </button>
            {props.onLoadTape === undefined ? null : (
              <label className={cx(menuItemClass, 'justify-center rounded border border-(--wb-grid)')}>
                load JSON
                <input
                  type="file"
                  accept=".json,application/json"
                  className="sr-only"
                  data-testid="load-tape"
                  onChange={(e) => {
                    loadTape(e.target.files?.[0])
                    e.target.value = ''
                  }}
                />
              </label>
            )}
          </div>
        </div>
      </Popover>
    </div>
  )
}
