import type { DictSpace } from 'omai-engine/space'
import { ControlPanel, SpaceControls } from 'omai-render/react'
import { type ReactNode, useCallback, useEffect, useState } from 'react'
import type { ExampleModule, Values } from '../../../../examples/_shared/contract.ts'
import { valuesOf } from '../../../../examples/_shared/options.ts'
import { ENTRIES } from '../gallery/registry.ts'
import { Link } from '../shell/Link.tsx'
import { type ExampleEntry, ExampleLinks, LiveExample, stillOf } from './live.tsx'

/** A small still for a card: the example's figure, loaded lazily. */
export function StillThumb(props: { readonly entry: ExampleEntry }): ReactNode {
  const { entry } = props
  const [url, setUrl] = useState<string | null>(null)
  useEffect(() => {
    void stillOf(entry.name)?.().then(setUrl)
  }, [entry.name])
  return url === null ? (
    <div className="h-full w-full bg-white" />
  ) : (
    <img src={url} alt="" loading="lazy" className="h-full w-full bg-white object-contain p-1" />
  )
}

/** The still of an example: its `figure.svg`, the figure the README shows, on its own white page. */
export function ExampleStill(props: { readonly entry: ExampleEntry; readonly className?: string }): ReactNode {
  const { entry, className } = props
  const [url, setUrl] = useState<string | null>(null)
  useEffect(() => {
    void stillOf(entry.name)?.().then(setUrl)
  }, [entry.name])
  return (
    <div className={`overflow-hidden rounded-lg border border-line bg-white p-1 ${className ?? ''}`}>
      {url === null ? (
        <div className="h-48" />
      ) : (
        <img src={url} alt={entry.alt} className="mx-auto h-auto max-h-[560px] w-full object-contain" />
      )}
    </div>
  )
}

/** The render parts an example's figure uses, each linked to its recipe in the render reference. */
export function RenderLinks(props: { readonly entry: ExampleEntry }): ReactNode {
  const parts = (props.entry.render ?? []).map((p) => ({
    path: p,
    recipe: ENTRIES.find((e) => e.path === `/gallery/${p}`),
  }))
  if (parts.length === 0) return null
  return (
    <div className="space-y-1">
      <h2 className="text-sm font-semibold">How the figure is built</h2>
      <ul className="flex flex-wrap gap-2 text-sm">
        {parts.map((p) => (
          <li key={p.path}>
            <Link
              to={p.recipe?.path ?? `/gallery/${p.path}`}
              className="rounded-md border border-line px-2 py-0.5 text-muted hover:bg-surface hover:text-fg"
            >
              {p.recipe?.title ?? p.path}
            </Link>
          </li>
        ))}
      </ul>
    </div>
  )
}

/**
 * An example's page body: its still first (the figure the README shows), then the same program run live in the browser
 * on one player, with controls made from the estimator's own options (a change runs it again), then the render parts
 * its figure uses and the links to its source and tapes.
 */
export function ExampleView(props: { readonly entry: ExampleEntry }): ReactNode {
  const { entry } = props
  const [options, setOptions] = useState<DictSpace | undefined>(undefined)
  const [values, setValues] = useState<Values>({})
  const loaded = useCallback((program: ExampleModule) => setOptions(program.options), [])
  return (
    <div className="flex flex-col gap-6">
      <ExampleStill entry={entry} />
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Run it here</h2>
        <p className="max-w-prose text-sm text-muted">
          The same program, computed in this browser.
          {options === undefined ? '' : ' The controls are the model’s own options; a change runs it again.'}
        </p>
        {options === undefined ? null : (
          <ControlPanel columns={3}>
            <SpaceControls space={options} value={valuesOf(options, values)} onChange={(v) => setValues(v as Values)} />
          </ControlPanel>
        )}
        <LiveExample entry={entry} values={values} links={false} onProgram={loaded} />
      </section>
      <RenderLinks entry={entry} />
      <ExampleLinks entry={entry} />
    </div>
  )
}
