/**
 * A Guide page's body: the text, the figure its code draws (loaded when the page opens), the code that ran, and where to
 * go next: what to try, the examples that go further and the API docs of the folders it used.
 */
import { optionSize } from 'omai-render/figure'
import { Chart, FigureFrame, SceneView, useColourMode } from 'omai-render/react'
import { Fragment, lazy, type ReactNode, Suspense, useMemo } from 'react'
import { StillThumb } from '../examples/ExampleView.tsx'
import { examplePath } from '../examples/families.ts'
import { EXAMPLES } from '../examples/live.tsx'
import { CodeBlock } from '../shell/CodeBlock.tsx'
import { ErrorBoundary } from '../shell/ErrorBoundary.tsx'
import { Link } from '../shell/Link.tsx'
import { Card, CardGrid, PageSection } from '../shell/layout.tsx'
import type { Entry, PageModule } from './registry.ts'

/** Text with `code` in backticks. */
export function Inline(props: { readonly text: string }): ReactNode {
  return (
    <>
      {props.text.split('`').map((part, i) =>
        i % 2 === 1 ? (
          // biome-ignore lint/suspicious/noArrayIndexKey: the parts of one fixed string
          <code key={i} className="rounded bg-surface px-1 py-0.5 text-[0.9em]">
            {part}
          </code>
        ) : (
          // biome-ignore lint/suspicious/noArrayIndexKey: the parts of one fixed string
          <Fragment key={i}>{part}</Fragment>
        ),
      )}
    </>
  )
}

function Paragraphs(props: { readonly items: readonly string[] }): ReactNode {
  return (
    <div className="flex max-w-3xl flex-col gap-3 text-[15px] leading-relaxed">
      {props.items.map((p) => (
        <p key={p} className="m-0">
          <Inline text={p} />
        </p>
      ))}
    </div>
  )
}

function OptionFigure(props: { readonly figure: NonNullable<PageModule['figure']>; readonly name: string }): ReactNode {
  const mode = useColourMode()
  const option = useMemo(() => props.figure(mode), [props.figure, mode])
  // An option laid out for a figure of its own size (`figure: sized(...)`) is framed at that size, not the default.
  const size = optionSize(option)
  return (
    <FigureFrame filename={props.name} {...size}>
      <Chart option={option} />
    </FigureFrame>
  )
}

function SceneFigure(props: { readonly scene: NonNullable<PageModule['scene']>; readonly name: string }): ReactNode {
  const mode = useColourMode()
  const scene = useMemo(() => props.scene(mode), [props.scene, mode])
  return (
    <FigureFrame filename={props.name} width={scene.width} height={scene.height}>
      <SceneView scene={scene} mode={mode} />
    </FigureFrame>
  )
}

const views = new Map<string, ReturnType<typeof lazy>>()

function viewOf(entry: Entry): ReturnType<typeof lazy> {
  let View = views.get(entry.path)
  if (View === undefined) {
    View = lazy(() =>
      entry.load().then(
        ({ module, snippet }) => ({
          default: (): ReactNode => {
            const Own = module.default
            return (
              <div className="flex flex-col gap-6">
                <div className="min-w-0 overflow-x-auto">
                  {Own !== undefined ? (
                    <Own />
                  ) : module.figure !== undefined ? (
                    <OptionFigure figure={module.figure} name={entry.slug} />
                  ) : module.scene !== undefined ? (
                    <SceneFigure scene={module.scene} name={entry.slug} />
                  ) : null}
                </div>
                {entry.reading === undefined ? null : <Paragraphs items={entry.reading} />}
                <PageSection
                  id="code"
                  title="The code that ran"
                  blurb="The figure above is drawn by this code, run in your browser as the page opened."
                >
                  <CodeBlock code={snippet} title={entry.file} />
                </PageSection>
              </div>
            )
          },
        }),
        (e: unknown) => {
          views.delete(entry.path)
          throw e
        },
      ),
    )
    views.set(entry.path, View)
  }
  return View
}

/** A Guide page under its header: text, live figure, code, and where to go next. */
export function GuideView(props: { readonly entry: Entry }): ReactNode {
  const { entry } = props
  const View = viewOf(entry)
  const examples = entry.examples.flatMap((name) => EXAMPLES.filter((e) => e.name === name))
  return (
    <div className="flex flex-col gap-6">
      <Paragraphs items={entry.body} />
      <ErrorBoundary resetKey={entry.path}>
        <Suspense fallback={<p className="text-sm text-muted">Running the page's code…</p>}>
          <View />
        </Suspense>
      </ErrorBoundary>
      <PageSection id="next" title="Try next">
        <ul className="m-0 flex max-w-3xl list-disc flex-col gap-1.5 pl-5 text-[15px] leading-relaxed">
          {entry.next.map((n) => (
            <li key={n}>
              <Inline text={n} />
            </li>
          ))}
        </ul>
      </PageSection>
      {examples.length === 0 ? null : (
        <PageSection id="examples" title="Examples">
          <CardGrid min={240}>
            {examples.map((e) => (
              <Card
                key={e.name}
                path={examplePath(e)}
                title={e.title}
                text={e.summary}
                preview={<StillThumb entry={e} />}
              />
            ))}
          </CardGrid>
        </PageSection>
      )}
      <PageSection id="api" title="API">
        <ul className="m-0 flex list-none flex-wrap gap-x-4 gap-y-1 p-0 text-sm">
          {entry.api.map((a) => (
            <li key={a}>
              <Link to={`/docs/lib/${a}`} className="font-mono underline underline-offset-4 hover:text-fg">
                omai-engine/{a}
              </Link>
            </li>
          ))}
        </ul>
      </PageSection>
    </div>
  )
}
