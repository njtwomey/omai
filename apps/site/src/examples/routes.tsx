import type { ReactNode } from 'react'
import { Link } from '../shell/Link.tsx'
import { Card, CardGrid, PageHeader, PageSection } from '../shell/layout.tsx'
import { PrevNext } from '../shell/PrevNext.tsx'
import { TocSidebar } from '../shell/TocSidebar.tsx'
import { ExampleView, StillThumb } from './ExampleView.tsx'
import { EXAMPLES_HOME, EXAMPLES_TOC, examplePath, FAMILIES, type Family, TASKS } from './families.ts'
import { EXAMPLES } from './live.tsx'

function ExampleCards(props: { readonly family: Family }): ReactNode {
  return (
    <CardGrid min={260}>
      {props.family.examples.map((e) => (
        <Card key={e.name} path={examplePath(e)} title={e.title} text={e.summary} preview={<StillThumb entry={e} />} />
      ))}
    </CardGrid>
  )
}

/** The front page: every family with its examples, then the examples by task. */
function ExamplesHome(props: { readonly nav: ReactNode }): ReactNode {
  return (
    <>
      <PageHeader
        title="Examples"
        actions={props.nav}
        lede={`${EXAMPLES.length} worked problems, grouped by the part of the library their model comes from. Each opens on the figure the program draws, then runs the same program in your browser, with the model's own options as controls.`}
      />
      {FAMILIES.map((f) => (
        <PageSection
          key={f.id}
          id={f.id}
          title={<Link to={f.path}>{f.title}</Link>}
          {...(f.blurb === '' ? {} : { blurb: f.blurb })}
        >
          <ExampleCards family={f} />
        </PageSection>
      ))}
      <PageSection id="by-task" title="By task" blurb="The same examples, by what they do.">
        <ul className="m-0 grid list-none grid-cols-1 gap-2 p-0 text-sm sm:grid-cols-2">
          {TASKS.map((t) => (
            <li key={t.task}>
              <span className="font-medium">{t.task}</span>
              <span className="text-muted">: </span>
              {t.examples.map((e, i) => (
                <span key={e.name}>
                  {i === 0 ? '' : ', '}
                  <Link to={examplePath(e)} className="underline underline-offset-4 hover:text-fg">
                    {e.title}
                  </Link>
                </span>
              ))}
            </li>
          ))}
        </ul>
      </PageSection>
    </>
  )
}

/** A family's index page: what the family is, and its examples. */
function FamilyPage(props: { readonly family: Family; readonly nav: ReactNode }): ReactNode {
  const { family } = props
  return (
    <>
      <PageHeader
        title={family.title}
        eyebrow={{ label: EXAMPLES_HOME.title, path: EXAMPLES_HOME.path }}
        actions={props.nav}
        {...(family.blurb === '' ? {} : { lede: family.blurb })}
      />
      <ExampleCards family={family} />
    </>
  )
}

/** The Examples section: the page for a path under /examples, with previous and next links. */
export function ExamplesSection(props: { readonly path: string }): ReactNode {
  const path = props.path.replace(/\/$/, '')
  const nav = <PrevNext nodes={EXAMPLES_TOC} home={EXAMPLES_HOME} current={path} compact />
  const entry = EXAMPLES.find((e) => examplePath(e) === path)
  const family = FAMILIES.find((f) => f.path === path || (entry !== undefined && entry.name.startsWith(`${f.id}/`)))
  const page =
    entry !== undefined ? (
      <>
        <PageHeader
          title={entry.title}
          lede={entry.summary}
          eyebrow={{ label: family?.title ?? 'Examples', path: family?.path ?? '/examples' }}
          actions={nav}
        />
        <ExampleView key={entry.name} entry={entry} />
      </>
    ) : family !== undefined ? (
      <FamilyPage family={family} nav={nav} />
    ) : (
      <ExamplesHome nav={nav} />
    )
  return (
    <>
      {page}
      <PrevNext nodes={EXAMPLES_TOC} home={EXAMPLES_HOME} current={entry || family ? path : EXAMPLES_HOME.path} />
    </>
  )
}

/** The Examples section's sidebar: the families as folders. */
export function ExamplesToc(props: { readonly path: string }): ReactNode {
  return (
    <TocSidebar
      nodes={EXAMPLES_TOC}
      current={props.path.replace(/\/$/, '')}
      home={EXAMPLES_HOME}
      placeholder="Filter examples"
    />
  )
}
