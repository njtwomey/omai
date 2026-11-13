import type { ComponentProps } from 'react'
import { Link as SiteLink } from '../../../site/src/shell/Link.tsx'
import { canonicalLessonPath } from '../curriculum.ts'

export function Link(props: ComponentProps<typeof SiteLink>) {
  return <SiteLink {...props} to={canonicalLessonPath(props.to)}/>
}
