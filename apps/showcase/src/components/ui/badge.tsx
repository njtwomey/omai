import * as React from 'react'
import { clsx } from 'clsx'
export function Badge({ className, ...props }: React.ComponentProps<'span'>) {
  return <span data-slot="badge" className={clsx('shadcn-badge inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium', className)} {...props} />
}
