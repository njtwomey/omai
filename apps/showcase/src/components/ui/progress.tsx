import * as React from 'react'
import { Progress as ProgressPrimitive } from 'radix-ui'

export function Progress({ value = 0, ...props }: React.ComponentProps<typeof ProgressPrimitive.Root>) {
  return <ProgressPrimitive.Root data-slot="progress" value={value} className="shadcn-progress" {...props}>
    <ProgressPrimitive.Indicator data-slot="progress-indicator" className="shadcn-progress-indicator" style={{ transform: `translateX(-${100 - Math.max(0, Math.min(100, value ?? 0))}%)` }} />
  </ProgressPrimitive.Root>
}
