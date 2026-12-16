import type { PageSituation } from '../../api/pageLine'
import { usePageLine } from './usePageLine'

/** A wordless wait: three dots, nothing to read. */
export function Spinner() {
  return (
    <span className="agent-working-dots page-spinner" aria-hidden="true">
      <span />
      <span />
      <span />
    </span>
  )
}

/**
 * A line the model writes for the page (#314, #317, #323): a wordless
 * spinner while it is written (or while `situation` isn't known yet), then
 * the model's words. Never code's.
 */
export function PageLine({ situation, className }: { situation: PageSituation | null; className?: string }) {
  const line = usePageLine(situation)
  return (
    <p className={className ? `page-line ${className}` : 'page-line'} role="status" aria-busy={line === null}>
      {line ?? <Spinner />}
    </p>
  )
}
