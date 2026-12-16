import { useEffect, useState } from 'react'
import { writePageLine, type PageSituation } from '../../api/pageLine'

/** The waits between tries for a line that didn't come (the last repeats).
 * Pacing only: no try is ever given a deadline, and the asking only stops
 * when the line comes or the situation is gone. */
export const LINE_RETRY_MS = [1_000, 2_000, 4_000, 8_000, 15_000, 30_000] as const

export function lineRetryDelay(failures: number): number {
  return LINE_RETRY_MS[Math.min(failures, LINE_RETRY_MS.length - 1)]
}

/**
 * The model's line for `situation` (#314, #317, #323), or null while it is
 * being written. A failed call waits and asks again, with backoff, until the
 * line comes or the situation is gone (null, or a different one): the page
 * never shows code's words in its place.
 */
export function usePageLine(situation: PageSituation | null): string | null {
  const key = situation === null ? null : JSON.stringify(situation)
  const [written, setWritten] = useState<{ key: string; line: string } | null>(null)

  useEffect(() => {
    if (key === null) return
    const asked = JSON.parse(key) as PageSituation
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    let failures = 0
    const ask = () => {
      writePageLine(asked, abort.signal).then(
        (line) => {
          if (!abort.signal.aborted) setWritten({ key, line })
        },
        () => {
          if (abort.signal.aborted) return
          timer = setTimeout(ask, lineRetryDelay(failures))
          failures += 1
        },
      )
    }
    ask()
    return () => {
      abort.abort()
      clearTimeout(timer)
      // Gone: the next time it happens gets a line of its own.
      setWritten(null)
    }
  }, [key])

  return written !== null && written.key === key ? written.line : null
}
