import { useCallback, useEffect, useState } from 'react'
import { getTimeline } from '../../api/agent'
import type { Timeline } from '../../types/agent'

/** The waits between tries of a first timeline read that failed (the last
 * repeats): it tries again on its own until the backend answers. */
export const TIMELINE_RETRY_MS = [1_000, 2_000, 4_000, 8_000, 15_000, 30_000] as const

/**
 * The one timeline (#82), created on first use.
 *
 * A read that fails means the backend is down (#316), so no model can word
 * it: `offline` is set, with no error text, and the read is tried again on
 * its own with backoff until it answers. `retry` (the Try again button)
 * reads at once and starts the backoff over.
 */
export function useTimeline(): { timeline: Timeline | null; offline: boolean; retry: () => void } {
  const [timeline, setTimeline] = useState<Timeline | null>(null)
  const [offline, setOffline] = useState(false)
  // Each press of Try again starts the reading over.
  const [round, setRound] = useState(0)

  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout> | undefined
    let failures = 0
    const read = () => {
      getTimeline().then(
        (found) => {
          if (!active) return
          setTimeline(found)
          setOffline(false)
        },
        () => {
          if (!active) return
          setOffline(true)
          timer = setTimeout(read, TIMELINE_RETRY_MS[Math.min(failures, TIMELINE_RETRY_MS.length - 1)])
          failures += 1
        },
      )
    }
    read()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [round])

  const retry = useCallback(() => setRound((n) => n + 1), [])
  return { timeline, offline, retry }
}
