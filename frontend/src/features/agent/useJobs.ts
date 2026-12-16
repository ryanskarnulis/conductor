import { useCallback, useEffect, useRef, useState } from 'react'
import { cancelJob, turnEventsUrl } from '../../api/agent'
import { applyJobEvent, EMPTY_JOBS, JOB_EVENTS, jobKey, type JobsState } from './jobStream'
import { sendErrorMessage } from './useConversation'

// Errors in a row after which a stream that keeps failing is given up.
export const JOB_STREAM_RETRIES = 3

const NONE: Readonly<Record<string, never>> = {}

interface Tagged<T> {
  id: number
  value: T
}

/** What the page knows about the jobs this conversation started (#90), and
 * whether a turn it didn't send is running (#323).
 *
 * While no send is in flight, the page follows the live channel
 * (`GET …/events`): its first snapshot lists the jobs still running (from the
 * ledger, so a reload mid-job finds them) and says whether a turn is in
 * flight, then each `job` event moves a card and `turn_started`/`turn_ended`
 * say when a turn from elsewhere (another device, or before a reload) runs.
 * The stream stays open while nothing runs: the server ends an idle stream
 * and the browser opens it again, so a turn started elsewhere still shows.
 * A job that ends has its note on the server already, so `refresh` brings it
 * into the thread; so does a snapshot that no longer lists a job the page
 * thought was running, and so does the end of a turn from elsewhere.
 *
 * `cancel` is a card's Cancel: the direct route, no model; the tap shows as
 * `sending` until the app answers, then `asked`. A failure is the card's
 * `errors` entry, never a stopped job. */
export function useJobs(conversationId: number | null, follow: boolean, refresh: (after: 'job' | 'turn') => void) {
  const [tagged, setTagged] = useState<Tagged<JobsState> | null>(null)
  const [asked, setAsked] = useState<Tagged<Record<string, 'sending' | 'asked'>> | null>(null)
  const [failed, setFailed] = useState<Tagged<Record<string, string>> | null>(null)
  const latest = useRef<Tagged<JobsState> | null>(null)
  const refreshRef = useRef(refresh)
  useEffect(() => {
    refreshRef.current = refresh
  })

  useEffect(() => {
    if (conversationId === null || !follow || typeof EventSource === 'undefined') return
    // What the page knew before, so a job that ended unseen is noticed.
    const known = latest.current?.id === conversationId ? latest.current.value : EMPTY_JOBS
    let state: JobsState = { ...known, lastId: 0 }
    const es = new EventSource(turnEventsUrl(conversationId))
    let closed = false
    let errors = 0
    const onEvent = (name: (typeof JOB_EVENTS)[number]) => (event: MessageEvent<string>) => {
      if (closed) return
      errors = 0
      let data: unknown
      try {
        data = JSON.parse(event.data)
      } catch {
        return
      }
      const before = state
      state = applyJobEvent(state, name, data, Number(event.lastEventId) || state.lastId + 1)
      latest.current = { id: conversationId, value: state }
      setTagged(latest.current)
      const ended = name === 'job' && (data as { ended?: boolean }).ended === true
      if (ended || state.dropped.length > 0) refreshRef.current('job')
      else if (before.active && !state.active) refreshRef.current('turn')
    }
    for (const name of JOB_EVENTS) es.addEventListener(name, onEvent(name) as EventListener)
    es.onerror = () => {
      errors += 1
      // The server ending an idle stream is one error, and the browser opens
      // it again; a stream that keeps failing is given up.
      if (es.readyState === EventSource.CLOSED || errors >= JOB_STREAM_RETRIES) es.close()
    }
    return () => {
      closed = true
      es.close()
    }
  }, [conversationId, follow])

  const cancel = useCallback(
    async (app: string, ref: string) => {
      if (conversationId === null) return
      const key = jobKey({ app, ref })
      const put = (value: 'sending' | 'asked' | null) =>
        setAsked((prev) => {
          const rest = { ...(prev?.id === conversationId ? prev.value : {}) }
          if (value === null) delete rest[key]
          else rest[key] = value
          return { id: conversationId, value: rest }
        })
      const note = (text: string | null) =>
        setFailed((prev) => {
          const rest = { ...(prev?.id === conversationId ? prev.value : {}) }
          if (text === null) delete rest[key]
          else rest[key] = text
          return { id: conversationId, value: rest }
        })
      note(null)
      put('sending')
      try {
        await cancelJob(conversationId, app, ref)
        put('asked')
        refreshRef.current('job')
      } catch (e: unknown) {
        put(null)
        note(sendErrorMessage(e))
      }
    },
    [conversationId],
  )

  return {
    state: tagged?.id === conversationId ? tagged.value : EMPTY_JOBS,
    asks: asked?.id === conversationId ? asked.value : NONE,
    errors: failed?.id === conversationId ? failed.value : NONE,
    cancel,
  }
}
