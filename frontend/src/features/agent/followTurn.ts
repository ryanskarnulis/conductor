import { getConversation, getTurnActivity } from '../../api/agent'
import { ApiError, ApiTimeoutError } from '../../api/client'
import { JOB_NOTE, THREAD_NOTE, type AgentMessage } from '../../types/agent'

// A turn the browser stopped waiting for (#279) keeps running on the server
// and lands in the thread. The page follows it instead of reporting a failure:
// it reads the thread on a relaxed beat (and at once when the live channel says
// the turn ended), until the answer to *this* message is there.

/** How often the thread is read while following. */
export const FOLLOW_POLL_MS = 5_000
/** How long a turn is followed. A longer one still lands in the thread. */
export const FOLLOW_MAX_MS = 30 * 60_000
/** Reads in a row that find the turn not running and unanswered, after which
 * it is not coming (the server restarted, the message never arrived). */
export const FOLLOW_IDLE_READS = 3

/** True when a failed send says nothing about the run: the browser gave up
 * waiting, the connection dropped (a phone locking or changing network: the
 * browser rejects with a plain `TypeError`, "Failed to fetch" or "Load
 * failed", #321), or the gateway in front of the backend gave up (nginx or
 * Caddy answer 502/504 with a page of their own; the backend's own errors
 * carry a JSON `detail`). The server may well still be running the turn. */
export function turnMayStillRun(e: unknown): boolean {
  if (e instanceof ApiTimeoutError) return true
  if (!(e instanceof ApiError)) return e instanceof TypeError
  if (e.status !== 502 && e.status !== 504) return false
  return typeof (e.body as { detail?: unknown } | null)?.detail !== 'string'
}

export type Followed =
  /** The answer to the sent message landed in the thread. */
  | { kind: 'reply'; message: AgentMessage }
  /** The turn is not running and nothing answered: it failed to start or died. */
  | { kind: 'gone' }
  /** Still running when the follow-up bound passed. */
  | { kind: 'late' }
  /** The page went away; nobody is waiting. */
  | { kind: 'stopped' }

export interface Follow {
  conversationId: number
  /** What was sent, to find its turn in the thread. */
  content: string
  /** The newest message id the page had when it sent; its turn is after that. */
  after: number
  /** Set by the follower: calling it re-reads the thread now (the live channel
   * saw the turn end). */
  wake: { current: (() => void) | null }
  stopped: () => boolean
}

/** The first answer after the user turn that carries `content`, if landed. */
export function answerTo(messages: AgentMessage[], content: string, after: number): AgentMessage | null {
  const said = content.trim()
  const at = messages.findIndex((m) => m.id > after && m.role === 'user' && (m.incognito === true || m.content?.trim() === said))
  if (at === -1) return null
  // A job's or a thread's note can land first; it is not this turn's answer.
  return messages.slice(at + 1).find((m) => m.role === 'assistant' && m.stop_reason !== JOB_NOTE && m.stop_reason !== THREAD_NOTE) ?? null
}

export async function followTurn(follow: Follow): Promise<Followed> {
  const { conversationId, content, after, wake, stopped } = follow
  const until = Date.now() + FOLLOW_MAX_MS
  let idle = 0
  while (!stopped()) {
    try {
      const thread = await getConversation(conversationId)
      const message = answerTo(thread.messages, content, after)
      if (message) return { kind: 'reply', message }
      idle = (await getTurnActivity(conversationId)).active ? 0 : idle + 1
    } catch {
      // A blip is not an answer either way; read again.
    }
    if (idle >= FOLLOW_IDLE_READS) return { kind: 'gone' }
    if (Date.now() >= until) return { kind: 'late' }
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, FOLLOW_POLL_MS)
      wake.current = () => {
        clearTimeout(timer)
        resolve()
      }
    })
    wake.current = null
  }
  return { kind: 'stopped' }
}
