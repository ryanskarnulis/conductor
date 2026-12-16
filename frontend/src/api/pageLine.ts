import { apiClient } from './client'

/** What the page had just done when a re-read of the conversation failed (#314). */
export type RefreshAfter = 'send' | 'tap' | 'job' | 'turn' | 'memory' | 'retry'
/** What a Stop came to (#323). */
export type StopOutcome = 'stopping' | 'nothing_running' | 'failed'

/** A situation the page needs a line for, as typed facts: never the
 * person's words, never a transcript. */
export type PageSituation =
  | { situation: 'refresh_failed'; details: { after: RefreshAfter } }
  | { situation: 'search_failed'; details: Record<string, never> }
  | { situation: 'stop_outcome'; details: { outcome: StopOutcome } }

/** The model's line for a situation, in Glitch's voice. A model call takes
 * as long as it takes (no deadline); `signal` cancels it when the situation
 * is gone. Any failure throws, and the caller asks again: code never words
 * the line. */
export async function writePageLine(situation: PageSituation, signal: AbortSignal): Promise<string> {
  const res = await apiClient('/api/agent/page-line', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(situation),
    signal,
    timeoutMs: null,
  })
  return ((await res.json()) as { line: string }).line
}
