import { useEffect, useRef, useState } from 'react'
import { RotateCw, Search, X } from 'lucide-react'
import type { TimelineHit } from '../../types/agent'
import { PageLine, Spinner } from '../agent/PageLine'
import { dayLabel, surfaceLabel } from '../agent/timeline'
import { searchTimeline } from './timelineApi'
import '../../styles/timeline.css'

// Typing settles this long before a search goes out.
const DEBOUNCE_MS = 250
const MIN_CHARS = 2

const MATCHED: Record<TimelineHit['matched'][number], string> = {
  words: 'what you said',
  reply: 'the reply',
  receipt: 'what an app did',
}

/**
 * Search the timeline (#82): what was said, conductor's replies and the titles
 * the apps' receipts touched. A lazy chunk: the entry never carries it.
 * Incognito and forgotten turns are never hits (the server leaves them out).
 * Picking a hit closes the panel and brings that turn into view when it is on
 * the page.
 *
 * What a search came to is kept with the words (and the try) that asked
 * (#317): hits or a failure show only for the words typed now, a wordless
 * searching state shows until they come, and a failure clears the hits and
 * shows the model's line with a retry. Editing or closing cancels the search
 * in flight; it is given no deadline of its own.
 */
export default function TimelineSearch({ onClose, onOpen }: { onClose: () => void; onOpen: (messageId: number | null) => void }) {
  const [query, setQuery] = useState('')
  // The person's retries: each asks the same words again.
  const [attempt, setAttempt] = useState(0)
  const [result, setResult] = useState<{ words: string; attempt: number; hits: TimelineHit[] | null } | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const words = query.trim()
  const searching = words.length >= MIN_CHARS

  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  useEffect(() => {
    if (!searching) return
    const abort = new AbortController()
    const timer = setTimeout(() => {
      searchTimeline(words, abort.signal).then(
        (found) => {
          if (!abort.signal.aborted) setResult({ words, attempt, hits: found })
        },
        () => {
          // A failure clears the hits: null is "didn't come back".
          if (!abort.signal.aborted) setResult({ words, attempt, hits: null })
        },
      )
    }, DEBOUNCE_MS)
    return () => {
      clearTimeout(timer)
      abort.abort()
    }
  }, [words, searching, attempt])

  // Only what these words (and this try) found.
  const settled = searching && result !== null && result.words === words && result.attempt === attempt ? result : null
  const shown = settled?.hits ?? null
  const failed = settled !== null && settled.hits === null

  return (
    <section id="shell-search" className="tl-search" aria-labelledby="tl-search-title">
      <header className="tl-search-head">
        <h2 id="tl-search-title">Search the timeline</h2>
        <button type="button" className="shell-iconbtn" aria-label="Close search" onClick={onClose}>
          <X size={17} aria-hidden="true" />
        </button>
      </header>
      <div className="tl-search-body">
        <label className="tl-search-field">
          <Search size={15} aria-hidden="true" />
          <input
            ref={inputRef}
            type="search"
            value={query}
            placeholder="Words, replies, what the apps did…"
            aria-label="Search the timeline"
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') onClose()
            }}
          />
        </label>
        <p className="tl-search-note">Incognito turns aren’t searched: their words were never kept.</p>
        {searching && settled === null && (
          <span className="tl-searching" role="status" aria-label="Searching">
            <Spinner />
          </span>
        )}
        {failed && (
          <div className="page-notice">
            <PageLine situation={{ situation: 'search_failed', details: {} }} />
            <button type="button" className="shell-iconbtn page-retry" aria-label="Search again" onClick={() => setAttempt((n) => n + 1)}>
              <RotateCw size={15} aria-hidden="true" />
            </button>
          </div>
        )}
        {shown !== null && shown.length === 0 && <p className="tl-search-empty">Nothing on the timeline matches “{words}”.</p>}
        {shown !== null && shown.length > 0 && (
          <ul className="tl-hits" aria-label="Matches">
            {shown.map((hit) => (
              <li key={hit.turn_id}>
                <button type="button" className="tl-hit" onClick={() => onOpen(hit.message_id)}>
                  <span className="tl-hit-meta">
                    {dayLabel(hit.at)} · {new Date(hit.at).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })}
                    <span className="tl-tag">{hit.kind === 'job' ? 'job' : surfaceLabel(hit.surface)}</span>
                  </span>
                  {hit.said && <q className="tl-hit-said">{hit.said}</q>}
                  {hit.reply && <span className="tl-hit-reply">{hit.reply}</span>}
                  {hit.titles.length > 0 && (
                    <span className="tl-hit-titles">{hit.titles.map((title) => `“${title}”`).join(', ')}</span>
                  )}
                  <span className="cd-sr">Matched {hit.matched.map((m) => MATCHED[m]).join(', ')}.</span>
                </button>
              </li>
            ))}
          </ul>
        )}
        <div className="cd-sr" aria-live="polite">
          {shown !== null ? `${shown.length} ${shown.length === 1 ? 'match' : 'matches'}` : ''}
        </div>
      </div>
    </section>
  )
}
