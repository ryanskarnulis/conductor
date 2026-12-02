// vendored voice module — canonical: speech/client/frontend/tts.ts (agent-standard/voice.md); re-copy, never edit
// Voice out: fetch spoken audio for a piece of agent commentary and play it.
// Best-effort by design — if voice is unavailable (503/502) or autoplay is
// blocked, the commentary is still on screen. A reply that fails to play once
// the element is unlocked plays a short falling failure cue instead, so a
// listener who isn't looking knows to read the screen (see playFailureCue).
//
// Mobile autoplay: iOS Safari and Android Chrome refuse play() outside a user
// gesture, and the agent reply lands seconds after the tap that requested it.
// The escape hatch is per-element: an <audio> element that has once played
// inside a gesture may be reused programmatically forever after. So all
// playback goes through ONE shared element, and unlockAudio() — called
// synchronously from the gesture handlers — primes it with a silent clip.
//
// Long replies: the voice routes refuse speak text over SPEAK_MAX_CHARS (422),
// so a longer reply is split at sentence boundaries (splitForSpeech) and its
// pieces are fetched and played back to back as one reply, the next piece
// fetched while the current one plays. Every word is spoken; nothing is cut.

/**
 * Client deadline for one /api/voice/speak request, in milliseconds.
 *
 * A request the backend or proxy accepts but never settles is the one failure
 * the catch below cannot see — nothing rejects, so the promise stays pending
 * forever, currentPlayback never settles and the hands-free loop awaiting
 * audioIdle() never reopens the mic. So the fetch carries its own deadline.
 *
 * The value sits between the two timeouts that bracket it: comfortably ABOVE
 * the backend's own speech timeout (60s read + 10s connect), so a slow but
 * living upstream always wins the race and reports its own 502 rather than
 * being cut off by the client, and far BELOW the ~300s proxy ceiling, so the
 * give-up is always this deadline rather than a socket dying under us.
 */
const SPEAK_DEADLINE_MS = 90_000

/**
 * The most characters one /api/voice/speak request may carry: every app's
 * voice route refuses more with a 422 (agent-standard/voice.md, "Voice route
 * limits"). A longer reply is spoken in pieces of at most this many.
 */
export const SPEAK_MAX_CHARS = 2_000

// Four samples of 8 kHz 8-bit silence: the shortest well-formed WAV.
const SILENT_WAV =
  'data:audio/wav;base64,UklGRigAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQQAAACAgICA'

let sharedAudio: HTMLAudioElement | null = null
let unlocked = false
/** Object URL of the clip currently loaded in the shared element. */
let liveUrl: string | null = null
/** How one playback ended. `ended` played to the end; `error` failed while
 * playing; `interrupted` was cut off before it ended — by a newer clip, or by
 * stopPlayback() (mid-clip or while its audio was still being fetched);
 * `blocked` was refused by the browser (autoplay); `no_audio` never got a clip
 * (voice unavailable, a transport failure); `timeout` gave up at the speak
 * deadline. */
export type PlaybackOutcome =
  | 'ended'
  | 'error'
  | 'interrupted'
  | 'blocked'
  | 'no_audio'
  | 'timeout'

/** How much of a reply the listener heard before it was cut off by
 * stopPlayback() (a barge-in, a mute) — what a host sends along with the next
 * utterance so the agent does not assume the rest was heard. Read it once with
 * takeHeard(). A reply that played to the end has no report. A reply spoken in
 * pieces is reported as one reply, across all its pieces. */
export interface Heard {
  /** Milliseconds of the reply that played before the cut (0 if none did),
   * summed over its pieces. */
  playedMs: number
  /** Length of the whole reply audio, or null when the browser can't say —
   * and for a reply in pieces, null unless the cut came in its last piece,
   * since the length of a piece not yet played is not known. */
  totalMs: number | null
  /** Estimated characters of the reply text heard: text length × played/total,
   * rounded. For a reply in pieces, the characters before the piece that was
   * cut plus that piece's estimate, so it is always an offset into the whole
   * reply text. null only when audio played but the cut clip's length is
   * unknown. */
  heardChars: number | null
  /** Length of the reply text, so `heardChars` of `totalChars` was heard. */
  totalChars: number
}

/** Optional observer of one playback, for latency measurement. `id` rides the
 * speak request as `X-Interaction-Id`, so the host's server can join its own
 * record of the synthesis to the client's; the callbacks fire once each, at
 * the moment the clip is loaded and the moment audio actually starts. A reply
 * spoken in pieces is still one playback: `id` rides every piece's request
 * (one synthesis record each), and the callbacks fire once, for the first
 * piece — the wait the listener actually sits through. */
export interface PlaybackObserver {
  id?: string
  onReady?: () => void
  onStart?: () => void
}

/** The most recently requested playback, settled when it finishes (or fails,
 * or is interrupted) — never rejected. */
let currentPlayback: Promise<PlaybackOutcome | void> = Promise.resolve()
/** Settles the promise of the clip currently in the element; called when a
 * new clip interrupts it, because its own onended will never fire. */
let settleInterrupted: (() => void) | null = null
/** Cancels each speak request still fetching its clip; stopPlayback() runs
 * them all, since any of them would otherwise start playing when it lands. */
const pendingStops = new Set<() => void>()
/** Computes the report of the reply whose clip is loaded in the shared
 * element from the element's readings (played, total), for stopPlayback(). */
let liveHeard: ((playedMs: number, totalMs: number | null) => Heard) | null = null
/** Counts clips loaded into the shared element, so a reply waiting between
 * two of its pieces can tell a newer reply has taken over. */
let loads = 0
/** The report of the reply stopPlayback() last cut, until read or superseded. */
let heardReport: Heard | null = null

function element(): HTMLAudioElement {
  if (!sharedAudio) sharedAudio = new Audio()
  return sharedAudio
}

/**
 * Prime the shared audio element so later programmatic playback is allowed.
 * MUST be called synchronously from a user-gesture handler (click/submit) —
 * that's the whole point. No-op once an unlock has succeeded.
 */
export function unlockAudio(): void {
  if (unlocked) return
  const el = element()
  el.src = SILENT_WAV
  el.play().then(
    () => {
      unlocked = true
    },
    () => {
      // Blocked even inside the gesture (or jsdom); the next gesture retries.
    },
  )
}

/**
 * Resolves when the most recently requested clip has finished playing (or
 * failed, or was interrupted). Resolves immediately when nothing is pending.
 * The hands-free loop waits on this before reopening the mic, so the agent
 * never listens to its own voice.
 */
export function audioIdle(): Promise<void> {
  return currentPlayback.then(() => undefined)
}

/**
 * Fetch spoken audio for `text` and play it. Resolves once playback has
 * *finished* — not merely started — so callers can sequence work after the
 * reply has been heard, with how it finished. Never rejects. A reply longer
 * than SPEAK_MAX_CHARS is spoken in pieces (splitForSpeech), back to back, and
 * still resolves once, with one outcome for the whole reply: `ended` only when
 * its last piece ended, otherwise how the piece that stopped it ended.
 */
export function playText(text: string, observer?: PlaybackObserver): Promise<PlaybackOutcome> {
  const request = ++requests
  const playback = speak(text, observer).then(async (outcome) => {
    // Only the newest request cues: an older one that failed was superseded.
    if (FAILED.has(outcome) && request === requests) await playFailureCue()
    return outcome
  })
  currentPlayback = playback
  return playback
}

/** Outcomes that mean the listener heard nothing they were owed. `blocked`
 * is left out: the element is locked, so the cue would be refused too. */
const FAILED: ReadonlySet<PlaybackOutcome> = new Set(['error', 'no_audio', 'timeout'])
/** Shortest gap between two failure cues, so an outage that fails a spoken
 * acknowledgment and then the reply sounds one cue, not two. */
const FAILURE_CUE_GAP_MS = 10_000
/** Upper bound on waiting for the cue to end, should its onended never fire. */
const FAILURE_CUE_MAX_MS = 1_500
/** Counts playText() calls, so a superseded failure stays quiet. */
let requests = 0
let lastCueAt = -Infinity
let failureCue: string | null = null

/**
 * Play the failure cue — two short falling tones — through the shared element,
 * and resolve when it has ended. Quiet when the element was never unlocked,
 * when a clip is live, or within FAILURE_CUE_GAP_MS of the last cue.
 * stopPlayback() cuts it off like any clip. Never rejects.
 */
function playFailureCue(): Promise<void> {
  const now = Date.now()
  if (!unlocked || liveUrl !== null || now - lastCueAt < FAILURE_CUE_GAP_MS) {
    return Promise.resolve()
  }
  lastCueAt = now
  const el = element()
  failureCue ??= toneWav([
    [660, 0.12],
    [0, 0.05],
    [440, 0.2],
  ])
  el.src = failureCue
  return new Promise<void>((resolve) => {
    let settled = false
    const done = () => {
      if (settled) return
      settled = true
      clearTimeout(cap)
      pendingStops.delete(stop)
      resolve()
    }
    const stop = () => {
      el.pause()
      done()
    }
    const cap = setTimeout(done, FAILURE_CUE_MAX_MS)
    pendingStops.add(stop)
    el.onplaying = null
    el.onended = done
    el.onerror = done
    el.play().then(undefined, done)
  })
}

/** A mono 8 kHz 8-bit WAV data URL of the given [hertz, seconds] tones (0 Hz
 * is a rest), each faded in and out so it doesn't click. */
function toneWav(tones: [number, number][]): string {
  const rate = 8000
  const samples: number[] = []
  for (const [hz, seconds] of tones) {
    const n = Math.round(rate * seconds)
    for (let i = 0; i < n; i++) {
      const fade = Math.min(1, i / 80, (n - i) / 80)
      const wave = hz ? Math.sin((2 * Math.PI * hz * i) / rate) : 0
      samples.push(128 + Math.round(40 * fade * wave))
    }
  }
  const bytes = new Uint8Array(44 + samples.length)
  const view = new DataView(bytes.buffer)
  const ascii = (at: number, text: string) => {
    for (let i = 0; i < text.length; i++) bytes[at + i] = text.charCodeAt(i)
  }
  ascii(0, 'RIFF')
  view.setUint32(4, 36 + samples.length, true)
  ascii(8, 'WAVE')
  ascii(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, rate, true)
  view.setUint32(28, rate, true)
  view.setUint16(32, 1, true)
  view.setUint16(34, 8, true)
  ascii(36, 'data')
  view.setUint32(40, samples.length, true)
  bytes.set(samples, 44)
  let binary = ''
  for (const b of bytes) binary += String.fromCharCode(b)
  return `data:audio/wav;base64,${btoa(binary)}`
}

/**
 * The heard-up-to report of the reply stopPlayback() last cut short, or null
 * when there is none — and then clears it, so each cut is reported once, with
 * the next utterance. Null for a reply that played to the end, failed, or was
 * replaced by a newer one; a report is also dropped when the next reply's clip
 * loads, since the next utterance answers that one. Hosts that ignore it lose
 * nothing.
 */
export function takeHeard(): Heard | null {
  const report = heardReport
  heardReport = null
  return report
}

function heardOf(text: string, playedMs: number, totalMs: number | null): Heard {
  const totalChars = text.length
  let heardChars: number | null = null
  if (playedMs <= 0) heardChars = 0
  else if (totalMs !== null) {
    heardChars = Math.min(totalChars, Math.round((totalChars * playedMs) / totalMs))
  }
  return { playedMs, totalMs, heardChars, totalChars }
}

/** One piece of a reply: its text, and where it starts in the reply's text. */
export interface SpeechPiece {
  text: string
  start: number
}

/** Sentence ends — terminal punctuation and any closing quotes or brackets,
 * followed by whitespace — and line breaks. A match's end is a place to cut. */
const SENTENCE_END = /[.!?…]+["'”’)\]]*(?=\s)|(?=\n)/g

/**
 * Split a reply into pieces the voice routes will take: at most `max`
 * characters each, cut at the last sentence boundary that fits, else the last
 * word boundary, else hard at `max` (never inside a surrogate pair). Pieces
 * are taken in order and cover every word; only the whitespace between two
 * pieces is left out, and blank stretches are skipped. A reply of at most
 * `max` characters is one piece, exactly as given.
 */
export function splitForSpeech(text: string, max = SPEAK_MAX_CHARS): SpeechPiece[] {
  if (text.length <= max) return [{ text, start: 0 }]
  const pieces: SpeechPiece[] = []
  let start = 0
  for (;;) {
    // Each piece starts on a word: the whitespace before it is nobody's.
    while (start < text.length && /\s/.test(text[start])) start++
    if (start >= text.length) return pieces
    if (text.length - start <= max) {
      pieces.push({ text: text.slice(start).trimEnd(), start })
      return pieces
    }
    // One character past the limit, so a sentence ending exactly at it shows.
    const window = text.slice(start, start + max + 1)
    let cut = 0
    for (const m of window.matchAll(SENTENCE_END)) {
      const end = m.index + m[0].length
      if (end > 0 && end <= max) cut = end
    }
    if (cut === 0) cut = window.slice(0, max + 1).search(/\s\S*$/)
    if (cut <= 0) {
      cut = max
      const code = text.charCodeAt(start + cut - 1)
      if (code >= 0xd800 && code <= 0xdbff) cut--
    }
    pieces.push({ text: text.slice(start, start + cut).trimEnd(), start })
    start += cut
  }
}

/**
 * Stop speaking now: cut off the clip that is playing and cancel any clip
 * still being fetched. Every playback this cuts short resolves `interrupted`,
 * so audioIdle() resolves and a hands-free loop awaiting it reopens the mic.
 * A reply in pieces stops whole: the piece playing, the next one being
 * fetched, and every piece after it, which is then never requested.
 * The shared element is paused, not replaced, so its mobile-autoplay unlock
 * survives and the next playText() plays normally. No-op when nothing is
 * playing or pending — in particular it leaves an in-progress unlockAudio()
 * alone, since pausing that silent clip would void the unlock.
 *
 * What was cut is recorded for takeHeard(): the live clip with how much of it
 * played, or a clip still being fetched as nothing heard (for a reply in
 * pieces, as the pieces before it heard).
 */
export function stopPlayback(): void {
  if (liveUrl !== null) {
    const el = element()
    heardReport = liveHeard?.(playedMsOf(el), durationMsOf(el)) ?? null
  }
  // Requests still fetching are newer than the live clip, so they win — all
  // but the next piece of the live reply itself, whose report is the live one.
  for (const stop of [...pendingStops]) stop()
  if (liveUrl === null) return
  element().pause()
  // finish() revokes the live URL and clears the settle hook.
  settleInterrupted?.()
}

/** How far the element has played, in whole milliseconds. */
function playedMsOf(el: HTMLAudioElement): number {
  return Math.round((Number.isFinite(el.currentTime) ? el.currentTime : 0) * 1000)
}

/** The loaded clip's length in whole milliseconds, or null when unknown. */
function durationMsOf(el: HTMLAudioElement): number | null {
  return Number.isFinite(el.duration) && el.duration > 0 ? Math.round(el.duration * 1000) : null
}

/**
 * Request the audio for `text` and hand back an object URL for it, or null
 * when voice is unavailable (503/502) or the deadline has already passed.
 */
async function loadClip(
  text: string,
  signal: AbortSignal,
  id: string | undefined,
): Promise<string | null> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (id) headers['X-Interaction-Id'] = id
  const res = await fetch('/api/voice/speak', {
    method: 'POST',
    headers,
    body: JSON.stringify({ text }),
    signal,
  })
  if (!res.ok) return null
  const url = URL.createObjectURL(await res.blob())
  // The deadline may have fired while the body was being read. Nobody is
  // waiting for this clip any more, so release it rather than leak it.
  if (signal.aborted) {
    URL.revokeObjectURL(url)
    return null
  }
  return url
}

/** A fetched clip's object URL, or how the fetch ended without one. */
type Fetched = { url: string } | { outcome: PlaybackOutcome }

/** One clip being fetched. */
interface Fetch {
  clip: Promise<Fetched>
  /** Give the clip up — abort the fetch, or release a clip already fetched. */
  cancel: () => void
}

/**
 * Start fetching the clip for one piece of text. `onStop` runs when
 * stopPlayback() cuts the fetch short, to record what was heard.
 */
function fetchClip(text: string, id: string | undefined, onStop: () => void): Fetch {
  // Voice out is best-effort: a transport failure (offline, DNS, aborted
  // connection), an unreadable body or a request that never answers at all
  // must settle exactly like a 503 does, or the hands-free loop awaiting
  // audioIdle() never reopens the mic. So the deadline resolves the race with
  // "no clip" — the same best-effort completion every other failure produces —
  // rather than rejecting, and it settles the wait even if the request itself
  // stays pending forever. stopPlayback() cuts the wait short the same way.
  const controller = new AbortController()
  let release = () => {}
  /** Why the wait was cut short — the deadline or a stop — once it was. */
  let cut: PlaybackOutcome | null = null
  const cutShort = new Promise<null>((resolve) => {
    release = () => resolve(null)
  })
  const cutOff = (outcome: PlaybackOutcome) => {
    if (cut !== null) return
    cut = outcome
    controller.abort()
    release()
  }
  const deadline = setTimeout(() => cutOff('timeout'), SPEAK_DEADLINE_MS)
  const stop = () => {
    if (cut !== null) return
    onStop()
    cutOff('interrupted')
  }
  pendingStops.add(stop)

  const clip = (async (): Promise<Fetched> => {
    try {
      const url = await Promise.race([loadClip(text, controller.signal, id), cutShort])
      if (url !== null && cut !== null) {
        // The clip landed in the same tick it was given up on; nobody wants it.
        URL.revokeObjectURL(url)
      }
      if (url === null || cut !== null) return { outcome: cut ?? 'no_audio' }
      return { url }
    } catch {
      return { outcome: cut ?? 'no_audio' }
    } finally {
      // Every exit — fetched, unavailable, failed, expired, stopped — drops
      // the timer and the stop hook.
      clearTimeout(deadline)
      pendingStops.delete(stop)
    }
  })()
  const cancel = () => {
    cutOff('interrupted')
    void clip.then((got) => {
      if ('url' in got) URL.revokeObjectURL(got.url)
    })
  }
  return { clip, cancel }
}

/** A reply being spoken, piece by piece. */
interface Reply {
  text: string
  /** Milliseconds played in the pieces that have ended. */
  playedMs: number
  /** Those pieces' total length, or null once one's length was unknown. */
  totalMs: number | null
  /** Whether one of its pieces is loaded in the shared element. */
  live: boolean
  /** The `loads` count when its latest piece was loaded. */
  load: number
}

/** The report for a reply cut `playedMs` into `piece` (of `totalMs`). */
function replyHeard(
  reply: Reply,
  piece: SpeechPiece,
  last: boolean,
  playedMs: number,
  totalMs: number | null,
): Heard {
  const inPiece = heardOf(piece.text, playedMs, totalMs)
  const played = reply.playedMs + inPiece.playedMs
  return {
    playedMs: played,
    totalMs:
      last && reply.totalMs !== null && inPiece.totalMs !== null
        ? reply.totalMs + inPiece.totalMs
        : null,
    heardChars:
      inPiece.heardChars === null ? null : played <= 0 ? 0 : piece.start + inPiece.heardChars,
    totalChars: reply.text.length,
  }
}

/** The report for a reply cut while `piece` was still being fetched. */
function gapHeard(reply: Reply, piece: SpeechPiece): Heard {
  return {
    playedMs: reply.playedMs,
    totalMs: null,
    heardChars: reply.playedMs <= 0 ? 0 : piece.start,
    totalChars: reply.text.length,
  }
}

async function speak(text: string, observer?: PlaybackObserver): Promise<PlaybackOutcome> {
  const pieces = splitForSpeech(text)
  // Only a reply of nothing but whitespace, over the limit, has no pieces; the
  // route would refuse it whole as blank.
  if (pieces.length === 0) return 'no_audio'
  const reply: Reply = { text, playedMs: 0, totalMs: 0, live: false, load: 0 }
  const fetchPiece = (piece: SpeechPiece) =>
    fetchClip(piece.text, observer?.id, () => {
      // Cut before this piece played. While an earlier piece of the reply is
      // live, that piece's report is the true one; otherwise every piece
      // before this one was heard.
      if (!reply.live) heardReport = gapHeard(reply, piece)
    })
  let next = fetchPiece(pieces[0])
  for (let i = 0; ; i++) {
    const got = await next.clip
    if ('outcome' in got) return got.outcome
    // A newer reply took the element while this one waited for its piece.
    if (i > 0 && reply.load !== loads) {
      URL.revokeObjectURL(got.url)
      return 'interrupted'
    }
    const last = i === pieces.length - 1
    // The observer sees the reply's first clip only: once ready, once started.
    const playing = playClip(got.url, reply, pieces[i], last, i === 0 ? observer : undefined)
    // Fetch the next piece while this one plays, so they run back to back.
    if (!last) next = fetchPiece(pieces[i + 1])
    const outcome = await playing
    if (last) return outcome
    if (outcome !== 'ended') {
      // The reply stops here: the piece after it is never played.
      next.cancel()
      return outcome
    }
  }
}

/** Load one clip into the shared element and play it; resolves with how it
 * ended. A piece that ends adds what it played to its reply. */
function playClip(
  url: string,
  reply: Reply,
  piece: SpeechPiece,
  last: boolean,
  observer: PlaybackObserver | undefined,
): Promise<PlaybackOutcome> {
  const el = element()
  // A new clip interrupts whatever was loaded: settle the old clip's promise
  // (its onended will never fire now), release its URL, and guard the stale
  // handlers so they can't revoke the live clip.
  settleInterrupted?.()
  if (liveUrl) URL.revokeObjectURL(liveUrl)
  liveUrl = url
  const heard = (playedMs: number, totalMs: number | null) =>
    replyHeard(reply, piece, last, playedMs, totalMs)
  liveHeard = heard
  reply.live = true
  reply.load = ++loads
  // The next utterance answers this reply, not an earlier one that was cut.
  heardReport = null
  el.src = url
  observer?.onReady?.()
  return new Promise<PlaybackOutcome>((resolve) => {
    let settled = false
    const finish = (outcome: PlaybackOutcome) => {
      if (settled) return
      settled = true
      if (liveUrl === url) {
        URL.revokeObjectURL(url)
        liveUrl = null
      }
      if (liveHeard === heard) liveHeard = null
      reply.live = false
      if (settleInterrupted === interrupt) settleInterrupted = null
      resolve(outcome)
    }
    const interrupt = () => finish('interrupted')
    settleInterrupted = interrupt
    let started = false
    el.onplaying = () => {
      if (started || liveUrl !== url) return
      started = true
      observer?.onStart?.()
    }
    el.onended = () => {
      if (!settled) {
        const totalMs = durationMsOf(el)
        reply.playedMs += totalMs ?? playedMsOf(el)
        reply.totalMs = reply.totalMs !== null && totalMs !== null ? reply.totalMs + totalMs : null
      }
      finish('ended')
    }
    el.onerror = () => finish('error')
    // Autoplay blocked (no unlocked element) or playback failed — don't
    // leak the URL, and settle so callers never hang.
    el.play().then(undefined, () => finish('blocked'))
  })
}
