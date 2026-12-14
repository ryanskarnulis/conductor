// vendored voice module — canonical: speech/client/frontend/MicButton.tsx (agent-standard/voice.md); re-copy, never edit
import { useEffect, useRef, useState } from 'react'
import { transcribe, voiceStatus, type TooLong, type VoiceStatus } from './api'
import {
  audioIdle,
  endVoiceSession,
  isEcho,
  spokenSince,
  startVoiceSession,
  stopPlayback,
  takeHeard,
  unlockAudio,
  type Heard,
} from './tts'
import { createVad, type Vad } from './vad'
import { ListeningIcon, MicIcon } from './icons'
import { encodeWav } from './wav'

export interface MicButtonProps {
  /** Receives the recognized text — the caller sends it down the same
   * pipeline as a typed command. Hands-free mode awaits the returned promise
   * (the agent turn) before listening again. `interactionId` is whatever
   * `beginUtterance` returned for this utterance, if anything. `heard` is
   * passed only with `bargeIn`, and only when the reply before this utterance
   * was cut off: how much of it was heard (see `Heard`), so the agent does not
   * assume the rest was. Callbacks that ignore it work unchanged. */
  onTranscript: (
    text: string,
    interactionId?: string,
    heard?: Heard,
  ) => void | Promise<void>
  /** Optional: called the moment an utterance ends (the VAD's end of speech,
   * or the push-to-talk stop) — the start of the player's wait. Whatever id it
   * returns rides the transcription request as `X-Interaction-Id` and comes
   * back through `onTranscript`, so a host can join its latency records. */
  beginUtterance?: () => string | undefined
  /** Starting a conversation is pointless while the agent is busy — lock the
   * button. An already-running conversation stays escapable. */
  disabled: boolean
  /** Opt-in barge-in (default off, which keeps the mic shut while the agent
   * talks). On, the mic listens over a spoken reply and sustained speech stops
   * it at once (the minimum is `BARGE_IN_MIN_SPEECH_MS` in vad.ts); the next
   * utterance then carries the reply's `Heard` report. Relies on the browser's
   * echo cancellation to keep the agent's own voice out. Hands-free only —
   * push-to-talk has no live mic to talk over, though it still delivers a
   * pending report. */
  bargeIn?: boolean
}

type MicState =
  // Hands-free conversation mode (the normal path).
  | 'idle'
  | 'starting' // VAD model loading after the tap
  | 'listening' // waiting for speech
  | 'capturing' // user is talking
  | 'working' // transcribing / agent thinking / reply playing
  // Push-to-talk fallback when the VAD can't load.
  | 'recording'
  | 'transcribing'

const LABELS: Record<MicState, string> = {
  idle: 'Start voice conversation',
  starting: 'Stop listening',
  listening: 'Stop listening',
  capturing: 'Stop listening',
  working: 'Stop listening',
  recording: 'Stop recording',
  transcribing: 'Transcribing',
}

// Why the mic is greyed out (#10). Browsers expose the mic only on secure
// pages, so a plain-http page is the usual cause and gets its own line.
const UNSUPPORTED_INSECURE = 'Voice needs a secure (https) page'
const UNSUPPORTED_BROWSER = "This browser can't record audio"

// Why the mic is greyed when the app says voice can't listen (speech#14), for
// a status without its own reason; the app's reasons are normally shown.
const UNAVAILABLE = 'Voice is down right now — try again in a bit'
// The hover note when listening works but spoken replies won't.
const SPEAK_UNAVAILABLE = 'Spoken replies are down right now'

// How long a status that said voice can listen is trusted by the tap's own
// check. The app caches its health checks for the same 10 s, so asking again
// sooner gets the same answer and only delays the mic.
const STATUS_FRESH_MS = 10_000

// A recording over the voice route's size cap (a 413, speech#17). Voice works;
// this clip was just too big, so it is said plainly and hands-free carries on.
const TOO_LONG = 'That recording was too long'

// The detector's runtime ran out of WebAssembly memory. iOS Safari keeps a
// tab's memory across reloads, so after a few reloads hands-free can't start
// there; a fresh tab fixes it (speech#8). The raw error tells nobody that.
const OUT_OF_MEMORY = /out of memory|initWasm/i
const TAB_OUT_OF_MEMORY =
  'Hands-free ran out of memory in this tab: close this tab and open a new one. Tap-to-talk works until then.'

/** The push-to-talk clip's filename, from what the browser recorded: the
 * backend reads the container format from its extension (speech#29). iOS
 * Safari records mp4, Firefox ogg, Chrome webm. */
function clipName(mimeType: string): string {
  const container = mimeType.split(';')[0].trim().toLowerCase()
  if (/mp4|m4a/.test(container)) return 'clip.mp4'
  if (container.endsWith('/ogg')) return 'clip.ogg'
  return 'clip.webm'
}

/** Logged, not shown, when the mic drops the agent's own words (conductor#231). */
function droppedEcho(text: string) {
  console.info('voice: dropped a transcript that repeats the reply just spoken:', text)
}

/** `transcribe`'s answer for a recording over the size cap: the host's `./api`
 * resolves `{ tooLong: true }` for a 413 (agent-standard/voice.md). */
function tooLong(result: string | TooLong | null): result is TooLong {
  return typeof result === 'object' && result !== null && result.tooLong === true
}

// Inline icons, not emoji: iOS renders an emoji-presentation character in
// Apple Color Emoji whatever the surrounding style says, which put a color
// mic in an otherwise monochrome row. The typographic states ('…', '■') are
// text glyphs already and stay as they are.
const ICONS: Record<MicState, React.ReactNode> = {
  idle: <MicIcon />,
  starting: '…',
  listening: <ListeningIcon />,
  capturing: <ListeningIcon />,
  working: '…',
  recording: '■',
  transcribing: '…',
}

/**
 * Hands-free voice conversation: one tap opens a session where the VAD
 * detects each utterance's end, the clip is transcribed and sent down the
 * same pipeline as a typed command, and — once the agent's spoken reply has
 * finished — the mic reopens for the next utterance. Half-duplex by
 * construction: the mic is never open while the agent is thinking or
 * talking, so the agent cannot hear itself. A second tap ends the session.
 *
 * When the VAD can't load, degrades to classic push-to-talk (tap to record,
 * tap to send). In a browser without MediaRecorder / getUserMedia the mic is
 * greyed (`mic-unsupported`) and a tap says why in the `mic-error` line: the
 * page is not secure (browsers allow the mic only on https and localhost) or
 * the browser can't record. Voice is an enhancement, the text box always works.
 *
 * A recording over the voice route's size cap says "That recording was too
 * long" in the `mic-error` line; hands-free keeps listening and push-to-talk
 * goes back to idle, since voice itself is fine.
 *
 * Voice status (speech#14): the app's `voiceStatus()` is asked on mount, when
 * the page is shown or focused again, after a failed transcription, and on
 * the tap that starts listening (skipped while a "can listen" answer is under
 * 10 s old) — never on a timer and never between utterances; an open
 * conversation is never greyed. Can't listen (voice down or not set up): the
 * idle mic is greyed (`mic-unavailable`) with the app's reason as its title,
 * and a tap checks again, starting if voice is back. Can listen but can't
 * speak: only the title gains a line. A status the app can't get (`null`)
 * changes nothing. The unsupported browser state comes first.
 *
 * Tapping to stop a conversation also stops the agent speaking: the reply
 * playing is cut off, and the reply to a turn still under way is shown but
 * not spoken (speech#25). A conversation that ends on its own (voice
 * unavailable, a turn that failed) leaves playback alone.
 *
 * Echo backstop (conductor#231): a transcript that is the reply audible when
 * the utterance began, heard back through the mic (`isEcho` in tts.ts), is
 * dropped quietly, like an utterance with no words. Short answers and the
 * person's own words over a reply still go through.
 *
 * The page going away (`pagehide`) ends the conversation and tears the
 * detector down, so its memory is released before a reload (speech#8).
 */
export function MicButton({ onTranscript, beginUtterance, disabled, bargeIn }: MicButtonProps) {
  const [micState, setMicState] = useState<MicState>('idle')
  const [error, setError] = useState<string | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  // Held so teardown can release the mic: onstop stops the tracks on the
  // normal record → send path, but teardown never lets onstop run.
  const streamRef = useRef<MediaStream | null>(null)
  const vadRef = useRef<Vad | null>(null)
  // Conversation sessions are numbered; async continuations belonging to an
  // exited session must not touch state or reopen the mic.
  const sessionRef = useRef(0)
  // The session whose utterance is being processed, or null — drop any VAD
  // event that slips through before pause() takes effect. Scoped to the
  // session, not the component: a latch left held by an ended conversation
  // would silently swallow the next one's utterances (#508).
  const busyRef = useRef<number | null>(null)
  // When the utterance being captured began (the VAD's speech start), for
  // the echo check: which replies were audible then.
  const speechAtRef = useRef<number | null>(null)
  // The agent turn under way (the host's onTranscript), if any: a tap to stop
  // keeps its reply from being spoken.
  const turnRef = useRef<Promise<void> | null>(null)
  // The app's last voice status (null: unknown, which greys nothing), when it
  // last arrived, and the check in flight, shared by overlapping triggers.
  const [status, setStatus] = useState<VoiceStatus | null>(null)
  const statusRef = useRef<VoiceStatus | null>(null)
  const statusAtRef = useRef(0)
  const statusCheckRef = useRef<Promise<VoiceStatus | null> | null>(null)

  /**
   * Abandon any push-to-talk recording and release the microphone. Handlers
   * are cleared first: this is the teardown path, so the half-captured clip
   * must not reach transcription or setState on the way out.
   */
  function discardRecording() {
    const recorder = recorderRef.current
    if (recorder) {
      recorder.ondataavailable = null
      recorder.onstop = null
      if (recorder.state !== 'inactive') recorder.stop()
    }
    streamRef.current?.getTracks().forEach((t) => t.stop())
    recorderRef.current = null
    streamRef.current = null
  }

  /** Ask the app whether voice can listen and speak. One request at a time;
   * resolves null when the app can't tell, which clears any earlier answer. */
  function checkStatus(): Promise<VoiceStatus | null> {
    statusCheckRef.current ??= (async () => {
      let next: VoiceStatus | null = null
      try {
        next = await voiceStatus()
      } catch {
        // The host's voiceStatus never rejects; if one does, it can't tell.
      }
      statusCheckRef.current = null
      statusRef.current = next
      statusAtRef.current = Date.now()
      setStatus(next)
      return next
    })()
    return statusCheckRef.current
  }

  /** The tap's check: reuse a fresh "can listen", otherwise ask (a greyed or
   * unknown mic always asks, so a tap after voice comes back starts it). */
  function statusBeforeListening(): Promise<VoiceStatus | null> {
    const known = statusRef.current
    if (known?.listen.ok && Date.now() - statusAtRef.current < STATUS_FRESH_MS) {
      return Promise.resolve(known)
    }
    return checkStatus()
  }

  useEffect(
    () => () => {
      sessionRef.current++
      vadRef.current?.destroy()
      discardRecording()
    },
    [],
  )

  useEffect(() => {
    // Leaving the page (a reload, navigating away, the back/forward cache):
    // end any conversation and release the detector and the mic now, so the
    // detector's memory is freed before the next page allocates its own. A
    // detector still loading is destroyed when it arrives (the session moved
    // on). Shown again from the cache, the mic is idle, ready for a tap.
    const leave = () => {
      sessionRef.current++
      busyRef.current = null
      vadRef.current?.destroy()
      vadRef.current = null
      discardRecording()
      setMicState('idle')
    }
    window.addEventListener('pagehide', leave)
    return () => window.removeEventListener('pagehide', leave)
  }, [])

  const supported =
    typeof MediaRecorder !== 'undefined' &&
    typeof navigator.mediaDevices?.getUserMedia === 'function'

  useEffect(() => {
    if (!supported) return
    void checkStatus()
    // Coming back to the page is when voice may have changed under it; there
    // is no polling timer.
    const recheck = () => {
      if (document.visibilityState === 'visible') void checkStatus()
    }
    document.addEventListener('visibilitychange', recheck)
    window.addEventListener('focus', recheck)
    return () => {
      document.removeEventListener('visibilitychange', recheck)
      window.removeEventListener('focus', recheck)
    }
  }, [supported])

  if (!supported) {
    // Greyed, not hidden: a mic that is there on one device and gone on
    // another reads as broken voice (#10). Not `disabled`, so a tap can say
    // why; every hook above has already run, so this early return is safe.
    const reason = window.isSecureContext ? UNSUPPORTED_BROWSER : UNSUPPORTED_INSECURE
    return (
      <>
        <button
          type="button"
          className="mic-button mic-unsupported"
          aria-label="Voice input unavailable"
          aria-disabled="true"
          title={reason}
          onClick={() => setError(reason)}
        >
          <MicIcon />
        </button>
        {error && (
          <p className="mic-error" role="alert">
            {error}
          </p>
        )}
      </>
    )
  }

  function endConversation() {
    sessionRef.current++
    // Whatever the ended session is still awaiting, the next one must not
    // inherit its latch.
    busyRef.current = null
    vadRef.current?.destroy()
    vadRef.current = null
    setMicState('idle')
  }

  /** The person tapped to stop: end the conversation and stop the agent
   * talking — the reply playing, and the reply to the turn under way. */
  function stopConversation() {
    const turn = turnRef.current
    endConversation()
    endVoiceSession(turn ?? undefined)
  }

  async function handleUtterance(audio: Float32Array, session: number) {
    // Replies audible since the speech began (16 kHz samples, should the
    // start not have been seen): the ones this could be an echo of.
    const startedAt = speechAtRef.current ?? Date.now() - audio.length / 16
    speechAtRef.current = null
    if (busyRef.current !== null) return
    busyRef.current = session
    const spoken = spokenSince(startedAt)
    const interactionId = beginUtterance?.()
    // Whether the mic was already reopened over the reply (barge-in).
    let listening = false
    try {
      vadRef.current?.pause()
      setMicState('working')
      const text = await transcribe(encodeWav(audio), 'clip.wav', interactionId)
      if (sessionRef.current !== session) return
      if (text === null) {
        // The speech service is down; auto-resuming would hammer it forever.
        endConversation()
        setError('Voice input is unavailable.')
        // Grey the mic now if the app agrees voice is down.
        void checkStatus()
        return
      }
      if (tooLong(text)) {
        // Voice is fine, the clip was just too big: say so and keep listening.
        setError(TOO_LONG)
      } else if (text.trim() && isEcho(text, spoken)) {
        // The agent's own reply came back through the mic: not the person's
        // turn. Dropped like a misfire, so a cut reply's report waits for the
        // utterance that is theirs.
        droppedEcho(text)
      } else if (text.trim()) {
        // A clip that made it clears the too-long line it followed.
        setError((shown) => (shown === TOO_LONG ? null : shown))
        // The agent turn, then its spoken reply — only when both are done is
        // it safe to listen for the next utterance (half-duplex), unless
        // barge-in is on and the mic listens over the reply for a cut-in.
        const heard = bargeIn ? takeHeard() : null
        const turn = (async () => {
          await (heard
            ? onTranscript(text.trim(), interactionId, heard)
            : onTranscript(text.trim(), interactionId))
        })()
        turnRef.current = turn
        try {
          await turn
        } finally {
          if (turnRef.current === turn) turnRef.current = null
        }
        // Barge-in: open the mic as the reply starts, so talking over it is
        // heard. The latch above stays held, so speech picked up now is not
        // taken as an utterance until the reply has been cut or has ended.
        if (bargeIn && sessionRef.current === session) {
          vadRef.current?.resume()
          listening = true
        }
        await audioIdle()
        if (sessionRef.current !== session) return
      }
      // Empty transcript: a VAD misfire, not worth nagging about. Too long:
      // already said, and the next utterance may well fit. An echo: dropped.
      if (!listening) vadRef.current?.resume()
      setMicState('listening')
    } catch {
      // Nothing above is meant to reject — the api client resolves its failures
      // to null (or too-long) and tts.ts never rejects — so reaching here means
      // the turn died somewhere unaccounted for. That is exactly the case that
      // must not be resumed: an escape past the two lines above leaves the mic
      // showing 'working' with the VAD paused and nothing left to reopen it,
      // which on a phone is a session that has silently stopped listening
      // (#232). End it like the unavailable branch — visibly, one tap from the
      // way back.
      if (sessionRef.current !== session) return
      endConversation()
      setError('Voice conversation stopped — tap to start again.')
    } finally {
      // An abandoned turn settling late must not unlock a newer session.
      if (busyRef.current === session) busyRef.current = null
    }
  }

  async function startConversation() {
    const session = ++sessionRef.current
    // A new conversation speaks its replies, whatever a stop held back.
    startVoiceSession()
    setError(null)
    setMicState('starting')
    // Half-duplex across sessions too: a reply still playing — from a session
    // just ended, or a typed command — must finish before the mic opens, or
    // the agent's own words get transcribed as the player's (#508). The status
    // check runs alongside, so it only costs time when nothing is playing.
    const [known] = await Promise.all([statusBeforeListening(), audioIdle()])
    if (sessionRef.current !== session) return
    if (known && !known.listen.ok) {
      // Voice can't listen: back to the greyed mic, saying why.
      setMicState('idle')
      setError(known.listen.reason ?? UNAVAILABLE)
      return
    }
    const vad = await createVad({
      onSpeechStart: () => {
        if (sessionRef.current !== session) return
        speechAtRef.current = Date.now()
        if (busyRef.current === null) setMicState('capturing')
      },
      onSpeechEnd: (audio) => {
        if (sessionRef.current === session) void handleUtterance(audio, session)
      },
      // Sustained speech over a reply: cut it. A no-op when nothing is playing.
      ...(bargeIn && {
        onSustainedSpeech: () => {
          if (sessionRef.current === session) stopPlayback()
        },
      }),
      onUnavailable: (reason) => {
        // Surfaced, not swallowed: on a phone this line is the only
        // diagnostic anyone will ever see. Out of memory gets what fixes it.
        setError(
          OUT_OF_MEMORY.test(reason)
            ? TAB_OUT_OF_MEMORY
            : `Hands-free unavailable (${reason}) — tap-to-talk instead.`,
        )
      },
    })
    // A stale build: the page is reloading. Start nothing before it goes
    // (speech#24) — no push-to-talk, no mic prompt.
    if (vad === 'reloading') return
    if (sessionRef.current !== session) {
      // The user tapped out (or the component unmounted) while loading.
      vad?.destroy()
      return
    }
    if (!vad) {
      // No worklet/WASM support or the mic was refused to the VAD — degrade
      // to classic push-to-talk.
      await startRecording(session)
      return
    }
    vadRef.current = vad
    setMicState('listening')
  }

  async function startRecording(session: number) {
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    } catch {
      if (sessionRef.current !== session) return
      setError('Microphone unavailable — check browser permissions.')
      setMicState('idle')
      return
    }
    if (sessionRef.current !== session) {
      // The user tapped out (or the component unmounted) while the permission
      // prompt was up. The grant still arrived — release it rather than open
      // a mic nobody asked for and nothing is left to close.
      stream.getTracks().forEach((t) => t.stop())
      return
    }
    const recorder = new MediaRecorder(stream)
    const chunks: Blob[] = []
    // Recording starts below, in this same tick: replies audible since then
    // are the ones the clip could be an echo of.
    const startedAt = Date.now()
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data)
    }
    recorder.onstop = async () => {
      const interactionId = beginUtterance?.()
      // Release the mic as soon as the clip is captured; transcription is
      // backend work.
      stream.getTracks().forEach((t) => t.stop())
      recorderRef.current = null
      streamRef.current = null
      setMicState('transcribing')
      const spoken = spokenSince(startedAt)
      const clip = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' })
      const text = await transcribe(clip, clipName(clip.type), interactionId)
      if (sessionRef.current !== session) return
      setMicState('idle')
      if (text === null) {
        setError('Voice input is unavailable.')
        void checkStatus()
      } else if (tooLong(text)) {
        setError(TOO_LONG)
      } else if (text.trim() && !isEcho(text, spoken)) {
        const heard = bargeIn ? takeHeard() : null
        void (heard
          ? onTranscript(text.trim(), interactionId, heard)
          : onTranscript(text.trim(), interactionId))
      } else {
        // Nothing said — or only the agent's own reply, heard back.
        if (text.trim()) droppedEcho(text)
        setError("Didn't catch that — try again.")
      }
    }
    recorderRef.current = recorder
    streamRef.current = stream
    recorder.start()
    setMicState('recording')
  }

  function toggle() {
    // Mobile browsers only allow audio primed inside a user gesture; a mic
    // tap is the last gesture before the agent's spoken reply.
    unlockAudio()
    if (micState === 'idle') void startConversation()
    else if (micState === 'recording') recorderRef.current?.stop()
    else if (micState !== 'transcribing') stopConversation()
  }

  if (micState === 'idle' && status && !status.listen.ok) {
    // Greyed like the unsupported mic, but a tap checks again and starts the
    // conversation if voice is back (or says why not).
    const reason = status.listen.reason ?? UNAVAILABLE
    return (
      <>
        <button
          type="button"
          className="mic-button mic-unavailable"
          aria-label="Voice input unavailable"
          aria-disabled="true"
          title={reason}
          onClick={() => {
            if (disabled) {
              setError(reason)
              return
            }
            unlockAudio()
            void startConversation()
          }}
        >
          <MicIcon />
        </button>
        {error && (
          <p className="mic-error" role="alert">
            {error}
          </p>
        )}
      </>
    )
  }

  // Listening works but replies won't be spoken: a line on the title, nothing
  // else (a reply that fails still plays the failure cue).
  const speakNote =
    status?.listen.ok && !status.speak.ok ? (status.speak.reason ?? SPEAK_UNAVAILABLE) : null

  return (
    <>
      <button
        type="button"
        className={`mic-button mic-${micState}`}
        aria-label={LABELS[micState]}
        title={speakNote ? `${LABELS[micState]}\n${speakNote}` : LABELS[micState]}
        onClick={toggle}
        disabled={micState === 'transcribing' || (disabled && micState === 'idle')}
      >
        {ICONS[micState]}
      </button>
      {error && (
        <p className="mic-error" role="alert">
          {error}
        </p>
      )}
    </>
  )
}
