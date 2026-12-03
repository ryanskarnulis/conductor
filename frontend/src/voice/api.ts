// Conductor-owned adapter for the vendored voice modules (which import
// './api'). Not vendored itself: this is the app-side seam the standard
// allows — restyling and wiring live outside the verbatim copies.
//
// Relative URL on purpose, matching the vendored tts.ts: nginx proxies /api
// in the docker deployment, the Vite dev server proxies it to the backend.

/**
 * Client deadline for one /api/voice/transcribe request, in milliseconds.
 *
 * A request the backend or proxy accepts but never settles is the one failure
 * the catch below cannot see — nothing rejects, so the promise stays pending
 * forever and the mic never leaves 'transcribing', the state that disables the
 * button the user would tap to retry or exit. So the fetch carries its own
 * deadline.
 *
 * The value sits between the two timeouts that bracket it: comfortably ABOVE
 * the backend's own speech timeout (60s read + 10s connect), so a slow but
 * living upstream always wins the race and reports its own 502 rather than
 * being cut off by the client, and far BELOW the ~330s nginx ceiling, so the
 * give-up is always this deadline rather than a socket dying under us. Same
 * value and same shape as the vendored tts.ts SPEAK_DEADLINE_MS — one voice
 * deadline, not two.
 */
const TRANSCRIBE_DEADLINE_MS = 90_000

/** What `transcribe` resolves for a recording over the voice route's size cap
 * (a 413): voice works, that clip was just too long. The vendored MicButton
 * says so and keeps a hands-free conversation listening (speech#17). */
export interface TooLong {
  tooLong: true
}

/** Post the clip and read the transcript out of the response; too-long for a
 * clip over the size cap (413); null when voice is unavailable (503/502) or
 * the body isn't the shape we expect. */
async function requestTranscript(
  audio: Blob,
  filename: string,
  signal: AbortSignal,
  interactionId: string | undefined,
): Promise<string | TooLong | null> {
  const form = new FormData()
  // The filename extension tells the speech backend the container format
  // (webm from MediaRecorder push-to-talk, wav from the hands-free VAD).
  form.append('audio', audio, filename)
  const res = await fetch('/api/voice/transcribe', {
    method: 'POST',
    body: form,
    signal,
    ...(interactionId ? { headers: { 'X-Interaction-Id': interactionId } } : {}),
  })
  if (res.status === 413) return { tooLong: true }
  if (!res.ok) return null
  const data = (await res.json()) as { text?: unknown }
  return typeof data.text === 'string' ? data.text : null
}

/**
 * Send recorded audio to the backend for transcription. Returns the
 * recognized text; `{ tooLong: true }` when the clip is over the backend's
 * size cap (413), so the mic says so instead of calling voice unavailable; or
 * null when voice is unavailable (no speech service → 503, speech backend
 * down → 502) or the deadline expired. The caller feeds
 * the text into the same agent pipeline as typed input — voice never gets its
 * own path.
 *
 * Never rejects: an offline backend, DNS/proxy loss, a malformed response
 * body, or a request that never answers at all is an availability failure, not
 * a programmer error, and the vendored MicButton relies on the null to leave
 * 'working'/'transcribing'. A rejection escaping here strands the mic in a
 * state the user can't tap out of.
 *
 * `interactionId` is whatever the vendored MicButton's optional
 * `beginUtterance` hook returned (chess's latency tracing); it rides along as
 * `X-Interaction-Id`. Conductor passes no hook today, so no header is sent.
 */
export async function transcribe(
  audio: Blob,
  filename = 'clip.webm',
  interactionId?: string,
): Promise<string | TooLong | null> {
  // Expiry has to convert into the same "unavailable" null every other failure
  // produces. Aborting alone would not be enough: a fetch that ignores the
  // signal — the wedge shape this guards against — leaves the request pending
  // regardless, so the race against the timer is what guarantees settlement
  // and the abort is what makes a real browser actually cancel the request.
  const controller = new AbortController()
  let expire = () => {}
  const expired = new Promise<null>((resolve) => {
    expire = () => resolve(null)
  })
  const deadline = setTimeout(() => {
    controller.abort()
    expire()
  }, TRANSCRIBE_DEADLINE_MS)

  try {
    return await Promise.race([
      requestTranscript(audio, filename, controller.signal, interactionId),
      expired,
    ])
  } catch {
    return null
  } finally {
    // Every exit — transcribed, unavailable, failed, expired — drops the timer.
    clearTimeout(deadline)
  }
}

/** One half of voice in `GET /api/voice/status`: `reason` says why not, in
 * words the mic shows as they are. */
export interface VoicePart {
  ok: boolean
  reason: string | null
}

/** Whether voice can listen (STT) and speak (TTS) right now (speech#14). */
export interface VoiceStatus {
  listen: VoicePart
  speak: VoicePart
}

/** Client deadline for one /api/voice/status request, in milliseconds: the
 * backend's health checks give up after 1.5 s, and the mic tap waits on this. */
const VOICE_STATUS_DEADLINE_MS = 3_000

function voicePart(value: unknown): VoicePart | null {
  const part = value as { ok?: unknown; reason?: unknown } | null
  if (typeof part?.ok !== 'boolean') return null
  return { ok: part.ok, reason: typeof part.reason === 'string' ? part.reason : null }
}

/**
 * Ask the backend whether voice can listen and speak. Never rejects: null when
 * it can't tell (a transport failure, a non-200, a body of the wrong shape, the
 * deadline), and the vendored MicButton treats null as "keep the mic as it
 * was", never as voice down.
 */
export async function voiceStatus(): Promise<VoiceStatus | null> {
  const controller = new AbortController()
  let expire = () => {}
  const expired = new Promise<null>((resolve) => {
    expire = () => resolve(null)
  })
  const deadline = setTimeout(() => {
    controller.abort()
    expire()
  }, VOICE_STATUS_DEADLINE_MS)
  try {
    return await Promise.race([requestVoiceStatus(controller.signal), expired])
  } catch {
    return null
  } finally {
    clearTimeout(deadline)
  }
}

async function requestVoiceStatus(signal: AbortSignal): Promise<VoiceStatus | null> {
  const res = await fetch('/api/voice/status', { signal })
  if (!res.ok) return null
  const data = (await res.json()) as { listen?: unknown; speak?: unknown } | null
  const listen = voicePart(data?.listen)
  const speak = voicePart(data?.speak)
  return listen && speak ? { listen, speak } : null
}
