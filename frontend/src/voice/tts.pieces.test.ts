import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Canonical tests for long replies spoken in pieces (agent-standard#58). They
// run inside a consumer's vitest setup next to its vendored copy of tts.ts —
// this repo has no JS tooling of its own — and assume jsdom, like the apps'
// own tts tests. jsdom plays no audio, so the shared <audio> element is faked
// and the speak requests are answered by hand. tts.ts keeps module-level
// state, so every test re-imports a fresh copy.

class FakeURL extends URL {
  static createObjectURL = vi.fn()
  static revokeObjectURL = vi.fn()
}

const play = vi.fn()
let audioInstances: FakeAudio[]

class FakeAudio {
  src = ''
  currentTime = 0
  duration = NaN
  onended: (() => void) | null = null
  onerror: (() => void) | null = null
  onplaying: (() => void) | null = null
  play = play
  pause = vi.fn()
  constructor() {
    audioInstances.push(this)
  }
}

/** The shared element every clip plays through. */
const el = () => audioInstances[0]

async function loadTts() {
  vi.resetModules()
  return import('./tts')
}

/** One speak request, answered by the test. */
interface Call {
  text: string
  signal: AbortSignal
  headers: Record<string, string>
  answer: (res?: Response) => void
}
let calls: Call[]

const clipResponse = () => new Response(new Blob([new Uint8Array([1])]), { status: 200 })

/** Speak requests wait for the test to answer them. */
function answerByHand() {
  vi.stubGlobal(
    'fetch',
    vi.fn(
      (_url: string, init: RequestInit) =>
        new Promise<Response>((resolve) => {
          calls.push({
            text: JSON.parse(String(init.body)).text,
            signal: init.signal!,
            headers: init.headers as Record<string, string>,
            answer: (res = clipResponse()) => resolve(res),
          })
        }),
    ),
  )
}

/** Speak requests answer at once with a clip; recorded in `calls` too. */
function answerAtOnce() {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (_url: string, init: RequestInit) => {
      calls.push({
        text: JSON.parse(String(init.body)).text,
        signal: init.signal!,
        headers: init.headers as Record<string, string>,
        answer: () => {},
      })
      return clipResponse()
    }),
  )
}

/** A reply of `n` 100-character sentences, one space apart: 101n − 1 chars.
 * Each sentence starts with its number, so pieces are easy to tell apart. */
function reply(n: number): string {
  return Array.from({ length: n }, (_, i) => `${i}`.padEnd(99, 'a') + '.').join(' ')
}

/** Let pending promise chains run (real timers). */
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

beforeEach(() => {
  audioInstances = []
  calls = []
  let urls = 0
  FakeURL.createObjectURL.mockReset().mockImplementation(() => `blob:${++urls}`)
  FakeURL.revokeObjectURL.mockReset()
  play.mockReset().mockResolvedValue(undefined)
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('splitForSpeech', () => {
  it('leaves a reply at or under the limit whole, exactly as given', async () => {
    const { splitForSpeech, SPEAK_MAX_CHARS } = await loadTts()
    expect(SPEAK_MAX_CHARS).toBe(2000)
    const atLimit = '  ' + 'x'.repeat(1996) + '  '
    expect(splitForSpeech(atLimit)).toEqual([{ text: atLimit, start: 0 }])
    expect(splitForSpeech('Check!')).toEqual([{ text: 'Check!', start: 0 }])
    expect(splitForSpeech('')).toEqual([{ text: '', start: 0 }])
  })

  it('packs whole sentences into pieces of at most the limit', async () => {
    const { splitForSpeech } = await loadTts()
    const text = reply(50) // 5,049 characters
    const pieces = splitForSpeech(text)
    // 19 sentences end at 1,918; a 20th would end at 2,019.
    expect(pieces.map((p) => p.text.length)).toEqual([1918, 1918, 1211])
    for (const p of pieces) {
      expect(p.text.length).toBeLessThanOrEqual(2000)
      expect(p.text).toMatch(/^\d+a+\.( \d+a+\.)*$/)
      expect(text.slice(p.start, p.start + p.text.length)).toBe(p.text)
    }
  })

  it('covers every word: only whitespace lies between and after the pieces', async () => {
    const { splitForSpeech } = await loadTts()
    const text = reply(30) + '\n\n' + 'word '.repeat(500) + 'x'.repeat(2500)
    const pieces = splitForSpeech(text)
    let at = 0
    for (const p of pieces) {
      expect(text.slice(at, p.start)).toMatch(/^\s*$/)
      expect(text.slice(p.start, p.start + p.text.length)).toBe(p.text)
      expect(p.text.length).toBeLessThanOrEqual(2000)
      expect(p.text.trim()).toBe(p.text)
      at = p.start + p.text.length
    }
    expect(text.slice(at)).toMatch(/^\s*$/)
    // Every character but whitespace, in order (the 2,500-x word is cut hard).
    expect(pieces.map((p) => p.text).join('').replace(/\s/g, '')).toBe(text.replace(/\s/g, ''))
  })

  it('cuts after closing quotes and brackets, and at line breaks', async () => {
    const { splitForSpeech } = await loadTts()
    const quoted = 'a'.repeat(20) + ' He said "stop." ' + 'b'.repeat(30)
    expect(splitForSpeech(quoted, 40).map((p) => p.text)).toEqual([
      'a'.repeat(20) + ' He said "stop."',
      'b'.repeat(30),
    ])
    const list = '- first item\n- second item\n- third item'
    expect(splitForSpeech(list, 30).map((p) => p.text)).toEqual([
      '- first item\n- second item',
      '- third item',
    ])
  })

  it('takes a sentence that ends exactly at the limit', async () => {
    const { splitForSpeech } = await loadTts()
    const text = 'a'.repeat(9) + '. ' + 'b'.repeat(9) + '.'
    expect(splitForSpeech(text, 10).map((p) => p.text)).toEqual([
      'a'.repeat(9) + '.',
      'b'.repeat(9) + '.',
    ])
  })

  it('falls back to a word boundary for a sentence longer than the limit', async () => {
    const { splitForSpeech } = await loadTts()
    const text = 'word '.repeat(600).trim() + '.' // one 3,000-character sentence
    const pieces = splitForSpeech(text)
    expect(pieces).toHaveLength(2)
    expect(pieces[0].text).toBe('word '.repeat(400).trim()) // 1,999: no word is split
    expect(pieces[1].text).toBe('word '.repeat(200).trim() + '.')
  })

  it('cuts hard at the limit when there is no boundary, never inside a surrogate pair', async () => {
    const { splitForSpeech } = await loadTts()
    expect(splitForSpeech('x'.repeat(4500)).map((p) => p.text.length)).toEqual([2000, 2000, 500])
    const emoji = '😀' // two UTF-16 code units
    const text = 'x'.repeat(1999) + emoji + 'y'.repeat(100)
    const pieces = splitForSpeech(text)
    expect(pieces.map((p) => p.text)).toEqual(['x'.repeat(1999), emoji + 'y'.repeat(100)])
  })

  it('has no pieces for a reply of only whitespace over the limit', async () => {
    const { splitForSpeech } = await loadTts()
    expect(splitForSpeech(' '.repeat(2500))).toEqual([])
  })
})

describe('playText with a long reply', () => {
  it('sends a reply at the limit as one request, exactly as before', async () => {
    const tts = await loadTts()
    answerAtOnce()
    const text = reply(19) + ' ' + 'z'.repeat(81) // 2,000 characters
    expect(text).toHaveLength(2000)
    const done = tts.playText(text)
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    await settle()
    expect(calls.map((c) => c.text)).toEqual([text])
    el().onended?.()
    await expect(done).resolves.toBe('ended')
  })

  it('speaks every piece in order, back to back, as one reply', async () => {
    const tts = await loadTts()
    answerByHand()
    const text = reply(50)
    const pieces = tts.splitForSpeech(text)
    let finished = false
    const done = tts.playText(text).then((outcome) => {
      finished = true
      return outcome
    })
    let idle = false
    void tts.audioIdle().then(() => (idle = true))

    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    expect(el().src).toBe('blob:1')
    // The next piece is fetched while this one plays — one ahead, no more.
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    calls[1].answer()
    await settle()
    expect(calls).toHaveLength(2)

    el().onended?.()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    expect(el().src).toBe('blob:2')
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:1')
    await vi.waitFor(() => expect(calls).toHaveLength(3))

    // The second piece ends before the third has arrived: the reply waits.
    el().onended?.()
    await settle()
    expect(finished).toBe(false)
    expect(idle).toBe(false)
    calls[2].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(3))
    expect(finished).toBe(false)
    el().onended?.()

    await expect(done).resolves.toBe('ended')
    await vi.waitFor(() => expect(idle).toBe(true))
    expect(calls.map((c) => c.text)).toEqual(pieces.map((p) => p.text))
    expect(audioInstances).toHaveLength(1)
  })

  it('stops the whole reply: the piece playing and the one being fetched, and never asks for the rest', async () => {
    const tts = await loadTts()
    answerByHand()
    const text = reply(50)
    const done = tts.playText(text)
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(calls).toHaveLength(2))

    el().duration = 10
    el().currentTime = 4
    tts.stopPlayback()
    await expect(done).resolves.toBe('interrupted')
    expect(el().pause).toHaveBeenCalled()
    expect(calls[1].signal.aborted).toBe(true)
    // The report is the live piece's, not the fetching piece's "nothing heard".
    const pieces = tts.splitForSpeech(text)
    expect(tts.takeHeard()).toEqual({
      playedMs: 4000,
      totalMs: null,
      heardChars: Math.round((pieces[0].text.length * 4) / 10),
      totalChars: text.length,
    })

    // A late answer to the cancelled fetch plays nothing.
    calls[1].answer()
    await settle()
    expect(play).toHaveBeenCalledTimes(1)
    expect(calls).toHaveLength(2)
    await expect(tts.audioIdle()).resolves.toBeUndefined()
  })

  it('releases a piece already fetched but not yet played when the reply stops', async () => {
    const tts = await loadTts()
    answerAtOnce()
    const done = tts.playText(reply(50))
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    await settle()
    tts.stopPlayback()
    await expect(done).resolves.toBe('interrupted')
    await vi.waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:2'))
    expect(play).toHaveBeenCalledTimes(1)
    expect(calls).toHaveLength(2)
  })

  it('stops between pieces, reporting the pieces before as heard', async () => {
    const tts = await loadTts()
    answerByHand()
    const text = reply(50)
    const pieces = tts.splitForSpeech(text)
    const done = tts.playText(text)
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    el().duration = 10
    el().currentTime = 10
    el().onended?.()
    await settle()

    tts.stopPlayback()
    await expect(done).resolves.toBe('interrupted')
    expect(calls[1].signal.aborted).toBe(true)
    expect(tts.takeHeard()).toEqual({
      playedMs: 10_000,
      totalMs: null,
      heardChars: pieces[1].start,
      totalChars: text.length,
    })
    expect(calls).toHaveLength(2)
  })

  it('reports nothing heard for a long reply stopped before its first piece arrived', async () => {
    const tts = await loadTts()
    answerByHand()
    const text = reply(50)
    const done = tts.playText(text)
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    tts.stopPlayback()
    await expect(done).resolves.toBe('interrupted')
    expect(tts.takeHeard()).toEqual({
      playedMs: 0,
      totalMs: null,
      heardChars: 0,
      totalChars: text.length,
    })
    expect(calls).toHaveLength(1)
  })

  it('reports what was heard across pieces: played time summed, characters offset', async () => {
    const tts = await loadTts()
    answerAtOnce()
    const text = reply(50)
    const pieces = tts.splitForSpeech(text)
    const done = tts.playText(text)
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    el().duration = 10
    el().currentTime = 10
    el().onended?.()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    el().duration = 8
    el().currentTime = 2
    tts.stopPlayback()
    await expect(done).resolves.toBe('interrupted')
    expect(tts.takeHeard()).toEqual({
      playedMs: 12_000,
      // The third piece never played, so the whole reply's length is unknown.
      totalMs: null,
      heardChars: pieces[1].start + Math.round(pieces[1].text.length / 4),
      totalChars: text.length,
    })
  })

  it('knows the whole length when the cut comes in the last piece', async () => {
    const tts = await loadTts()
    answerAtOnce()
    const text = reply(30) // two pieces
    const pieces = tts.splitForSpeech(text)
    expect(pieces).toHaveLength(2)
    const done = tts.playText(text)
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    el().duration = 10
    el().currentTime = 10
    el().onended?.()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    el().duration = 6
    el().currentTime = 3
    tts.stopPlayback()
    await expect(done).resolves.toBe('interrupted')
    expect(tts.takeHeard()).toEqual({
      playedMs: 13_000,
      totalMs: 16_000,
      heardChars: pieces[1].start + Math.round(pieces[1].text.length / 2),
      totalChars: text.length,
    })
  })

  it('says nothing heard for a long reply that played to the end', async () => {
    const tts = await loadTts()
    answerAtOnce()
    const done = tts.playText(reply(30))
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    el().onended?.()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    el().onended?.()
    await expect(done).resolves.toBe('ended')
    expect(tts.takeHeard()).toBeNull()
  })

  it('ends the reply at a piece that fails, with one failure cue', async () => {
    vi.resetModules()
    const tts = await import('./tts')
    tts.unlockAudio()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    await settle()
    play.mockClear()
    let n = 0
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => (++n === 2 ? new Response(null, { status: 422 }) : clipResponse())),
    )
    const done = tts.playText(reply(50))
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledTimes(2))
    el().onended?.()
    // The failed piece ends the reply; the cue plays once, and the reply
    // settles when the cue has ended.
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    expect(el().src).toMatch(/^data:audio\/wav;base64,/)
    let idle = false
    void tts.audioIdle().then(() => (idle = true))
    await settle()
    expect(idle).toBe(false)
    el().onended?.()
    await expect(done).resolves.toBe('no_audio')
    await vi.waitFor(() => expect(idle).toBe(true))
    expect(fetch).toHaveBeenCalledTimes(2)
    expect(play).toHaveBeenCalledTimes(2)
  })

  it('ends the reply at a piece that fails to play, asking for no more', async () => {
    const tts = await loadTts()
    answerAtOnce()
    const done = tts.playText(reply(50))
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    el().onended?.()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    await vi.waitFor(() => expect(calls).toHaveLength(3))
    el().onerror?.()
    await expect(done).resolves.toBe('error')
    await vi.waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:3'))
    expect(play).toHaveBeenCalledTimes(2)
  })

  it('gives each piece its own deadline', async () => {
    vi.useFakeTimers()
    const tts = await loadTts()
    answerByHand()
    const done = tts.playText(reply(30))
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    el().onended?.()
    await vi.advanceTimersByTimeAsync(90_000)
    await expect(done).resolves.toBe('timeout')
    expect(calls[1].signal.aborted).toBe(true)
  })

  it('tells the observer once — first clip ready, first audio — and names every request', async () => {
    const tts = await loadTts()
    answerAtOnce()
    const onReady = vi.fn()
    const onStart = vi.fn()
    const done = tts.playText(reply(30), { id: 'a1b2c3d4e5f6', onReady, onStart })
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    expect(onReady).toHaveBeenCalledTimes(1)
    el().onplaying?.()
    expect(onStart).toHaveBeenCalledTimes(1)
    el().onended?.()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    el().onplaying?.()
    el().onended?.()
    await expect(done).resolves.toBe('ended')
    expect(onReady).toHaveBeenCalledTimes(1)
    expect(onStart).toHaveBeenCalledTimes(1)
    expect(calls).toHaveLength(2)
    for (const c of calls) expect(c.headers).toMatchObject({ 'X-Interaction-Id': 'a1b2c3d4e5f6' })
  })

  it('gives way to a newer reply that starts while it waits between pieces', async () => {
    const tts = await loadTts()
    answerByHand()
    const first = tts.playText(reply(30))
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    el().onended?.()
    await settle()

    const second = tts.playText('A newer reply.')
    await vi.waitFor(() => expect(calls).toHaveLength(3))
    calls[2].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    expect(el().src).toBe('blob:2')

    // The older reply's piece lands late and must not talk over the newer one.
    calls[1].answer()
    await expect(first).resolves.toBe('interrupted')
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:3')
    expect(el().src).toBe('blob:2')
    expect(play).toHaveBeenCalledTimes(2)
    el().onended?.()
    await expect(second).resolves.toBe('ended')
  })

  it('is cut off whole by a newer reply, its next piece cancelled', async () => {
    const tts = await loadTts()
    answerByHand()
    const first = tts.playText(reply(50))
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(calls).toHaveLength(2))

    const second = tts.playText('A newer reply.')
    await vi.waitFor(() => expect(calls).toHaveLength(3))
    calls[2].answer()
    await expect(first).resolves.toBe('interrupted')
    expect(calls[1].signal.aborted).toBe(true)
    // Replaced, not stopped: nobody cut it, so there is no report.
    expect(tts.takeHeard()).toBeNull()
    el().onended?.()
    await expect(second).resolves.toBe('ended')
    expect(calls).toHaveLength(3)
  })

  it('has nothing to say for a reply of only whitespace over the limit', async () => {
    const tts = await loadTts()
    answerAtOnce()
    await expect(tts.playText(' '.repeat(2500))).resolves.toBe('no_audio')
    expect(calls).toHaveLength(0)
  })
})
