import { useCallback, useEffect, useRef, useState } from 'react';
import { Animated, AppState } from 'react-native';
import { AudioManager, AudioRecorder } from 'react-native-audio-api';
import type { CheckerEvent, EngineEvent, PositionEvent, TilawaSession } from '@tilawa/core';
import { loadChecker } from './tilawa';

const RATE = 16000;

export type Phase = 'idle' | 'loading' | 'listening' | 'stopping' | 'stopped';
/** Where the tracker is: still listening for a place, sure of it, torn between a few, or lost. */
export type Place = PositionEvent['state'] | null;

/** Mistakes shown to the reader (the demo's lib/explain.ts); the engine has others. */
export const EXPLAIN: Record<string, { label: string; text: string }> = {
  wrong_word: { label: 'Different word', text: 'It sounded like a different word here.' },
  omitted_word: { label: 'Missed word', text: 'This word seems to have been left out.' },
  added_word: { label: 'Extra word', text: 'An extra word seems to have been added here.' },
  skipped_passage: { label: 'Skipped part', text: 'Part of the passage seems to have been skipped from here.' },
};
export const isShown = (e: CheckerEvent) => e.errorClass in EXPLAIN;

export interface Summary {
  /** Ayahs Tilawa locked on, in order, as `surah:ayah`. */
  recited: { surah: number; ayah: number }[];
  mistakes: number;
}

/**
 * Listens to the reader recite anywhere in the Quran (Tilawa's free recitation) and hands every engine event to
 * `onEvent`. One recording at a time; it stops if the app goes to the background.
 */
export function useRecitation(onEvent: (e: EngineEvent) => void) {
  const [phase, setPhase] = useState<Phase>('idle');
  const [place, setPlace] = useState<Place>(null);
  const [where, setWhere] = useState<{ surah: number; ayah: number } | null>(null);
  const [notes, setNotes] = useState<CheckerEvent[]>([]);
  // The mic's loudness, 0–1, moved without re-rendering the screen (it changes ten times a second).
  const level = useRef(new Animated.Value(0)).current;
  const setLevel = useCallback((v: number) => Animated.timing(level, { toValue: v, duration: 90, useNativeDriver: true }).start(), [level]);
  const [error, setError] = useState('');
  const [summary, setSummary] = useState<Summary | null>(null);
  const session = useRef<TilawaSession | null>(null);
  const recorder = useRef<AudioRecorder | null>(null);
  const queue = useRef<Promise<void>>(Promise.resolve());
  const recited = useRef<{ surah: number; ayah: number }[]>([]);
  const busy = useRef(false);
  const handler = useRef(onEvent);
  handler.current = onEvent;

  const release = useCallback(async () => {
    const rec = recorder.current;
    recorder.current = null;
    if (rec) {
      rec.clearOnAudioReady();
      await Promise.resolve(rec.stop()).catch(() => undefined);
    }
    await queue.current.catch(() => undefined);
    const s = session.current;
    session.current = null;
    // Ending lets the checker settle what it heard last; its final events still arrive.
    if (s) await Promise.resolve(s.end()).catch(() => undefined);
    return s;
  }, []);

  const start = useCallback(async () => {
    if (busy.current) return false;
    busy.current = true;
    setError('');
    setSummary(null);
    setPhase('loading');
    try {
      const permission = await AudioManager.requestRecordingPermissions();
      if (permission !== 'Granted') {
        setError('Tilawa needs the microphone to hear you recite. Allow it in Settings, then try again.');
        busy.current = false;
        setPhase('idle');
        return false;
      }
      const tilawa = await loadChecker();
      recited.current = [];
      setNotes([]);
      setPlace('acquiring');
      setWhere(null);
      const s = tilawa.startFreeRecitation();
      session.current = s;
      // Events keep coming until end() settles: the last ones still count.
      s.subscribe((e) => {
        if (e.type === 'position') {
          setPlace(e.state);
          const top = e.observed[0];
          if (top && e.state === 'locked') {
            const { surah, ayah } = top.word;
            const last = recited.current[recited.current.length - 1];
            if (!last || last.surah !== surah || last.ayah !== ayah) {
              if (!recited.current.some((r) => r.surah === surah && r.ayah === ayah)) recited.current.push({ surah, ayah });
              setWhere({ surah, ayah });
            }
          }
        } else if (e.type === 'checker' && isShown(e)) {
          if (e.state === 'confirmed') setNotes((n) => [...n.filter((x) => x.id !== e.id), e]);
          else if (e.state === 'resolved') setNotes((n) => n.filter((x) => x.id !== e.id));
        }
        handler.current(e);
      });
      const rec = new AudioRecorder();
      recorder.current = rec;
      queue.current = Promise.resolve();
      let shown = 0;
      rec.onAudioReady({ sampleRate: RATE, bufferLength: RATE / 10, channelCount: 1 }, ({ buffer, numFrames }) => {
        // Copy: the native buffer is reused. Feed chunks in order, one at a time.
        const samples = buffer.getChannelData(0).slice(0, numFrames);
        const rate = buffer.sampleRate;
        let sum = 0;
        for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
        const rms = Math.sqrt(sum / Math.max(1, samples.length));
        const next = Math.min(1, rms * 9);
        if (Math.abs(next - shown) > 0.04) setLevel((shown = next));
        queue.current = queue.current.then(async () => void (await s.pushAudio(samples, rate))).catch(() => undefined);
      });
      const started = await rec.start();
      if (started.status !== 'success') throw new Error(started.message ?? 'The microphone didn’t start');
      setPhase('listening');
      return true;
    } catch (e) {
      await release();
      busy.current = false;
      setPhase('idle');
      setPlace(null);
      setError(
        e instanceof Error && /download|fetch|network/i.test(e.message)
          ? 'The recitation model isn’t downloaded yet. Connect to the internet and try again.'
          : 'Couldn’t start listening. Close other apps using the microphone and try again.',
      );
      return false;
    }
  }, [release]);

  /** Stops listening and sums up the take. */
  const stop = useCallback(async () => {
    if (!session.current) return null;
    setPhase('stopping');
    const s = await release();
    const mistakes = s ? s.mistakes().filter((m) => m.state === 'confirmed' && isShown(m)).length : 0;
    s?.dispose();
    busy.current = false;
    setLevel(0);
    const sum = { recited: recited.current, mistakes };
    setSummary(sum);
    setPhase('stopped');
    return sum;
  }, [release]);

  const reset = useCallback(() => {
    setPhase('idle');
    setPlace(null);
    setWhere(null);
    setNotes([]);
    setSummary(null);
  }, []);

  // Never leave the microphone on behind the reader's back.
  useEffect(() => {
    const sub = AppState.addEventListener('change', (next) => {
      if (next !== 'active' && recorder.current) void stop();
    });
    return () => {
      sub.remove();
      void release();
    };
  }, [stop, release]);

  return { phase, place, where, notes, level, error, summary, start, stop, reset };
}
