import { useSyncExternalStore } from 'react';
import { Directory, File, Paths } from 'expo-file-system';
import type { Tilawa } from '@tilawa/core';
import { createTilawa, type NativeModelStorage } from '@tilawa/core/react-native';

/**
 * Tilawa on the phone. Its model and Quran reference (about 33 MB) download once into the app documents and load
 * from there afterwards, with no network. One shared copy for the whole app.
 */

/** Lite model + reference v3, for the download size shown before it starts. */
export const MODEL_MB = 33;

const dir = new Directory(Paths.document, 'tilawa');
// No '%' in names: File.uri percent-encodes again, so '%40' would become '%2540' when ONNX opens the path.
const nameOf = (key: string) => encodeURIComponent(key).replace(/%/g, '!');
const keyOf = (name: string) => decodeURIComponent(name.replace(/!/g, '%'));
const fileFor = (key: string) => new File(dir, nameOf(key));
const storage: NativeModelStorage = {
  async get(key) {
    const f = fileFor(key);
    return f.exists ? f.bytes() : null;
  },
  async put(key, bytes) {
    if (!dir.exists) dir.create({ intermediates: true });
    const f = fileFor(key);
    if (f.exists) f.delete();
    f.create();
    f.write(bytes);
  },
  async delete(key) {
    const f = fileFor(key);
    if (f.exists) f.delete();
  },
  async keys() {
    return dir.exists ? dir.list().map((e) => keyOf(e.name)) : [];
  },
  async size(key) {
    const f = fileFor(key);
    return f.exists ? f.size : null;
  },
};
const pathOf = (key: string) => decodeURIComponent(fileFor(key).uri.replace(/^file:\/\//, ''));

/** True when the model and reference are already saved, so loading needs no network. */
export function modelOnDisk(): boolean {
  try {
    if (!dir.exists) return false;
    const files = dir.list().filter((e): e is File => e instanceof File && (e.size ?? 0) > 0);
    const names = files.map((f) => keyOf(f.name));
    return names.some((n) => n.endsWith('.onnx')) && names.some((n) => n.includes('ref-'));
  } catch {
    return false;
  }
}

export type CheckerState =
  /** Not loaded yet this session; modelOnDisk() says whether it still needs downloading. */
  | { status: 'idle' }
  | { status: 'downloading'; progress: number }
  | { status: 'loading' }
  | { status: 'ready' }
  | { status: 'error'; message: string };

let state: CheckerState = { status: 'idle' };
const listeners = new Set<() => void>();
function set(next: CheckerState) {
  state = next;
  for (const l of listeners) l();
}

let loading: Promise<Tilawa> | null = null;

/**
 * Downloads (first time only) and loads the checker. Every caller shares one load, so taps during the download
 * never start a second model. A failed load can be retried.
 */
export function loadChecker(): Promise<Tilawa> {
  if (loading) return loading;
  const cached = modelOnDisk();
  set(cached ? { status: 'loading' } : { status: 'downloading', progress: 0 });
  // Model and reference download separately; weigh them by size for one progress bar.
  const done: Record<string, { loaded: number; total: number }> = {};
  loading = createTilawa({
    tier: 'lite',
    storage,
    pathOf,
    onProgress: (p) => {
      if (p.fromCache || p.stage === 'warmup') {
        if (state.status === 'downloading' && p.stage === 'warmup') set({ status: 'loading' });
        return;
      }
      done[p.stage] = { loaded: p.loaded, total: p.total };
      const parts = Object.values(done);
      const total = Math.max(MODEL_MB * 1e6, parts.reduce((n, d) => n + d.total, 0));
      set({ status: 'downloading', progress: Math.min(1, parts.reduce((n, d) => n + d.loaded, 0) / total) });
    },
  }).then(
    (tilawa) => {
      set({ status: 'ready' });
      return tilawa;
    },
    (err: unknown) => {
      loading = null;
      set({
        status: 'error',
        message: cached
          ? 'Couldn’t start the recitation checker. Please try again.'
          : 'The download didn’t finish. Check your connection and try again.',
      });
      throw err;
    },
  );
  return loading;
}

/** The checker's state, for progress bars and buttons. */
export function useChecker(): CheckerState {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => state,
  );
}
