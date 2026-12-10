import { useSyncExternalStore } from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';

/** The reader's choices, kept on the phone. */
export interface Settings {
  /** Light, dark, or as the phone is set. */
  theme: 'system' | 'light' | 'dark';
  /** Surah names in Arabic or in English transliteration. */
  names: 'en' | 'ar';
  /** Onboarding done (the model is downloaded or skipped). */
  onboarded: boolean;
  /** The spread last open, by its right-hand page. */
  page: number;
}

const KEY = 'tilawa.settings.v1';
const DEFAULTS: Settings = { theme: 'system', names: 'en', onboarded: false, page: 1 };

let current: Settings = DEFAULTS;
let loaded = false;
const listeners = new Set<() => void>();
const emit = () => listeners.forEach((l) => l());

/** Reads the saved settings once, at start. */
export async function loadSettings(): Promise<Settings> {
  if (loaded) return current;
  try {
    const raw = await AsyncStorage.getItem(KEY);
    if (raw) current = { ...DEFAULTS, ...(JSON.parse(raw) as Partial<Settings>) };
  } catch {
    // Unreadable settings: start from the defaults.
  }
  loaded = true;
  emit();
  return current;
}

export function setSettings(patch: Partial<Settings>) {
  current = { ...current, ...patch };
  emit();
  void AsyncStorage.setItem(KEY, JSON.stringify(current)).catch(() => undefined);
}

export const getSettings = () => current;

export function useSettings(): Settings {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
  );
}
