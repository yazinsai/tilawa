import { useState } from 'react';
import { StyleSheet, View } from 'react-native';
import { router } from 'expo-router';
import { AudioManager } from 'react-native-audio-api';
import { Button, Screen, T } from '@/components/ui';
import { setSettings } from '@/lib/settings';
import { loadChecker, modelOnDisk, MODEL_MB, useChecker } from '@/lib/tilawa';
import { useTheme } from '@/lib/theme';

const PAGES = [
  {
    title: 'Recite. The mushaf follows.',
    lines: ['Start anywhere. Tilawa finds your place from the sound alone.', 'It follows you word by word, and turns the pages itself.'],
  },
  {
    title: 'Catches memorization mistakes',
    lines: ['Missed words, extra words, different words and skipped parts are noted once it is sure.', 'It does not grade tajweed.'],
  },
  {
    title: 'Runs on your phone',
    lines: [`The listening model downloads once (about ${MODEL_MB} MB) and then works offline.`, 'Your voice never leaves your phone.'],
  },
];

type Step = 'intro' | 'mic';

function finish() {
  setSettings({ onboarded: true });
  router.replace('/');
}

export default function Onboarding() {
  const t = useTheme();
  const [page, setPage] = useState(0);
  const [step, setStep] = useState<Step>('intro');
  const [micError, setMicError] = useState('');
  const checker = useChecker();
  const last = page === PAGES.length - 1;
  const onDisk = modelOnDisk();

  const download = async () => {
    try {
      await loadChecker();
      setStep('mic');
    } catch {
      // useChecker() shows the error and the button retries.
    }
  };

  const askMic = async () => {
    setMicError('');
    const permission = await AudioManager.requestRecordingPermissions();
    if (permission === 'Granted') finish();
    else setMicError('Without the microphone Tilawa can’t hear you. You can allow it later in Settings.');
  };

  if (step === 'mic') {
    return (
      <Screen style={styles.wrap}>
        <View style={styles.body}>
          <T v="title">One last thing</T>
          <T muted style={styles.line}>Tilawa listens while you recite. Allow the microphone so it can follow you.</T>
          <T muted style={styles.line}>The audio is heard on your phone and is never saved or uploaded.</T>
          {micError ? <T v="small" style={[styles.line, { color: t.heat }]}>{micError}</T> : null}
        </View>
        <View style={styles.actions}>
          <Button title="Allow microphone" onPress={() => void askMic()} />
          <Button title={micError ? 'Continue' : 'Not now'} kind="secondary" onPress={finish} />
        </View>
      </Screen>
    );
  }

  const busy = checker.status === 'downloading' || checker.status === 'loading';
  const label =
    checker.status === 'downloading' ? `Downloading… ${Math.round(checker.progress * 100)}%`
    : checker.status === 'loading' ? 'Getting ready…'
    : checker.status === 'error' ? 'Try again'
    : onDisk ? 'Continue'
    : `Download (~${MODEL_MB} MB)`;

  return (
    <Screen style={styles.wrap}>
      <View style={styles.dots}>
        {PAGES.map((_, i) => (
          <View key={i} style={[styles.dot, { backgroundColor: t.text, opacity: i === page ? 1 : 0.25 }]} />
        ))}
      </View>
      <View style={styles.body}>
        <T v="title">{PAGES[page].title}</T>
        {PAGES[page].lines.map((l) => <T key={l} muted style={styles.line}>{l}</T>)}
        {last && checker.status === 'downloading' ? (
          <View style={[styles.track, { backgroundColor: t.card }]}>
            <View style={[styles.fill, { backgroundColor: t.accent, width: `${Math.round(checker.progress * 100)}%` }]} />
          </View>
        ) : null}
        {last && checker.status === 'error' ? <T v="small" style={[styles.line, { color: t.heat }]}>{checker.message}</T> : null}
      </View>
      <View style={styles.actions}>
        {last ? (
          <>
            <Button title={label} disabled={busy} onPress={() => (onDisk && checker.status === 'idle' ? setStep('mic') : void download())} />
            <Button title="Not now" kind="secondary" disabled={busy} onPress={finish} />
          </>
        ) : (
          <>
            <Button title="Next" onPress={() => setPage(page + 1)} />
            <Button title="Skip" kind="secondary" onPress={() => setPage(PAGES.length - 1)} />
          </>
        )}
      </View>
    </Screen>
  );
}

const styles = StyleSheet.create({
  wrap: { paddingHorizontal: 22 },
  dots: { flexDirection: 'row', gap: 6, paddingTop: 18 },
  dot: { width: 8, height: 8, borderRadius: 4 },
  body: { flex: 1, justifyContent: 'center', gap: 4 },
  line: { marginTop: 12 },
  track: { height: 6, borderRadius: 3, marginTop: 24, overflow: 'hidden' },
  fill: { height: 6, borderRadius: 3 },
  actions: { gap: 12, paddingBottom: 16 },
});
