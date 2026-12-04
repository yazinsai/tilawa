import { Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { router } from 'expo-router';
import { Ionicons } from '@expo/vector-icons';
import { Button, Header, Row, Screen, T } from '@/components/ui';
import { setSettings, useSettings, type Settings } from '@/lib/settings';
import { loadChecker, modelOnDisk, MODEL_MB, useChecker } from '@/lib/tilawa';
import { useTheme } from '@/lib/theme';

function Segmented<V extends string>({ value, options, onChange }: { value: V; options: { value: V; label: string }[]; onChange: (v: V) => void }) {
  const t = useTheme();
  return (
    <View style={[styles.tabs, { backgroundColor: t.card }]}>
      {options.map((o) => (
        <Pressable
          key={o.value}
          accessibilityRole="button"
          accessibilityState={{ selected: value === o.value }}
          onPress={() => onChange(o.value)}
          style={[styles.tab, value === o.value && { backgroundColor: t.button }]}
        >
          <T v="label" style={{ color: value === o.value ? t.onButton : t.text }}>{o.label}</T>
        </Pressable>
      ))}
    </View>
  );
}

function Chevron() {
  const t = useTheme();
  return <Ionicons name="chevron-forward" size={18} color={t.muted} />;
}

export default function SettingsScreen() {
  const s = useSettings();
  const checker = useChecker();
  const onDisk = modelOnDisk();

  const model =
    checker.status === 'downloading' ? `Downloading… ${Math.round(checker.progress * 100)}%`
    : checker.status === 'loading' ? 'Loading…'
    : checker.status === 'ready' ? 'Ready'
    : checker.status === 'error' ? checker.message
    : onDisk ? 'Downloaded. Works offline.'
    : `Not downloaded yet (about ${MODEL_MB} MB).`;

  return (
    <Screen>
      <Header title="Settings" />
      <ScrollView contentContainerStyle={styles.pad}>
        <T v="heading" style={styles.section}>Appearance</T>
        <Segmented<Settings['theme']>
          value={s.theme}
          onChange={(theme) => setSettings({ theme })}
          options={[{ value: 'system', label: 'System' }, { value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }]}
        />

        <T v="heading" style={styles.section}>Surah names</T>
        <Segmented<Settings['names']>
          value={s.names}
          onChange={(names) => setSettings({ names })}
          options={[{ value: 'en', label: 'English' }, { value: 'ar', label: 'العربية' }]}
        />

        <T v="heading" style={styles.section}>Recitation model</T>
        <T muted>{model}</T>
        {!onDisk && checker.status !== 'ready' ? (
          <Button
            style={{ marginTop: 14 }}
            title={checker.status === 'error' ? 'Try again' : `Download (~${MODEL_MB} MB)`}
            disabled={checker.status === 'downloading' || checker.status === 'loading'}
            onPress={() => void loadChecker().catch(() => undefined)}
          />
        ) : null}

        <View style={styles.section}>
          <Row title="About" detail="How Tilawa works" end={<Chevron />} onPress={() => router.push('/about')} />
          <Row title="Credits" detail="Licences and sources" end={<Chevron />} onPress={() => router.push('/credits')} />
          <Row
            title="Show the introduction again"
            end={<Chevron />}
            onPress={() => {
              setSettings({ onboarded: false });
              router.push('/onboarding');
            }}
          />
        </View>
      </ScrollView>
    </Screen>
  );
}

const styles = StyleSheet.create({
  pad: { paddingHorizontal: 22, paddingBottom: 40 },
  section: { marginTop: 26, marginBottom: 10 },
  tabs: { flexDirection: 'row', borderRadius: 999, padding: 4 },
  tab: { flex: 1, height: 40, borderRadius: 999, alignItems: 'center', justifyContent: 'center' },
});
