import { Linking, ScrollView, StyleSheet, View } from 'react-native';
import { Header, Screen, T } from '@/components/ui';
import { fonts, useTheme } from '@/lib/theme';

const STEPS = [
  ['Listen', 'Your phone hears your voice and turns it into sound features.'],
  ['Hear', 'A small speech model, trained on Quran recitation, says what it heard every 40 milliseconds.'],
  ['Find', 'The tracker matches that against all 6,236 ayahs to find your place, and keeps following it.'],
  ['Check', 'The checker compares what you said with what is written there. It notes a mistake only once it is sure.'],
];

function Link({ url, children }: { url: string; children: string }) {
  const t = useTheme();
  return (
    <T accessibilityRole="link" onPress={() => void Linking.openURL(url)} style={{ color: t.accent, fontFamily: fonts.semibold, textDecorationLine: 'underline' }}>
      {children}
    </T>
  );
}

export default function About() {
  const t = useTheme();
  return (
    <Screen>
      <Header title="About" />
      <ScrollView contentContainerStyle={styles.pad}>
        <T v="title">Tilawa</T>
        <T style={{ fontFamily: fonts.quran, fontSize: 24, lineHeight: 40 }} muted>تلاوة</T>
        <T style={styles.p}>
          An offline Quran recitation tracker. Recite from anywhere; the mushaf finds your place, follows you word by word and turns its own pages.
        </T>
        <T style={styles.p}>
          It is built on the open-source Tilawa engine: <Link url="https://tilawa.dev">tilawa.dev</Link> ·{' '}
          <Link url="https://github.com/yazinsai/tilawa">github.com/yazinsai/tilawa</Link>
        </T>

        <T v="heading" style={styles.h}>How it works</T>
        {STEPS.map(([title, text], i) => (
          <View key={title} style={[styles.step, { borderColor: t.line }]}>
            <View style={[styles.num, { borderColor: t.accent }]}>
              <T v="small" style={{ fontFamily: fonts.semibold }}>{i + 1}</T>
            </View>
            <View style={{ flex: 1 }}>
              <T v="label">{title}</T>
              <T muted>{text}</T>
            </View>
          </View>
        ))}

        <T v="heading" style={styles.h}>What it doesn’t do yet</T>
        <T muted>• Hafs ʿan ʿAsim only.</T>
        <T muted>• It does not grade tajweed or pronunciation.</T>
        <T muted>• Fast recitation (hadr) and children’s voices are not supported yet.</T>

        <T v="heading" style={styles.h}>Privacy</T>
        <T muted>Everything runs on your phone. Your audio is never uploaded or saved. The only download is the model, once.</T>
      </ScrollView>
    </Screen>
  );
}

const styles = StyleSheet.create({
  pad: { paddingHorizontal: 22, paddingBottom: 40, paddingTop: 8 },
  p: { marginTop: 14 },
  h: { marginTop: 30, marginBottom: 10 },
  step: { flexDirection: 'row', gap: 14, paddingVertical: 12, borderBottomWidth: StyleSheet.hairlineWidth },
  num: { width: 30, height: 30, borderRadius: 15, borderWidth: 1.5, alignItems: 'center', justifyContent: 'center', marginTop: 2 },
});
