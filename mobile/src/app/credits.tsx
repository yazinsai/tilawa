import { Linking, ScrollView, StyleSheet, View } from 'react-native';
import { Header, Screen, T } from '@/components/ui';
import { fonts, useTheme } from '@/lib/theme';

type Credit = { name: string; text: string; licence: string; url: string };

const CREDITS: Credit[] = [
  {
    name: 'Tilawa engine and app',
    text: 'The recitation engine, the mushaf renderer and this app, by Tilawa (yazinsai/tilawa).',
    licence: 'MIT',
    url: 'https://github.com/yazinsai/tilawa',
  },
  {
    name: 'Tilawa v2 listener model',
    text: 'The speech model weights, distilled from w2v-BERT 2.0. Trained on tlog (tarteel-ai/tlog) by Tarteel, CC BY 4.0, and the other datasets listed in the project’s NOTICE.md.',
    licence: 'CC BY 4.0',
    url: 'https://github.com/yazinsai/tilawa/blob/main/NOTICE.md',
  },
  {
    name: 'Quran text: Tanzil',
    text: 'The Uthmani Quran text is reproduced verbatim from the Tanzil Project, which is credited as its source. Page and juz starts are from Tanzil’s metadata.',
    licence: 'Tanzil terms of use',
    url: 'https://tanzil.net',
  },
  {
    name: 'Printed line starts: Quran.com',
    text: 'Where each line of the printed Madani mushaf begins, from the Quran.com API (mushaf 2).',
    licence: 'Quran.com API',
    url: 'https://api.quran.com',
  },
  {
    name: 'quran-transcript',
    text: 'The phonetic script the model’s reference is written in (obadx/quran-transcript).',
    licence: 'MIT',
    url: 'https://github.com/obadx/quran-transcript',
  },
  {
    name: 'k2-fsa icefall',
    text: 'The streaming Zipformer architecture, training recipe and ONNX export.',
    licence: 'Apache-2.0',
    url: 'https://github.com/k2-fsa/icefall',
  },
  {
    name: 'ONNX Runtime',
    text: 'Runs the model on your phone.',
    licence: 'MIT',
    url: 'https://github.com/microsoft/onnxruntime',
  },
  {
    name: 'Amiri Quran',
    text: 'The typeface the mushaf is set in, by the Amiri Quran Project Authors.',
    licence: 'SIL Open Font License 1.1',
    url: 'https://github.com/aliftype/amiri',
  },
  {
    name: 'Bricolage Grotesque',
    text: 'The typeface of the app, by the Bricolage Grotesque Project Authors.',
    licence: 'SIL Open Font License 1.1',
    url: 'https://github.com/ateliertriay/bricolage',
  },
];

export default function Credits() {
  const t = useTheme();
  return (
    <Screen>
      <Header title="Credits" />
      <ScrollView contentContainerStyle={styles.pad}>
        <T muted>Tilawa is made from open work. Thank you to everyone below.</T>
        {CREDITS.map((c) => (
          <View key={c.name} style={[styles.item, { borderColor: t.line }]}>
            <T v="label">{c.name}</T>
            <T muted style={{ marginTop: 4 }}>{c.text}</T>
            <View style={styles.meta}>
              <View style={[styles.badge, { borderColor: t.line }]}>
                <T v="small">{c.licence}</T>
              </View>
              <T
                v="small"
                accessibilityRole="link"
                onPress={() => void Linking.openURL(c.url)}
                style={{ color: t.accent, fontFamily: fonts.semibold, textDecorationLine: 'underline' }}
              >
                {c.url.replace(/^https:\/\//, '')}
              </T>
            </View>
          </View>
        ))}
      </ScrollView>
    </Screen>
  );
}

const styles = StyleSheet.create({
  pad: { paddingHorizontal: 22, paddingBottom: 40, paddingTop: 8 },
  item: { paddingVertical: 16, borderBottomWidth: StyleSheet.hairlineWidth },
  meta: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginTop: 10 },
  badge: { borderWidth: 1, borderRadius: 999, paddingHorizontal: 10, paddingVertical: 2 },
});
