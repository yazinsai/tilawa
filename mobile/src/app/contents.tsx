import { useMemo, useState } from 'react';
import { FlatList, Pressable, StyleSheet, TextInput, View } from 'react-native';
import { router } from 'expo-router';
import { Header, Screen, T } from '@/components/ui';
import { arabicDigits, juzs, surahs } from '@/lib/quran';
import { useSettings } from '@/lib/settings';
import { fonts, useTheme } from '@/lib/theme';

type Tab = 'surah' | 'juz';

// Plain reading, flat pages with nothing over them (reciting stays on the book).
const open = (page: number) => router.push({ pathname: '/read', params: { page: String(page) } });

export default function Contents() {
  const t = useTheme();
  const { names } = useSettings();
  const [tab, setTab] = useState<Tab>('surah');
  const [query, setQuery] = useState('');

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return surahs;
    return surahs.filter((s) => String(s.number) === q || s.name.toLowerCase().includes(q) || s.nameAr.includes(q));
  }, [query]);

  return (
    <Screen>
      <Header title="Contents" />
      <View style={styles.pad}>
        <View style={[styles.tabs, { backgroundColor: t.card }]}>
          {(['surah', 'juz'] as const).map((k) => (
            <Pressable key={k} onPress={() => setTab(k)} style={[styles.tab, tab === k && { backgroundColor: t.button }]}>
              <T v="label" style={{ color: tab === k ? t.onButton : t.text }}>{k === 'surah' ? 'Surah' : 'Juz'}</T>
            </Pressable>
          ))}
        </View>
        {tab === 'surah' ? (
          <TextInput
            value={query}
            onChangeText={setQuery}
            placeholder="Search by name or number"
            placeholderTextColor={t.muted}
            style={[styles.search, { color: t.text, borderColor: t.line, fontFamily: fonts.regular }]}
          />
        ) : null}
      </View>
      {tab === 'surah' ? (
        <FlatList
          data={shown}
          keyExtractor={(s) => String(s.number)}
          contentContainerStyle={styles.list}
          keyboardShouldPersistTaps="handled"
          renderItem={({ item: s }) => (
            <Pressable onPress={() => open(s.page)} style={({ pressed }) => [styles.row, { borderColor: t.line, opacity: pressed ? 0.7 : 1 }]}>
              <View style={[styles.medal, { borderColor: t.accent }]}>
                <T v="small" style={{ fontFamily: fonts.semibold }}>{s.number}</T>
              </View>
              <View style={{ flex: 1 }}>
                {names === 'ar' ? (
                  <T style={{ fontFamily: fonts.quran, fontSize: 20, lineHeight: 34 }}>{s.nameAr}</T>
                ) : (
                  <T v="label">{s.name}</T>
                )}
                <T v="small" muted>{s.ayahs} ayahs · page {s.page}</T>
              </View>
              <T muted style={{ fontFamily: names === 'ar' ? fonts.semibold : fonts.quran, fontSize: names === 'ar' ? 14 : 18 }}>
                {names === 'ar' ? s.name : s.nameAr}
              </T>
            </Pressable>
          )}
        />
      ) : (
        <FlatList
          data={juzs}
          keyExtractor={(j) => String(j.number)}
          contentContainerStyle={styles.list}
          renderItem={({ item: j }) => {
            const s = surahs[j.surah - 1];
            return (
              <Pressable onPress={() => open(j.page)} style={({ pressed }) => [styles.row, { borderColor: t.line, opacity: pressed ? 0.7 : 1 }]}>
                <View style={[styles.medal, { borderColor: t.accent }]}>
                  <T v="small" style={{ fontFamily: fonts.semibold }}>{j.number}</T>
                </View>
                <View style={{ flex: 1 }}>
                  <T v="label">Juz {j.number}</T>
                  <T v="small" muted>Starts at {names === 'ar' ? s.nameAr : s.name} {j.surah}:{j.ayah} · page {j.page}</T>
                </View>
                <T muted style={{ fontFamily: fonts.quran, fontSize: 18 }}>{arabicDigits(j.number)}</T>
              </Pressable>
            );
          }}
        />
      )}
    </Screen>
  );
}

const styles = StyleSheet.create({
  pad: { paddingHorizontal: 22, gap: 12, paddingBottom: 6 },
  tabs: { flexDirection: 'row', borderRadius: 999, padding: 4 },
  tab: { flex: 1, height: 40, borderRadius: 999, alignItems: 'center', justifyContent: 'center' },
  search: { height: 46, borderWidth: 1, borderRadius: 999, paddingHorizontal: 18, fontSize: 16 },
  list: { paddingHorizontal: 22, paddingBottom: 32 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 14, paddingVertical: 12, borderBottomWidth: StyleSheet.hairlineWidth },
  medal: { width: 38, height: 38, borderRadius: 19, borderWidth: 1.5, alignItems: 'center', justifyContent: 'center' },
});
