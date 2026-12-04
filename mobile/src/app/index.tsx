import { useCallback, useEffect, useRef, useState } from 'react';
import { Animated, Easing, Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { Redirect, router, useIsFocused, useLocalSearchParams } from 'expo-router';
import { Ionicons } from '@expo/vector-icons';
import type { EngineEvent } from '@tilawa/core';
import { displayIndex } from '@tilawa-web/lib/quran-words';
import { Button, Screen, T } from '@/components/ui';
import { MushafBook } from '@/mushaf/MushafBook';
import type { Mushaf } from '@/mushaf/book';
import { playExample } from '@/mushaf/example';
import { setSettings, useSettings } from '@/lib/settings';
import { fonts, useTheme } from '@/lib/theme';
import { juzOfPage, surahOfPage, surahs } from '@/lib/quran';
import { EXPLAIN, useRecitation, type Summary } from '@/lib/use-recitation';
import { useChecker } from '@/lib/tilawa';

/**
 * The reader: the open mushaf. Press Start and recite anywhere: Tilawa finds the place, the book riffles to it and
 * follows word by word, turning its own pages; words worth a second look are marked in orange. As tilawa.dev's demo.
 */
export default function Reader() {
  const settings = useSettings();
  const t = useTheme();
  // The book draws only while this screen is showing (not under Contents, the flat reader or Settings).
  const focused = useIsFocused();
  const params = useLocalSearchParams<{ page?: string }>();
  const [book, setBook] = useState<Mushaf | null>(null);
  const [page, setPage] = useState(settings.page);
  const [example, setExample] = useState<{ status: string; note: { label: string; word: string } | null } | null>(null);
  const stopExample = useRef<(() => void) | null>(null);
  const checker = useChecker();

  // Engine events move the book as the demo's main.ts does: only a lock moves it to a word; until then it searches.
  const onEvent = useCallback((e: EngineEvent) => {
    const m = book;
    if (!m) return;
    if (e.type === 'position') {
      const top = e.observed[0];
      if (!top || e.state !== 'locked') return void m.search(e.observed.map((o) => m.index(o.word.surah, o.word.ayah)));
      const { surah, ayah, word } = top.word;
      void m.lock(m.index(surah, ayah));
      m.follow(surah, ayah, displayIndex(surah, ayah, word));
    } else if (e.type === 'checker' && e.errorClass in EXPLAIN) {
      const { surah, ayah, word } = e.location;
      if (e.state === 'confirmed') m.mark(surah, ayah, displayIndex(surah, ayah, word), true);
      else if (e.state === 'resolved') m.mark(surah, ayah, displayIndex(surah, ayah, word), false);
    }
  }, [book]);
  const rec = useRecitation(onEvent);

  const onReady = useCallback((m: Mushaf) => {
    m.onTurn = (p) => {
      setPage(p);
      setSettings({ page: p });
    };
    m.onUser = () => {
      stopExample.current?.();
      stopExample.current = null;
      setExample(null);
    };
    setBook(m);
    if (settings.page > 1) void m.open(settings.page);
    // Opened only once: later changes of the saved page come from the book itself.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // A surah or juz picked in the contents.
  useEffect(() => {
    const p = Number(params.page);
    if (book && p >= 1 && p <= 604) {
      stopExample.current?.();
      book.survey();
      void book.open(p);
      router.setParams({ page: undefined });
    }
  }, [book, params.page]);

  // The take's view: the camera leans in while listening; after it, the ayahs recited stay lit.
  useEffect(() => {
    if (!book) return;
    book.reading(rec.phase === 'listening');
    if (rec.phase === 'listening') book.search([]);
    if (rec.phase === 'stopped' && rec.summary) book.lit(rec.summary.recited.map((r) => book.index(r.surah, r.ayah)));
  }, [book, rec.phase, rec.summary]);

  const start = async () => {
    stopExample.current?.();
    stopExample.current = null;
    setExample(null);
    await rec.start();
  };
  const showExample = () => {
    if (!book) return;
    setExample({ status: '', note: null });
    stopExample.current = playExample(book, {
      status: (status) => setExample((x) => (x ? { ...x, status } : x)),
      note: (note) => setExample((x) => (x ? { ...x, note } : x)),
      done: () => setExample(null),
    });
  };
  const done = () => {
    book?.survey();
    rec.reset();
  };

  if (!settings.onboarded) return <Redirect href="/onboarding" />;

  const surah = surahOfPage(page);
  const listening = rec.phase === 'listening' || rec.phase === 'stopping';
  const hint = listening ? hintFor(rec.place, !!rec.where) : example?.status || null;

  return (
    <Screen>
      {/* Top: the wordmark, where the book is open, and the way to the contents and settings. */}
      <View style={styles.top}>
        <View style={styles.wordmark}>
          <T v="heading" style={{ fontFamily: fonts.bold, letterSpacing: -0.8 }}>Tilawa</T>
          <T v="body" muted style={{ fontFamily: fonts.quran, fontSize: 18 }}>تلاوة</T>
        </View>
        <View style={{ flexDirection: 'row', gap: 6 }}>
          <IconButton name="list" label="Contents" onPress={() => router.push('/contents')} />
          <IconButton name="settings-outline" label="Settings" onPress={() => router.push('/settings')} />
        </View>
      </View>
      <Pressable onPress={() => router.push('/contents')} style={styles.place} accessibilityRole="button" accessibilityLabel="Open contents">
        <T v="label">
          {rec.where ? `${nameOf(rec.where.surah, settings.names)} ${rec.where.surah}:${rec.where.ayah}` : `${nameOf(surah.number, settings.names)}`}
        </T>
        <T v="small" muted>Page {page} · Juz {juzOfPage(page)}</T>
        <Ionicons name="chevron-down" size={14} color={t.muted} />
      </Pressable>

      {/* The book. */}
      <View style={{ flex: 1 }}>
        <MushafBook onReady={onReady} arabic={settings.names === 'ar'} fade={t.base} active={focused} />
        {hint ? (
          <View pointerEvents="none" style={styles.hintWrap}>
            <View style={[styles.hint, { backgroundColor: t.dark ? 'rgba(15,24,153,0.92)' : 'rgba(27,41,224,0.94)' }]}>
              <T v="label" style={{ color: '#fcfbf7', textAlign: 'center' }}>{hint}</T>
            </View>
          </View>
        ) : null}
      </View>

      {/* Notes: confirmed mistakes, in the site's orange. */}
      {(rec.notes.length > 0 || example?.note) && (
        <ScrollView horizontal showsHorizontalScrollIndicator={false} style={{ flexGrow: 0 }} contentContainerStyle={styles.notes}>
          {example?.note ? <Note label={example.note.label} word={example.note.word} /> : null}
          {rec.notes.map((n) => (
            <Note key={n.id} label={`${EXPLAIN[n.errorClass]?.label ?? 'Check'} · ${n.location.surah}:${n.location.ayah}`} text={EXPLAIN[n.errorClass]?.text} />
          ))}
        </ScrollView>
      )}

      {/* The dock. */}
      <View style={styles.dock}>
        {rec.error ? <T v="small" style={{ color: t.heat, textAlign: 'center' }}>{rec.error}</T> : null}
        {listening ? (
          <View style={styles.live}>
            <Mic level={rec.level} />
            <View style={{ flex: 1 }}>
              <T v="label">{rec.phase === 'stopping' ? 'Finishing…' : 'Listening'}</T>
              <T v="small" muted>{rec.where ? 'Following you' : 'Recite from anywhere'}</T>
            </View>
            <Button title="Stop" kind="secondary" onPress={() => void rec.stop()} disabled={rec.phase === 'stopping'} style={{ height: 48, paddingHorizontal: 22 }}
              icon={<View style={{ width: 11, height: 11, borderRadius: 2, backgroundColor: t.text }} />} />
          </View>
        ) : rec.phase === 'stopped' && rec.summary ? (
          <View style={{ gap: 12 }}>
            <T v="body" style={{ textAlign: 'center' }}>{summaryText(rec.summary, settings.names)}</T>
            <View style={{ flexDirection: 'row', gap: 10 }}>
              <Button title="Done" kind="secondary" onPress={done} style={{ flex: 1 }} />
              <Button title="Recite again" onPress={() => void start()} style={{ flex: 1.4 }} />
            </View>
          </View>
        ) : (
          <View style={{ gap: 10 }}>
            <Button
              title={rec.phase === 'loading' ? loadingLabel(checker) : 'Start reciting'}
              onPress={() => void start()}
              disabled={rec.phase === 'loading' || !book}
              icon={<Ionicons name="mic" size={20} color={t.onButton} />}
            />
            {example ? (
              <Pressable onPress={() => { stopExample.current?.(); stopExample.current = null; setExample(null); book?.survey(); }} hitSlop={8}>
                <T v="small" muted style={{ textAlign: 'center' }}>Example playing · tap to stop</T>
              </Pressable>
            ) : (
              <Pressable onPress={showExample} hitSlop={8} disabled={!book}>
                <T v="small" muted style={{ textAlign: 'center', textDecorationLine: 'underline' }}>See how it works</T>
              </Pressable>
            )}
          </View>
        )}
      </View>
    </Screen>
  );
}

const nameOf = (n: number, lang: 'en' | 'ar') => (lang === 'ar' ? surahs[n - 1].nameAr : surahs[n - 1].name);

function hintFor(place: string | null, found: boolean): string | null {
  if (place === 'lost') return 'Lost your place. Keep reciting and Tilawa will find it again.';
  if (place === 'ambiguous') return 'A few places match. Keep going.';
  if (!found) return place === 'acquiring' ? 'Finding your place…' : 'Recite a few words. Tilawa will find your place.';
  return null;
}

function loadingLabel(c: ReturnType<typeof useChecker>) {
  if (c.status === 'downloading') return `Downloading ${Math.round(c.progress * 100)}%`;
  if (c.status === 'loading') return 'Getting ready…';
  return 'Starting…';
}

function summaryText(s: Summary, lang: 'en' | 'ar'): string {
  if (!s.recited.length) return 'Tilawa didn’t find your place this time. Try a little longer, a little louder, or closer to the phone.';
  const runs: string[] = [];
  for (let i = 0; i < s.recited.length; ) {
    const first = s.recited[i];
    let last = first;
    while (i + 1 < s.recited.length && s.recited[i + 1].surah === first.surah && s.recited[i + 1].ayah === last.ayah + 1) last = s.recited[++i];
    i++;
    runs.push(`${nameOf(first.surah, lang)} ${first.surah}:${first.ayah}${last.ayah !== first.ayah ? `–${last.ayah}` : ''}`);
  }
  const notes = s.mistakes === 0 ? 'Nothing to review.' : s.mistakes === 1 ? 'One word worth a second look.' : `${s.mistakes} words worth a second look.`;
  return `You recited ${runs.join(', ')}. ${notes}`;
}

function IconButton({ name, label, onPress }: { name: keyof typeof Ionicons.glyphMap; label: string; onPress: () => void }) {
  const t = useTheme();
  return (
    <Pressable accessibilityRole="button" accessibilityLabel={label} onPress={onPress} hitSlop={6}
      style={({ pressed }) => [styles.icon, { backgroundColor: t.card, opacity: pressed ? 0.7 : 1 }]}>
      <Ionicons name={name} size={20} color={t.text} />
    </Pressable>
  );
}

function Note({ label, word, text }: { label: string; word?: string; text?: string }) {
  const t = useTheme();
  return (
    <View style={[styles.note, { backgroundColor: t.heat }]}>
      <View style={{ flexDirection: 'row', alignItems: 'baseline', gap: 8 }}>
        <T v="small" style={{ color: t.onHeat, fontFamily: fonts.bold }}>{label}</T>
        {word ? <T v="quran" style={{ color: t.onHeat, fontSize: 20, lineHeight: 30 }}>{word}</T> : null}
      </View>
      {text ? <T v="small" style={{ color: t.onHeat }}>{text}</T> : null}
    </View>
  );
}

/** The site's live microphone: a breathing ring, and a halo that swells with the voice. */
function Mic({ level: halo }: { level: Animated.Value }) {
  const t = useTheme();
  const breathe = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    const loop = Animated.loop(Animated.timing(breathe, { toValue: 1, duration: 2000, easing: Easing.out(Easing.quad), useNativeDriver: true }));
    loop.start();
    return () => loop.stop();
  }, [breathe]);
  return (
    <View style={styles.mic}>
      <Animated.View style={[styles.micRing, { borderColor: t.button, opacity: breathe.interpolate({ inputRange: [0, 1], outputRange: [0.7, 0] }), transform: [{ scale: breathe.interpolate({ inputRange: [0, 1], outputRange: [1, 1.75] }) }] }]} />
      <Animated.View style={[styles.micRing, { backgroundColor: t.button, borderWidth: 0, opacity: halo.interpolate({ inputRange: [0, 1], outputRange: [0.12, 0.42] }), transform: [{ scale: halo.interpolate({ inputRange: [0, 1], outputRange: [1, 1.75] }) }] }]} />
      <View style={[styles.micDot, { backgroundColor: t.button }]}>
        <Ionicons name="mic" size={22} color={t.onButton} />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  top: { height: 56, paddingHorizontal: 20, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  wordmark: { flexDirection: 'row', alignItems: 'baseline', gap: 10 },
  icon: { width: 40, height: 40, borderRadius: 20, alignItems: 'center', justifyContent: 'center' },
  place: { flexDirection: 'row', alignItems: 'center', gap: 8, paddingHorizontal: 20, paddingBottom: 4, zIndex: 2 },
  hintWrap: { position: 'absolute', left: 0, right: 0, bottom: 12, alignItems: 'center', paddingHorizontal: 24 },
  hint: { borderRadius: 12, paddingHorizontal: 16, paddingVertical: 7, shadowColor: '#05083c', shadowOpacity: 0.4, shadowRadius: 14, shadowOffset: { width: 0, height: 8 }, elevation: 6 },
  notes: { paddingHorizontal: 20, paddingTop: 10, gap: 8, alignItems: 'flex-start' },
  note: { paddingHorizontal: 14, paddingVertical: 8, borderRadius: 12, maxWidth: 300, gap: 2 },
  dock: { paddingHorizontal: 20, paddingTop: 14, paddingBottom: 12, gap: 10 },
  live: { flexDirection: 'row', alignItems: 'center', gap: 14 },
  mic: { width: 48, height: 48, alignItems: 'center', justifyContent: 'center' },
  micRing: { position: 'absolute', width: 48, height: 48, borderRadius: 24, borderWidth: 2 },
  micDot: { width: 48, height: 48, borderRadius: 24, alignItems: 'center', justifyContent: 'center' },
});
