import { memo, useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, FlatList, Pressable, StyleSheet, useWindowDimensions, View, type ViewToken } from 'react-native';
import { router, useLocalSearchParams } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { Canvas, Image as SkiaImage, type SkImage } from '@shopify/react-native-skia';
import { T } from '@/components/ui';
import { flatPage, PH, PW } from '@/mushaf/flat';
import { juzOfPage, PAGES, surahOfPage } from '@/lib/quran';
import { setSettings, useSettings } from '@/lib/settings';

// The page's own paper (page.ts), so the screen around a page reads as more of it.
const PAPER = '#f5edd9';
// The page's outer margin, cropped: the frame runs to the screen's edges.
const ZOOM = 1.05;
const pages = Array.from({ length: PAGES }, (_, i) => i + 1);

// Pages already set, kept for the few around the one being read (each is a full-screen image).
const images = new Map<number, Promise<SkImage>>();
function pageImage(p: number, width: number) {
  let img = images.get(p);
  if (!img) images.set(p, (img = flatPage(p, width)));
  return img;
}
function keepNear(p: number) {
  for (const [k, img] of images) if (Math.abs(k - p) > 3) { images.delete(k); void img.then((i) => i.dispose()); }
}

/**
 * Plain reading: the mushaf's pages flat and full screen, swiped right to left like a printed copy, with nothing over
 * them. A tap shows a small bar to go back.
 */
export default function Read() {
  const { width, height } = useWindowDimensions();
  const insets = useSafeAreaInsets();
  const params = useLocalSearchParams<{ page?: string }>();
  const { names } = useSettings();
  const start = Math.min(PAGES, Math.max(1, Number(params.page) || 1));
  const [page, setPage] = useState(start);
  const [bar, setBar] = useState(false);

  useEffect(() => () => { for (const img of images.values()) void img.then((i) => i.dispose()); images.clear(); }, []);
  useEffect(() => {
    keepNear(page);
    setSettings({ page });
    // Set the neighbours ahead of the swipe, once it has settled, one at a time (each takes the JS thread a moment).
    const timers = [page + 1, page - 1].map((p, i) =>
      setTimeout(() => { if (p >= 1 && p <= PAGES) void pageImage(p, width * ZOOM); }, 250 + i * 200));
    return () => timers.forEach(clearTimeout);
  }, [page, width]);

  const onViewable = useRef(({ viewableItems }: { viewableItems: ViewToken<number>[] }) => {
    const p = viewableItems[0]?.item;
    if (p) setPage(p);
  }).current;

  const render = useCallback(({ item }: { item: number }) => (
    <PageView page={item} width={width} height={height} onTap={() => setBar((b) => !b)} />
  ), [width, height]);

  const surah = surahOfPage(page);
  return (
    <View style={[styles.root, { backgroundColor: PAPER }]}>
      <StatusBar hidden={!bar} style="dark" />
      <FlatList
        data={pages}
        keyExtractor={String}
        renderItem={render}
        horizontal
        inverted // page 1 on the right: the next page is to the left, as in a printed mushaf
        pagingEnabled
        showsHorizontalScrollIndicator={false}
        initialScrollIndex={start - 1}
        getItemLayout={(_, i) => ({ length: width, offset: width * i, index: i })}
        windowSize={3}
        initialNumToRender={1}
        maxToRenderPerBatch={1}
        onViewableItemsChanged={onViewable}
        viewabilityConfig={{ itemVisiblePercentThreshold: 60 }}
      />
      {bar && (
        <View style={[styles.bar, { paddingTop: insets.top + 6 }]}>
          <Pressable onPress={() => router.back()} hitSlop={12} style={styles.back}>
            <Ionicons name="chevron-back" size={24} color="#14151a" />
          </Pressable>
          <T v="label" style={styles.title}>
            {names === 'ar' ? surah.nameAr : surah.name} · Page {page} · Juz {juzOfPage(page)}
          </T>
        </View>
      )}
    </View>
  );
}

const PageView = memo(function PageView({ page, width, height, onTap }: { page: number; width: number; height: number; onTap: () => void }) {
  const [img, setImg] = useState<SkImage | null>(null);
  useEffect(() => {
    let live = true;
    void pageImage(page, width * ZOOM).then((i) => live && setImg(i));
    return () => { live = false; };
  }, [page, width]);
  // The page as wide as the screen (a little wider: its margin is cropped), centred top to bottom.
  const w = width * ZOOM, h = Math.min(height, (w * PH) / PW);
  return (
    <Pressable onPress={onTap} style={{ width, height, justifyContent: 'center', backgroundColor: PAPER }}>
      {img ? (
        <Canvas style={{ width, height: h }}>
          <SkiaImage image={img} x={(width - w) / 2} y={0} width={w} height={h} fit="contain" />
        </Canvas>
      ) : (
        <ActivityIndicator color="#1b29e0" />
      )}
    </Pressable>
  );
});

const styles = StyleSheet.create({
  root: { flex: 1 },
  bar: {
    position: 'absolute', left: 0, right: 0, top: 0, flexDirection: 'row', alignItems: 'center', gap: 8,
    paddingHorizontal: 12, paddingBottom: 10, backgroundColor: 'rgba(252,251,247,0.96)',
  },
  back: { padding: 4 },
  title: { color: '#14151a' },
});
