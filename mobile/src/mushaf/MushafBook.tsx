import { useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, AppState, StyleSheet, Text, View, type LayoutChangeEvent } from 'react-native';
import { GLView, type ExpoWebGLRenderingContext } from 'expo-gl';
import { Gesture, GestureDetector } from 'react-native-gesture-handler';
import { LinearGradient } from 'expo-linear-gradient';
import { PH, PW } from '@/mushaf/page';
import { createMushaf, type Mushaf } from './book';
import { loadBookData } from './data';
import { getSettings } from '@/lib/settings';
import { bookShown } from '@/lib/splash';

/**
 * The open mushaf: the demo's WebGL book on a GLView. Turn pages by dragging a corner or tapping a side. `onReady`
 * hands over the controller (follow, mark, lock, open…); the book draws only while it's on screen.
 */
export function MushafBook({
  onReady,
  arabic,
  fade,
  active = true,
}: {
  onReady: (m: Mushaf) => void;
  arabic: boolean;
  /** The colour behind the book: its edges fade into it when reading in close. */
  fade: string;
  active?: boolean;
}) {
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [leaning, setLeaning] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const book = useRef<Mushaf | null>(null);
  const made = useRef(0); // which GL view the book in hand was made for
  const shown = useRef(active);
  shown.current = active;

  // A new size means a new GL view and a new book (every page set again), so only a real change makes one: the
  // controls below the book grow and shrink a little as a take starts or a note appears, and the book just runs
  // under them.
  const onLayout = (e: LayoutChangeEvent) => {
    const { width, height } = e.nativeEvent.layout;
    if (!size || Math.abs(size.w - width) > 1 || Math.abs(size.h - height) > size.h * 0.2) setSize({ w: width, h: height });
  };

  // The GL view reaches above the box (the demo's --lift), so a page standing up as it turns isn't cut off.
  const lift = size ? liftFor(size.w, size.h) : 0;

  const onContextCreate = (gl: ExpoWebGLRenderingContext) => {
    // A book that can't open says so, rather than taking the app down with it.
    open(gl).catch((e: unknown) => {
      console.warn('[mushaf] the book could not open', e);
      setFailed(e instanceof Error ? e.message : String(e));
      bookShown();
    });
  };
  const open = async (gl: ExpoWebGLRenderingContext) => {
    if (!size) return;
    const mine = ++made.current;
    const [data, reduced] = await Promise.all([loadBookData(), AccessibilityInfo.isReduceMotionEnabled()]);
    if (mine !== made.current) return; // a newer GL view came along while this one waited
    // The book of the last GL view goes first, with its pages: two at once would run the phone out of memory.
    book.current?.dispose();
    book.current = null;
    const m = createMushaf(gl, {
      ...data,
      page: getSettings().page,
      arabic,
      reduced,
      onLift: () => {},
      onLeaning: setLeaning,
      onFirstFrame: bookShown,
    });
    m.resize(size.w, size.h);
    m.visible(shown.current && AppState.currentState === 'active');
    book.current = m;
    onReady(m);
  };

  useEffect(() => {
    book.current?.visible(active);
    const sub = AppState.addEventListener('change', (s) => book.current?.visible(active && s === 'active'));
    return () => sub.remove();
  }, [active]);
  useEffect(() => () => book.current?.dispose(), []);

  const pan = Gesture.Pan()
    .minDistance(0)
    .runOnJS(true)
    .onBegin((e) => book.current?.touch('down', e.x, e.y, 1))
    .onUpdate((e) => book.current?.touch('move', e.x, e.y, 1))
    .onEnd((e) => book.current?.touch('up', e.x, e.y, 1))
    .onFinalize((e, ok) => { if (!ok) book.current?.touch('cancel', e.x, e.y, 1); });

  return (
    <GestureDetector gesture={pan}>
      <View style={styles.box} onLayout={onLayout} collapsable={false}>
        {size && (
          <GLView
            key={`${Math.round(size.w)}x${Math.round(size.h)}`}
            style={{ position: 'absolute', left: 0, top: -lift, width: size.w, height: size.h + lift }}
            onContextCreate={onContextCreate}
            pointerEvents="none"
          />
        )}
        {failed && (
          <View pointerEvents="none" style={styles.failed}>
            <Text style={styles.failedText}>The mushaf couldn't open on this phone. Please close the app and open it again.</Text>
          </View>
        )}
        {leaning && (
          <>
            <LinearGradient pointerEvents="none" colors={[fade, `${fade}00`]} style={[styles.edge, { top: 0 }]} />
            <LinearGradient pointerEvents="none" colors={[`${fade}00`, fade]} style={[styles.edge, { bottom: 0 }]} />
          </>
        )}
      </View>
    </GestureDetector>
  );
}

/** The demo's layout() lift, for the view's size (it sizes the book the same way). */
function liftFor(W: number, H: number) {
  const ratio = PW / PH;
  const wide = W >= 620 && W > H * 0.9;
  const pw = Math.floor(wide ? Math.min((W - 90) / 2, (H - 90) * ratio) : Math.min(W - 34, (H - 50) * ratio));
  return Math.round(Math.min(pw * 0.6, 300));
}

const styles = StyleSheet.create({
  box: { flex: 1, overflow: 'visible' },
  edge: { position: 'absolute', left: 0, right: 0, height: 46 },
  failed: { position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, alignItems: 'center', justifyContent: 'center', padding: 32 },
  failedText: { color: '#fcfbf7', textAlign: 'center', fontSize: 15, lineHeight: 22 },
});
