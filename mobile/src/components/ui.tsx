import type { ReactNode } from 'react';
import { Pressable, StyleSheet, Text, View, type StyleProp, type TextProps, type TextStyle, type ViewStyle } from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { router } from 'expo-router';
import { fonts, useTheme } from '@/lib/theme';

/** A screen on the app's background (the site's cobalt in dark, paper in light), inside the safe area. */
export function Screen({ children, style, edges = true }: { children: ReactNode; style?: StyleProp<ViewStyle>; edges?: boolean }) {
  const t = useTheme();
  const inset = useSafeAreaInsets();
  return (
    <LinearGradient colors={t.bg} style={{ flex: 1 }}>
      <View style={[{ flex: 1 }, edges && { paddingTop: inset.top, paddingBottom: inset.bottom }, style]}>{children}</View>
    </LinearGradient>
  );
}

type Variant = 'title' | 'heading' | 'body' | 'label' | 'small' | 'quran';
const sizes: Record<Variant, TextStyle> = {
  title: { fontFamily: fonts.bold, fontSize: 34, lineHeight: 36, letterSpacing: -0.6 },
  heading: { fontFamily: fonts.semibold, fontSize: 20, lineHeight: 26, letterSpacing: -0.2 },
  body: { fontFamily: fonts.regular, fontSize: 16, lineHeight: 23 },
  label: { fontFamily: fonts.semibold, fontSize: 15, lineHeight: 20 },
  small: { fontFamily: fonts.regular, fontSize: 13, lineHeight: 18 },
  quran: { fontFamily: fonts.quran, fontSize: 22, lineHeight: 40, writingDirection: 'rtl' },
};

export function T({ v = 'body', muted, style, ...rest }: TextProps & { v?: Variant; muted?: boolean }) {
  const t = useTheme();
  return <Text {...rest} style={[sizes[v], { color: muted ? t.muted : t.text }, style]} />;
}

/** The site's pill button: solid (primary) or outlined. */
export function Button({ title, onPress, kind = 'primary', disabled, icon, style }: {
  title: string; onPress: () => void; kind?: 'primary' | 'secondary'; disabled?: boolean; icon?: ReactNode; style?: StyleProp<ViewStyle>;
}) {
  const t = useTheme();
  const primary = kind === 'primary';
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [
        styles.button,
        primary ? { backgroundColor: t.button } : { borderWidth: 1.5, borderColor: t.text },
        { opacity: disabled ? 0.55 : 1, transform: [{ scale: pressed ? 0.98 : 1 }] },
        style,
      ]}
    >
      {icon}
      <Text style={[styles.buttonText, { color: primary ? t.onButton : t.text }]}>{title}</Text>
    </Pressable>
  );
}

/** A screen's top bar: back, a title, and room for an action on the other side. */
export function Header({ title, right, back = true }: { title?: string; right?: ReactNode; back?: boolean }) {
  const t = useTheme();
  return (
    <View style={styles.header}>
      {back ? (
        <Pressable accessibilityRole="button" accessibilityLabel="Back" hitSlop={12} onPress={() => router.back()} style={styles.headerSide}>
          <Text style={{ color: t.text, fontSize: 26, fontFamily: fonts.medium }}>‹</Text>
        </Pressable>
      ) : <View style={styles.headerSide} />}
      <T v="label" style={{ flex: 1, textAlign: 'center' }} numberOfLines={1}>{title}</T>
      <View style={[styles.headerSide, { alignItems: 'flex-end' }]}>{right}</View>
    </View>
  );
}

/** A row in a list: title, detail, and whatever sits at its end. */
export function Row({ title, detail, end, onPress }: { title: string; detail?: string; end?: ReactNode; onPress?: () => void }) {
  const t = useTheme();
  return (
    <Pressable onPress={onPress} disabled={!onPress} style={({ pressed }) => [styles.row, { borderColor: t.line, opacity: pressed ? 0.7 : 1 }]}>
      <View style={{ flex: 1 }}>
        <T v="label">{title}</T>
        {detail ? <T v="small" muted>{detail}</T> : null}
      </View>
      {end}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  button: { height: 56, borderRadius: 999, paddingHorizontal: 30, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 10 },
  buttonText: { fontFamily: fonts.semibold, fontSize: 17 },
  header: { height: 52, flexDirection: 'row', alignItems: 'center', paddingHorizontal: 12 },
  headerSide: { width: 56, justifyContent: 'center' },
  row: { flexDirection: 'row', alignItems: 'center', gap: 12, paddingVertical: 14, borderBottomWidth: StyleSheet.hairlineWidth },
});
