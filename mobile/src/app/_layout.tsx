import { useEffect, useState } from 'react';
import { LogBox } from 'react-native';
import { Stack } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { StatusBar } from 'expo-status-bar';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { useFonts } from 'expo-font';
import {
  BricolageGrotesque_400Regular,
  BricolageGrotesque_500Medium,
  BricolageGrotesque_600SemiBold,
  BricolageGrotesque_700Bold,
} from '@expo-google-fonts/bricolage-grotesque';
import { AmiriQuran_400Regular } from '@expo-google-fonts/amiri-quran';
import { getSettings, loadSettings } from '@/lib/settings';
import { appReady } from '@/lib/splash';
import { pageFonts, quranText } from '@/mushaf/data';
import { useTheme } from '@/lib/theme';

void SplashScreen.preventAutoHideAsync();
// The page canvas (src/mushaf/canvas.ts) still builds paths the pre-PathBuilder way: Skia warns, it works.
LogBox.ignoreLogs(['[react-native-skia] SkPath']);
// The book's font and text, read while the splash is up.
void pageFonts().catch(() => {});
void quranText().catch(() => {});

export default function RootLayout() {
  const [fontsLoaded] = useFonts({
    BricolageGrotesque_400Regular,
    BricolageGrotesque_500Medium,
    BricolageGrotesque_600SemiBold,
    BricolageGrotesque_700Bold,
    AmiriQuran_400Regular,
  });
  const [ready, setReady] = useState(false);
  const t = useTheme();

  useEffect(() => {
    void loadSettings().finally(() => setReady(true));
  }, []);
  useEffect(() => {
    if (fontsLoaded && ready) appReady(getSettings().onboarded);
  }, [fontsLoaded, ready]);

  if (!fontsLoaded || !ready) return null;
  return (
    <GestureHandlerRootView style={{ flex: 1, backgroundColor: t.base }}>
      <SafeAreaProvider>
        <StatusBar style={t.dark ? 'light' : 'dark'} />
        <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: t.base }, animation: 'fade' }}>
          <Stack.Screen name="index" />
          <Stack.Screen name="onboarding" options={{ gestureEnabled: false }} />
          <Stack.Screen name="contents" options={{ animation: 'slide_from_bottom' }} />
          <Stack.Screen name="read" options={{ animation: 'fade', contentStyle: { backgroundColor: '#f5edd9' } }} />
          <Stack.Screen name="settings" options={{ animation: 'slide_from_right' }} />
          <Stack.Screen name="about" options={{ animation: 'slide_from_right' }} />
          <Stack.Screen name="credits" options={{ animation: 'slide_from_right' }} />
        </Stack>
      </SafeAreaProvider>
    </GestureHandlerRootView>
  );
}
