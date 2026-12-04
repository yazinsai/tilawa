import { useColorScheme } from 'react-native';
import { useSettings } from './settings';

/**
 * tilawa.dev's palette (web/frontend/src/site.css): cobalt, the warm white of its paper, ink, and the orange it
 * marks mistakes with. Dark is the site's hero: deep cobalt falling to near black. Light is paper.
 */
export const palette = {
  blue: '#1b29e0',
  blueLit: '#2536f5',
  blueDeep: '#0f1899',
  white: '#fcfbf7',
  heat: '#ffa34d',
  heatInk: '#c9560a',
  ink: '#14151a',
  ink2: '#55565e',
  rule: '#cfcfca',
  panel: '#efefeb',
  black: '#101114',
};

export interface Theme {
  dark: boolean;
  /** Top and bottom of the screen's background. */
  bg: [string, string];
  /** Flat background (behind the book, where its edges fade). */
  base: string;
  text: string;
  muted: string;
  card: string;
  line: string;
  accent: string;
  /** Text on the accent. */
  onAccent: string;
  /** Primary button: in dark, white with cobalt text (as the site's); in light, cobalt with white. */
  button: string;
  onButton: string;
  heat: string;
  onHeat: string;
}

const dark: Theme = {
  dark: true,
  bg: [palette.blue, palette.blueDeep],
  base: palette.blueDeep,
  text: palette.white,
  muted: 'rgba(252,251,247,0.72)',
  card: 'rgba(252,251,247,0.1)',
  line: 'rgba(252,251,247,0.2)',
  accent: palette.white,
  onAccent: palette.blue,
  button: palette.white,
  onButton: palette.blue,
  heat: palette.heat,
  onHeat: palette.blueDeep,
};

const light: Theme = {
  dark: false,
  bg: [palette.white, '#f1efe7'],
  base: '#f1efe7',
  text: palette.ink,
  muted: palette.ink2,
  card: palette.panel,
  line: palette.rule,
  accent: palette.blue,
  onAccent: palette.white,
  button: palette.blue,
  onButton: palette.white,
  heat: palette.heatInk,
  onHeat: palette.white,
};

export function useTheme(): Theme {
  const { theme } = useSettings();
  const system = useColorScheme();
  return (theme === 'system' ? system === 'dark' : theme === 'dark') ? dark : light;
}

/** Type: Bricolage Grotesque for the app (the site's face), Amiri Quran for Arabic. */
export const fonts = {
  regular: 'BricolageGrotesque_400Regular',
  medium: 'BricolageGrotesque_500Medium',
  semibold: 'BricolageGrotesque_600SemiBold',
  bold: 'BricolageGrotesque_700Bold',
  quran: 'AmiriQuran_400Regular',
};
