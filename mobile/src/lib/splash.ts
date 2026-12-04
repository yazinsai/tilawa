import * as SplashScreen from 'expo-splash-screen';

/**
 * The splash stays up until the app is ready and, on the home screen, the book has drawn its first frame (or failed,
 * or a few seconds have passed): the book appears whole instead of popping in over an empty screen.
 */
let app = false, book = false, hidden = false;
const hide = () => { if (!hidden) { hidden = true; void SplashScreen.hideAsync(); } };
const check = () => { if (app && book) hide(); };

/** Fonts and settings are in. `waitForBook`: the home screen (with the book) is what shows first. */
export function appReady(waitForBook: boolean) {
  app = true;
  if (!waitForBook) book = true;
  setTimeout(hide, 2500);
  check();
}
/** The book has drawn its first frame, or won't. */
export function bookShown() { book = true; check(); }
