// @shopify/react-native-skia for Node: its web API over CanvasKit, so the page shim can run in a test.
import CanvasKitInit from 'canvaskit-wasm/bin/full/canvaskit.js';
import { JsiSkApi } from '../../node_modules/@shopify/react-native-skia/lib/module/skia/web/JsiSkia.js';
export * from '../../node_modules/@shopify/react-native-skia/lib/module/skia/types/index.js';
const CanvasKit = await CanvasKitInit({ locateFile: (f: string) => new URL('../../../node_modules/canvaskit-wasm/bin/full/' + f, import.meta.url).pathname });
(globalThis as any).CanvasKit = CanvasKit;
export const Skia = JsiSkApi(CanvasKit);
