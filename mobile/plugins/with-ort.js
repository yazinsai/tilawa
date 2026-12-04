// onnxruntime-react-native 1.24.3 doesn't build/load as-is on current Expo + React Native. These are the
// Android fixes from Tilawa's support matrix (github.com/yazinsai/tilawa/blob/main/docs/support.md), applied at
// prebuild so node_modules stays untouched. Drop each one once upstream fixes it.
// iOS fixes (#1 pod archive mirror, #2 RCTCxxBridge on RN 0.88) are not applied: this app builds for Android only so far.
const { withProjectBuildGradle, withMainApplication } = require('expo/config-plugins');

const ORT_VERSION = '1.24.3';
const MARK = '// tilawa-mobile: onnxruntime-react-native fixes';

// Fix 3: Gradle 9 removed VersionNumber from default imports, and the module floats onnxruntime-android to
// latest.integration. Pin it so Android runs the same ORT as the JS package.
const withOrtGradle = (config) =>
  withProjectBuildGradle(config, (c) => {
    if (c.modResults.contents.includes(MARK)) return c;
    const block = `${MARK}
subprojects { p ->
  if (p.name == 'onnxruntime-react-native') {
    p.ext.VersionNumber = org.gradle.util.internal.VersionNumber
    p.configurations.configureEach { resolutionStrategy.force 'com.microsoft.onnxruntime:onnxruntime-android:${ORT_VERSION}' }
    // Its own CMakeLists builds libonnxruntimejsi.so with 4 KB pages on NDK r27; Play and Android 15+ need 16 KB.
    p.afterEvaluate {
      p.android.defaultConfig.externalNativeBuild.cmake.arguments '-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON'
    }
  }
}
`;
    c.modResults.contents = c.modResults.contents.replace(/^allprojects\s*\{/m, `${block}\nallprojects {`);
    if (!c.modResults.contents.includes(MARK)) throw new Error('with-ort: no allprojects block in build.gradle');
    return c;
  });

// Fix 4: the package ships a legacy unimodule.json, so Expo autolinking skips it and the module is never
// registered ("Cannot read property 'install' of null"). Add it by hand.
const withOrtPackage = (config) =>
  withMainApplication(config, (c) => {
    const pkg = 'add(ai.onnxruntime.reactnative.OnnxruntimePackage())';
    if (c.modResults.contents.includes(pkg)) return c;
    c.modResults.contents = c.modResults.contents.replace(
      /PackageList\(this\)\.packages\.apply\s*\{/,
      (m) => `${m}\n              ${pkg}`,
    );
    if (!c.modResults.contents.includes(pkg)) throw new Error('with-ort: PackageList apply block not found');
    return c;
  });

module.exports = (config) => withOrtPackage(withOrtGradle(config));
