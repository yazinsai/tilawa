import com.vanniktech.maven.publish.AndroidSingleVariantLibrary
import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.SourcesJar
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    id("com.vanniktech.maven.publish")
}

// The engine is @tilawa/core/embedded from this repo's packages/tilawa-core: same version, same pin as npm.
val core: File = rootDir.resolve("../tilawa-core")
val coreBundle: File = core.resolve("dist/embedded/tilawa-embedded.js")
group = "dev.tilawa"
val coreVersion = Regex("\"version\":\\s*\"([^\"]+)\"").find(core.resolve("package.json").readText())!!.groupValues[1]
// Keep the default artifact compatible with the hosted registry. A LiteRT build never replaces it.
val liteRt = providers.gradleProperty("tilawa.litert").getOrElse("false").toBooleanStrict()
version = coreVersion + (if (liteRt) "-litert" else "") + providers.gradleProperty("tilawaVersionSuffix").getOrElse("")

android {
    namespace = "dev.tilawa"
    compileSdk = 36
    defaultConfig {
        minSdk = 24 // onnxruntime-android's floor
        consumerProguardFiles("consumer-rules.pro")
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    sourceSets {
        getByName("main").java.srcDir(if (liteRt) "src/litert/kotlin" else "src/onnx/kotlin")
        // The desktop parity fixtures are ONNX even when building the optional Android backend.
        if (liteRt) getByName("test").java.srcDirs("src/onnx/kotlin", "src/litertTest/kotlin")
        getByName("test").java.srcDir("src/sharedTest/kotlin")
        getByName("test").resources.srcDir("src/sharedTest/fixtures")
        getByName("androidTest").java.srcDir("src/sharedTest/kotlin")
        getByName("androidTest").assets.srcDirs("src/sharedTest/fixtures", layout.buildDirectory.dir("generated/deviceFixtures"))
    }
    testOptions.unitTests.isReturnDefaultValues = true // android.util.Log in the JVM tests
}

// `./gradlew :tilawa-android:publishAllPublicationsToLocalRepository` puts the AAR in build/repo, a Maven repository
// that the Flutter plugin's example reads. A Flutter app can't include this build directly: Flutter needs a newer
// Android Gradle plugin than this one.
// `./gradlew :tilawa-android:publishToMavenCentral` releases it to Maven Central (the Publish workflow does, on a tag).
mavenPublishing {
    configure(AndroidSingleVariantLibrary(JavadocJar.Empty(), SourcesJar.Sources(), "release"))
    publishToMavenCentral(automaticRelease = true)
    if (providers.gradleProperty("signingInMemoryKey").isPresent) { // CI only; local builds publish unsigned to build/repo
        signAllPublications()
    }
    coordinates("dev.tilawa", "tilawa-android", version.toString())
    pom {
        name.set("Tilawa for Android")
        description.set("Live, word-by-word Quran recitation tracking and memorization-mistake detection, on the device.")
        inceptionYear.set("2026")
        url.set("https://tilawa.dev")
        licenses {
            license {
                name.set("MIT License")
                url.set("https://github.com/yazinsai/tilawa/blob/main/LICENSE")
            }
        }
        developers {
            developer {
                id.set("tilawa")
                name.set("Tilawa")
                url.set("https://tilawa.dev")
            }
        }
        scm {
            url.set("https://github.com/yazinsai/tilawa")
            connection.set("scm:git:https://github.com/yazinsai/tilawa.git")
        }
    }
}
publishing.repositories.maven(rootDir.resolve("build/repo")) { name = "local" }

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
        // litert-api:2.5.0 ships Kotlin 2.4 metadata; we only call its pure-Java org.tensorflow.lite.Interpreter API.
        if (liteRt) freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}

/** Copies the built @tilawa/core/embedded bundle into the AAR's assets (`tilawa/tilawa-embedded.js`). */
abstract class EngineBundle : DefaultTask() {
    @get:InputFiles abstract val bundle: ConfigurableFileCollection
    @get:OutputDirectory abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val file = bundle.singleFile
        if (!file.isFile) throw GradleException("$file is missing: build @tilawa/core first (cd packages/tilawa-core && npm ci && npm run build)")
        file.copyTo(outputDir.file("tilawa/tilawa-embedded.js").get().asFile, overwrite = true)
    }
}

androidComponents.onVariants { variant ->
    val copy = tasks.register<EngineBundle>("${variant.name}EngineBundle") { bundle.from(coreBundle) }
    variant.sources.assets?.addGeneratedSourceDirectory(copy, EngineBundle::outputDir)
    // The JVM tests run the copied bundle, the one the AAR ships.
    tasks.withType<Test>().configureEach {
        if (name == "test${variant.name.replaceFirstChar(Char::uppercase)}UnitTest") {
            dependsOn(copy)
            jvmArgumentProviders.add(CommandLineArgumentProvider { listOf("-Dtilawa.assets=${copy.get().outputDir.get().asFile}") })
        }
    }
}

// libtilawa for the build machine, so `./gradlew test` runs QuickJS and the JNI shim on the JVM.
val hostJni = tasks.register<Exec>("hostJni") {
    val cmake = android.sdkDirectory.resolve("cmake/3.22.1/bin")
    val jniH = android.ndkDirectory.resolve("toolchains/llvm/prebuilt").listFiles()!!.first().resolve("sysroot/usr/include/jni.h")
    val out = layout.buildDirectory.dir("host-jni").get().asFile
    inputs.dir("src/main/cpp")
    outputs.dir(out)
    commandLine(
        "sh", "-c",
        "'$cmake/cmake' -S src/main/cpp -B '$out' -G Ninja -DCMAKE_MAKE_PROGRAM='$cmake/ninja' -DCMAKE_BUILD_TYPE=Release -DJNI_H='$jniH' >/dev/null && '$cmake/cmake' --build '$out'",
    )
}

// Exercise the SDK source before promotion, without changing the pinned bundle shipped in the AAR.
val fbankTestScript = layout.buildDirectory.file("generated/fbank-test.js")
val bundleFbankTest = tasks.register<Exec>("bundleFbankTest") {
    val entry = file("src/test/fbank.js")
    val esbuild = core.resolve("node_modules/.bin/esbuild")
    inputs.files(entry, rootDir.resolve("../sdk/src/fbank.ts"), esbuild)
    outputs.file(fbankTestScript)
    commandLine(esbuild, entry, "--bundle", "--target=es2020", "--outfile=${fbankTestScript.get().asFile}")
}

// The v6 lite model + verifier for the tests that need them: `-Ptilawa.modelsDir`, default the Node SDK's cache. They skip without them.
val modelsDir = File(providers.gradleProperty("tilawa.modelsDir").getOrElse(System.getProperty("user.home") + "/.cache/tilawa"))

tasks.withType<Test>().configureEach {
    dependsOn(hostJni, bundleFbankTest)
    inputs.file(fbankTestScript)
    systemProperty("tilawa.fbankTest", fbankTestScript.get().asFile.path)
    systemProperty("tilawa.modelsDir", modelsDir.path)
    systemProperty("java.library.path", layout.buildDirectory.dir("host-jni").get().asFile.path)
    systemProperty("tilawa.core", core.path)
    systemProperty("tilawa.yasin", rootDir.resolve("../../web/frontend/e2e/fixtures/multi_036_001_005.wav").path)
    // A local Tilawa server's report endpoint for the end-to-end report test, which skips without it.
    systemProperty("tilawa.e2eReports", providers.gradleProperty("tilawa.e2eReports").getOrElse(""))
}

// Device test fixtures: the clips, and a registry (the v6 lite model, verifier, and ref-v6-45) served as file:// URLs.
val deviceFixtures = tasks.register<Sync>("deviceFixtures") {
    into(layout.buildDirectory.dir("generated/deviceFixtures"))
    from(files(core.resolve("test/fixtures/tlog-clean-00010-630.wav"), rootDir.resolve("../../web/frontend/e2e/fixtures/multi_036_001_005.wav"))) { into("clips") }
    from(core.resolve("assets/ref-v6-45.json")) { into("registry/reference") }
    if (liteRt) {
        from(modelsDir) {
            include("stream_manifest.json", "verifier_manifest.json", "*/*.tflite")
            into("registry")
        }
    } else {
        from(core.resolve("test/fixtures/tiny-v6")) { into("tiny-v6") }
        from(modelsDir.resolve("tilawa-v6-lite-int8@2/model.onnx")) { into("registry/models/tilawa-v6-lite-int8/2") }
        from(modelsDir.resolve("tilawa-v6-verifier-int8@2/verifier.onnx")) { into("registry/models/tilawa-v6-verifier-int8/2") }
    }
}
tasks.configureEach { if (name.matches(Regex("merge\\w*AndroidTestAssets"))) dependsOn(deviceFixtures) }

configurations.configureEach {
    // The JVM tests run ONNX Runtime's desktop build (same Java API) instead of the Android one.
    if (name.endsWith("UnitTestRuntimeClasspath")) exclude(group = "com.microsoft.onnxruntime", module = "onnxruntime-android")
}

dependencies {
    implementation(if (liteRt) "com.google.ai.edge.litert:litert:2.5.0" else "com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    api("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.32.0")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}
