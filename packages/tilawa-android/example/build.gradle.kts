import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "dev.tilawa.example"
    compileSdk = 36
    defaultConfig {
        applicationId = "dev.tilawa.example"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" } // phones and Apple-silicon emulators; remove for every ABI
    }
    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
            signingConfig = signingConfigs.getByName("debug") // an installable example, not a store build
        }
    }
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // Debug builds carry the Yā-Sīn test clip for the "Play clip" buttons; release builds don't.
    sourceSets.getByName("debug").assets.srcDir(layout.buildDirectory.dir("generated/clip"))
}

kotlin {
    compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
}

val clip = tasks.register<Sync>("debugClip") {
    from(rootDir.resolve("../../web/frontend/e2e/fixtures/multi_036_001_005.wav")) { rename { "yasin.wav" } }
    into(layout.buildDirectory.dir("generated/clip"))
}
tasks.configureEach { if (name == "mergeDebugAssets") dependsOn(clip) }

dependencies {
    implementation(project(":tilawa-android"))
    implementation(platform("androidx.compose:compose-bom:2025.10.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.11.0")
}
