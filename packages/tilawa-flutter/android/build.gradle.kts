group = "dev.tilawa.flutter"
version = "2.3.0"

buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        classpath("com.android.tools.build:gradle:9.3.1")
    }
}

plugins {
    id("com.android.library")
}

android {
    namespace = "dev.tilawa.flutter"
    compileSdk = 36
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    defaultConfig {
        minSdk = 24 // the Tilawa Android SDK's floor
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

dependencies {
    // @tilawa/core's version: the Android SDK is versioned with the engine it carries. See README.md, Android.
    implementation("dev.tilawa:tilawa-android:2.2.0")
}
