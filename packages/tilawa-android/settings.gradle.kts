pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "tilawa-android"
// The library's project is named after its artifact, so `includeBuild` substitutes dev.tilawa:tilawa-android.
include(":tilawa-android", ":example")
project(":tilawa-android").projectDir = file("tilawa")
