allprojects {
    repositories {
        // The Tilawa Android SDK built from this checkout (`./gradlew :tilawa-android:publishAllPublicationsToLocalRepository`
        // there), ahead of Maven Central's copy. See README.md, Develop.
        maven(rootDir.resolve("../../../tilawa-android/build/repo"))
        google()
        mavenCentral()
    }
}

val newBuildDir: Directory =
    rootProject.layout.buildDirectory
        .dir("../../build")
        .get()
rootProject.layout.buildDirectory.value(newBuildDir)

subprojects {
    val newSubprojectBuildDir: Directory = newBuildDir.dir(project.name)
    project.layout.buildDirectory.value(newSubprojectBuildDir)
}
subprojects {
    project.evaluationDependsOn(":app")
}

tasks.register<Delete>("clean") {
    delete(rootProject.layout.buildDirectory)
}
