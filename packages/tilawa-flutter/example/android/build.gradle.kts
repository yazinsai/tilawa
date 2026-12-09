allprojects {
    repositories {
        google()
        mavenCentral()
        // The Tilawa Android SDK from this repository (`./gradlew :tilawa-android:publish` there), until
        // dev.tilawa:tilawa-android is on Maven Central. See README.md, Develop.
        maven(rootDir.resolve("../../../tilawa-android/build/repo"))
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
