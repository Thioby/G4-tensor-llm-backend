plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "io.g4.demo"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.g4.demo"
        minSdk = 33
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }
}

kotlin { jvmToolchain(17) }

dependencies {
    implementation(project(":g4"))
}
