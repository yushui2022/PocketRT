plugins {
    id("com.android.library")
    kotlin("android")
    kotlin("plugin.serialization") version "2.0.21"
}

android {
    namespace = "org.pocketrt"
    compileSdk = 35
    ndkVersion = "28.2.13676358"

    defaultConfig {
        minSdk = 26 // Android 8.0+ (Vulkan 1.1 & AHardwareBuffer baseline)

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++20")
                arguments += listOf(
                    "-DPOCKETRT_SLIM=ON",
                    "-DPOCKETRT_BUILD_TESTS=OFF",
                    "-DPOCKETRT_BUILD_ANDROID_JNI=ON",
                    "-DANDROID_STL=c++_static"
                )
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Strip native debug symbols from release AAR while archiving unstripped .so in build/intermediates
            packaging {
                jniLibs {
                    keepDebugSymbols += emptySet()
                }
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
}
