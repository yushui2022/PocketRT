plugins {
    id("com.android.library")
    id("maven-publish")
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

    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

afterEvaluate {
    publishing {
        publications {
            create<MavenPublication>("release") {
                groupId = providers.gradleProperty("GROUP").orElse("com.github.yushui2022").get()
                artifactId = providers.gradleProperty("POM_ARTIFACT_ID").orElse("pocketrt-android").get()
                version = providers.gradleProperty("VERSION_NAME").orElse("0.2.0").get()
                from(components["release"])
                pom {
                    name.set("PocketRT Android SDK")
                    description.set("Lightweight C++20 multimodal, RAG embedding & structured-JSON inference runtime for Android (Vulkan + Arm64 DotProd/BFMMLA + QNN HTP)")
                    url.set("https://github.com/yushui2022/PocketRT")
                    licenses {
                        license {
                            name.set("MIT License")
                            url.set("https://opensource.org/licenses/MIT")
                        }
                    }
                }
            }
        }
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
}
