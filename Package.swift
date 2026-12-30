// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PocketRT",
    platforms: [
        .iOS(.v16),
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "PocketRT",
            targets: ["PocketRT"]
        ),
        .library(
            name: "PocketRTCore",
            targets: ["PocketRTCore", "PocketRTBackendsCPU", "PocketRTMetal", "PocketRTCoreML"]
        )
    ],
    targets: [
        .target(
            name: "PocketRTCore",
            path: "core",
            exclude: ["shaders"],
            sources: ["runtime", "structured", "vision"],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("."),
                .headerSearchPath("include"),
                .headerSearchPath("internal"),
                .unsafeFlags(["-std=c++20", "-Oz", "-ffunction-sections", "-fdata-sections"])
            ]
        ),
        .target(
            name: "PocketRTBackendsCPU",
            dependencies: ["PocketRTCore"],
            path: "backends",
            exclude: ["metal", "coreml_ane"],
            sources: ["kleidiai_cpu", "vulkan", "qnn_plugin"],
            publicHeadersPath: "kleidiai_cpu",
            cxxSettings: [
                .headerSearchPath("../core"),
                .headerSearchPath("../core/include"),
                .headerSearchPath("../core/internal"),
                .unsafeFlags(["-std=c++20", "-O3"])
            ],
            linkerSettings: [
                .linkedFramework("Accelerate", .when(platforms: [.iOS, .macOS]))
            ]
        ),
        .target(
            name: "PocketRTMetal",
            dependencies: ["PocketRTCore"],
            path: "backends/metal",
            exclude: ["pocketrt_kernels.metal", "metal_kernels_packed.inc"],
            sources: ["metal_backend.mm"],
            publicHeadersPath: ".",
            cxxSettings: [
                .headerSearchPath("../../core"),
                .headerSearchPath("../../core/include"),
                .headerSearchPath("../../core/internal"),
                .unsafeFlags(["-std=c++20", "-O3", "-fobjc-arc"])
            ],
            linkerSettings: [
                .linkedLibrary("z", .when(platforms: [.iOS, .macOS])),
                .linkedFramework("Foundation", .when(platforms: [.iOS, .macOS])),
                .linkedFramework("Metal", .when(platforms: [.iOS, .macOS])),
                .linkedFramework("CoreVideo", .when(platforms: [.iOS, .macOS]))
            ]
        ),
        .target(
            name: "PocketRTCoreML",
            dependencies: ["PocketRTCore"],
            path: "backends/coreml_ane",
            sources: ["coreml_ane_accel.mm"],
            publicHeadersPath: ".",
            cxxSettings: [
                .headerSearchPath("../../core"),
                .headerSearchPath("../../core/include"),
                .headerSearchPath("../../core/internal"),
                .unsafeFlags(["-std=c++20", "-O3", "-fobjc-arc"])
            ],
            linkerSettings: [
                .linkedFramework("Foundation", .when(platforms: [.iOS, .macOS])),
                .linkedFramework("CoreML", .when(platforms: [.iOS, .macOS]))
            ]
        ),
        .target(
            name: "PocketRT",
            dependencies: [
                "PocketRTCore",
                "PocketRTBackendsCPU",
                "PocketRTMetal",
                "PocketRTCoreML"
            ],
            path: "sdk-ios/Sources/PocketRT"
        ),
        .testTarget(
            name: "PocketRTTests",
            dependencies: ["PocketRT", "PocketRTCore"],
            path: "sdk-ios/Tests/PocketRTTests",
            cxxSettings: [
                .headerSearchPath("../../../core"),
                .headerSearchPath("../../../core/include")
            ]
        )
    ],
    cxxLanguageStandard: .cxx20
)
