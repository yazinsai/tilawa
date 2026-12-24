// swift-tools-version: 5.9
// The Tilawa SDK for iOS and macOS. Its sources live in packages/tilawa-swift; this manifest sits at the repository root
// because SwiftPM only resolves a package from a git URL when Package.swift is at the root.
import PackageDescription

let swift = "packages/tilawa-swift"

let package = Package(
    name: "Tilawa",
    // iOS 15.4: the engine calls Array.prototype.at, which JavaScriptCore has from 15.4. macOS 14: ONNX Runtime's build.
    platforms: [.iOS("15.4"), .macOS(.v14)],
    products: [.library(name: "Tilawa", targets: ["Tilawa"])],
    targets: [
        .target(
            name: "Tilawa",
            dependencies: ["COnnxRuntime"],
            path: "\(swift)/Sources/Tilawa",
            resources: [.copy("Resources/tilawa-embedded.js"), .copy("Resources/PrivacyInfo.xcprivacy")]
        ),
        .target(
            name: "COnnxRuntime",
            dependencies: ["onnxruntime"],
            path: "\(swift)/Sources/COnnxRuntime",
            linkerSettings: [.linkedLibrary("c++"), .linkedFramework("CoreML")]
        ),
        // ONNX Runtime 1.24.3: Microsoft's unmodified iOS/macOS archive (pod-archive-onnxruntime-c), pinned by its
        // sha256. Microsoft's own host for it (download.onnxruntime.ai) and its Swift package went offline in Nov 2026,
        // so Tilawa re-hosts the same file on its own release; SwiftPM refuses any file whose checksum differs.
        .binaryTarget(
            name: "onnxruntime",
            url: "https://github.com/yazinsai/tilawa/releases/download/deps-onnxruntime-c-1.24.3/pod-archive-onnxruntime-c-1.24.3.zip",
            checksum: "b7eedc45932bac758ffd057cac0feb3f682269e47750b159e4c865145cbf0a8e"
        ),
        .testTarget(
            name: "TilawaTests",
            dependencies: ["Tilawa"],
            path: "\(swift)/Tests/TilawaTests",
            exclude: ["Fixtures"]
        ),
    ]
)
