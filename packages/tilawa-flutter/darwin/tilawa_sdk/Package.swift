// swift-tools-version: 5.9
import Foundation
import PackageDescription

// An app inside the Tilawa repository builds against the Swift SDK in the same checkout. Flutter copies the plugin
// into the app's build folder first, so look upward for the checkout. Any other app builds against the SDK's release.
var root = URL(fileURLWithPath: #filePath).resolvingSymlinksInPath().deletingLastPathComponent()
while root.path != "/", !FileManager.default.fileExists(atPath: root.appendingPathComponent("packages/tilawa-swift").path) {
    root.deleteLastPathComponent()
}
let inRepo = root.path != "/"

let package = Package(
    name: "tilawa_sdk",
    platforms: [.iOS("15.4"), .macOS(.v14)],
    products: [.library(name: "tilawa-sdk", targets: ["tilawa_sdk"])],
    dependencies: [
        .package(name: "FlutterFramework", path: "../FlutterFramework"),
        inRepo ? .package(path: root.path) : .package(url: "https://github.com/yazinsai/tilawa", from: "3.0.0"),
    ],
    targets: [
        .target(
            name: "tilawa_sdk",
            dependencies: [
                .product(name: "FlutterFramework", package: "FlutterFramework"),
                // A package's identity is its directory's name for a path, the repository's for a URL.
                .product(name: "Tilawa", package: inRepo ? root.lastPathComponent : "tilawa"),
            ]
        ),
    ]
)
