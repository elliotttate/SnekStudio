// swift-tools-version:5.7
import PackageDescription

let package = Package(
    name: "SnekVisionTracker",
    platforms: [
        .macOS(.v12)
    ],
    products: [
        .executable(name: "SnekVisionTracker", targets: ["SnekVisionTracker"])
    ],
    dependencies: [],
    targets: [
        .executableTarget(
            name: "SnekVisionTracker",
            dependencies: [],
            path: "Sources")
    ]
)

