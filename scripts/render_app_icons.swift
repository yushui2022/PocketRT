#!/usr/bin/env swift
// Renders razor-sharp, optically centered PocketRT Kangaroo app icons (PNG, sRGB opaque)
// directly from the official docs/assets/pocketrt-icon.svg cubic Bezier geometry.
//
// Usage: swift scripts/render_app_icons.swift <output_png> <size_px> [--transparent]

import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

func buildKangarooPath() -> CGMutablePath {
    let p = CGMutablePath()

    // 1. Aerodynamic tapered kangaroo tail
    p.move(to: CGPoint(x: 73.5, y: 75.5))
    p.addCurve(to: CGPoint(x: 13.0, y: 92.5), control1: CGPoint(x: 57.5, y: 91.5), control2: CGPoint(x: 35.5, y: 99.5))
    p.addCurve(to: CGPoint(x: 2.0, y: 79.8),  control1: CGPoint(x: 6.5,  y: 90.5), control2: CGPoint(x: 2.5,  y: 85.2))
    p.addCurve(to: CGPoint(x: 22.5, y: 82.6), control1: CGPoint(x: 7.5,  y: 82.8), control2: CGPoint(x: 14.5, y: 84.0))
    p.addCurve(to: CGPoint(x: 67.8, y: 53.0), control1: CGPoint(x: 39.5, y: 79.8), control2: CGPoint(x: 55.2, y: 69.5))
    p.addCurve(to: CGPoint(x: 73.5, y: 75.5), control1: CGPoint(x: 67.0, y: 61.8), control2: CGPoint(x: 69.2, y: 69.8))
    p.closeSubpath()

    // 2. Sculpted leaping body, swept ears & snout
    p.move(to: CGPoint(x: 72.5, y: 50.2))
    p.addCurve(to: CGPoint(x: 114.5, y: 30.5), control1: CGPoint(x: 83.5,  y: 38.2), control2: CGPoint(x: 98.5,  y: 32.2))
    p.addCurve(to: CGPoint(x: 123.0, y: 15.8), control1: CGPoint(x: 119.5, y: 26.5), control2: CGPoint(x: 122.5, y: 20.8))
    p.addCurve(to: CGPoint(x: 115.0, y: 2.2),  control1: CGPoint(x: 118.4, y: 10.2), control2: CGPoint(x: 114.0, y: 4.8))
    p.addCurve(to: CGPoint(x: 127.5, y: 11.8), control1: CGPoint(x: 116.5, y: 0.2),  control2: CGPoint(x: 122.0, y: 2.8))
    p.addCurve(to: CGPoint(x: 134.0, y: 2.2),  control1: CGPoint(x: 128.5, y: 5.2),  control2: CGPoint(x: 131.0, y: 1.2))
    p.addCurve(to: CGPoint(x: 135.5, y: 18.8), control1: CGPoint(x: 136.5, y: 3.2),  control2: CGPoint(x: 137.0, y: 9.8))
    p.addCurve(to: CGPoint(x: 158.0, y: 28.2), control1: CGPoint(x: 143.5, y: 20.2), control2: CGPoint(x: 151.5, y: 23.8))
    p.addCurve(to: CGPoint(x: 156.2, y: 34.6), control1: CGPoint(x: 160.0, y: 29.8), control2: CGPoint(x: 159.4, y: 33.4))
    p.addCurve(to: CGPoint(x: 137.8, y: 36.2), control1: CGPoint(x: 150.6, y: 36.8), control2: CGPoint(x: 143.6, y: 36.8))
    p.addCurve(to: CGPoint(x: 130.0, y: 57.2), control1: CGPoint(x: 134.2, y: 42.4), control2: CGPoint(x: 131.6, y: 49.4))
    p.addCurve(to: CGPoint(x: 99.5,  y: 86.2), control1: CGPoint(x: 127.4, y: 71.4), control2: CGPoint(x: 116.2, y: 82.8))
    p.addCurve(to: CGPoint(x: 70.2,  y: 67.8), control1: CGPoint(x: 84.5,  y: 89.2), control2: CGPoint(x: 71.8,  y: 81.8))
    p.addCurve(to: CGPoint(x: 72.5,  y: 50.2), control1: CGPoint(x: 69.4,  y: 61.2), control2: CGPoint(x: 70.4,  y: 55.0))
    p.closeSubpath()

    // Eye cutout (even-odd)
    p.addEllipse(in: CGRect(x: 142.0 - 3.4, y: 27.8 - 3.4, width: 6.8, height: 6.8))

    // Tapered pocket pouch arc cutout (even-odd)
    p.move(to: CGPoint(x: 120.8, y: 57.4))
    p.addCurve(to: CGPoint(x: 93.0,  y: 78.4), control1: CGPoint(x: 116.0, y: 69.0), control2: CGPoint(x: 106.2, y: 76.4))
    p.addCurve(to: CGPoint(x: 117.0, y: 57.0), control1: CGPoint(x: 96.8,  y: 75.5), control2: CGPoint(x: 108.4, y: 71.2))
    p.addCurve(to: CGPoint(x: 120.8, y: 57.4), control1: CGPoint(x: 118.2, y: 55.0), control2: CGPoint(x: 121.4, y: 55.6))
    p.closeSubpath()

    // 3. Neat bent forepaw
    p.move(to: CGPoint(x: 134.2, y: 47.4))
    p.addLine(to: CGPoint(x: 146.2, y: 51.4))
    p.addCurve(to: CGPoint(x: 148.0, y: 56.8), control1: CGPoint(x: 148.8, y: 52.2), control2: CGPoint(x: 149.4, y: 54.6))
    p.addLine(to: CGPoint(x: 143.2, y: 63.4))
    p.addCurve(to: CGPoint(x: 139.8, y: 62.0), control1: CGPoint(x: 142.0, y: 65.0), control2: CGPoint(x: 139.4, y: 64.2))
    p.addLine(to: CGPoint(x: 141.6, y: 56.2))
    p.addLine(to: CGPoint(x: 132.6, y: 54.4))
    p.closeSubpath()

    // 4. Athletic leaping hind leg & streamlined foot
    p.move(to: CGPoint(x: 94.0, y: 91.8))
    p.addCurve(to: CGPoint(x: 107.6, y: 98.8), control1: CGPoint(x: 103.0, y: 90.2), control2: CGPoint(x: 110.5, y: 93.8))
    p.addLine(to: CGPoint(x: 95.8, y: 108.4))
    p.addLine(to: CGPoint(x: 124.2, y: 109.2))
    p.addCurve(to: CGPoint(x: 124.0, y: 114.2), control1: CGPoint(x: 127.6, y: 109.3), control2: CGPoint(x: 128.0, y: 113.6))
    p.addLine(to: CGPoint(x: 83.2, y: 114.2))
    p.addCurve(to: CGPoint(x: 78.8, y: 104.6), control1: CGPoint(x: 77.2, y: 114.2), control2: CGPoint(x: 74.8, y: 109.2))
    p.addLine(to: CGPoint(x: 91.6, y: 92.6))
    p.addCurve(to: CGPoint(x: 94.0, y: 91.8), control1: CGPoint(x: 92.3, y: 92.0), control2: CGPoint(x: 93.2, y: 91.9))
    p.closeSubpath()

    return p
}

let args = CommandLine.arguments
guard args.count >= 3, let sizeInt = Int(args[2]), sizeInt >= 16 else {
    fputs("Usage: swift scripts/render_app_icons.swift <output_png> <size_px> [--transparent]\n", stderr)
    exit(1)
}
let outPath = args[1]
let transparent = args.contains("--transparent")
let S = CGFloat(sizeInt)

let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
let bitmapInfo: UInt32 = transparent
    ? CGImageAlphaInfo.premultipliedLast.rawValue
    : CGImageAlphaInfo.noneSkipLast.rawValue

guard let ctx = CGContext(
    data: nil,
    width: sizeInt,
    height: sizeInt,
    bitsPerComponent: 8,
    bytesPerRow: 0,
    space: colorSpace,
    bitmapInfo: bitmapInfo
) else {
    fputs("Failed to create CGContext\n", stderr)
    exit(1)
}

ctx.setAllowsAntialiasing(true)
ctx.setShouldAntialias(true)
ctx.interpolationQuality = .high

// Flip to SVG Y-down coordinate space
ctx.translateBy(x: 0, y: S)
ctx.scaleBy(x: 1, y: -1)

if !transparent {
    // Enterprise Light porcelain-white full-bleed backdrop (#FFFFFF -> #F1F4F8)
    let bgColors = [
        CGColor(colorSpace: colorSpace, components: [1.000, 1.000, 1.000, 1.0])!,
        CGColor(colorSpace: colorSpace, components: [0.945, 0.957, 0.973, 1.0])!
    ] as CFArray
    if let grad = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 1.0]) {
        ctx.drawRadialGradient(
            grad,
            startCenter: CGPoint(x: S * 0.48, y: S * 0.36),
            startRadius: 0,
            endCenter: CGPoint(x: S * 0.5, y: S * 0.5),
            endRadius: S * 0.78,
            options: [.drawsBeforeStartLocation, .drawsAfterEndLocation]
        )
    }
}

// Optically center kangaroo inside safe zone (74% width for opaque app icon, 56% for adaptive foreground)
let widthFrac: CGFloat = transparent ? 0.56 : 0.74
let scale = (S * widthFrac) / 157.4
let midX: CGFloat = 80.7
let midY: CGFloat = 57.85

ctx.saveGState()
ctx.translateBy(x: S * 0.50 - midX * scale, y: S * 0.505 - midY * scale)
ctx.scaleBy(x: scale, y: scale)

let path = buildKangarooPath()
ctx.addPath(path)
ctx.clip(using: .evenOdd)

// Signature PocketRT terracotta gradient (#C6502A -> #A43A1C)
let brandColors = [
    CGColor(colorSpace: colorSpace, components: [0.776, 0.314, 0.165, 1.0])!,
    CGColor(colorSpace: colorSpace, components: [0.643, 0.227, 0.110, 1.0])!
] as CFArray
if let grad = CGGradient(colorsSpace: colorSpace, colors: brandColors, locations: [0.0, 1.0]) {
    ctx.drawLinearGradient(
        grad,
        start: CGPoint(x: 90, y: 0),
        end: CGPoint(x: 80, y: 118),
        options: [.drawsBeforeStartLocation, .drawsAfterEndLocation]
    )
}
ctx.restoreGState()

guard let image = ctx.makeImage() else {
    fputs("Failed to render CGImage\n", stderr)
    exit(1)
}
let outURL = URL(fileURLWithPath: outPath)
try? FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
guard let dest = CGImageDestinationCreateWithURL(outURL as CFURL, UTType.png.identifier as CFString, 1, nil) else {
    fputs("Failed to create PNG destination\n", stderr)
    exit(1)
}
CGImageDestinationAddImage(dest, image, nil)
guard CGImageDestinationFinalize(dest) else {
    fputs("Failed to write PNG\n", stderr)
    exit(1)
}
