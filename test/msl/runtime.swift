import Foundation
import Metal

struct Case {
    let name: String
    let expected: SIMD4<Float>
    let tol: Float
}

// Runtime inputs passed in a GPU buffer so LLVM cannot constant-fold the kernel.
let runtimeArgs: [Float] = [
    1.0,    // 0: one / angle
    0.0,    // 1: dynamic zero (pincushion amt=0 guard under fast-math)
    0.5,    // 2: half / spectral x / rotation angle
    0.25,   // 3: pincushion amt / kaleidoscope phase / gerstner steepness
    0.35,   // 4: triTile st.x
    0.65,   // 5: triTile st.y / kaleidoscope.y
    0.75,   // 6: SDF st.x
    0.6,    // 7: SDF st.y
    0.8,    // 8: color R / kaleidoscope.x
    0.3,    // 9: color G / pincushion.x / gerstner time
    0.2,    // 10: color B / brightness
    0.7,    // 11: pincushion.y / rgb2hcy R / gerstner uv.y
    0.4,    // 12: rgb2hcy G / viewPos.x
    50.0,   // 13: lab L
    20.0,   // 14: lab a
    40.0,   // 15: lab b
    0.5022, // 16: dither input
    7.0,    // 17: dither st.x
    11.0,   // 18: dither st.y
    1.5,    // 19: perspective aspect / julia r / gerstner uv.x
]

// Provenance: golden values were derived independently in Python directly from
// the mathematical formulas in the corresponding .glsl files (not copied from
// Metal output). Exceptions that verify PR #318 fixes where upstream/main
// .glsl still has the bug:
//   - pincushion(amt=0): avoids 0/0 when amount is 0
//   - juliaSDF(center): subtracts center instead of hardcoded 0.5
let cases: [Case] = [
    Case(name: "translate4d",         expected: SIMD4(3.0, 3.5, 3.0, 1.0),                    tol: 1e-5),
    Case(name: "toMat4",              expected: SIMD4(30.0, 36.0, 42.0, 1.0),                 tol: 1e-5),
    Case(name: "rotate3dY",           expected: SIMD4(3.064715, 2.0, 0.779436, 0.0),          tol: 1e-4),
    Case(name: "inverse",             expected: SIMD4(1.5, 2.0, 3.0, 1.0),                    tol: 1e-4),
    Case(name: "triTile",             expected: SIMD4(0.025278, 0.249445, -1.0, 0.0),         tol: 1e-4),
    Case(name: "lookAt",              expected: SIMD4(2.151051, 2.259309, 2.066035, 0.0),     tol: 1e-4),
    Case(name: "view2screenPosition", expected: SIMD4(0.622033, 0.362713, 0.0, 0.0),          tol: 1e-4),
    Case(name: "screen2viewPosition", expected: SIMD4(0.4, -0.3, -2.0, 1.0),                  tol: 1e-4),
    Case(name: "xyz2equirect",        expected: SIMD4(0.676208, 0.570024, 0.0, 0.0),          tol: 1e-4),
    Case(name: "lab2lch",             expected: SIMD4(50.0, 44.721360, 63.434949, 0.0),       tol: 1e-3),
    Case(name: "starSDF",             expected: SIMD4(0.344720, 0.0, 0.0, 0.0),               tol: 1e-4),
    Case(name: "polySDF",             expected: SIMD4(0.455696, 0.0, 0.0, 0.0),               tol: 1e-4),
    Case(name: "kaleidoscope",        expected: SIMD4(0.753563, 0.719558, 0.0, 0.0),          tol: 1e-4),
    Case(name: "rgb2oklab",           expected: SIMD4(0.746878, 0.083904, 0.065242, 0.0),     tol: 1e-4),
    Case(name: "oklab2rgb",           expected: SIMD4(0.8, 0.3, 0.2, 0.0),                    tol: 1e-4),
    Case(name: "brightnessMatrix",    expected: SIMD4(0.5, 0.6, 0.7, 1.0),                    tol: 1e-5),
    Case(name: "rgb2hcy",             expected: SIMD4(0.066667, 0.571643, 0.4669, 0.0),       tol: 1e-4),
    Case(name: "hcy2rgb",             expected: SIMD4(0.7, 0.4, 0.2, 0.0),                    tol: 1e-4),
    Case(name: "srgb2luma(float4)",   expected: SIMD4(0.4445, 0.0, 0.0, 0.0),                 tol: 1e-4),
    Case(name: "tonemapACES",         expected: SIMD4(0.616307, 0.803797, 0.914855, 0.0),     tol: 1e-4),
    Case(name: "spectral",            expected: SIMD4(0.673365, 0.901989, 0.200246, 0.0),     tol: 1e-4),
    Case(name: "dither",              expected: SIMD4(0.5, 0.50390625, 0.50390625, 0.0),      tol: 1e-5),
    Case(name: "gerstnerWave(pos)",   expected: SIMD4(0.021085, 0.157399, 0.010542, 0.0),     tol: 1e-4),
    Case(name: "gerstnerWave(inout)", expected: SIMD4(0.802206, 0.033120, 0.016560, 0.950552), tol: 1e-4),
    Case(name: "pincushion",          expected: SIMD4(0.3, 0.7, 0.369768, 0.984753),          tol: 1e-4),
    Case(name: "juliaSDF(center)",    expected: SIMD4(0.948, 0.948, 0.0, 0.0),                tol: 1e-5),
    Case(name: "rotate2d",            expected: SIMD4(-1.142640, 1.922076, 0.0, 0.0),         tol: 1e-4),
    Case(name: "rotate3d",            expected: SIMD4(2.029428, 0.795114, -0.706552, 0.0),    tol: 1e-4),
    Case(name: "rotate3dX",           expected: SIMD4(1.0, -1.443808, 3.303849, 0.0),         tol: 1e-4),
    Case(name: "rotate3dZ",           expected: SIMD4(-1.142640, 1.922076, 3.0, 0.0),         tol: 1e-4),
    Case(name: "rotate4d",            expected: SIMD4(2.029428, 0.795114, -0.706552, 1.0),    tol: 1e-4),
    Case(name: "rotate4dX",           expected: SIMD4(1.0, -1.443808, 3.303849, 1.0),         tol: 1e-4),
    Case(name: "rotate4dY",           expected: SIMD4(3.064715, 2.0, 0.779436, 1.0),          tol: 1e-4),
    Case(name: "rotate4dZ",           expected: SIMD4(-1.142640, 1.922076, 3.0, 1.0),         tol: 1e-4),
    Case(name: "atan2Custom",         expected: SIMD4(3.926991, 2.356194, 5.497787, 0.785398), tol: 1e-4),
    Case(name: "dither(scalar+3)",    expected: SIMD4(0.5, 0.498039, 0.50390625, 0.5),         tol: 1e-4),
    Case(name: "dither(triangle)",    expected: SIMD4(0.494118, 0.0, 0.0, 0.0),                tol: 1e-4),
    // blueNoise's 1/(1e-6*p.x*p.y + 1e-5) hash varies with float32 fast-math reciprocal rounding,
    // so check that the output lands on an adjacent 8-bit quantization level (128/256 or 129/256).
    Case(name: "dither(blueNoise)",   expected: SIMD4(0.501953, 0.0, 0.0, 0.0),                tol: 2e-3),
]

guard CommandLine.arguments.count == 2 else {
    fputs("usage: runtime <path/to/runtime.metallib>\n", stderr)
    exit(2)
}

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    fputs("error: no Metal device available\n", stderr)
    exit(2)
}

do {
    let library = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
    guard let fn = library.makeFunction(name: "run") else {
        fputs("error: kernel 'run' not found in metallib\n", stderr)
        exit(2)
    }

    let pipeline = try device.makeComputePipelineState(function: fn)
    let outByteLength = cases.count * MemoryLayout<SIMD4<Float>>.stride
    let argsByteLength = runtimeArgs.count * MemoryLayout<Float>.stride
    var caseCount = UInt32(cases.count)

    guard let outBuffer = device.makeBuffer(length: outByteLength, options: .storageModeShared),
          let argsBuffer = device.makeBuffer(bytes: runtimeArgs, length: argsByteLength, options: .storageModeShared),
          let cmd = queue.makeCommandBuffer(),
          let enc = cmd.makeComputeCommandEncoder() else {
        fputs("error: failed to allocate Metal resources\n", stderr)
        exit(2)
    }

    // Poison output with NaN so unwritten slots/lanes fail loudly.
    let outPtr = outBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: cases.count)
    for i in 0..<cases.count {
        outPtr[i] = SIMD4<Float>(repeating: .nan)
    }

    enc.setComputePipelineState(pipeline)
    enc.setBuffer(outBuffer, offset: 0, index: 0)
    enc.setBuffer(argsBuffer, offset: 0, index: 1)
    enc.setBytes(&caseCount, length: MemoryLayout<UInt32>.size, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    if cmd.status != .completed {
        let msg = cmd.error?.localizedDescription ?? "status \(cmd.status.rawValue)"
        fputs("error: GPU execution failed: \(msg)\n", stderr)
        exit(2)
    }

    var failed = 0
    for (i, c) in cases.enumerated() {
        let got = outPtr[i]
        let exp = c.expected
        let ok = (0..<4).allSatisfy { k in abs(got[k] - exp[k]) <= c.tol }
        if !ok {
            print("FAIL [\(i)] \(c.name): got \(got), expected \(exp) (tol \(c.tol))")
            failed += 1
        }
    }

    let passed = cases.count - failed
    print("MSL runtime (\(device.name)): \(passed)/\(cases.count) passed")
    exit(failed == 0 ? 0 : 1)
} catch {
    fputs("error: \(error.localizedDescription)\n", stderr)
    exit(2)
}
