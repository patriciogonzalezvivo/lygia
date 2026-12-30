#include <metal_stdlib>
using namespace metal;

#include "../../math/translate4d.msl"
#include "../../math/scale4d.msl"
#include "../../math/toMat4.msl"
#include "../../math/rotate2d.msl"
#include "../../math/rotate3d.msl"
#include "../../math/rotate3dX.msl"
#include "../../math/rotate3dY.msl"
#include "../../math/rotate3dZ.msl"
#include "../../math/rotate4d.msl"
#include "../../math/rotate4dX.msl"
#include "../../math/rotate4dY.msl"
#include "../../math/rotate4dZ.msl"
#include "../../math/atan2.msl"
#include "../../math/inverse.msl"
#include "../../space/triTile.msl"
#include "../../space/lookAt.msl"
#include "../../space/perspective.msl"
#include "../../space/view2screenPosition.msl"
#include "../../space/screen2viewPosition.msl"
#include "../../space/xyz2equirect.msl"
#include "../../space/kaleidoscope.msl"
#include "../../sdf/starSDF.msl"
#include "../../sdf/polySDF.msl"
#include "../../sdf/juliaSDF.msl"
#include "../../color/space/lab2lch.msl"
#include "../../color/space/rgb2oklab.msl"
#include "../../color/space/oklab2rgb.msl"
#include "../../color/space/rgb2hcy.msl"
#include "../../color/space/hcy2rgb.msl"
#include "../../color/space/srgb2luma.msl"
#include "../../color/brightnessMatrix.msl"
#include "../../color/tonemap/aces.msl"
#include "../../color/palette/spectral.msl"
#include "../../color/dither.msl"
#include "../../generative/gerstnerWave.msl"
#include "../../distort/pincushion.msl"

constant uint RUNTIME_CASE_COUNT = 38;

kernel void run(
    device float4* out [[buffer(0)]],
    constant float* args [[buffer(1)]],
    constant uint& count [[buffer(2)]]
) {
    if (count != RUNTIME_CASE_COUNT) {
        return;
    }

    // Matrices: column-major layout, full 4x4 inverse, vec *= mat, projection round-trip
    out[0] = translate4d(float3(2.0, 3.0, 4.0)) * float4(args[0], args[2], -args[0], args[0]);
    out[1] = toMat4(float3x3(args[0], 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)) * float4(args[0], 2.0, 3.0, args[0]);
    out[2] = float4(rotate3dY(args[0]) * float3(args[0], 2.0, 3.0), 0.0);

    float4x4 m = translate4d(float3(2.0, -3.0, 5.0)) * toMat4(rotate3dY(args[2])) * scale4d(float3(2.0, 4.0, args[2]));
    out[3] = inverse(m) * float4(5.351886, 5.0, 4.878097, args[0]);

    out[4] = triTile(float2(args[4], args[5]));
    out[5] = float4(lookAt(float3(args[0], args[10], 2.0), float3(0.0, args[0], 0.0)) * float3(args[0], 2.0, 3.0), 0.0);

    float4x4 proj = perspective(args[0], args[19], 0.1, 100.0);
    float3 vp = float3(args[12], -args[9], -2.0);
    float2 screen = view2screenPosition(vp, proj);
    out[6] = float4(screen, 0.0, 0.0);

    float4 clip = proj * float4(vp, 1.0);
    float depth = (clip.z / clip.w) * 0.5 + 0.5;
    out[7] = screen2viewPosition(screen, depth, vp.z, proj);

    // Two-argument atan2 argument order across space, color, and SDFs
    out[8] = float4(xyz2equirect(normalize(float3(args[0], args[2], 2.0))), 0.0, 0.0);
    out[9] = float4(lab2lch(float3(args[13], args[14], args[15])), 0.0);
    out[10] = float4(starSDF(float2(args[6], args[7]), 5, 0.1), 0.0, 0.0, 0.0);
    out[11] = float4(polySDF(float2(args[6], args[7]), 5), 0.0, 0.0, 0.0);
    out[12] = float4(kaleidoscope(float2(args[8], args[5]), 6.0, args[3]), 0.0, 0.0);

    // Color matrices, local const, RGBA overload, new ports, explicit dither st
    float3 oklab = rgb2oklab(float3(args[8], args[9], args[10]));
    out[13] = float4(oklab, 0.0);
    out[14] = float4(oklab2rgb(oklab), 0.0);
    out[15] = brightnessMatrix(args[10]) * float4(args[9], args[12], args[2], args[0]);

    float3 hcy = rgb2hcy(float3(args[11], args[12], args[10]));
    out[16] = float4(hcy, 0.0);
    out[17] = float4(hcy2rgb(hcy), 0.0);

    out[18] = float4(srgb2luma(float4(args[10], args[2], args[8], 0.9)), 0.0, 0.0, 0.0);
    out[19] = float4(tonemapACES(float3(args[2], args[0], 2.0)), 0.0);
    out[20] = float4(spectral(args[2]), 0.0);
    out[21] = float4(dither(float3(args[16]), float2(args[17], args[18])), 0.0);

    // inout thread reference parameters (non-zero initial values to test += accumulation)
    float3 tang = float3(args[0], 0.0, 0.0);
    float3 binorm = float3(0.0, 0.0, args[0]);
    float3 pos = gerstnerWave(float2(args[19], args[11]), float2(args[0], args[2]), args[3], 4.0, args[9], tang, binorm);
    out[22] = float4(pos, 0.0);
    out[23] = float4(tang.x, tang.y, binorm.y, binorm.z);

    // Bug fixes: dynamic pincushion amt=0 (no NaN) + non-zero distortion, juliaSDF center argument
    float2 p0 = pincushion(float2(args[9], args[11]), float2(args[0], args[0]), args[1]);
    float2 p1 = pincushion(float2(args[9], args[11]), float2(16.0, 9.0), args[3]);
    out[24] = float4(p0, p1);

    float j1 = juliaSDF(float2(args[9], args[12]), float2(args[10], args[9]), float2(-args[8], 0.156), args[19]);
    float j2 = juliaSDF(float2(args[7], args[7]), float2(args[2], args[2]), float2(-args[8], 0.156), args[19]);
    out[25] = float4(j1, j2, 0.0, 0.0);

    // Rotation matrix orientation across all 2D, 3D, and 4D helpers (matching GLSL)
    float3 rotAxis = float3(args[0], 2.0, 3.0);
    float3 rotVec3 = float3(args[0], 2.0, 3.0);
    float4 rotVec4 = float4(args[0], 2.0, 3.0, args[0]);
    float3 rotAxisVec3 = float3(2.0, -args[0], args[2]);
    float4 rotAxisVec4 = float4(2.0, -args[0], args[2], args[0]);
    out[26] = float4(rotate2d(args[0]) * float2(args[0], 2.0), 0.0, 0.0);
    out[27] = float4(rotate3d(rotAxis, args[0]) * rotAxisVec3, 0.0);
    out[28] = float4(rotate3dX(args[0]) * rotVec3, 0.0);
    out[29] = float4(rotate3dZ(args[0]) * rotVec3, 0.0);
    out[30] = rotate4d(rotAxis, args[0]) * rotAxisVec4;
    out[31] = rotate4dX(args[0]) * rotVec4;
    out[32] = rotate4dY(args[0]) * rotVec4;
    out[33] = rotate4dZ(args[0]) * rotVec4;

    // math/atan2.msl [0, TAU) wrapper across all four quadrants
    out[34] = float4(
        atan2Custom( args[0],  args[0]),
        atan2Custom(-args[0],  args[0]),
        atan2Custom( args[0], -args[0]),
        atan2Custom(-args[0], -args[0])
    );

    // Scalar dither(float, float2) and float3-overload coverage across all non-texture backends
    float2 ditherSt = float2(args[17], args[18]);
    float3 ditherCol = float3(args[16]);
    out[35] = float4(
        dither(args[16], ditherSt),
        ditherInterleavedGradientNoise(ditherCol, ditherSt).r,
        ditherBayer(ditherCol, ditherSt).r,
        ditherShift(ditherCol, ditherSt).r
    );
    out[36] = float4(
        ditherTriangleNoise(ditherCol, float2(args[1], args[1])).r,
        0.0,
        0.0,
        0.0
    );
    out[37] = float4(
        ditherBlueNoise(ditherCol, ditherSt).r,
        0.0,
        0.0,
        0.0
    );
}
