#include "../sampler.glsl"
#include "../math/saturate.glsl"
#include "../math/sum.glsl"

/*
contributors: Patricio Gonzalez Vivo
description: "morphological dilation operation. Based on: \n    https://lettier.github.io/3d-game-shaders-for-beginners/dilation.html\n\
    \    https://www.shadertoy.com/view/WsyXWc\n"
use: dilation(<SAMPLER_TYPE> texture, <float2> st, <float2> pixels_scale, <int> passes)
options:
    - SAMPLER_FNC(TEX, UV): optional depending the target version of GLSL (texture2D(...) or texture(...))
    - DILATION_TYPE
    - DILATION_SAMPLE_FNC(TEX, UV)
license:
    - Copyright (c) 2021 Patricio Gonzalez Vivo under Prosperity License - https://prosperitylicense.com/versions/3.0.0
    - Copyright (c) 2021 Patricio Gonzalez Vivo under Patron License - https://lygia.xyz/license
*/

#ifndef DILATION_TYPE
#define DILATION_TYPE float
#endif

#ifndef DILATION_MAX_RADIUS
#define DILATION_MAX_RADIUS 16
#endif

#ifndef DILATION_SAMPLE_FNC
#define DILATION_SAMPLE_FNC(TEX, UV) SAMPLER_FNC(TEX, UV).r
#endif

#ifndef FNC_DILATE
#define FNC_DILATE

DILATION_TYPE dilation(SAMPLER_TYPE tex, vec2 st, vec2 pixel, int radius) {
    float invKR = 1.0 / float(radius);
    DILATION_TYPE acc = DILATION_TYPE(0.0);
    float w = 0.0;

    #if defined(PLATFORM_WEBGL) || (defined(GL_ES) && __VERSION__ < 300)
    // GLSL ES 1.00 only allows constant loop bounds
    for(int i = -DILATION_MAX_RADIUS; i <= DILATION_MAX_RADIUS; ++i) {
        if (i < -radius || i > radius) continue;
        for(int j = -DILATION_MAX_RADIUS; j <= DILATION_MAX_RADIUS; ++j) {
            if (j < -radius || j > radius) continue;
    #else
    for(int i = -radius; i <= radius; ++i) {
        for(int j = -radius; j <= radius; ++j) {
    #endif
            vec2 rxy = vec2(ivec2(i, j));
            vec2 kst = rxy * invKR * 2.0;
            vec2 texOffset = st + rxy * pixel;
            float kernel = saturate(1.0 - dot(kst, kst));
            DILATION_TYPE t = DILATION_SAMPLE_FNC(tex, texOffset);
            DILATION_TYPE v = t + kernel;
            if (sum(v) > sum(acc)) {
                acc = v;
                w = kernel;
            }
        }
    }
    
    return acc - w;
}

#endif