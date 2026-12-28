/*
contributors: nan
description: |
    Converts the input HDR RGB color into one of 16 debug colors that represent
    the pixel's exposure. When the output is cyan, the input color represents
    middle gray (18% exposure). Every exposure stop above or below middle gray
    causes a color shift.
 
    The relationship between exposures and colors is:
 
    -5EV  - black
    -4EV  - darkest blue
    -3EV  - darker blue
    -2EV  - dark blue
    -1EV  - blue
     OEV  - cyan
    +1EV  - dark green
    +2EV  - green
    +3EV  - yellow
    +4EV  - yellow-orange
    +5EV  - orange
    +6EV  - bright red
    +7EV  - red
    +8EV  - magenta
    +9EV  - purple
    +10EV - white

use: <vec3|vec4> tonemapDebug(<vec3|vec4> x)
*/

#ifndef FNC_TONEMAPDEBUG
#define FNC_TONEMAPDEBUG

// Selecting by comparison instead of indexing an array keeps this valid in GLSL ES 1.00 (WebGL)
vec3 tonemapDebugColor(const int i) {
    if (i == 0) return vec3(0.0, 0.0, 0.0); // black
    if (i == 1) return vec3(0.0, 0.0, 0.1647); // darkest blue
    if (i == 2) return vec3(0.0, 0.0, 0.3647); // darker blue
    if (i == 3) return vec3(0.0, 0.0, 0.6647); // dark blue
    if (i == 4) return vec3(0.0, 0.0, 0.9647); // blue
    if (i == 5) return vec3(0.0, 0.9255, 0.9255); // cyan
    if (i == 6) return vec3(0.0, 0.5647, 0.0); // dark green
    if (i == 7) return vec3(0.0, 0.7843, 0.0); // green
    if (i == 8) return vec3(1.0, 1.0, 0.0); // yellow
    if (i == 9) return vec3(0.90588, 0.75294, 0.0); // yellow-orange
    if (i == 10) return vec3(1.0, 0.5647, 0.0); // orange
    if (i == 11) return vec3(1.0, 0.0, 0.0); // bright red
    if (i == 12) return vec3(0.8392, 0.0, 0.0); // red
    if (i == 13) return vec3(1.0, 0.0, 1.0); // magenta
    if (i == 14) return vec3(0.6, 0.3333, 0.7882); // purple
    return vec3(1.0); // white
}

vec3 tonemapDebug(const vec3 x) {
    // The 5th color (cyan) represents middle gray (18%)
    // Every stop above or below middle gray causes a color shift
    float l = dot(x, vec3(0.21250175, 0.71537574, 0.07212251));
    float v = log2(l / 0.18);
    v = clamp(v + 5.0, 0.0, 15.0);
    int index = int(v);
    return mix(tonemapDebugColor(index), tonemapDebugColor(index + 1), v - float(index));
}
vec4 tonemapDebug(const vec4 x) { return vec4(tonemapDebug(x.rgb), x.a); }

#endif
