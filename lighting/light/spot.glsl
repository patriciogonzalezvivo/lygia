/*
contributors: Patricio Gonzalez Vivo
description: Calculate spot light
use: lightSpot(<vec3> _diffuseColor, <vec3> _specularColor, <vec3> _N, <vec3> _V, <float> _NoV, <float> _f0, out <vec3> _diffuse, out <vec3> _specular)
options:
    - DIFFUSE_FNC: diffuseOrenNayar, diffuseBurley, diffuseLambert (default)
    - SURFACE_POSITION: in glslViewer is v_position
    - LIGHT_POSITION: in glslViewer is u_light
    - LIGHT_COLOR: in glslViewer is u_lightColor
    - LIGHT_INTENSITY: in glslViewer is  u_lightIntensity
    - LIGHT_DIRECTION: direction the spot points to (default vec3(0.0, -1.0, 0.0))
    - LIGHT_SPOT_CUTOFF: cone angle in degrees (default 30.0)
    - LIGHT_SPOT_FACTOR: soft edge width in degrees (default 5.0)
    - LIGHT_SPOT_DISTANCE: falloff radius (default 100.0)
license:
    - Copyright (c) 2021 Patricio Gonzalez Vivo under Prosperity License - https://prosperitylicense.com/versions/3.0.0
    - Copyright (c) 2021 Patricio Gonzalez Vivo under Patron License - https://lygia.xyz/license
*/

#include "../specular.glsl"
#include "../diffuse.glsl"
#include "falloff.glsl"

#ifndef SURFACE_POSITION
#define SURFACE_POSITION vec3(0.0, 0.0, 0.0)
#endif

#ifndef LIGHT_POSITION
#define LIGHT_POSITION vec3(0.0, 10.0, -50.0)
#endif

#ifndef LIGHT_COLOR
#define LIGHT_COLOR vec3(0.5)
#endif

#ifndef LIGHT_INTENSITY
#define LIGHT_INTENSITY 1.0
#endif

#ifndef LIGHT_DIRECTION
#define LIGHT_DIRECTION vec3(0.0, -1.0, 0.0)
#endif

#ifndef LIGHT_SPOT_CUTOFF
#define LIGHT_SPOT_CUTOFF 30.0
#endif

#ifndef LIGHT_SPOT_FACTOR
#define LIGHT_SPOT_FACTOR 5.0
#endif

#ifndef LIGHT_SPOT_DISTANCE
#define LIGHT_SPOT_DISTANCE 100.0
#endif

#ifndef FNC_LIGHT_SPOT
#define FNC_LIGHT_SPOT

void lightSpot(const in vec3 _diffuseColor, const in vec3 _specularColor, const in vec3 _N, const in vec3 _V, const in float _NoV, const in float _roughness, const in float _f0, out vec3 _diffuse, out vec3 _specular) {
    vec3 toLight = LIGHT_POSITION - (SURFACE_POSITION).xyz;
    float toLightLength = length(toLight);
    vec3 s = toLight/toLightLength;

    float angle = acos(dot(-s, normalize(LIGHT_DIRECTION)));
    float cutoff1 = radians(clamp(LIGHT_SPOT_CUTOFF - max(LIGHT_SPOT_FACTOR, 0.01), 0.0, 89.9));
    float cutoff2 = radians(clamp(LIGHT_SPOT_CUTOFF, 0.0, 90.0));
    if (angle < cutoff2) {
        vec3 H = normalize(s + _V);
        float NoL = saturate(dot(_N, s));
        float NoH = saturate(dot(_N, H));
        float dif = diffuseOrenNayar(s, _N, _V, _NoV, NoL, _roughness);
        float fall = falloff(toLightLength, LIGHT_SPOT_DISTANCE);
        vec3 spec = specularCookTorrance(s, _N, H, _NoV, NoL, NoH, _roughness, _specularColor);
        float cone = smoothstep(cutoff2, cutoff1, angle);
        _diffuse = LIGHT_INTENSITY * (_diffuseColor * LIGHT_COLOR * dif * fall) * cone;
        _specular = LIGHT_INTENSITY * (LIGHT_COLOR * spec * fall) * cone;
    }
    else {
        _diffuse = vec3(0.0);
        _specular = vec3(0.0);
    }
}

#endif