# METAL version

Metal support is currently highly experimental and very work in progress.

Every `*.msl` file is compiled by CI (for macOS and iOS), both on its own and all together in a single translation unit, and a small compute kernel checks runtime outputs for a set of core functions against expected GLSL reference values. Run the same checks locally on macOS with:

```sh
pnpm test:msl                              # all checks below
test/msl/compile.sh                        # every *.msl file (macOS SDK)
METAL_SDK=iphoneos test/msl/compile.sh     # every *.msl file (iOS SDK)
test/msl/compile.sh sdf/*.msl              # just some
test/msl/runtime.sh                        # GPU runtime checks
```

LYGIA files don't include the Metal standard library themselves, so include it before any of them:

```cpp
#include <metal_stdlib>
using namespace metal;

#include "lygia/sdf/starSDF.msl"
#include "lygia/space/kaleidoscope.msl"
```

## Porting Progress

- [ ] Animation
- [x] Blend
- [ ] Color 
  - [x] Blend
  - [x] Dither (not fully vetted / just spot checked)
  - [ ] Palette (spectral, macbeth and spyder done)
  - [x] Levels
  - [x] Space
  - [x] Tonemap
- [x] Distort
- [x] Draw - (not fully vetted / just spot checked)
- [ ] Filters
    - [x] Gaussian Blur
    - [x] Box 2d 
- [x] Generative (not fully vetted / just spot checked)
- [ ] Geometry
- [ ] Lighting 
- [x] Math - (not fully vetted / just spot checked)
- [ ] Morphological
- [ ] Sample (clamp2edge and nearest done)
- [x] Sampler
- [x] SDF - (not fully vetted / just spot checked)
- [ ] Space

## Porting Methodology

`test/msl/glsl2msl.py path/to/file.glsl` does a first pass of the steps below. Always review its output and run `test/msl/compile.sh` on it. Note that the CI converter check only verifies that converted fixtures compile; it does not check semantic or numerical correctness.

- dupe `*.glsl` files -> and rename them to `*.msl`
- find replace `.glsl` -> `.msl` and ensure you repeat the above for imports
- find replace `vec2` -> `float2`
- find replace `vec3` -> `float3`
- find replace `vec4` -> `float4`
- find replace `matN` -> `floatNxN`. Avoid spelling it `matrix<float, N, N>`: `draw/matrix.msl` defines a `matrix()` function, which makes that spelling ambiguous
- find replace two-argument `atan(y, x)` -> `atan2(y, x)`
- find replace `in ` function argument keyword -> `` as metal doesn't have the in function keyword
- find `inout` and determine which thread local memory keyword should replace it, and make it a reference
- ensure `const` is only used within functions, `constant` must be used for global scoped constants
- make sure every `#ifndef FNC_*` include guard is followed by its `#define`

## Things to look out for

- **Multiple `.metal` files in one target (non-`inline` limitation):** Most of LYGIA's Metal functions are currently plain (non-`inline`) definitions. When two `.metal` files in the same target include the same `.msl` header and link into a single metallib (for example, an Xcode target's `default.metallib` used by SwiftUI `ShaderLibrary` or RealityKit `CustomMaterial`), linking fails with duplicate symbols. This is tracked in [#322](https://github.com/patriciogonzalezvivo/lygia/issues/322). As a workaround, wrap LYGIA `#include`s in an anonymous `namespace { ... }` in each `.metal` file (note that types defined inside an anonymous namespace are local to that translation unit), or compile each shader into its own library.
- Metal does not have the same basic math functions signatures as GLSL. We are adding all the polyfill functions in the `math/` folder.
- Texture precision and filtering.
  - Added `SAMPLER_TYPE` which specifies the texture precisions. Defaults to `texture2d<float>`
  - This means your texture definition must match the default `float` precision, or you will need to override `SAMPLER_TYPE`
  - Added `SAMPLER` which specifies the Metal sampler object. Defaults to `sampler( min_filter::linear, mag_filter::linear )`

- Metal already has a native `atan2(y, x)` in `[-PI, PI]`, equivalent to GLSL's two-argument `atan(y, x)`. LYGIA's GLSL `atan2` (with a `[0, TAU)` range) can't be redefined as `atan2` without making every call ambiguous, so `math/atan2.msl` provides `atan2Custom(y, x)` (matching `math/atan2.wesl`).
- **OpenGL clip-space Z convention:** `space/perspective.msl` and `space/orthographic.msl` preserve GLSL/OpenGL's `[-1, 1]` clip-space Z range rather than Metal's `[0, 1]` NDC depth range. Remap depth or use a `[0, 1]` projection matrix if passing them directly into a Metal render pipeline.
- Metal has no global uniforms, textures or `gl_FragCoord`, and library functions can't see the entry point's arguments. So:
  - functions that default to `gl_FragCoord` in GLSL (e.g. dithering) only have overloads taking the coordinate explicitly. Pass the `[[position]]` coords from your main shader.
  - functions that default to a uniform in GLSL (e.g. `u_projectionMatrix`) take it as an explicit argument. The overload without it only exists when you `#define` the option (e.g. `CAMERA_PROJECTION_MATRIX`) to something in scope. See `space/view2screenPosition.msl`.

## Things not yet done

- Porting the modules still missing above. Lighting and sample depend heavily on GLSL global uniforms and textures (`LIGHT_*`, `SCENE_*`), so they need the explicit-argument approach above rather than a straight translation.
