# AGENTS.md — LYGIA

LYGIA is a granular, multi-language shader library: one function per file, resolved with `#include` (GLSL/HLSL/Metal/CUDA/WGSL) or `import` (WESL). This file tells an agent how to **use** it and how to **contribute** to it.

Languages and extensions: GLSL `.glsl` (reference implementation), HLSL `.hlsl`, Metal `.msl`, CUDA `.cuh`, WGSL `.wgsl`, WESL `.wesl`.

---

## 1. Layout

```
lygia/
  animation/ color/ distort/ draw/ filter/ generative/ geometry/ lighting/
  math/ morphological/ sample/ sdf/ simulate/ space/     <- function categories
  math.glsl sample.glsl sdf.glsl ... (+ .hlsl/.msl/.wgsl/.cuh)   <- umbrella files that include a whole folder
  sampler.glsl      <- defines default SAMPLER_TYPE / SAMPLER_FNC
  version.glsl      <- LYGIA_VERSION_MAJOR/MINOR/PATCH
  test/             <- vitest + wgsl-test suites (WESL/WGSL only, see §5)
  dist/             <- generated bundles. Never edit by hand.
  bundle.py prune.py  CMakeLists.txt  package.json  wesl.toml
  CONTRIBUTE.md DESIGN.md README*.md
```

Categories: `math` (constants, scalar/vector utils), `space` (UV transforms, projections), `color` (spaces, blend, palettes, tonemap, dither), `animation` (easing), `generative` (random, noise, fbm, voronoi...), `sdf` (distance functions), `draw` (shapes, stroke, fill, digits, char), `sample` (sampling helpers), `filter` (blur, median, edge...), `distort`, `lighting` (PBR, IBL, raymarching, atmosphere, shadows), `geometry` (aabb, triangle, intersections), `morphological`, `simulate` (grayscott, fluid, ripple...).

Rules of the layout:
- **One function (and its overloads) per file; file name == function name** (`math/mirror.glsl` → `mirror()`).
- A file `foo.glsl` next to a folder `foo/` is an **umbrella** that includes `foo/*.glsl` (e.g. `color/blend.glsl` → `color/blend/*.glsl`).
- The same relative path exists per language with a different extension. Not every function exists in every language (see §4).

---

## 2. Using LYGIA

### 2.1 GLSL
```glsl
#ifdef GL_ES
precision mediump float;
#endif
uniform vec2 u_resolution;

#include "lygia/space/ratio.glsl"
#include "lygia/draw/circle.glsl"

void main(void) {
    vec2 st = ratio(gl_FragCoord.xy / u_resolution, u_resolution);
    gl_FragColor = vec4(vec3(circle(st, 0.5)), 1.0);
}
```
- `#include` is **not** core GLSL; the host must resolve it. Paths are written `"lygia/<category>/<file>.glsl"` and resolved relative to the project root (e.g. `glslViewer -I.`), or via:
  - local clone / git submodule: `git submodule add https://github.com/patriciogonzalezvivo/lygia.git`
  - npm: `npm i lygia` (+ vite-plugin-glsl / esbuild-plugin-glsl-include / webpack-glsl-loader)
  - server: `<script src="https://lygia.xyz/resolve.js">` → `resolveLygia(src)` / `resolveLygiaAsync(src)`; versions: `#include "lygia/v1.2.1/math/decimation.glsl"`
  - glslViewer, vera (`ops/fs.cpp`), p5/three/OF/Unity/etc. integrations (see README.md).
- Includes are idempotent (guarded), so including the same file twice is safe.
- **Always include what you use.** Never rely on transitive includes of another file.
- Many functions are templated with `#define`s that **must be set before the include**:
  ```glsl
  #define SAMPLER_FNC(TEX, UV) texture2D(TEX, UV)   // or texture() on GLSL >= 300
  #define GAUSSIANBLUR_2D                           // function-specific option
  #include "lygia/filter/gaussianBlur.glsl"
  ```
  The available options of each file are listed in its header (`options:`). Option names are prefixed with the function name in upper case.
- Default sampling: `SAMPLER_TYPE` (`sampler2D`) and `SAMPLER_FNC(TEX,UV)` come from `sampler.glsl` and follow `__VERSION__` (`texture()` if >= 300, else `texture2D()`). Override before including.
- Lighting needs `#define`s describing the scene (`SURFACE_POSITION`, `CAMERA_POSITION`, `LIGHT_DIRECTION|LIGHT_POSITION`, `LIGHT_COLOR`, `IBL_LUMINANCE`, `SHADING_MODEL_*`, `SCENE_*`, `RAYMARCH_*`, `ATMOSPHERE_*`, ...). Read the header of `lighting/pbr.glsl`, `lighting/raymarch.glsl`, `lighting/atmosphere.glsl`, etc. Working references live in the `lygia_examples` repo (§6).
- Find a function's signature in its header `use:` line; read `description:`, `options:`, `notes:` before calling.
- Colors: LYGIA assumes **linear** colour in lighting; convert with `color/space/gamma2linear.glsl` / `linear2gamma.glsl` at I/O boundaries. XYZ is on a **0–1** scale (not 0–100) across all `xyz2*/…2xyz` converters.

### 2.2 HLSL
Same shape, `float2/float3/float4`, `frac`, `lerp`, `#include "lygia/color/space/hsl2rgb.hlsl"`. Texture sampling templated via `SAMPLER_FNC`/`SAMPLER_TYPE` defines in the file header. Include path resolution is up to the engine (Unity/Unreal examples in README.md).

### 2.3 Metal (`.msl`) — experimental
- GLSL → MSL port conventions (README_METAL.md): `vecN→floatN`, `matN→matrix<float,N,N>`, no `in` keyword, `inout` → reference with address-space keyword, `const` only inside functions, `constant` for globals.
- Texture params use `SAMPLER_TYPE` (default `texture2d<float>`) and `SAMPLER` (default `sampler(min_filter::linear, mag_filter::linear)`); override before including.
- No `gl_FragCoord`: use the variants that take `[[position]]` coords from your entry point. `atan`/`atan2` signatures differ from GLSL.

### 2.4 CUDA (`.cuh`)
Functions are `inline __device__ __host__`, built on `float2/3/4`, `math/make.cuh`, `math/operations.cuh` (GLSL-style vector operators), `frac`, `mod`. Float literals need the `f` suffix (`2.0f`). Language lead: help wanted.

### 2.5 WGSL (`.wgsl`)
- **No overloading in WGSL**, so names carry a size suffix (DESIGN.md):
  - scalar in/out: `random(p: f32) -> f32`
  - consistent scalar return, vector arg: suffix = arg size: `random2(vec2f)`, `random3(vec3f)`, `random4(vec4f)` → `f32`
  - vector return: two digits, **return size then arg size**: `random21(f32)`, `random22(vec2f)`, `random32(vec2f)->vec3f`, `random43(vec3f)->vec4f`
- LYGIA's WGSL files use `#include "x.wgsl"` (a preprocessor/bundler step is required — e.g. the `dist/` bundles or your own resolver).
- Modulo is `%` (not `mod()`), constants are `let`/`const`, no implicit scalar→vector broadcasting in all positions: write explicit `vec3f(x)`.

### 2.6 WESL (`.wesl`) — recommended way to use LYGIA on WebGPU
WESL is a superset of WGSL with imports and conditional compilation (see README_WebGPU.md, README_WESL.md).
```rs
import lygia::color::space::hsl2rgb::hsl2rgb;      // path::to::file::function
fn f() -> f32 { return lygia::math::consts::PI; }  // inline reference also works
```
- Install: `npm i lygia` (≈500+ functions/constants, tree-shaken automatically). Link at runtime (`?link` + `link()` from `wesl`) or statically (`?static`); `wesl-link` CLI or Rust tooling also work.
- Directory hierarchy → `::`. File names cannot start with a digit or be a WGSL/WESL keyword.
- Conditional compilation: `@if`, `@else` and friends (see the WESL conditional-translation spec); set at build or run time.
- Variants of the same function for different types (e.g. `f32` and `vec3f`) go in the **same** `.wesl` file.

---

## 3. File anatomy (all languages)

```glsl
#include "dep1.glsl"          // includes at TOP (before the header), sibling-relative
#include "../math/dep2.glsl"

/*
contributors: <FULL NAME>
description: [DESCRIPTION + URL]
use: <vec2> myFunc(<vec2> st, <float> x [, <float> y])
options:
    - MYFUNC_TYPE
    - MYFUNC_SAMPLER_FNC(TEX, UV)
notes:
    - MYFUNC_TYPE is not supported on WGSL.
examples:
    - https://raw.githubusercontent.com/patriciogonzalezvivo/lygia_examples/main/<name>.frag
license:
    - Copyright (c) 2021 Patricio Gonzalez Vivo under Prosperity License - https://prosperitylicense.com/versions/3.0.0
    - Copyright (c) 2021 Patricio Gonzalez Vivo under Patron License - https://lygia.xyz/license
*/

#ifndef MYFUNC_SAMPLER_FNC
#define MYFUNC_SAMPLER_FNC(TEX, UV) SAMPLER_FNC(TEX, UV)
#endif

#ifndef FNC_MYFUNC            // FNC_<UPPERCASE NAME> — unique per function
#define FNC_MYFUNC
vec2 myFunc(vec2 st, float x) { return st * x; }
vec2 myFunc(vec2 st, float x, float y) { return st * vec2(x, y); }
#endif
```
Conventions:
1. **Include guard** `FNC_<NAME>` must be unique across the whole library. Copy-pasted guards (two files sharing one guard) silently drop one function — check with `grep -rn "FNC_MYFUNC" .`.
2. **Self-documenting YAML header** with `contributors`, `description`, `use`, and when applicable `options`, `notes`, `examples`, `license`. `use:` lists every overload.
3. **Templating via `#define`**, prefixed by the function name (`MYFUNC_*`), each with an `#ifndef` default, documented in `options:`.
4. **Argument order**: required first, optional last; textures first; otherwise by decreasing size: `SAMPLER_TYPE, mat4, mat3, mat2, vec4, vec3, vec2, float, ivec4, ivec3, ivec2, int, bool`.
5. **Overloads** for `float/vec2/vec3/vec4` where it makes sense (GLSL/HLSL/MSL/CUDA); **suffixed names** in WGSL/WESL.
6. No global mutable state, no `uniform`s declared inside library functions (use `#define` hooks such as `CAMERA_POSITION`, `LIGHT_POSITION` to receive them). 
7. Keep it portable: no non-GLSL-120 syntax in generic files (see §4 gotchas). Gate newer features: `#if __VERSION__ >= 130` / `#ifdef PLATFORM_WEBGL` / `#ifdef GL_ES` and provide a fallback `#else` branch.

---

## 4. Contributing

Process (CONTRIBUTE.md): everything goes through **PRs** (no standalone commits to main); at least one **language lead** reviews; PRs that change an existing function **must keep language parity**.

Language leads: GLSL @patriciogonzalezvivo · HLSL @shadielhajj · WGSL @sdedovic · Metal @vade · CUDA/TSL/OSL: help wanted.

### 4.1 Adding a function
1. Choose the category; create `<category>/<name>.glsl` (file == function name; camelCase).
2. Write the header, guard and overloads exactly as in §3. Add `#include`s for every dependency (e.g. `../math/const.glsl` for `PI`/`TAU`, `../sampler.glsl` for sampling).
3. If it belongs to a family, also add it to the umbrella (`<category>/<family>.glsl`) include list.
4. Port to the other languages (§4.2). If you cannot, say so in the PR so a language lead can pick it up; do not silently skip.
5. Add a usage example/test (§5, §6).

### 4.2 Porting rules
| GLSL | HLSL | MSL | CUDA | WGSL/WESL |
|---|---|---|---|---|
| `vec2/3/4` | `float2/3/4` | `float2/3/4` | `float2/3/4` | `vec2f/3f/4f` |
| `mat2/3/4` | `float2x2…` | `matrix<float,N,N>` | custom/`float2x2` | `mat2x2f…` |
| `fract` | `frac` | `fract` | `frac` | `fract` |
| `mix` | `lerp` | `mix` | `lerp` | `mix` |
| `mod(x,y)` | `mod` from `math/mod.hlsl` | `mod` helper | `mod` helper | `x % y` |
| `atan(y,x)` | `atan2` | `atan2` | `atan2f` | `atan2` |
| `in/out/inout` | `in/out/inout` | drop `in`; refs for `out/inout` | refs | `ptr<function,T>` |
| `#include "x.glsl"` | `#include "x.hlsl"` | `#include "x.msl"` | `#include "x.cuh"` | `#include "x.wgsl"` / `import lygia::…` (WESL) |
- Include paths must point to the same-language sibling (`.hlsl`→`.hlsl`).
- Keep the same header, same guard name, same function name (except WGSL suffixes) and same option names across languages.
- Document unsupported options in `notes:`.
- WGSL: apply the suffix scheme of §2.5. WESL: put all type variants in one file, use `import`, add tests in `test/wesl`.

### 4.3 GLSL portability gotchas (found by running the full library under real drivers)
- `char`, `centroid` and other GLSL keywords/reserved words (check the GLSL spec for your target version) are rejected as identifiers by the NVIDIA driver (this is why `draw/char` is `drawChar()` and AABB uses `center` not `centroid`).
- Integer `clamp/min/max` do not exist in GLSL 120 / ES 1.00. Use ternaries or float math.
- `pow(x, y)` with `x < 0` is undefined (NaN on NVIDIA). Use explicit multiplication for integer exponents (`pow2/pow3/pow5/pow7`) and `abs()` guards.
- Bit operators, `uint`, `texelFetch`, `textureSize`, `dFdx` need `#version >= 130`/extensions. Guard with `__VERSION__` and give a pure-float fallback (see `math/hammersley.glsl`: `hammersley(uint,int)` for `>= 130`, `hammersley(int,int)` otherwise).
- Do not declare `varying/uniform` in generic function files; take them through a `#define` hook.
- Array initialisers, `const` arrays and non-constant loop bounds are not valid in GLSL 120; use unrolled code or constant bounds.
- Prefer `inout` over returning structs with arrays when ported to HLSL/MSL; the three must be semantically identical.
- `texture2D` vs `texture`: always go through `SAMPLER_FNC`.
- Don't use `u_*` uniforms by name inside library files. Use a `#define` hook.
- Units: angles in radians, normalized colors 0–1, XYZ 0–1, linear light in `lighting/`, UVs `st` in 0–1 with origin bottom-left (GLSL).
- Duplicate include guards, missing `#endif`, a function using a macro that is defined only by a later include, and uncalled overloads that only fail when instantiated are the most common bugs. Test every overload.

### 4.4 Housekeeping
- Do not edit `dist/`, `node_modules/` or generated bundles; `pnpm build` / `pnpm build:wesl` regenerate them.
- `prune.py --all --keep glsl` reduces a checkout to one language; `bundle.py` builds the C++ `lygia.h/.cpp` bundle.
- Bump `version.*` only in release commits.
- Keep `README*.md` category lists and `CONTRIBUTE.md` accurate if you change structure.
- Licence: every file keeps the Prosperity/Patron licence header (original third-party licences stay in `license:` when code is ported, e.g. `CC BY 3.0` for Hammersley).

---

## 5. Tests

- **WESL / WGSL** (`test/`, vitest + `wgsl-test`, headless WebGPU):
  ```bash
  pnpm install --frozen-lockfile
  pnpm test           # vitest watch
  pnpm vitest run     # once
  pnpm ci:check       # test:once + test:built (build:wesl, TEST_BUNDLES=true)
  ```
  Use `testCompute()` for pure math, `testFragment()` for derivatives/texture sampling, `toMatchImage()` for visual regression. Tests live in `test/wesl/*.test.ts` with assets in `test/wesl/assets`.
- GitHub Actions (`.github/workflows`): on PR to `main`, macOS runner, pnpm 10 + Node 24, runs `pnpm ci:check`.
- **GLSL/HLSL/MSL/CUDA** have no unit-test harness in this repo. Validate GLSL by rendering it (§6); validate others by compiling in their toolchain (`dxc`, `xcrun metal`, `nvcc`).

---

## 6. Validating GLSL with glslViewer + `lygia_examples`

`https://github.com/patriciogonzalezvivo/lygia_examples` (usually checked out with LYGIA as the `./lygia` submodule) contains `*.frag` examples for ~all GLSL functions, a `Makefile` (one target per example with camera/geometry/texture args), `config.yaml` and `scripts/ci.py`.

```bash
glslViewer example.frag [model.obj|.ply|.glb] [tex.png] -I. -e camera_position,x,y,z -e camera_look_at,0,0,0 -C env.hdr --width 512 --height 512
make <example>                      # interactive
# headless smoke / golden CI over the glslViewer MCP server:
python scripts/ci.py [--only name ...] [--golden] [--out DIR]   # on NVIDIA/Optimus: prefix with prime-run
```
`ci.py` drives `glslViewer --mcp --headless` (JSON-RPC over stdio; tools `get_shader_errors`, `capture_frame`, `benchmark`, `diff_frames`). Per example it checks: compile errors/warnings, non-blank frame, optional benchmark, optional golden diff against `images/<name>.jpg`. It builds each command from the Makefile recipe (`--source makefile`) and falls back to `config.yaml` (`--source config`).

Contribution checklist for a GLSL change:
1. Make sure there is an example that **calls every overload** of the changed function (add to an existing themed example or create `<category>_<name>.frag` + a Makefile target + `config.yaml` entry).
2. Run `ci.py --only <example>`; fix all errors **and** warnings.
3. Verify the image visually (not just "non-blank"); if intended output changed, refresh `images/<name>.jpg`.
4. Port to other languages, run the vitest suite for WESL.

glslViewer notes: in current glslViewer builds the rasterised view uses the **negated** `camera_position` of older examples (the Makefile uses e.g. `camera_position,1.43923,-0.891203,-1.98093 -e camera_look_at,0,0,0`), and raymarch examples read `vec3 cam = u_camera * 0.11;` with the Makefile's camera args; if an old example renders blank, try negating the camera; `u_mouse` is `(0, h-1)`-ish when headless, so default behaviour must not depend on it; simulations need ping-pong `DOUBLE_BUFFER_n` (`u_doubleBufferN`), not `BUFFER_n`; deferred/buffer pipelines turn on from `SCENE_BUFFER_*`/`BUFFER_n` defines in source.

---

## 7. Quick reference for agents

- Find a function: `ls lygia/<category>/`, or `grep -rn "^use:.*<name>" lygia/<category>`; the file name is the function name.
- Use a function: `#include "lygia/<category>/<name>.glsl"`, set its `options:` defines first, call per the `use:` line.
- Missing in your language? Check the GLSL file, port by §4.2, or open an issue/PR.
- Never edit `dist/`; never copy third-party code without keeping its licence; keep guards unique; keep the 6 languages in parity; add an example.
- Links: https://lygia.xyz · https://github.com/patriciogonzalezvivo/lygia · README.md, DESIGN.md, CONTRIBUTE.md, README_{GLSL,METAL,WESL,WebGPU}.md.
