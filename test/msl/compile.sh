#!/usr/bin/env bash
# Compiles every *.msl file in LYGIA as a standalone translation unit
# using the Metal compiler. Requires macOS with the Metal toolchain.
#
# usage: test/msl/compile.sh [file.msl ...]
# env:   METAL_SDK=macosx|iphoneos (default: macosx)
#        METAL_STD=metal3.1        (default: metal3.1)

set -u

ORIG_PWD="$(pwd)"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SDK="${METAL_SDK:-macosx}"
STD="${METAL_STD:-metal3.1}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [ "$#" -gt 0 ]; then
    : > "$TMP/list"
    for a in "$@"; do
        if [ -f "$ORIG_PWD/$a" ]; then
            p="$(cd "$(dirname "$ORIG_PWD/$a")" && pwd)/$(basename "$a")"
        elif [ -f "$a" ]; then
            p="$(cd "$(dirname "$a")" && pwd)/$(basename "$a")"
        elif [ -f "$ROOT/$a" ]; then
            p="$(cd "$(dirname "$ROOT/$a")" && pwd)/$(basename "$a")"
        else
            echo "FAIL $a (file not found)" >&2
            exit 1
        fi
        printf '%s\n' "${p#"$ROOT"/}" >> "$TMP/list"
    done
else
    (cd "$ROOT" && find . -name '*.msl' -not -path './.git/*' -not -path './node_modules/*' | sed 's|^\./||' | sort) > "$TMP/list"
fi

cd "$ROOT"

compile_one() {
    f="$1"
    id="$(echo "$f" | tr '/.' '__')"
    case "$f" in
        /*) inc="$f" ;;
        *)  inc="$ROOT/$f" ;;
    esac
    printf '#include <metal_stdlib>\nusing namespace metal;\n#include "%s"\n' "$inc" > "$TMP/$id.metal"
    # print each result in a single write so parallel jobs don't interleave
    if xcrun -sdk "$SDK" metal -std="$STD" -c "$TMP/$id.metal" -o "$TMP/$id.air" 2> "$TMP/$id.err"; then
        printf 'OK   %s\n' "$f"
    else
        printf 'FAIL %s\n%s\n' "$f" "$(grep -m3 'error:' "$TMP/$id.err" | sed "s|$ROOT/||g; s|^|     |")"
    fi
}
export -f compile_one
export ROOT SDK STD TMP

xargs_rc=0
xargs -P "$JOBS" -I{} bash -c 'compile_one "$@"' _ {} < "$TMP/list" > "$TMP/results" || xargs_rc=$?

awk '/^FAIL/{p=1; print; next} /^OK/{p=0} p' "$TMP/results"
total=$(grep -c '' "$TMP/list")
ok=$(grep -c '^OK ' "$TMP/results")
failed=$(grep -c '^FAIL ' "$TMP/results")
echo "MSL ($SDK): $ok/$total compiled"
if [ "$xargs_rc" -ne 0 ] || [ "$total" -eq 0 ] || [ "$ok" -ne "$total" ]; then
    echo "FAIL ($SDK): expected $total OK results, got $ok (xargs exit $xargs_rc)"
    failed=$((failed == 0 ? 1 : failed))
fi

# All files together in one translation unit, to catch clashes between modules
# (names that shadow Metal types, ...). Each file is included twice, to catch
# missing include guards.
{
    printf '#include <metal_stdlib>\nusing namespace metal;\n'
    while IFS= read -r f; do
        case "$f" in
            /*) printf '#include "%s"\n' "$f" ;;
            *)  printf '#include "%s/%s"\n' "$ROOT" "$f" ;;
        esac
    done < "$TMP/list"
    while IFS= read -r f; do
        case "$f" in
            /*) printf '#include "%s"\n' "$f" ;;
            *)  printf '#include "%s/%s"\n' "$ROOT" "$f" ;;
        esac
    done < "$TMP/list"
} > "$TMP/all.metal"
if xcrun -sdk "$SDK" metal -std="$STD" -c "$TMP/all.metal" -o "$TMP/all.air" 2> "$TMP/all.err"; then
    echo "MSL ($SDK): combined translation unit compiled"
    combined=0
else
    echo "FAIL ($SDK) combined translation unit"
    grep 'error:' "$TMP/all.err" | sed "s|$ROOT/||g; s|^|     |" | head -20
    combined=1
fi

converter=0
if [ "$#" -eq 0 ]; then
    # Verify glsl2msl.py converts real GLSL files and a synthetic snippet covering
    # two-arg atan (including nested/multi-line), in/out/inout/array qualifiers,
    # preprocessor-branched braces, precision qualifiers, local const, and
    # multi-line program-scope constant, and that every result compiles and
    # preserves expected Metal declarations.
    for g in \
        sdf/starSDF.glsl \
        generative/gerstnerWave.glsl \
        color/space/hcy2rgb.glsl \
        color/space/oklab2rgb.glsl \
        distort/stretch.glsl \
        color/dither/triangleNoise.glsl
    do
        id="$(echo "$g" | tr '/.' '__')"
        dir="$(dirname "$g")"
        extra_flags=()
        case "$g" in
            color/dither/triangleNoise.glsl) extra_flags=("-DHIGHP=" "-DDITHER_TRIANGLENOISE_COORD=float2(0.0)") ;;
        esac
        if ! python3 -B "$ROOT/test/msl/glsl2msl.py" -o "$TMP/conv_$id.msl" "$ROOT/$g" > "$TMP/conv_$id.out" 2> "$TMP/conv_$id.err" || [ ! -s "$TMP/conv_$id.msl" ]; then
            echo "FAIL ($SDK) glsl2msl.py conversion failed: $g"
            sed 's/^/     /' "$TMP/conv_$id.err"
            converter=1
            continue
        fi
        printf '#include <metal_stdlib>\nusing namespace metal;\n#include "%s/conv_%s.msl"\n' "$TMP" "$id" > "$TMP/conv_$id.metal"
        if ! xcrun -sdk "$SDK" metal -std="$STD" ${extra_flags[@]+"${extra_flags[@]}"} -I "$ROOT/$dir" -c "$TMP/conv_$id.metal" -o "$TMP/conv_$id.air" 2> "$TMP/conv_$id.err"; then
            echo "FAIL ($SDK) glsl2msl.py output did not compile: $g"
            grep -m3 'error:' "$TMP/conv_$id.err" | sed "s|$TMP/||g; s|^|     |"
            converter=1
        fi
    done

    if ! python3 -B - "$TMP/conv_distort_stretch_glsl.msl" "$TMP/conv_color_dither_triangleNoise_glsl.msl" << 'PY'
import pathlib, re, sys
ok = True
for arg in sys.argv[1:]:
    p = pathlib.Path(arg)
    if not p.exists():
        print(f"FAIL missing {p}")
        ok = False
        continue
    src = p.read_text(encoding="utf-8")
    masked = re.sub(r"(//[^\n]*|/\*[\s\S]*?\*/)", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src)
    if re.search(r"\bin\b", masked):
        print(f"FAIL {p.name} still contains leftover 'in' qualifier in converted code")
        ok = False
sys.exit(0 if ok else 1)
PY
    then
        converter=1
    fi

    cat > "$TMP/synth.glsl" << 'EOF'
#define HIGHP
const float SCALE
    = 2.0;
const mat2 GLOBAL_M = mat2(1.0, 0.0, 0.0, 1.0);
const float ret_const(in float x) { return x; }
/* helper */ void synth(
    const in vec2 a,
    in const float b,
    HIGHP in vec2 h,
    out highp vec3 dst,
    out /*c*/ vec2 dst2,
    inout float arr[2]
) {
    const vec3 bias = vec3(0.5);
    float x = atan(length(a),
                   b + 1.0);
    float y = atan(b /* a, b */);
    vec2 p = GLOBAL_M * (a + h) * SCALE;
    arr[0] += ret_const(p.x);
    dst = vec3(x, y, arr[0]) + bias;
    dst2 = p;
}
EOF
    if ! python3 -B "$ROOT/test/msl/glsl2msl.py" -o "$TMP/synth.msl" "$TMP/synth.glsl" > "$TMP/synth.out" 2> "$TMP/synth.err" || [ ! -s "$TMP/synth.msl" ]; then
        echo "FAIL ($SDK) glsl2msl.py conversion failed: synthetic fixture"
        sed 's/^/     /' "$TMP/synth.err"
        converter=1
    else
        if ! python3 -B - "$TMP/synth.msl" << 'PY'
import pathlib, re, sys
src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
masked = re.sub(r"(//[^\n]*|/\*[\s\S]*?\*/)", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src)
required = [
    "constant float SCALE",
    "const float ret_const(float x)",
    "thread float3& dst",
    "thread float2& dst2",
    "thread float (&arr)[2]",
    "HIGHP float2 h",
    "atan2(length(a),",
    "const float3 bias",
]
ok = True
for tok in required:
    if tok not in src:
        print(f"FAIL synth.msl missing expected declaration: {tok}")
        ok = False
for forbidden in [r"\bhighp\b", r"\bin\b"]:
    if re.search(forbidden, masked):
        print(f"FAIL synth.msl contains forbidden token {forbidden} in code")
        ok = False
sys.exit(0 if ok else 1)
PY
        then
            converter=1
        fi
        printf '#include <metal_stdlib>\nusing namespace metal;\n#include "%s/synth.msl"\n' "$TMP" > "$TMP/synth.metal"
        if ! xcrun -sdk "$SDK" metal -std="$STD" -c "$TMP/synth.metal" -o "$TMP/synth.air" 2> "$TMP/synth.err"; then
            echo "FAIL ($SDK) glsl2msl.py synthetic fixture did not compile"
            grep -m3 'error:' "$TMP/synth.err" | sed "s|$TMP/||g; s|^|     |"
            converter=1
        fi
    fi

    if [ "$converter" -eq 0 ]; then
        echo "MSL ($SDK): glsl2msl.py conversion check passed"
    fi
fi

[ "$failed" -eq 0 ] && [ "$combined" -eq 0 ] && [ "$converter" -eq 0 ]
