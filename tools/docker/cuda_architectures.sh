# Sourced in each Docker build layer: canonical CUDA architectures and package metadata.
# No GPU is required; nvcc reports the architectures this exact toolkit can compile.
_cuda_arch_fail() { printf '%s\n' "CUDA_ARCHITECTURES: $*" >&2; return 1; }
CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES:-86;89}
case "$CUDA_ARCHITECTURES" in
  *[!0-9,\;\ ]*) _cuda_arch_fail "expected numeric SMs separated by commas, semicolons or spaces" || return 1 ;;
esac
_cuda_supported=$(nvcc --list-gpu-code) || return 1
_cuda_list=$(printf '%s\n' "$CUDA_ARCHITECTURES" | tr ',; ' '\n' | sed '/^$/d' | sort -nu)
[ -n "$_cuda_list" ] || { _cuda_arch_fail "empty SM list"; return 1; }
real=""; last=""; lingreal=""; linglast=""; archs=""; ling_archs=""; sm60=OFF
CUDA_ARCHITECTURES=""
for a in $_cuda_list; do
  printf '%s\n' "$_cuda_supported" | grep -Fxq "sm_$a" || { _cuda_arch_fail "sm_$a is unsupported by this nvcc toolkit"; return 1; }
  CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:+$CUDA_ARCHITECTURES;}$a"
  real="${real:+$real;}$a-real"; last=$a; archs="$archs --arch sm_$a"
  if [ "$a" -lt 75 ]; then sm60=ON; else
    lingreal="${lingreal:+$lingreal;}$a-real"; linglast=$a; ling_archs="$ling_archs --arch sm_$a"
  fi
done
lingarch=""
if [ "${BUILD_LING32:-1}" = 1 ]; then
  [ -n "$linglast" ] || { _cuda_arch_fail "Ling requires an SM of at least 75; set BUILD_LING32=0 for older cards"; return 1; }
  lingarch="$lingreal;$linglast-virtual"
  ling_archs="$ling_archs --arch compute_$linglast"
fi
if [ "${BUILD_SPLIT:-1}" = 1 ]; then
  case ";${CUDA_ARCHITECTURES};" in
    *";${SPLIT_ARCH:-86};"*) ;;
    *) _cuda_arch_fail "SPLIT_ARCH must be in the requested SM list (or set BUILD_SPLIT=0)"; return 1 ;;
  esac
fi
