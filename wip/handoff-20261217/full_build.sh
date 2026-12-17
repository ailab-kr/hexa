set -u
REF=~/hexa-pr-build
get() { grep -m1 "^$1:" $REF/CMakeCache.txt | cut -d= -f2-; }
GEN=$(get CMAKE_GENERATOR); [ -z "$GEN" ] && GEN=$(grep -m1 '^CMAKE_GENERATOR:' $REF/CMakeCache.txt | cut -d= -f2-)
ARGS=()
for v in CMAKE_BUILD_TYPE CMAKE_CUDA_COMPILER CMAKE_CXX_COMPILER CMAKE_C_COMPILER CMAKE_CUDA_HOST_COMPILER CMAKE_CUDA_ARCHITECTURES CUDAToolkit_ROOT CMAKE_CUDA_FLAGS CMAKE_CXX_FLAGS CMAKE_EXE_LINKER_FLAGS CMAKE_PREFIX_PATH Python3_EXECUTABLE CMAKE_CXX_COMPILER_LAUNCHER CMAKE_CUDA_COMPILER_LAUNCHER; do
  x=$(get $v); [ -n "$x" ] && [[ "$x" != *NOTFOUND ]] && ARGS+=("-D$v=$x"); done
echo "gen=$GEN"; printf '%s\n' "${ARGS[@]}"
export LD_LIBRARY_PATH=~/hexa-cuda-13/nvidia/cu13/lib:/usr/lib/wsl/lib
for n in fix sync; do
  W=~/hexa-$n-wt; B=~/hexa-$n-fullbuild
  echo "=== $n $(git -C $W log -1 --format=%h) $(date +%T)"
  cmake -S $W -B $B -G "$GEN" "${ARGS[@]}" -DBUILD_TESTING=ON > $B.cfg.log 2>&1 || { tail -15 $B.cfg.log; continue; }
  cmake --build $B -j 16 > $B.log 2>&1; rc=$?
  echo "build rc $rc $(date +%T)"; grep -E 'error:|error |warning:' $B.log | head -20
  [ $rc = 0 ] || { tail -15 $B.log; continue; }
  (cd $B && ctest -N | tail -1; ctest -LE gpu -j 8 --output-on-failure > $B.ctest.log 2>&1; echo "ctest rc $?"; grep -E 'tests passed|\*\*\*|Not Run' $B.ctest.log | head -20)
done
date +%T
