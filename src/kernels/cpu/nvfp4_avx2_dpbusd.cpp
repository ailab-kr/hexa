// AVX-VNNI uses biased NVFP4 codes as unsigned operands of vpdpbusd. Each Q8_0
// activation supplies the initial lane sums that cancel the bias across all rows.
// CPUs with AVX-VNNI-INT8 use the signed vpdpbssd build instead.

#include "basalt/kernels/cpu/nvfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#define BASALT_NVFP4_VNNI_INT8 0
#define BASALT_NVFP4_VNNI 1
#define BASALT_NVFP4_EXPORT(name) name##_dpbusd
#include "nvfp4_avx2_rows.inc"
