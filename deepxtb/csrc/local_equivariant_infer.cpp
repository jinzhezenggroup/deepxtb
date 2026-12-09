// Fused CPU inference kernel for DeepXTB LocalEquivariantInitialStateModel.
//
// Implements exact O(3)-equivariant L=0,1,2 sparse-edge message passing and
// symmetric 6-component quadrupole contractions in either strict FP64 or fast
// FP32 (with exact FP64 shell-charge neutrality projection).
//
// Designed for zero-dependency compilation via standard C++17:
//   g++ -O3 -march=native -std=c++17 -fPIC -shared -fno-math-errno \
//       local_equivariant_infer.cpp -o libdeepxtb_local_eq.so

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define DEEPXTB_HAS_AVX2 1
#else
#define DEEPXTB_HAS_AVX2 0
#endif

namespace {

constexpr int32_t kAbiVersion = 2;
constexpr int32_t kStatusOk = 0;
constexpr int32_t kStatusInvalidArg = -1;
constexpr int32_t kStatusUnsupportedElement = -2;
constexpr int32_t kStatusNonFinite = -3;
constexpr int32_t kStatusAllocError = -4;

constexpr double kPi = 3.141592653589793238462643383279502884;

inline int32_t shells_for_z(int32_t z) noexcept {
  switch (z) {
    case 1:
      return 1;
    case 6:
    case 7:
    case 8:
      return 2;
    default:
      return 0;
  }
}

template <typename T>
inline T scalar_silu(T x) noexcept {
  if (x < T(-80.0)) return T(0.0);
  if (x > T(80.0)) return x;
  return x / (T(1.0) + std::exp(-x));
}

#if DEEPXTB_HAS_AVX2
// Fast, NaN-preserving 8-wide float32 exp(z) accurate to ~1 ULP on [-87, 87.5].
inline __m256 fast_expf_avx2(__m256 z) noexcept {
  const __m256 lo = _mm256_set1_ps(-87.0f);
  const __m256 hi = _mm256_set1_ps(87.5f);
  z = _mm256_max_ps(lo, z);
  z = _mm256_min_ps(hi, z);

  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

  const __m256 k = _mm256_round_ps(
      _mm256_mul_ps(z, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(k, ln2_hi, z);
  r = _mm256_fnmadd_ps(k, ln2_lo, r);

  const __m256 c6 = _mm256_set1_ps(1.38888889e-3f);
  const __m256 c5 = _mm256_set1_ps(8.33333333e-3f);
  const __m256 c4 = _mm256_set1_ps(4.16666667e-2f);
  const __m256 c3 = _mm256_set1_ps(1.66666667e-1f);
  const __m256 c2 = _mm256_set1_ps(0.5f);
  const __m256 one = _mm256_set1_ps(1.0f);

  __m256 p = _mm256_fmadd_ps(c6, r, c5);
  p = _mm256_fmadd_ps(p, r, c4);
  p = _mm256_fmadd_ps(p, r, c3);
  p = _mm256_fmadd_ps(p, r, c2);
  p = _mm256_fmadd_ps(p, r, one);
  p = _mm256_fmadd_ps(p, r, one);

  const __m256i ki = _mm256_cvtps_epi32(k);
  const __m256i exp_bits =
      _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
}

// Fast 8-wide float32 SiLU using rcp + 1 Newton-Raphson step (~23-bit exact).
inline __m256 fast_silu_avx2(__m256 x) noexcept {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
  const __m256 denom = _mm256_add_ps(one, fast_expf_avx2(neg_x));
  const __m256 r0 = _mm256_rcp_ps(denom);
  const __m256 r1 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(denom, r0, two));
  return _mm256_mul_ps(x, r1);
}

// Pack row-major B[K, N] into 16-column sequential panels for L1 streaming:
// panel p covers columns [16*p .. 16*p + 15] stored as [K, 16];
// tail covers remaining (N % 16) columns stored as [K, N % 16].
inline std::vector<float> pack_b_panels16_f32(const float* B, int32_t K,
                                              int32_t N) {
  std::vector<float> packed(static_cast<size_t>(K) * N);
  int32_t j = 0;
  size_t dst_off = 0;
  for (; j + 16 <= N; j += 16) {
    for (int32_t k = 0; k < K; ++k) {
      std::memcpy(packed.data() + dst_off,
                  B + static_cast<size_t>(k) * N + j, 16 * sizeof(float));
      dst_off += 16;
    }
  }
  const int32_t rem = N - j;
  if (rem > 0) {
    for (int32_t k = 0; k < K; ++k) {
      std::memcpy(packed.data() + dst_off,
                  B + static_cast<size_t>(k) * N + j,
                  static_cast<size_t>(rem) * sizeof(float));
      dst_off += static_cast<size_t>(rem);
    }
  }
  return packed;
}

// 6x16 register-blocked AVX2+FMA GEMM using 16-column packed B:
// C[M, N] += A[M, K] * B[K, N].
inline void gemm_acc_packed_f32_avx2(int32_t M, int32_t N, int32_t K,
                                     const float* __restrict A, int32_t lda,
                                     const float* __restrict Bp,
                                     float* __restrict C,
                                     int32_t ldc) noexcept {
  int32_t j = 0;
  const float* panel = Bp;
  for (; j + 16 <= N; j += 16, panel += static_cast<size_t>(K) * 16) {
    int32_t i = 0;
    for (; i + 6 <= M; i += 6) {
      const float* a0 = A + static_cast<size_t>(i + 0) * lda;
      const float* a1 = A + static_cast<size_t>(i + 1) * lda;
      const float* a2 = A + static_cast<size_t>(i + 2) * lda;
      const float* a3 = A + static_cast<size_t>(i + 3) * lda;
      const float* a4 = A + static_cast<size_t>(i + 4) * lda;
      const float* a5 = A + static_cast<size_t>(i + 5) * lda;
      float* c0 = C + static_cast<size_t>(i + 0) * ldc + j;
      float* c1 = C + static_cast<size_t>(i + 1) * ldc + j;
      float* c2 = C + static_cast<size_t>(i + 2) * ldc + j;
      float* c3 = C + static_cast<size_t>(i + 3) * ldc + j;
      float* c4 = C + static_cast<size_t>(i + 4) * ldc + j;
      float* c5 = C + static_cast<size_t>(i + 5) * ldc + j;

      __m256 acc00 = _mm256_loadu_ps(c0);
      __m256 acc01 = _mm256_loadu_ps(c0 + 8);
      __m256 acc10 = _mm256_loadu_ps(c1);
      __m256 acc11 = _mm256_loadu_ps(c1 + 8);
      __m256 acc20 = _mm256_loadu_ps(c2);
      __m256 acc21 = _mm256_loadu_ps(c2 + 8);
      __m256 acc30 = _mm256_loadu_ps(c3);
      __m256 acc31 = _mm256_loadu_ps(c3 + 8);
      __m256 acc40 = _mm256_loadu_ps(c4);
      __m256 acc41 = _mm256_loadu_ps(c4 + 8);
      __m256 acc50 = _mm256_loadu_ps(c5);
      __m256 acc51 = _mm256_loadu_ps(c5 + 8);

      const float* bp = panel;
      for (int32_t k = 0; k < K; ++k, bp += 16) {
        const __m256 b0 = _mm256_loadu_ps(bp);
        const __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 va;
        va = _mm256_broadcast_ss(a0 + k);
        acc00 = _mm256_fmadd_ps(va, b0, acc00);
        acc01 = _mm256_fmadd_ps(va, b1, acc01);
        va = _mm256_broadcast_ss(a1 + k);
        acc10 = _mm256_fmadd_ps(va, b0, acc10);
        acc11 = _mm256_fmadd_ps(va, b1, acc11);
        va = _mm256_broadcast_ss(a2 + k);
        acc20 = _mm256_fmadd_ps(va, b0, acc20);
        acc21 = _mm256_fmadd_ps(va, b1, acc21);
        va = _mm256_broadcast_ss(a3 + k);
        acc30 = _mm256_fmadd_ps(va, b0, acc30);
        acc31 = _mm256_fmadd_ps(va, b1, acc31);
        va = _mm256_broadcast_ss(a4 + k);
        acc40 = _mm256_fmadd_ps(va, b0, acc40);
        acc41 = _mm256_fmadd_ps(va, b1, acc41);
        va = _mm256_broadcast_ss(a5 + k);
        acc50 = _mm256_fmadd_ps(va, b0, acc50);
        acc51 = _mm256_fmadd_ps(va, b1, acc51);
      }

      _mm256_storeu_ps(c0, acc00);
      _mm256_storeu_ps(c0 + 8, acc01);
      _mm256_storeu_ps(c1, acc10);
      _mm256_storeu_ps(c1 + 8, acc11);
      _mm256_storeu_ps(c2, acc20);
      _mm256_storeu_ps(c2 + 8, acc21);
      _mm256_storeu_ps(c3, acc30);
      _mm256_storeu_ps(c3 + 8, acc31);
      _mm256_storeu_ps(c4, acc40);
      _mm256_storeu_ps(c4 + 8, acc41);
      _mm256_storeu_ps(c5, acc50);
      _mm256_storeu_ps(c5 + 8, acc51);
    }
    for (; i + 4 <= M; i += 4) {
      const float* a0 = A + static_cast<size_t>(i + 0) * lda;
      const float* a1 = A + static_cast<size_t>(i + 1) * lda;
      const float* a2 = A + static_cast<size_t>(i + 2) * lda;
      const float* a3 = A + static_cast<size_t>(i + 3) * lda;
      float* c0 = C + static_cast<size_t>(i + 0) * ldc + j;
      float* c1 = C + static_cast<size_t>(i + 1) * ldc + j;
      float* c2 = C + static_cast<size_t>(i + 2) * ldc + j;
      float* c3 = C + static_cast<size_t>(i + 3) * ldc + j;

      __m256 acc00 = _mm256_loadu_ps(c0);
      __m256 acc01 = _mm256_loadu_ps(c0 + 8);
      __m256 acc10 = _mm256_loadu_ps(c1);
      __m256 acc11 = _mm256_loadu_ps(c1 + 8);
      __m256 acc20 = _mm256_loadu_ps(c2);
      __m256 acc21 = _mm256_loadu_ps(c2 + 8);
      __m256 acc30 = _mm256_loadu_ps(c3);
      __m256 acc31 = _mm256_loadu_ps(c3 + 8);

      const float* bp = panel;
      for (int32_t k = 0; k < K; ++k, bp += 16) {
        const __m256 b0 = _mm256_loadu_ps(bp);
        const __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 va;
        va = _mm256_broadcast_ss(a0 + k);
        acc00 = _mm256_fmadd_ps(va, b0, acc00);
        acc01 = _mm256_fmadd_ps(va, b1, acc01);
        va = _mm256_broadcast_ss(a1 + k);
        acc10 = _mm256_fmadd_ps(va, b0, acc10);
        acc11 = _mm256_fmadd_ps(va, b1, acc11);
        va = _mm256_broadcast_ss(a2 + k);
        acc20 = _mm256_fmadd_ps(va, b0, acc20);
        acc21 = _mm256_fmadd_ps(va, b1, acc21);
        va = _mm256_broadcast_ss(a3 + k);
        acc30 = _mm256_fmadd_ps(va, b0, acc30);
        acc31 = _mm256_fmadd_ps(va, b1, acc31);
      }
      _mm256_storeu_ps(c0, acc00);
      _mm256_storeu_ps(c0 + 8, acc01);
      _mm256_storeu_ps(c1, acc10);
      _mm256_storeu_ps(c1 + 8, acc11);
      _mm256_storeu_ps(c2, acc20);
      _mm256_storeu_ps(c2 + 8, acc21);
      _mm256_storeu_ps(c3, acc30);
      _mm256_storeu_ps(c3 + 8, acc31);
    }
    for (; i < M; ++i) {
      const float* a0 = A + static_cast<size_t>(i) * lda;
      float* c0 = C + static_cast<size_t>(i) * ldc + j;
      __m256 acc0 = _mm256_loadu_ps(c0);
      __m256 acc1 = _mm256_loadu_ps(c0 + 8);
      const float* bp = panel;
      for (int32_t k = 0; k < K; ++k, bp += 16) {
        const __m256 va = _mm256_broadcast_ss(a0 + k);
        acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp), acc0);
        acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp + 8), acc1);
      }
      _mm256_storeu_ps(c0, acc0);
      _mm256_storeu_ps(c0 + 8, acc1);
    }
  }

  const int32_t rem = N - j;
  if (rem > 0) {
    if (rem >= 8) {
      for (int32_t i = 0; i < M; ++i) {
        const float* a0 = A + static_cast<size_t>(i) * lda;
        float* c0 = C + static_cast<size_t>(i) * ldc + j;
        __m256 acc0 = _mm256_loadu_ps(c0);
        const float* bp = panel;
        for (int32_t k = 0; k < K; ++k, bp += rem) {
          acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(a0 + k),
                                 _mm256_loadu_ps(bp), acc0);
        }
        _mm256_storeu_ps(c0, acc0);
        for (int32_t r = 8; r < rem; ++r) {
          float s = c0[r];
          for (int32_t k = 0; k < K; ++k) {
            s += a0[k] * panel[static_cast<size_t>(k) * rem + r];
          }
          c0[r] = s;
        }
      }
    } else {
      for (int32_t i = 0; i < M; ++i) {
        const float* a0 = A + static_cast<size_t>(i) * lda;
        float* c0 = C + static_cast<size_t>(i) * ldc + j;
        for (int32_t r = 0; r < rem; ++r) {
          float s = c0[r];
          for (int32_t k = 0; k < K; ++k) {
            s += a0[k] * panel[static_cast<size_t>(k) * rem + r];
          }
          c0[r] = s;
        }
      }
    }
  }
}

inline void gemm_acc_f64_avx2(int32_t M, int32_t N, int32_t K,
                              const double* __restrict A, int32_t lda,
                              const double* __restrict B, int32_t ldb,
                              double* __restrict C, int32_t ldc) noexcept {
  int32_t i = 0;
  for (; i + 4 <= M; i += 4) {
    const double* a0 = A + static_cast<size_t>(i + 0) * lda;
    const double* a1 = A + static_cast<size_t>(i + 1) * lda;
    const double* a2 = A + static_cast<size_t>(i + 2) * lda;
    const double* a3 = A + static_cast<size_t>(i + 3) * lda;
    double* c0 = C + static_cast<size_t>(i + 0) * ldc;
    double* c1 = C + static_cast<size_t>(i + 1) * ldc;
    double* c2 = C + static_cast<size_t>(i + 2) * ldc;
    double* c3 = C + static_cast<size_t>(i + 3) * ldc;
    int32_t j = 0;
    for (; j + 8 <= N; j += 8) {
      __m256d acc00 = _mm256_loadu_pd(c0 + j);
      __m256d acc01 = _mm256_loadu_pd(c0 + j + 4);
      __m256d acc10 = _mm256_loadu_pd(c1 + j);
      __m256d acc11 = _mm256_loadu_pd(c1 + j + 4);
      __m256d acc20 = _mm256_loadu_pd(c2 + j);
      __m256d acc21 = _mm256_loadu_pd(c2 + j + 4);
      __m256d acc30 = _mm256_loadu_pd(c3 + j);
      __m256d acc31 = _mm256_loadu_pd(c3 + j + 4);
      const double* b_ptr = B + j;
      for (int32_t k = 0; k < K; ++k) {
        const __m256d b0 = _mm256_loadu_pd(b_ptr);
        const __m256d b1 = _mm256_loadu_pd(b_ptr + 4);
        const __m256d va0 = _mm256_broadcast_sd(a0 + k);
        acc00 = _mm256_fmadd_pd(va0, b0, acc00);
        acc01 = _mm256_fmadd_pd(va0, b1, acc01);
        const __m256d va1 = _mm256_broadcast_sd(a1 + k);
        acc10 = _mm256_fmadd_pd(va1, b0, acc10);
        acc11 = _mm256_fmadd_pd(va1, b1, acc11);
        const __m256d va2 = _mm256_broadcast_sd(a2 + k);
        acc20 = _mm256_fmadd_pd(va2, b0, acc20);
        acc21 = _mm256_fmadd_pd(va2, b1, acc21);
        const __m256d va3 = _mm256_broadcast_sd(a3 + k);
        acc30 = _mm256_fmadd_pd(va3, b0, acc30);
        acc31 = _mm256_fmadd_pd(va3, b1, acc31);
        b_ptr += ldb;
      }
      _mm256_storeu_pd(c0 + j, acc00);
      _mm256_storeu_pd(c0 + j + 4, acc01);
      _mm256_storeu_pd(c1 + j, acc10);
      _mm256_storeu_pd(c1 + j + 4, acc11);
      _mm256_storeu_pd(c2 + j, acc20);
      _mm256_storeu_pd(c2 + j + 4, acc21);
      _mm256_storeu_pd(c3 + j, acc30);
      _mm256_storeu_pd(c3 + j + 4, acc31);
    }
    for (; j < N; ++j) {
      double s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
      for (int32_t k = 0; k < K; ++k) {
        const double bk = B[static_cast<size_t>(k) * ldb + j];
        s0 += a0[k] * bk;
        s1 += a1[k] * bk;
        s2 += a2[k] * bk;
        s3 += a3[k] * bk;
      }
      c0[j] = s0;
      c1[j] = s1;
      c2[j] = s2;
      c3[j] = s3;
    }
  }
  for (; i < M; ++i) {
    const double* a0 = A + static_cast<size_t>(i) * lda;
    double* c0 = C + static_cast<size_t>(i) * ldc;
    int32_t j = 0;
    for (; j + 4 <= N; j += 4) {
      __m256d acc = _mm256_loadu_pd(c0 + j);
      const double* b_ptr = B + j;
      for (int32_t k = 0; k < K; ++k) {
        acc = _mm256_fmadd_pd(_mm256_broadcast_sd(a0 + k), _mm256_loadu_pd(b_ptr), acc);
        b_ptr += ldb;
      }
      _mm256_storeu_pd(c0 + j, acc);
    }
    for (; j < N; ++j) {
      double s0 = c0[j];
      for (int32_t k = 0; k < K; ++k) {
        s0 += a0[k] * B[static_cast<size_t>(k) * ldb + j];
      }
      c0[j] = s0;
    }
  }
}
#endif

template <typename T>
inline void gemm_acc(int32_t M, int32_t N, int32_t K,
                     const T* __restrict A, int32_t lda,
                     const T* __restrict B, int32_t ldb,
                     T* __restrict C, int32_t ldc) noexcept {
  for (int32_t i = 0; i < M; ++i) {
    const T* a_row = A + static_cast<size_t>(i) * lda;
    T* c_row = C + static_cast<size_t>(i) * ldc;
    for (int32_t k = 0; k < K; ++k) {
      const T a_val = a_row[k];
      const T* b_row = B + static_cast<size_t>(k) * ldb;
      for (int32_t j = 0; j < N; ++j) {
        c_row[j] += a_val * b_row[j];
      }
    }
  }
}

#if DEEPXTB_HAS_AVX2
template <>
inline void gemm_acc<float>(int32_t M, int32_t N, int32_t K,
                            const float* __restrict A, int32_t lda,
                            const float* __restrict Bp, int32_t /*ldb*/,
                            float* __restrict C, int32_t ldc) noexcept {
  gemm_acc_packed_f32_avx2(M, N, K, A, lda, Bp, C, ldc);
}

template <>
inline void gemm_acc<double>(int32_t M, int32_t N, int32_t K,
                             const double* __restrict A, int32_t lda,
                             const double* __restrict B, int32_t ldb,
                             double* __restrict C, int32_t ldc) noexcept {
  gemm_acc_f64_avx2(M, N, K, A, lda, B, ldb, C, ldc);
}
#endif

template <typename T>
inline void finalize_b_layout(std::vector<T>& /*B*/, int32_t /*K*/,
                              int32_t /*N*/) {}

#if DEEPXTB_HAS_AVX2
template <>
inline void finalize_b_layout<float>(std::vector<float>& B, int32_t K,
                                     int32_t N) {
  B = pack_b_panels16_f32(B.data(), K, N);
}
#endif

template <typename T>
bool copy_pack_checked(const double* src, size_t n, std::vector<T>& dst) {
  dst.resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(src[i])) return false;
    dst[i] = static_cast<T>(src[i]);
  }
  return true;
}

template <typename T>
bool transpose_pack_checked(const double* src, int32_t rows, int32_t cols,
                            std::vector<T>& dst) {
  dst.resize(static_cast<size_t>(rows) * cols);
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t c = 0; c < cols; ++c) {
      const double v = src[static_cast<size_t>(r) * cols + c];
      if (!std::isfinite(v)) return false;
      dst[static_cast<size_t>(c) * rows + r] = static_cast<T>(v);
    }
  }
  finalize_b_layout<T>(dst, cols, rows);
  return true;
}

template <typename T>
struct PackedLayer {
  bool propagate_tensors = false;
  int32_t edge_out_dim = 0;
  std::vector<T> w_src_T;
  std::vector<T> w_dst_T;
  std::vector<T> w_rad_T;
  std::vector<T> edge_b0;
  std::vector<T> edge_w2_T;
  std::vector<T> edge_b2;
  std::vector<T> mix_uw_T;
  std::vector<T> mix_ab_T;
  std::vector<T> upd_w0_T;
  std::vector<T> upd_b0;
  std::vector<T> upd_w2_T;
  std::vector<T> upd_b2;
};

template <typename T>
struct PackedLRBlock {
  int32_t lr_channels = 0;
  int32_t n_unscreened = 0;
  std::vector<T> charge_w_T;   // (H, M)
  std::vector<T> charge_b;     // (M,)
  std::vector<T> sigma2;       // (M,)
  std::vector<T> kappa;        // (M,)
  std::vector<T> s_w0_T;       // (H + M, H)
  std::vector<T> s_b0;         // (H,)
  std::vector<T> s_w2_T;       // (H, H)
  std::vector<T> s_b2;         // (H,)
  std::vector<T> v_proj_T;     // (M, H)
  std::vector<T> v_gate_w_T;   // (H, H)
  std::vector<T> v_gate_b;     // (H,)
  std::vector<T> t_proj_T;     // (M, H)
  std::vector<T> t_gate_w_T;   // (H, H)
  std::vector<T> t_gate_b;     // (H,)
};

template <typename T>
struct ScratchWorkspace {
  std::vector<T> xyz;
  std::vector<int32_t> pair_i;
  std::vector<int32_t> pair_j;
  std::vector<T> pair_env_q;
  std::vector<T> pair_dir;
  std::vector<T> pair_dyad6;
  std::vector<T> pair_radial;
  std::vector<T> pair_p_rad;

  std::vector<int32_t> row_ptr;
  std::vector<int32_t> cursor;
  std::vector<int32_t> edge_dst;
  std::vector<int32_t> edge_pair;
  std::vector<int8_t> edge_sign;

  std::vector<T> s;
  std::vector<T> v;
  std::vector<T> t6;
  std::vector<T> s_delta;
  std::vector<T> v_delta;
  std::vector<T> t6_delta;

  std::vector<T> p_src;
  std::vector<T> p_dst;
  std::vector<T> edge_hid_tile;
  std::vector<T> edge_out_tile;

  std::vector<T> uw_buf;
  std::vector<T> ab_buf;
  std::vector<T> gate_in;
  std::vector<T> gate_hid;
  std::vector<T> gates;
  std::vector<T> atom_hid;
  std::vector<T> atoms_out;
  // Long-range electrostatic scratch (v2 only)
  std::vector<T> lr_q;
  std::vector<T> lr_phi;
  std::vector<T> lr_efield;
  std::vector<T> lr_efg6;
  std::vector<T> lr_s_in;
  std::vector<T> lr_s_hid;
  std::vector<T> lr_s_delta;
  std::vector<T> lr_v_gate;
  std::vector<T> lr_t_gate;
  std::vector<T> lr_dv;
  std::vector<T> lr_dt6;
};

template <typename T>
struct PackedModel {
  bool is_v2 = false;
  int32_t hidden_dim = 0;
  int32_t radial_centers = 0;
  int32_t num_layers = 0;
  int32_t lr_channels = 0;
  T cutoff = T(0);
  T inv_radial_width = T(0);
  std::vector<T> centers;
  std::vector<T> embedding;
  std::vector<PackedLayer<T>> layers;
  std::vector<PackedLRBlock<T>> lr_layers;
  std::vector<T> atom_w0_T;
  std::vector<T> atom_b0;
  std::vector<T> atom_w2_T;
  std::vector<T> atom_b2;
  std::vector<T> dipole_w;
  std::vector<T> quad_w;

  std::mutex workspace_mutex;
  ScratchWorkspace<T> ws;

  int32_t predict(int32_t natom, const int32_t* atomic_numbers,
                  const double* positions_bohr, double* out_values,
                  int32_t out_len) {
    if (natom < 1 || !atomic_numbers || !positions_bohr || !out_values) {
      return kStatusInvalidArg;
    }
    int32_t shell_count = 0;
    for (int32_t i = 0; i < natom; ++i) {
      const int32_t sh = shells_for_z(atomic_numbers[i]);
      if (sh == 0) return kStatusUnsupportedElement;
      shell_count += sh;
    }
    if (out_len != shell_count + 9 * natom) {
      return kStatusInvalidArg;
    }
    for (int32_t i = 0; i < 3 * natom; ++i) {
      if (!std::isfinite(positions_bohr[i])) return kStatusNonFinite;
    }

    std::lock_guard<std::mutex> lock(workspace_mutex);
    const int32_t H = hidden_dim;
    const int32_t K = radial_centers;
    const int32_t H2 = 2 * H;
    const int32_t H5 = 5 * H;

    // 1. Copy positions into working precision.
    ws.xyz.resize(static_cast<size_t>(natom) * 3);
    for (int32_t i = 0; i < 3 * natom; ++i) {
      ws.xyz[i] = static_cast<T>(positions_bohr[i]);
    }

    // 2. Scan unordered pairs i < j within cutoff; compute geometry once per pair.
    const T cutoff2 = cutoff * cutoff;
    const T eps_d2 = sizeof(T) == 4 ? T(1e-12) : T(1e-24);
    const T pi_over_cut = static_cast<T>(kPi / static_cast<double>(cutoff));
    const T one_third = T(1.0 / 3.0);

    ws.pair_i.clear();
    ws.pair_j.clear();
    ws.row_ptr.assign(static_cast<size_t>(natom) + 1, 0);

    for (int32_t i = 0; i < natom; ++i) {
      const T xi = ws.xyz[3 * i + 0];
      const T yi = ws.xyz[3 * i + 1];
      const T zi = ws.xyz[3 * i + 2];
      for (int32_t j = i + 1; j < natom; ++j) {
        const T dx = ws.xyz[3 * j + 0] - xi;
        const T dy = ws.xyz[3 * j + 1] - yi;
        const T dz = ws.xyz[3 * j + 2] - zi;
        const T d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < cutoff2) {
          ws.pair_i.push_back(i);
          ws.pair_j.push_back(j);
          ws.row_ptr[static_cast<size_t>(i) + 1] += 1;
          ws.row_ptr[static_cast<size_t>(j) + 1] += 1;
        }
      }
    }

    const int32_t num_pairs = static_cast<int32_t>(ws.pair_i.size());
    const int32_t num_edges = 2 * num_pairs;

    for (int32_t i = 0; i < natom; ++i) {
      ws.row_ptr[static_cast<size_t>(i) + 1] += ws.row_ptr[i];
    }

    if (num_pairs > 0) {
      ws.edge_dst.resize(static_cast<size_t>(num_edges));
      ws.edge_pair.resize(static_cast<size_t>(num_edges));
      ws.edge_sign.resize(static_cast<size_t>(num_edges));

      ws.cursor.assign(ws.row_ptr.begin(), ws.row_ptr.begin() + natom);
      for (int32_t p = 0; p < num_pairs; ++p) {
        const int32_t i = ws.pair_i[p];
        const int32_t j = ws.pair_j[p];
        const int32_t pos_ij = ws.cursor[i]++;
        ws.edge_dst[pos_ij] = j;
        ws.edge_pair[pos_ij] = p;
        ws.edge_sign[pos_ij] = 1;

        const int32_t pos_ji = ws.cursor[j]++;
        ws.edge_dst[pos_ji] = i;
        ws.edge_pair[pos_ji] = p;
        ws.edge_sign[pos_ji] = -1;
      }

      ws.pair_env_q.resize(static_cast<size_t>(num_pairs));
      ws.pair_dir.resize(static_cast<size_t>(num_pairs) * 3);
      ws.pair_dyad6.resize(static_cast<size_t>(num_pairs) * 6);
      ws.pair_radial.resize(static_cast<size_t>(num_pairs) * K);
      ws.pair_p_rad.resize(static_cast<size_t>(num_pairs) * H2);

      for (int32_t p = 0; p < num_pairs; ++p) {
        const int32_t i = ws.pair_i[p];
        const int32_t j = ws.pair_j[p];
        const T dx_raw = ws.xyz[3 * j + 0] - ws.xyz[3 * i + 0];
        const T dy_raw = ws.xyz[3 * j + 1] - ws.xyz[3 * i + 1];
        const T dz_raw = ws.xyz[3 * j + 2] - ws.xyz[3 * i + 2];
        const T d2 = dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw;
        const T d = std::sqrt(d2 + eps_d2);
        const T inv_d = T(1.0) / d;
        const T dx = dx_raw * inv_d;
        const T dy = dy_raw * inv_d;
        const T dz = dz_raw * inv_d;
        const T env = T(0.5) * (T(1.0) + std::cos(pi_over_cut * d));
        ws.pair_env_q[p] = env * T(0.25);

        T* dir_p = ws.pair_dir.data() + static_cast<size_t>(p) * 3;
        dir_p[0] = dx;
        dir_p[1] = dy;
        dir_p[2] = dz;

        T* dyad_p = ws.pair_dyad6.data() + static_cast<size_t>(p) * 6;
        dyad_p[0] = dx * dx - one_third;
        dyad_p[1] = dx * dy;
        dyad_p[2] = dy * dy - one_third;
        dyad_p[3] = dx * dz;
        dyad_p[4] = dy * dz;
        dyad_p[5] = dz * dz - one_third;

        T* rad_p = ws.pair_radial.data() + static_cast<size_t>(p) * K;
        compute_radial_row(d, env, rad_p);
      }
    }

    // 3. Initialize node states s, v, t6.
    ws.s.resize(static_cast<size_t>(natom) * H);
    ws.v.assign(static_cast<size_t>(natom) * 3 * H, T(0));
    ws.t6.assign(static_cast<size_t>(natom) * 6 * H, T(0));
    for (int32_t i = 0; i < natom; ++i) {
      std::memcpy(ws.s.data() + static_cast<size_t>(i) * H,
                  embedding.data() + static_cast<size_t>(atomic_numbers[i]) * H,
                  static_cast<size_t>(H) * sizeof(T));
    }

    ws.s_delta.resize(static_cast<size_t>(natom) * H);
    ws.v_delta.resize(static_cast<size_t>(natom) * 3 * H);
    ws.t6_delta.resize(static_cast<size_t>(natom) * 6 * H);
    ws.p_src.resize(static_cast<size_t>(natom) * H2);
    ws.p_dst.resize(static_cast<size_t>(natom) * H2);

    // Multiple of 6 to saturate the 6x16 AVX2 GEMM micro-kernel while staying in L1.
    constexpr int32_t kEdgeTile = 24;
    ws.edge_hid_tile.resize(static_cast<size_t>(kEdgeTile) * H2);
    ws.edge_out_tile.resize(static_cast<size_t>(kEdgeTile) * H5);

    ws.uw_buf.resize(static_cast<size_t>(natom) * 3 * H2);
    ws.ab_buf.resize(static_cast<size_t>(natom) * 6 * H2);
    ws.gate_in.resize(static_cast<size_t>(natom) * H5);
    ws.gate_hid.resize(static_cast<size_t>(natom) * H2);
    ws.gates.resize(static_cast<size_t>(natom) * H5);

    // 4. Interaction layers.
    for (int32_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
      const PackedLayer<T>& layer = layers[layer_idx];
      if (num_pairs > 0) {
        for (int32_t i = 0; i < natom; ++i) {
          std::memcpy(ws.p_src.data() + static_cast<size_t>(i) * H2,
                      layer.edge_b0.data(), static_cast<size_t>(H2) * sizeof(T));
        }
        gemm_acc<T>(natom, H2, H, ws.s.data(), H, layer.w_src_T.data(), H2,
                    ws.p_src.data(), H2);

        std::fill(ws.p_dst.begin(), ws.p_dst.end(), T(0));
        gemm_acc<T>(natom, H2, H, ws.s.data(), H, layer.w_dst_T.data(), H2,
                    ws.p_dst.data(), H2);

        std::fill(ws.pair_p_rad.begin(), ws.pair_p_rad.end(), T(0));
        gemm_acc<T>(num_pairs, H2, K, ws.pair_radial.data(), K,
                    layer.w_rad_T.data(), H2, ws.pair_p_rad.data(), H2);

        const int32_t out_dim = layer.edge_out_dim;
        const bool prop = layer.propagate_tensors;

        for (int32_t i = 0; i < natom; ++i) {
          const int32_t begin = ws.row_ptr[i];
          const int32_t end = ws.row_ptr[static_cast<size_t>(i) + 1];
          T* s_acc = ws.s_delta.data() + static_cast<size_t>(i) * H;
          T* v_acc = ws.v_delta.data() + static_cast<size_t>(i) * 3 * H;
          T* t_acc = ws.t6_delta.data() + static_cast<size_t>(i) * 6 * H;
          std::fill_n(s_acc, H, T(0));
          std::fill_n(v_acc, 3 * H, T(0));
          std::fill_n(t_acc, 6 * H, T(0));
          if (begin == end) continue;

          const T* p_src_i = ws.p_src.data() + static_cast<size_t>(i) * H2;
          for (int32_t e0 = begin; e0 < end; e0 += kEdgeTile) {
            const int32_t nb = std::min(kEdgeTile, end - e0);
            for (int32_t b = 0; b < nb; ++b) {
              const int32_t e = e0 + b;
              const int32_t j = ws.edge_dst[e];
              const int32_t p = ws.edge_pair[e];
              const T env_q = ws.pair_env_q[p];
              const T* p_dst_j = ws.p_dst.data() + static_cast<size_t>(j) * H2;
              const T* p_rad_p = ws.pair_p_rad.data() + static_cast<size_t>(p) * H2;
              T* hid_b = ws.edge_hid_tile.data() + static_cast<size_t>(b) * H2;
              compute_scaled_silu_sum3(p_src_i, p_dst_j, p_rad_p, env_q, H2, hid_b);

              T* out_b = ws.edge_out_tile.data() + static_cast<size_t>(b) * out_dim;
              scale_copy(layer.edge_b2.data(), env_q, out_dim, out_b);
            }

            gemm_acc<T>(nb, out_dim, H2, ws.edge_hid_tile.data(), H2,
                        layer.edge_w2_T.data(), out_dim, ws.edge_out_tile.data(),
                        out_dim);

            accumulate_edge_tile(nb, e0, H, out_dim, prop, s_acc, v_acc, t_acc);
          }
        }

        axpy_add(ws.s.data(), ws.s_delta.data(), natom * H);
        axpy_add(ws.v.data(), ws.v_delta.data(), natom * 3 * H);
        axpy_add(ws.t6.data(), ws.t6_delta.data(), natom * 6 * H);
      }

      // Node-wise linear mixing of v -> (u, w) and t6 -> (a6, b6).
      std::fill(ws.uw_buf.begin(), ws.uw_buf.end(), T(0));
      gemm_acc<T>(natom * 3, H2, H, ws.v.data(), H, layer.mix_uw_T.data(), H2,
                  ws.uw_buf.data(), H2);

      std::fill(ws.ab_buf.begin(), ws.ab_buf.end(), T(0));
      gemm_acc<T>(natom * 6, H2, H, ws.t6.data(), H, layer.mix_ab_T.data(), H2,
                  ws.ab_buf.data(), H2);

      // Compute invariant scalar features for update_mlp.
      compute_node_invariants(natom, H);

      for (int32_t i = 0; i < natom; ++i) {
        std::memcpy(ws.gate_hid.data() + static_cast<size_t>(i) * H2,
                    layer.upd_b0.data(), static_cast<size_t>(H2) * sizeof(T));
      }
      gemm_acc<T>(natom, H2, H5, ws.gate_in.data(), H5, layer.upd_w0_T.data(), H2,
                  ws.gate_hid.data(), H2);
      apply_silu_inplace(ws.gate_hid.data(), natom * H2);

      for (int32_t i = 0; i < natom; ++i) {
        std::memcpy(ws.gates.data() + static_cast<size_t>(i) * H5,
                    layer.upd_b2.data(), static_cast<size_t>(H5) * sizeof(T));
      }
      gemm_acc<T>(natom, H5, H2, ws.gate_hid.data(), H2, layer.upd_w2_T.data(), H5,
                  ws.gates.data(), H5);

      apply_node_updates(natom, H);

      if (is_v2 && layer_idx < static_cast<int32_t>(lr_layers.size())) {
        apply_lr_block(natom, H, lr_layers[layer_idx]);
      }
    }

    // 5. Readout heads + exact FP64 shell charge projection.
    const int32_t atom_out_dim = is_v2 ? 4 : 2;
    ws.atom_hid.resize(static_cast<size_t>(natom) * H);
    ws.atoms_out.resize(static_cast<size_t>(natom) * atom_out_dim);
    for (int32_t i = 0; i < natom; ++i) {
      std::memcpy(ws.atom_hid.data() + static_cast<size_t>(i) * H,
                  atom_b0.data(), static_cast<size_t>(H) * sizeof(T));
    }
    gemm_acc<T>(natom, H, H, ws.s.data(), H, atom_w0_T.data(), H,
                ws.atom_hid.data(), H);
    apply_silu_inplace(ws.atom_hid.data(), natom * H);

    for (int32_t i = 0; i < natom; ++i) {
      for (int32_t d = 0; d < atom_out_dim; ++d) {
        ws.atoms_out[static_cast<size_t>(i) * atom_out_dim + d] = atom_b2[d];
      }
    }
    gemm_acc<T>(natom, atom_out_dim, H, ws.atom_hid.data(), H, atom_w2_T.data(),
                atom_out_dim, ws.atoms_out.data(), atom_out_dim);

    if (!is_v2) {
      int32_t cursor = 0;
      long double charge_sum = 0.0L;
      for (int32_t i = 0; i < natom; ++i) {
        const int32_t sh = shells_for_z(atomic_numbers[i]);
        for (int32_t k = 0; k < sh; ++k) {
          const double val = static_cast<double>(ws.atoms_out[2 * i + k]);
          out_values[cursor++] = val;
          charge_sum += static_cast<long double>(val);
        }
      }
      const double mean_charge =
          static_cast<double>(charge_sum / static_cast<long double>(shell_count));
      for (int32_t s_idx = 0; s_idx < shell_count; ++s_idx) {
        out_values[s_idx] -= mean_charge;
      }
    } else {
      int32_t cursor = 0;
      long double charge_sum = 0.0L;
      long double weight_sum = 0.0L;
      std::vector<double> cap_w(static_cast<size_t>(shell_count));
      for (int32_t i = 0; i < natom; ++i) {
        const int32_t sh = shells_for_z(atomic_numbers[i]);
        const size_t base = static_cast<size_t>(i) * 4;
        for (int32_t k = 0; k < sh; ++k) {
          const double qv = static_cast<double>(ws.atoms_out[base + k]);
          const double cv = static_cast<double>(ws.atoms_out[base + 2 + k]);
          const double sp =
              std::log1p(std::exp(-std::abs(cv))) + (cv > 0.0 ? cv : 0.0) + 0.1;
          out_values[cursor] = qv;
          cap_w[cursor] = sp;
          charge_sum += static_cast<long double>(qv);
          weight_sum += static_cast<long double>(sp);
          ++cursor;
        }
      }
      const double ratio = static_cast<double>(charge_sum / weight_sum);
      for (int32_t s_idx = 0; s_idx < shell_count; ++s_idx) {
        out_values[s_idx] -= ratio * cap_w[s_idx];
      }
    }

    double* dip_out = out_values + shell_count;
    for (int32_t i = 0; i < natom; ++i) {
      const T* v_i = ws.v.data() + static_cast<size_t>(i) * 3 * H;
      for (int32_t d = 0; d < 3; ++d) {
        const T* vd = v_i + d * H;
        T acc = T(0);
        for (int32_t c = 0; c < H; ++c) acc += vd[c] * dipole_w[c];
        dip_out[3 * i + d] = static_cast<double>(acc);
      }
    }

    double* quad_out = out_values + shell_count + 3 * natom;
    for (int32_t i = 0; i < natom; ++i) {
      const T* t_i = ws.t6.data() + static_cast<size_t>(i) * 6 * H;
      for (int32_t q = 0; q < 6; ++q) {
        const T* tq = t_i + q * H;
        T acc = T(0);
        for (int32_t c = 0; c < H; ++c) acc += tq[c] * quad_w[c];
        quad_out[6 * i + q] = static_cast<double>(acc);
      }
    }

    for (int32_t idx = 0; idx < out_len; ++idx) {
      if (!std::isfinite(out_values[idx])) return kStatusNonFinite;
    }
    return kStatusOk;
  }

 private:
  void compute_radial_row(T d, T env, T* __restrict out) const noexcept;
  static void compute_scaled_silu_sum3(const T* __restrict a,
                                       const T* __restrict b,
                                       const T* __restrict c, T scale,
                                       int32_t n,
                                       T* __restrict out) noexcept;
  static void scale_copy(const T* __restrict src, T scale, int32_t n,
                         T* __restrict dst) noexcept;
  static void apply_silu_inplace(T* __restrict data, int32_t n) noexcept;
  static void axpy_add(T* __restrict dst, const T* __restrict src,
                       int32_t n) noexcept;
  void accumulate_edge_tile(int32_t nb, int32_t e0, int32_t H, int32_t out_dim,
                            bool prop, T* __restrict s_acc,
                            T* __restrict v_acc,
                            T* __restrict t_acc) const noexcept;
  void compute_node_invariants(int32_t natom, int32_t H) noexcept;
  void apply_node_updates(int32_t natom, int32_t H) noexcept;
  void accumulate_lr_pairs(int32_t natom,
                           const PackedLRBlock<T>& lr) noexcept;
  void apply_lr_block(int32_t natom, int32_t H,
                      const PackedLRBlock<T>& lr) noexcept;
};

template <typename T>
void PackedModel<T>::compute_radial_row(T d, T env,
                                        T* __restrict out) const noexcept {
  const int32_t K = radial_centers;
  for (int32_t k = 0; k < K; ++k) {
    const T arg = (d - centers[k]) * inv_radial_width;
    out[k] = std::exp(-(arg * arg)) * env;
  }
}

template <typename T>
void PackedModel<T>::compute_scaled_silu_sum3(const T* __restrict a,
                                              const T* __restrict b,
                                              const T* __restrict c, T scale,
                                              int32_t n,
                                              T* __restrict out) noexcept {
  for (int32_t m = 0; m < n; ++m) {
    out[m] = scalar_silu(a[m] + b[m] + c[m]) * scale;
  }
}

template <typename T>
void PackedModel<T>::scale_copy(const T* __restrict src, T scale, int32_t n,
                                T* __restrict dst) noexcept {
  for (int32_t i = 0; i < n; ++i) dst[i] = src[i] * scale;
}

template <typename T>
void PackedModel<T>::apply_silu_inplace(T* __restrict data, int32_t n) noexcept {
  for (int32_t i = 0; i < n; ++i) data[i] = scalar_silu(data[i]);
}

template <typename T>
void PackedModel<T>::axpy_add(T* __restrict dst, const T* __restrict src,
                              int32_t n) noexcept {
  for (int32_t i = 0; i < n; ++i) dst[i] += src[i];
}

template <typename T>
void PackedModel<T>::accumulate_edge_tile(int32_t nb, int32_t e0, int32_t H,
                                          int32_t out_dim, bool prop,
                                          T* __restrict s_acc,
                                          T* __restrict v_acc,
                                          T* __restrict t_acc) const noexcept {
  for (int32_t b = 0; b < nb; ++b) {
    const int32_t e = e0 + b;
    const int32_t j = ws.edge_dst[e];
    const int32_t p = ws.edge_pair[e];
    const T sgn = static_cast<T>(ws.edge_sign[e]);
    const T* dir_p = ws.pair_dir.data() + static_cast<size_t>(p) * 3;
    const T* dyad_p = ws.pair_dyad6.data() + static_cast<size_t>(p) * 6;
    const T* out_b = ws.edge_out_tile.data() + static_cast<size_t>(b) * out_dim;
    const T* m_s = out_b;
    const T* g_v_dir = out_b + H;
    const T dx = sgn * dir_p[0];
    const T dy = sgn * dir_p[1];
    const T dz = sgn * dir_p[2];

    for (int32_t c = 0; c < H; ++c) s_acc[c] += m_s[c];
    if (prop) {
      const T* g_v_prop = out_b + 2 * H;
      const T* g_t_dir = out_b + 3 * H;
      const T* g_t_prop = out_b + 4 * H;
      const T* v_j = ws.v.data() + static_cast<size_t>(j) * 3 * H;
      const T* t_j = ws.t6.data() + static_cast<size_t>(j) * 6 * H;
      for (int32_t c = 0; c < H; ++c) {
        const T vd = g_v_dir[c], vp = g_v_prop[c];
        v_acc[0 * H + c] += vd * dx + vp * v_j[0 * H + c];
        v_acc[1 * H + c] += vd * dy + vp * v_j[1 * H + c];
        v_acc[2 * H + c] += vd * dz + vp * v_j[2 * H + c];
      }
      for (int32_t q = 0; q < 6; ++q) {
        const T dq = dyad_p[q];
        const T* tjq = t_j + q * H;
        T* taq = t_acc + q * H;
        for (int32_t c = 0; c < H; ++c) {
          taq[c] += g_t_dir[c] * dq + g_t_prop[c] * tjq[c];
        }
      }
    } else {
      const T* g_t_dir = out_b + 2 * H;
      for (int32_t c = 0; c < H; ++c) {
        const T vd = g_v_dir[c];
        v_acc[0 * H + c] += vd * dx;
        v_acc[1 * H + c] += vd * dy;
        v_acc[2 * H + c] += vd * dz;
      }
      for (int32_t q = 0; q < 6; ++q) {
        const T dq = dyad_p[q];
        T* taq = t_acc + q * H;
        for (int32_t c = 0; c < H; ++c) taq[c] += g_t_dir[c] * dq;
      }
    }
  }
}

template <typename T>
void PackedModel<T>::compute_node_invariants(int32_t natom,
                                             int32_t H) noexcept {
  const int32_t H2 = 2 * H;
  const int32_t H5 = 5 * H;
  static constexpr T kW6[6] = {T(1), T(2), T(1), T(2), T(2), T(1)};
  for (int32_t i = 0; i < natom; ++i) {
    const T* s_i = ws.s.data() + static_cast<size_t>(i) * H;
    const T* uw_i = ws.uw_buf.data() + static_cast<size_t>(i) * 3 * H2;
    const T* ab_i = ws.ab_buf.data() + static_cast<size_t>(i) * 6 * H2;
    T* gin = ws.gate_in.data() + static_cast<size_t>(i) * H5;

    const T* ux = uw_i + 0 * H2;
    const T* wx = ux + H;
    const T* uy = uw_i + 1 * H2;
    const T* wy = uy + H;
    const T* uz = uw_i + 2 * H2;
    const T* wz = uz + H;

    for (int32_t c = 0; c < H; ++c) {
      const T u_sq = ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c];
      const T w_sq = wx[c] * wx[c] + wy[c] * wy[c] + wz[c] * wz[c];
      const T uv_dot_raw = ux[c] * wx[c] + uy[c] * wy[c] + uz[c] * wz[c];

      T a_sq = T(0), b_sq = T(0), ab_dot_raw = T(0);
      for (int32_t q = 0; q < 6; ++q) {
        const T aq = ab_i[q * H2 + c];
        const T bq = ab_i[q * H2 + H + c];
        a_sq += kW6[q] * aq * aq;
        b_sq += kW6[q] * bq * bq;
        ab_dot_raw += kW6[q] * aq * bq;
      }

      gin[0 * H + c] = s_i[c];
      gin[1 * H + c] = std::sqrt(w_sq + T(1e-12)) - T(1e-6);
      gin[2 * H + c] = std::sqrt(b_sq + T(1e-12)) - T(1e-6);
      gin[3 * H + c] = uv_dot_raw / std::sqrt(u_sq + w_sq + T(1.0));
      gin[4 * H + c] = ab_dot_raw / std::sqrt(a_sq + b_sq + T(1.0));
    }
  }
}

template <typename T>
void PackedModel<T>::apply_node_updates(int32_t natom, int32_t H) noexcept {
  const int32_t H2 = 2 * H;
  const int32_t H5 = 5 * H;
  const T one_third = T(1.0 / 3.0);
  for (int32_t i = 0; i < natom; ++i) {
    T* s_i = ws.s.data() + static_cast<size_t>(i) * H;
    T* v_i = ws.v.data() + static_cast<size_t>(i) * 3 * H;
    T* t_i = ws.t6.data() + static_cast<size_t>(i) * 6 * H;
    const T* uw_i = ws.uw_buf.data() + static_cast<size_t>(i) * 3 * H2;
    const T* ab_i = ws.ab_buf.data() + static_cast<size_t>(i) * 6 * H2;
    const T* g = ws.gates.data() + static_cast<size_t>(i) * H5;

    const T* ds = g + 0 * H;
    const T* a_vv = g + 1 * H;
    const T* a_vt = g + 2 * H;
    const T* a_tt = g + 3 * H;
    const T* a_tv = g + 4 * H;

    const T* ux = uw_i + 0 * H2;
    const T* wx = ux + H;
    const T* uy = uw_i + 1 * H2;
    const T* wy = uy + H;
    const T* uz = uw_i + 2 * H2;
    const T* wz = uz + H;

    const T* a0 = ab_i + 0 * H2;
    const T* a1 = ab_i + 1 * H2;
    const T* a2 = ab_i + 2 * H2;
    const T* a3 = ab_i + 3 * H2;
    const T* a4 = ab_i + 4 * H2;
    const T* a5 = ab_i + 5 * H2;

    for (int32_t c = 0; c < H; ++c) {
      const T uxc = ux[c], uyc = uy[c], uzc = uz[c];
      const T wxc = wx[c], wyc = wy[c], wzc = wz[c];
      const T a0c = a0[c], a1c = a1[c], a2c = a2[c];
      const T a3c = a3[c], a4c = a4[c], a5c = a5[c];

      const T u_sq = uxc * uxc + uyc * uyc + uzc * uzc;
      const T w_sq = wxc * wxc + wyc * wyc + wzc * wzc;
      const T a_sq = a0c * a0c + T(2) * a1c * a1c + a2c * a2c +
                     T(2) * a3c * a3c + T(2) * a4c * a4c + a5c * a5c;

      const T inv_a_norm = T(1.0) / std::sqrt(a_sq + T(1.0));
      const T inv_uv_scale = T(1.0) / std::sqrt(u_sq + w_sq + T(1.0));

      const T cx = (a0c * wxc + a1c * wyc + a3c * wzc) * inv_a_norm;
      const T cy = (a1c * wxc + a2c * wyc + a4c * wzc) * inv_a_norm;
      const T cz = (a3c * wxc + a4c * wyc + a5c * wzc) * inv_a_norm;

      const T oxx = uxc * wxc;
      const T oyy = uyc * wyc;
      const T ozz = uzc * wzc;
      const T tr3 = (oxx + oyy + ozz) * one_third;

      const T vov0 = (oxx - tr3) * inv_uv_scale;
      const T vov1 = T(0.5) * (uxc * wyc + uyc * wxc) * inv_uv_scale;
      const T vov2 = (oyy - tr3) * inv_uv_scale;
      const T vov3 = T(0.5) * (uxc * wzc + uzc * wxc) * inv_uv_scale;
      const T vov4 = T(0.5) * (uyc * wzc + uzc * wyc) * inv_uv_scale;
      const T vov5 = (ozz - tr3) * inv_uv_scale;

      s_i[c] += ds[c];

      const T gvv = a_vv[c], gvt = a_vt[c];
      v_i[0 * H + c] += gvv * uxc + gvt * cx;
      v_i[1 * H + c] += gvv * uyc + gvt * cy;
      v_i[2 * H + c] += gvv * uzc + gvt * cz;

      const T gtt = a_tt[c], gtv = a_tv[c];
      t_i[0 * H + c] += gtt * a0c + gtv * vov0;
      t_i[1 * H + c] += gtt * a1c + gtv * vov1;
      t_i[2 * H + c] += gtt * a2c + gtv * vov2;
      t_i[3 * H + c] += gtt * a3c + gtv * vov3;
      t_i[4 * H + c] += gtt * a4c + gtv * vov4;
      t_i[5 * H + c] += gtt * a5c + gtv * vov5;
    }
  }
}

#if DEEPXTB_HAS_AVX2
inline __m256 fast_rsqrt_nr_avx2(__m256 x) noexcept {
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 three = _mm256_set1_ps(3.0f);
  const __m256 r = _mm256_rsqrt_ps(x);
  return _mm256_mul_ps(
      _mm256_mul_ps(half, r),
      _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
}

template <>
void PackedModel<float>::compute_radial_row(float d, float env,
                                            float* __restrict out) const noexcept {
  const int32_t K = radial_centers;
  const __m256 vd = _mm256_set1_ps(d);
  const __m256 vinv = _mm256_set1_ps(inv_radial_width);
  const __m256 venv = _mm256_set1_ps(env);
  const __m256 vzero = _mm256_setzero_ps();
  int32_t k = 0;
  for (; k + 8 <= K; k += 8) {
    const __m256 vc = _mm256_loadu_ps(centers.data() + k);
    const __m256 arg = _mm256_mul_ps(_mm256_sub_ps(vd, vc), vinv);
    const __m256 neg_sq = _mm256_fnmadd_ps(arg, arg, vzero);
    _mm256_storeu_ps(out + k, _mm256_mul_ps(fast_expf_avx2(neg_sq), venv));
  }
  for (; k < K; ++k) {
    const float arg = (d - centers[k]) * inv_radial_width;
    out[k] = std::exp(-(arg * arg)) * env;
  }
}

template <>
void PackedModel<float>::compute_scaled_silu_sum3(
    const float* __restrict a, const float* __restrict b,
    const float* __restrict c, float scale, int32_t n,
    float* __restrict out) noexcept {
  const __m256 vscale = _mm256_set1_ps(scale);
  int32_t m = 0;
  for (; m + 8 <= n; m += 8) {
    const __m256 x = _mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(a + m), _mm256_loadu_ps(b + m)),
        _mm256_loadu_ps(c + m));
    _mm256_storeu_ps(out + m, _mm256_mul_ps(fast_silu_avx2(x), vscale));
  }
  for (; m < n; ++m) {
    out[m] = scalar_silu(a[m] + b[m] + c[m]) * scale;
  }
}

template <>
void PackedModel<float>::scale_copy(const float* __restrict src, float scale,
                                    int32_t n, float* __restrict dst) noexcept {
  const __m256 vscale = _mm256_set1_ps(scale);
  int32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vscale));
  }
  for (; i < n; ++i) dst[i] = src[i] * scale;
}

template <>
void PackedModel<float>::apply_silu_inplace(float* __restrict data,
                                            int32_t n) noexcept {
  int32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(data + i, fast_silu_avx2(_mm256_loadu_ps(data + i)));
  }
  for (; i < n; ++i) data[i] = scalar_silu(data[i]);
}

template <>
void PackedModel<float>::axpy_add(float* __restrict dst,
                                  const float* __restrict src,
                                  int32_t n) noexcept {
  int32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i,
                     _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
  }
  for (; i < n; ++i) dst[i] += src[i];
}

// Register-pinned AVX2 edge-tile accumulation: keeps all 10 accumulators
// (s, v[0..2], t6[0..5]) in YMM registers across all nb edges in the tile!
template <>
void PackedModel<float>::accumulate_edge_tile(
    int32_t nb, int32_t e0, int32_t H, int32_t out_dim, bool prop,
    float* __restrict s_acc, float* __restrict v_acc,
    float* __restrict t_acc) const noexcept {
  int32_t c = 0;
  for (; c + 8 <= H; c += 8) {
    __m256 sa = _mm256_loadu_ps(s_acc + c);
    __m256 v0 = _mm256_loadu_ps(v_acc + 0 * H + c);
    __m256 v1 = _mm256_loadu_ps(v_acc + 1 * H + c);
    __m256 v2 = _mm256_loadu_ps(v_acc + 2 * H + c);
    __m256 t0 = _mm256_loadu_ps(t_acc + 0 * H + c);
    __m256 t1 = _mm256_loadu_ps(t_acc + 1 * H + c);
    __m256 t2 = _mm256_loadu_ps(t_acc + 2 * H + c);
    __m256 t3 = _mm256_loadu_ps(t_acc + 3 * H + c);
    __m256 t4 = _mm256_loadu_ps(t_acc + 4 * H + c);
    __m256 t5 = _mm256_loadu_ps(t_acc + 5 * H + c);

    if (prop) {
      for (int32_t b = 0; b < nb; ++b) {
        const int32_t e = e0 + b;
        const int32_t j = ws.edge_dst[e];
        const int32_t p = ws.edge_pair[e];
        const float sgn = static_cast<float>(ws.edge_sign[e]);
        const float* dir_p = ws.pair_dir.data() + static_cast<size_t>(p) * 3;
        const float* dyad_p = ws.pair_dyad6.data() + static_cast<size_t>(p) * 6;
        const float* out_b =
            ws.edge_out_tile.data() + static_cast<size_t>(b) * out_dim + c;

        sa = _mm256_add_ps(sa, _mm256_loadu_ps(out_b));

        const __m256 gvd = _mm256_loadu_ps(out_b + H);
        const __m256 gvp = _mm256_loadu_ps(out_b + 2 * H);
        const float* vj = ws.v.data() + static_cast<size_t>(j) * 3 * H + c;
        v0 = _mm256_fmadd_ps(gvd, _mm256_set1_ps(sgn * dir_p[0]),
                             _mm256_fmadd_ps(gvp, _mm256_loadu_ps(vj + 0 * H), v0));
        v1 = _mm256_fmadd_ps(gvd, _mm256_set1_ps(sgn * dir_p[1]),
                             _mm256_fmadd_ps(gvp, _mm256_loadu_ps(vj + 1 * H), v1));
        v2 = _mm256_fmadd_ps(gvd, _mm256_set1_ps(sgn * dir_p[2]),
                             _mm256_fmadd_ps(gvp, _mm256_loadu_ps(vj + 2 * H), v2));

        const __m256 gtd = _mm256_loadu_ps(out_b + 3 * H);
        const __m256 gtp = _mm256_loadu_ps(out_b + 4 * H);
        const float* tj = ws.t6.data() + static_cast<size_t>(j) * 6 * H + c;
        t0 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 0),
                             _mm256_fmadd_ps(gtp, _mm256_loadu_ps(tj + 0 * H), t0));
        t1 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 1),
                             _mm256_fmadd_ps(gtp, _mm256_loadu_ps(tj + 1 * H), t1));
        t2 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 2),
                             _mm256_fmadd_ps(gtp, _mm256_loadu_ps(tj + 2 * H), t2));
        t3 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 3),
                             _mm256_fmadd_ps(gtp, _mm256_loadu_ps(tj + 3 * H), t3));
        t4 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 4),
                             _mm256_fmadd_ps(gtp, _mm256_loadu_ps(tj + 4 * H), t4));
        t5 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 5),
                             _mm256_fmadd_ps(gtp, _mm256_loadu_ps(tj + 5 * H), t5));
      }
    } else {
      for (int32_t b = 0; b < nb; ++b) {
        const int32_t e = e0 + b;
        const int32_t p = ws.edge_pair[e];
        const float sgn = static_cast<float>(ws.edge_sign[e]);
        const float* dir_p = ws.pair_dir.data() + static_cast<size_t>(p) * 3;
        const float* dyad_p = ws.pair_dyad6.data() + static_cast<size_t>(p) * 6;
        const float* out_b =
            ws.edge_out_tile.data() + static_cast<size_t>(b) * out_dim + c;

        sa = _mm256_add_ps(sa, _mm256_loadu_ps(out_b));

        const __m256 gvd = _mm256_loadu_ps(out_b + H);
        v0 = _mm256_fmadd_ps(gvd, _mm256_set1_ps(sgn * dir_p[0]), v0);
        v1 = _mm256_fmadd_ps(gvd, _mm256_set1_ps(sgn * dir_p[1]), v1);
        v2 = _mm256_fmadd_ps(gvd, _mm256_set1_ps(sgn * dir_p[2]), v2);

        const __m256 gtd = _mm256_loadu_ps(out_b + 2 * H);
        t0 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 0), t0);
        t1 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 1), t1);
        t2 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 2), t2);
        t3 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 3), t3);
        t4 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 4), t4);
        t5 = _mm256_fmadd_ps(gtd, _mm256_broadcast_ss(dyad_p + 5), t5);
      }
    }

    _mm256_storeu_ps(s_acc + c, sa);
    _mm256_storeu_ps(v_acc + 0 * H + c, v0);
    _mm256_storeu_ps(v_acc + 1 * H + c, v1);
    _mm256_storeu_ps(v_acc + 2 * H + c, v2);
    _mm256_storeu_ps(t_acc + 0 * H + c, t0);
    _mm256_storeu_ps(t_acc + 1 * H + c, t1);
    _mm256_storeu_ps(t_acc + 2 * H + c, t2);
    _mm256_storeu_ps(t_acc + 3 * H + c, t3);
    _mm256_storeu_ps(t_acc + 4 * H + c, t4);
    _mm256_storeu_ps(t_acc + 5 * H + c, t5);
  }

  if (c < H) {
    for (int32_t b = 0; b < nb; ++b) {
      const int32_t e = e0 + b;
      const int32_t j = ws.edge_dst[e];
      const int32_t p = ws.edge_pair[e];
      const float sgn = static_cast<float>(ws.edge_sign[e]);
      const float* dir_p = ws.pair_dir.data() + static_cast<size_t>(p) * 3;
      const float* dyad_p = ws.pair_dyad6.data() + static_cast<size_t>(p) * 6;
      const float* out_b = ws.edge_out_tile.data() + static_cast<size_t>(b) * out_dim;
      const float dx = sgn * dir_p[0], dy = sgn * dir_p[1], dz = sgn * dir_p[2];
      for (int32_t ch = c; ch < H; ++ch) s_acc[ch] += out_b[ch];
      if (prop) {
        const float* vj = ws.v.data() + static_cast<size_t>(j) * 3 * H;
        const float* tj = ws.t6.data() + static_cast<size_t>(j) * 6 * H;
        for (int32_t ch = c; ch < H; ++ch) {
          const float vd = out_b[H + ch], vp = out_b[2 * H + ch];
          v_acc[0 * H + ch] += vd * dx + vp * vj[0 * H + ch];
          v_acc[1 * H + ch] += vd * dy + vp * vj[1 * H + ch];
          v_acc[2 * H + ch] += vd * dz + vp * vj[2 * H + ch];
          const float td = out_b[3 * H + ch], tp = out_b[4 * H + ch];
          for (int32_t q = 0; q < 6; ++q) {
            t_acc[q * H + ch] += td * dyad_p[q] + tp * tj[q * H + ch];
          }
        }
      } else {
        for (int32_t ch = c; ch < H; ++ch) {
          const float vd = out_b[H + ch];
          v_acc[0 * H + ch] += vd * dx;
          v_acc[1 * H + ch] += vd * dy;
          v_acc[2 * H + ch] += vd * dz;
          const float td = out_b[2 * H + ch];
          for (int32_t q = 0; q < 6; ++q) t_acc[q * H + ch] += td * dyad_p[q];
        }
      }
    }
  }
}

template <>
void PackedModel<float>::compute_node_invariants(int32_t natom,
                                                 int32_t H) noexcept {
  const int32_t H2 = 2 * H;
  const int32_t H5 = 5 * H;
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256 v_two = _mm256_set1_ps(2.0f);
  const __m256 v_eps2 = _mm256_set1_ps(1e-12f);
  const __m256 v_eps = _mm256_set1_ps(1e-6f);
  static constexpr float kW6[6] = {1.0f, 2.0f, 1.0f, 2.0f, 2.0f, 1.0f};

  for (int32_t i = 0; i < natom; ++i) {
    const float* s_i = ws.s.data() + static_cast<size_t>(i) * H;
    const float* uw_i = ws.uw_buf.data() + static_cast<size_t>(i) * 3 * H2;
    const float* ab_i = ws.ab_buf.data() + static_cast<size_t>(i) * 6 * H2;
    float* gin = ws.gate_in.data() + static_cast<size_t>(i) * H5;

    const float* ux = uw_i + 0 * H2;
    const float* wx = ux + H;
    const float* uy = uw_i + 1 * H2;
    const float* wy = uy + H;
    const float* uz = uw_i + 2 * H2;
    const float* wz = uz + H;

    int32_t c = 0;
    for (; c + 8 <= H; c += 8) {
      const __m256 vux = _mm256_loadu_ps(ux + c);
      const __m256 vuy = _mm256_loadu_ps(uy + c);
      const __m256 vuz = _mm256_loadu_ps(uz + c);
      const __m256 vwx = _mm256_loadu_ps(wx + c);
      const __m256 vwy = _mm256_loadu_ps(wy + c);
      const __m256 vwz = _mm256_loadu_ps(wz + c);

      const __m256 u_sq = _mm256_fmadd_ps(
          vux, vux, _mm256_fmadd_ps(vuy, vuy, _mm256_mul_ps(vuz, vuz)));
      const __m256 w_sq = _mm256_fmadd_ps(
          vwx, vwx, _mm256_fmadd_ps(vwy, vwy, _mm256_mul_ps(vwz, vwz)));
      const __m256 uv_dot = _mm256_fmadd_ps(
          vux, vwx, _mm256_fmadd_ps(vuy, vwy, _mm256_mul_ps(vuz, vwz)));

      const __m256 a0 = _mm256_loadu_ps(ab_i + 0 * H2 + c);
      const __m256 b0 = _mm256_loadu_ps(ab_i + 0 * H2 + H + c);
      const __m256 a1 = _mm256_loadu_ps(ab_i + 1 * H2 + c);
      const __m256 b1 = _mm256_loadu_ps(ab_i + 1 * H2 + H + c);
      const __m256 a2 = _mm256_loadu_ps(ab_i + 2 * H2 + c);
      const __m256 b2 = _mm256_loadu_ps(ab_i + 2 * H2 + H + c);
      const __m256 a3 = _mm256_loadu_ps(ab_i + 3 * H2 + c);
      const __m256 b3 = _mm256_loadu_ps(ab_i + 3 * H2 + H + c);
      const __m256 a4 = _mm256_loadu_ps(ab_i + 4 * H2 + c);
      const __m256 b4 = _mm256_loadu_ps(ab_i + 4 * H2 + H + c);
      const __m256 a5 = _mm256_loadu_ps(ab_i + 5 * H2 + c);
      const __m256 b5 = _mm256_loadu_ps(ab_i + 5 * H2 + H + c);

      __m256 a_off = _mm256_fmadd_ps(
          a1, a1, _mm256_fmadd_ps(a3, a3, _mm256_mul_ps(a4, a4)));
      __m256 a_sq = _mm256_fmadd_ps(
          v_two, a_off,
          _mm256_fmadd_ps(a0, a0, _mm256_fmadd_ps(a2, a2, _mm256_mul_ps(a5, a5))));

      __m256 b_off = _mm256_fmadd_ps(
          b1, b1, _mm256_fmadd_ps(b3, b3, _mm256_mul_ps(b4, b4)));
      __m256 b_sq = _mm256_fmadd_ps(
          v_two, b_off,
          _mm256_fmadd_ps(b0, b0, _mm256_fmadd_ps(b2, b2, _mm256_mul_ps(b5, b5))));

      __m256 ab_off = _mm256_fmadd_ps(
          a1, b1, _mm256_fmadd_ps(a3, b3, _mm256_mul_ps(a4, b4)));
      __m256 ab_dot = _mm256_fmadd_ps(
          v_two, ab_off,
          _mm256_fmadd_ps(a0, b0, _mm256_fmadd_ps(a2, b2, _mm256_mul_ps(a5, b5))));

      _mm256_storeu_ps(gin + 0 * H + c, _mm256_loadu_ps(s_i + c));
      _mm256_storeu_ps(
          gin + 1 * H + c,
          _mm256_sub_ps(_mm256_sqrt_ps(_mm256_add_ps(w_sq, v_eps2)), v_eps));
      _mm256_storeu_ps(
          gin + 2 * H + c,
          _mm256_sub_ps(_mm256_sqrt_ps(_mm256_add_ps(b_sq, v_eps2)), v_eps));
      _mm256_storeu_ps(
          gin + 3 * H + c,
          _mm256_mul_ps(uv_dot,
                        fast_rsqrt_nr_avx2(_mm256_add_ps(_mm256_add_ps(u_sq, w_sq), v_one))));
      _mm256_storeu_ps(
          gin + 4 * H + c,
          _mm256_mul_ps(ab_dot,
                        fast_rsqrt_nr_avx2(_mm256_add_ps(_mm256_add_ps(a_sq, b_sq), v_one))));
    }
    for (; c < H; ++c) {
      const float u_sq = ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c];
      const float w_sq = wx[c] * wx[c] + wy[c] * wy[c] + wz[c] * wz[c];
      const float uv_dot_raw = ux[c] * wx[c] + uy[c] * wy[c] + uz[c] * wz[c];
      float a_sq = 0.0f, b_sq = 0.0f, ab_dot_raw = 0.0f;
      for (int32_t q = 0; q < 6; ++q) {
        const float aq = ab_i[q * H2 + c], bq = ab_i[q * H2 + H + c];
        a_sq += kW6[q] * aq * aq;
        b_sq += kW6[q] * bq * bq;
        ab_dot_raw += kW6[q] * aq * bq;
      }
      gin[0 * H + c] = s_i[c];
      gin[1 * H + c] = std::sqrt(w_sq + 1e-12f) - 1e-6f;
      gin[2 * H + c] = std::sqrt(b_sq + 1e-12f) - 1e-6f;
      gin[3 * H + c] = uv_dot_raw / std::sqrt(u_sq + w_sq + 1.0f);
      gin[4 * H + c] = ab_dot_raw / std::sqrt(a_sq + b_sq + 1.0f);
    }
  }
}

template <>
void PackedModel<float>::apply_node_updates(int32_t natom, int32_t H) noexcept {
  const int32_t H2 = 2 * H;
  const int32_t H5 = 5 * H;
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256 v_two = _mm256_set1_ps(2.0f);
  const __m256 v_half = _mm256_set1_ps(0.5f);
  const __m256 v_third = _mm256_set1_ps(1.0f / 3.0f);

  for (int32_t i = 0; i < natom; ++i) {
    float* s_i = ws.s.data() + static_cast<size_t>(i) * H;
    float* v_i = ws.v.data() + static_cast<size_t>(i) * 3 * H;
    float* t_i = ws.t6.data() + static_cast<size_t>(i) * 6 * H;
    const float* uw_i = ws.uw_buf.data() + static_cast<size_t>(i) * 3 * H2;
    const float* ab_i = ws.ab_buf.data() + static_cast<size_t>(i) * 6 * H2;
    const float* g = ws.gates.data() + static_cast<size_t>(i) * H5;

    const float* ux = uw_i + 0 * H2;
    const float* wx = ux + H;
    const float* uy = uw_i + 1 * H2;
    const float* wy = uy + H;
    const float* uz = uw_i + 2 * H2;
    const float* wz = uz + H;

    const float* a0 = ab_i + 0 * H2;
    const float* a1 = ab_i + 1 * H2;
    const float* a2 = ab_i + 2 * H2;
    const float* a3 = ab_i + 3 * H2;
    const float* a4 = ab_i + 4 * H2;
    const float* a5 = ab_i + 5 * H2;

    int32_t c = 0;
    for (; c + 8 <= H; c += 8) {
      const __m256 vux = _mm256_loadu_ps(ux + c);
      const __m256 vuy = _mm256_loadu_ps(uy + c);
      const __m256 vuz = _mm256_loadu_ps(uz + c);
      const __m256 vwx = _mm256_loadu_ps(wx + c);
      const __m256 vwy = _mm256_loadu_ps(wy + c);
      const __m256 vwz = _mm256_loadu_ps(wz + c);

      const __m256 va0 = _mm256_loadu_ps(a0 + c);
      const __m256 va1 = _mm256_loadu_ps(a1 + c);
      const __m256 va2 = _mm256_loadu_ps(a2 + c);
      const __m256 va3 = _mm256_loadu_ps(a3 + c);
      const __m256 va4 = _mm256_loadu_ps(a4 + c);
      const __m256 va5 = _mm256_loadu_ps(a5 + c);

      const __m256 u_sq = _mm256_fmadd_ps(
          vux, vux, _mm256_fmadd_ps(vuy, vuy, _mm256_mul_ps(vuz, vuz)));
      const __m256 w_sq = _mm256_fmadd_ps(
          vwx, vwx, _mm256_fmadd_ps(vwy, vwy, _mm256_mul_ps(vwz, vwz)));
      const __m256 a_off = _mm256_fmadd_ps(
          va1, va1, _mm256_fmadd_ps(va3, va3, _mm256_mul_ps(va4, va4)));
      const __m256 a_sq = _mm256_fmadd_ps(
          v_two, a_off,
          _mm256_fmadd_ps(va0, va0, _mm256_fmadd_ps(va2, va2, _mm256_mul_ps(va5, va5))));

      const __m256 inv_a = fast_rsqrt_nr_avx2(_mm256_add_ps(a_sq, v_one));
      const __m256 inv_uv =
          fast_rsqrt_nr_avx2(_mm256_add_ps(_mm256_add_ps(u_sq, w_sq), v_one));

      _mm256_storeu_ps(
          s_i + c, _mm256_add_ps(_mm256_loadu_ps(s_i + c), _mm256_loadu_ps(g + c)));

      const __m256 gvv = _mm256_loadu_ps(g + 1 * H + c);
      const __m256 gvt_s = _mm256_mul_ps(_mm256_loadu_ps(g + 2 * H + c), inv_a);

      const __m256 cx = _mm256_fmadd_ps(
          va0, vwx, _mm256_fmadd_ps(va1, vwy, _mm256_mul_ps(va3, vwz)));
      const __m256 cy = _mm256_fmadd_ps(
          va1, vwx, _mm256_fmadd_ps(va2, vwy, _mm256_mul_ps(va4, vwz)));
      const __m256 cz = _mm256_fmadd_ps(
          va3, vwx, _mm256_fmadd_ps(va4, vwy, _mm256_mul_ps(va5, vwz)));

      _mm256_storeu_ps(
          v_i + 0 * H + c,
          _mm256_fmadd_ps(gvt_s, cx,
                          _mm256_fmadd_ps(gvv, vux, _mm256_loadu_ps(v_i + 0 * H + c))));
      _mm256_storeu_ps(
          v_i + 1 * H + c,
          _mm256_fmadd_ps(gvt_s, cy,
                          _mm256_fmadd_ps(gvv, vuy, _mm256_loadu_ps(v_i + 1 * H + c))));
      _mm256_storeu_ps(
          v_i + 2 * H + c,
          _mm256_fmadd_ps(gvt_s, cz,
                          _mm256_fmadd_ps(gvv, vuz, _mm256_loadu_ps(v_i + 2 * H + c))));

      const __m256 gtt = _mm256_loadu_ps(g + 3 * H + c);
      const __m256 gtv_s = _mm256_mul_ps(_mm256_loadu_ps(g + 4 * H + c), inv_uv);
      const __m256 gtv_sh = _mm256_mul_ps(gtv_s, v_half);

      const __m256 oxx = _mm256_mul_ps(vux, vwx);
      const __m256 oyy = _mm256_mul_ps(vuy, vwy);
      const __m256 ozz = _mm256_mul_ps(vuz, vwz);
      const __m256 tr3 = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(oxx, oyy), ozz), v_third);

      _mm256_storeu_ps(
          t_i + 0 * H + c,
          _mm256_fmadd_ps(gtv_s, _mm256_sub_ps(oxx, tr3),
                          _mm256_fmadd_ps(gtt, va0, _mm256_loadu_ps(t_i + 0 * H + c))));
      _mm256_storeu_ps(
          t_i + 1 * H + c,
          _mm256_fmadd_ps(gtv_sh, _mm256_fmadd_ps(vux, vwy, _mm256_mul_ps(vuy, vwx)),
                          _mm256_fmadd_ps(gtt, va1, _mm256_loadu_ps(t_i + 1 * H + c))));
      _mm256_storeu_ps(
          t_i + 2 * H + c,
          _mm256_fmadd_ps(gtv_s, _mm256_sub_ps(oyy, tr3),
                          _mm256_fmadd_ps(gtt, va2, _mm256_loadu_ps(t_i + 2 * H + c))));
      _mm256_storeu_ps(
          t_i + 3 * H + c,
          _mm256_fmadd_ps(gtv_sh, _mm256_fmadd_ps(vux, vwz, _mm256_mul_ps(vuz, vwx)),
                          _mm256_fmadd_ps(gtt, va3, _mm256_loadu_ps(t_i + 3 * H + c))));
      _mm256_storeu_ps(
          t_i + 4 * H + c,
          _mm256_fmadd_ps(gtv_sh, _mm256_fmadd_ps(vuy, vwz, _mm256_mul_ps(vuz, vwy)),
                          _mm256_fmadd_ps(gtt, va4, _mm256_loadu_ps(t_i + 4 * H + c))));
      _mm256_storeu_ps(
          t_i + 5 * H + c,
          _mm256_fmadd_ps(gtv_s, _mm256_sub_ps(ozz, tr3),
                          _mm256_fmadd_ps(gtt, va5, _mm256_loadu_ps(t_i + 5 * H + c))));
    }
    for (; c < H; ++c) {
      const float uxc = ux[c], uyc = uy[c], uzc = uz[c];
      const float wxc = wx[c], wyc = wy[c], wzc = wz[c];
      const float a0c = a0[c], a1c = a1[c], a2c = a2[c];
      const float a3c = a3[c], a4c = a4[c], a5c = a5[c];
      const float u_sq = uxc * uxc + uyc * uyc + uzc * uzc;
      const float w_sq = wxc * wxc + wyc * wyc + wzc * wzc;
      const float a_sq = a0c * a0c + 2.0f * a1c * a1c + a2c * a2c +
                         2.0f * a3c * a3c + 2.0f * a4c * a4c + a5c * a5c;
      const float inv_a_norm = 1.0f / std::sqrt(a_sq + 1.0f);
      const float inv_uv_scale = 1.0f / std::sqrt(u_sq + w_sq + 1.0f);
      const float cx = (a0c * wxc + a1c * wyc + a3c * wzc) * inv_a_norm;
      const float cy = (a1c * wxc + a2c * wyc + a4c * wzc) * inv_a_norm;
      const float cz = (a3c * wxc + a4c * wyc + a5c * wzc) * inv_a_norm;
      const float oxx = uxc * wxc, oyy = uyc * wyc, ozz = uzc * wzc;
      const float tr3 = (oxx + oyy + ozz) * (1.0f / 3.0f);
      s_i[c] += g[c];
      const float gvv = g[H + c], gvt = g[2 * H + c];
      v_i[0 * H + c] += gvv * uxc + gvt * cx;
      v_i[1 * H + c] += gvv * uyc + gvt * cy;
      v_i[2 * H + c] += gvv * uzc + gvt * cz;
      const float gtt = g[3 * H + c], gtv = g[4 * H + c];
      t_i[0 * H + c] += gtt * a0c + gtv * (oxx - tr3) * inv_uv_scale;
      t_i[1 * H + c] += gtt * a1c + gtv * 0.5f * (uxc * wyc + uyc * wxc) * inv_uv_scale;
      t_i[2 * H + c] += gtt * a2c + gtv * (oyy - tr3) * inv_uv_scale;
      t_i[3 * H + c] += gtt * a3c + gtv * 0.5f * (uxc * wzc + uzc * wxc) * inv_uv_scale;
      t_i[4 * H + c] += gtt * a4c + gtv * 0.5f * (uyc * wzc + uzc * wyc) * inv_uv_scale;
      t_i[5 * H + c] += gtt * a5c + gtv * (ozz - tr3) * inv_uv_scale;
    }
  }
}
#endif

template <typename T>
void PackedModel<T>::accumulate_lr_pairs(int32_t natom,
                                         const PackedLRBlock<T>& lr) noexcept {
  const int32_t M = lr.lr_channels;
  const int32_t n_un = lr.n_unscreened;
  const T one_third = T(1.0 / 3.0);
  const T* xyz = ws.xyz.data();
  const T* q = ws.lr_q.data();
  T* phi = ws.lr_phi.data();
  T* ef = ws.lr_efield.data();
  T* efg = ws.lr_efg6.data();

  for (int32_t i = 0; i < natom; ++i) {
    const T xi = xyz[3 * i + 0];
    const T yi = xyz[3 * i + 1];
    const T zi = xyz[3 * i + 2];
    const T* qi = q + static_cast<size_t>(i) * M;
    T* phi_i = phi + static_cast<size_t>(i) * M;
    T* ef_i = ef + static_cast<size_t>(i) * 3 * M;
    T* efg_i = efg + static_cast<size_t>(i) * 6 * M;
    for (int32_t j = i + 1; j < natom; ++j) {
      const T rx = xyz[3 * j + 0] - xi;
      const T ry = xyz[3 * j + 1] - yi;
      const T rz = xyz[3 * j + 2] - zi;
      const T r2 = rx * rx + ry * ry + rz * rz;
      const T r2_3 = r2 * one_third;
      const T d0 = rx * rx - r2_3;
      const T d1 = rx * ry;
      const T d2 = ry * ry - r2_3;
      const T d3 = rx * rz;
      const T d4 = ry * rz;
      const T d5 = rz * rz - r2_3;

      const T* qj = q + static_cast<size_t>(j) * M;
      T* phi_j = phi + static_cast<size_t>(j) * M;
      T* ef_j = ef + static_cast<size_t>(j) * 3 * M;
      T* efg_j = efg + static_cast<size_t>(j) * 6 * M;

      for (int32_t m = 0; m < M; ++m) {
        const T rho = std::sqrt(r2 + lr.sigma2[m]);
        const T inv_rho = T(1.0) / rho;
        const T inv_rho2 = inv_rho * inv_rho;
        T c0, c1, c2;
        if (m < n_un) {
          c0 = inv_rho;
          c1 = c0 * inv_rho2;
          c2 = T(3.0) * c1 * inv_rho2;
        } else {
          const T kr = lr.kappa[m] * rho;
          c0 = std::exp(-kr) * inv_rho;
          c1 = (T(1.0) + kr) * c0 * inv_rho2;
          c2 = (T(3.0) + T(3.0) * kr + kr * kr) * c0 * inv_rho2 * inv_rho2;
        }
        const T qim = qi[m];
        const T qjm = qj[m];
        phi_i[m] += qjm * c0;
        phi_j[m] += qim * c0;

        const T w1i = qjm * c1;
        const T w1j = qim * c1;
        ef_i[0 * M + m] += w1i * rx;
        ef_i[1 * M + m] += w1i * ry;
        ef_i[2 * M + m] += w1i * rz;
        ef_j[0 * M + m] -= w1j * rx;
        ef_j[1 * M + m] -= w1j * ry;
        ef_j[2 * M + m] -= w1j * rz;

        const T w2i = qjm * c2;
        const T w2j = qim * c2;
        efg_i[0 * M + m] += w2i * d0;
        efg_i[1 * M + m] += w2i * d1;
        efg_i[2 * M + m] += w2i * d2;
        efg_i[3 * M + m] += w2i * d3;
        efg_i[4 * M + m] += w2i * d4;
        efg_i[5 * M + m] += w2i * d5;
        efg_j[0 * M + m] += w2j * d0;
        efg_j[1 * M + m] += w2j * d1;
        efg_j[2 * M + m] += w2j * d2;
        efg_j[3 * M + m] += w2j * d3;
        efg_j[4 * M + m] += w2j * d4;
        efg_j[5 * M + m] += w2j * d5;
      }
    }
  }
}

template <typename T>
void PackedModel<T>::apply_lr_block(int32_t natom, int32_t H,
                                    const PackedLRBlock<T>& lr) noexcept {
  const int32_t M = lr.lr_channels;
  const int32_t HM = H + M;

  ws.lr_q.resize(static_cast<size_t>(natom) * M);
  for (int32_t i = 0; i < natom; ++i) {
    std::memcpy(ws.lr_q.data() + static_cast<size_t>(i) * M, lr.charge_b.data(),
                static_cast<size_t>(M) * sizeof(T));
  }
  gemm_acc<T>(natom, M, H, ws.s.data(), H, lr.charge_w_T.data(), M,
              ws.lr_q.data(), M);

  // Project each latent monopole channel to zero net sum over the molecule.
  for (int32_t m = 0; m < M; ++m) {
    T sum = T(0);
    for (int32_t i = 0; i < natom; ++i) sum += ws.lr_q[static_cast<size_t>(i) * M + m];
    const T mean = sum / static_cast<T>(natom);
    for (int32_t i = 0; i < natom; ++i) ws.lr_q[static_cast<size_t>(i) * M + m] -= mean;
  }

  ws.lr_phi.assign(static_cast<size_t>(natom) * M, T(0));
  ws.lr_efield.assign(static_cast<size_t>(natom) * 3 * M, T(0));
  ws.lr_efg6.assign(static_cast<size_t>(natom) * 6 * M, T(0));
  accumulate_lr_pairs(natom, lr);

  // s = s + s_mlp(cat(s, phi))
  ws.lr_s_in.resize(static_cast<size_t>(natom) * HM);
  for (int32_t i = 0; i < natom; ++i) {
    T* dst = ws.lr_s_in.data() + static_cast<size_t>(i) * HM;
    std::memcpy(dst, ws.s.data() + static_cast<size_t>(i) * H,
                static_cast<size_t>(H) * sizeof(T));
    std::memcpy(dst + H, ws.lr_phi.data() + static_cast<size_t>(i) * M,
                static_cast<size_t>(M) * sizeof(T));
  }
  ws.lr_s_hid.resize(static_cast<size_t>(natom) * H);
  for (int32_t i = 0; i < natom; ++i) {
    std::memcpy(ws.lr_s_hid.data() + static_cast<size_t>(i) * H, lr.s_b0.data(),
                static_cast<size_t>(H) * sizeof(T));
  }
  gemm_acc<T>(natom, H, HM, ws.lr_s_in.data(), HM, lr.s_w0_T.data(), H,
              ws.lr_s_hid.data(), H);
  apply_silu_inplace(ws.lr_s_hid.data(), natom * H);

  ws.lr_s_delta.resize(static_cast<size_t>(natom) * H);
  for (int32_t i = 0; i < natom; ++i) {
    std::memcpy(ws.lr_s_delta.data() + static_cast<size_t>(i) * H, lr.s_b2.data(),
                static_cast<size_t>(H) * sizeof(T));
  }
  gemm_acc<T>(natom, H, H, ws.lr_s_hid.data(), H, lr.s_w2_T.data(), H,
              ws.lr_s_delta.data(), H);
  axpy_add(ws.s.data(), ws.lr_s_delta.data(), natom * H);

  // Polarizability gates depend on updated s.
  ws.lr_v_gate.resize(static_cast<size_t>(natom) * H);
  ws.lr_t_gate.resize(static_cast<size_t>(natom) * H);
  for (int32_t i = 0; i < natom; ++i) {
    std::memcpy(ws.lr_v_gate.data() + static_cast<size_t>(i) * H,
                lr.v_gate_b.data(), static_cast<size_t>(H) * sizeof(T));
    std::memcpy(ws.lr_t_gate.data() + static_cast<size_t>(i) * H,
                lr.t_gate_b.data(), static_cast<size_t>(H) * sizeof(T));
  }
  gemm_acc<T>(natom, H, H, ws.s.data(), H, lr.v_gate_w_T.data(), H,
              ws.lr_v_gate.data(), H);
  gemm_acc<T>(natom, H, H, ws.s.data(), H, lr.t_gate_w_T.data(), H,
              ws.lr_t_gate.data(), H);

  ws.lr_dv.assign(static_cast<size_t>(natom) * 3 * H, T(0));
  gemm_acc<T>(natom * 3, H, M, ws.lr_efield.data(), M, lr.v_proj_T.data(), H,
              ws.lr_dv.data(), H);

  ws.lr_dt6.assign(static_cast<size_t>(natom) * 6 * H, T(0));
  gemm_acc<T>(natom * 6, H, M, ws.lr_efg6.data(), M, lr.t_proj_T.data(), H,
              ws.lr_dt6.data(), H);

  for (int32_t i = 0; i < natom; ++i) {
    const T* vg = ws.lr_v_gate.data() + static_cast<size_t>(i) * H;
    const T* tg = ws.lr_t_gate.data() + static_cast<size_t>(i) * H;
    T* vi = ws.v.data() + static_cast<size_t>(i) * 3 * H;
    const T* dvi = ws.lr_dv.data() + static_cast<size_t>(i) * 3 * H;
    for (int32_t d = 0; d < 3; ++d) {
      for (int32_t c = 0; c < H; ++c) vi[d * H + c] += vg[c] * dvi[d * H + c];
    }
    T* ti = ws.t6.data() + static_cast<size_t>(i) * 6 * H;
    const T* dti = ws.lr_dt6.data() + static_cast<size_t>(i) * 6 * H;
    for (int32_t q_idx = 0; q_idx < 6; ++q_idx) {
      for (int32_t c = 0; c < H; ++c) {
        ti[q_idx * H + c] += tg[c] * dti[q_idx * H + c];
      }
    }
  }
}

#if DEEPXTB_HAS_AVX2
template <>
void PackedModel<float>::accumulate_lr_pairs(
    int32_t natom, const PackedLRBlock<float>& lr) noexcept {
  const int32_t M = lr.lr_channels;
  const int32_t n_un = lr.n_unscreened;
  const float one_third = 1.0f / 3.0f;
  const float* xyz = ws.xyz.data();
  const float* q = ws.lr_q.data();
  float* phi = ws.lr_phi.data();
  float* ef = ws.lr_efield.data();
  float* efg = ws.lr_efg6.data();
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256 v_three = _mm256_set1_ps(3.0f);
  const __m256 v_zero = _mm256_setzero_ps();

  for (int32_t i = 0; i < natom; ++i) {
    const float xi = xyz[3 * i + 0];
    const float yi = xyz[3 * i + 1];
    const float zi = xyz[3 * i + 2];
    const float* qi = q + static_cast<size_t>(i) * M;
    float* phi_i = phi + static_cast<size_t>(i) * M;
    float* ef_i = ef + static_cast<size_t>(i) * 3 * M;
    float* efg_i = efg + static_cast<size_t>(i) * 6 * M;

    for (int32_t j = i + 1; j < natom; ++j) {
      const float rx = xyz[3 * j + 0] - xi;
      const float ry = xyz[3 * j + 1] - yi;
      const float rz = xyz[3 * j + 2] - zi;
      const float r2 = rx * rx + ry * ry + rz * rz;
      const float r2_3 = r2 * one_third;
      const float d0 = rx * rx - r2_3;
      const float d1 = rx * ry;
      const float d2 = ry * ry - r2_3;
      const float d3 = rx * rz;
      const float d4 = ry * rz;
      const float d5 = rz * rz - r2_3;

      const float* qj = q + static_cast<size_t>(j) * M;
      float* phi_j = phi + static_cast<size_t>(j) * M;
      float* ef_j = ef + static_cast<size_t>(j) * 3 * M;
      float* efg_j = efg + static_cast<size_t>(j) * 6 * M;

      const __m256 vr2 = _mm256_set1_ps(r2);
      const __m256 vrx = _mm256_set1_ps(rx);
      const __m256 vry = _mm256_set1_ps(ry);
      const __m256 vrz = _mm256_set1_ps(rz);
      const __m256 vd0 = _mm256_set1_ps(d0);
      const __m256 vd1 = _mm256_set1_ps(d1);
      const __m256 vd2 = _mm256_set1_ps(d2);
      const __m256 vd3 = _mm256_set1_ps(d3);
      const __m256 vd4 = _mm256_set1_ps(d4);
      const __m256 vd5 = _mm256_set1_ps(d5);

      int32_t m = 0;
      for (; m + 8 <= M; m += 8) {
        const __m256 vs2 = _mm256_loadu_ps(lr.sigma2.data() + m);
        const __m256 vkap = _mm256_loadu_ps(lr.kappa.data() + m);
        const __m256 rho2 = _mm256_add_ps(vr2, vs2);
        const __m256 inv_rho = fast_rsqrt_nr_avx2(rho2);
        const __m256 rho = _mm256_mul_ps(rho2, inv_rho);
        const __m256 inv_rho2 = _mm256_mul_ps(inv_rho, inv_rho);
        const __m256 kr = _mm256_mul_ps(vkap, rho);
        const __m256 decay = fast_expf_avx2(_mm256_sub_ps(v_zero, kr));
        const __m256 c0 = _mm256_mul_ps(decay, inv_rho);
        const __m256 c1 =
            _mm256_mul_ps(_mm256_mul_ps(_mm256_add_ps(v_one, kr), c0), inv_rho2);
        const __m256 poly =
            _mm256_fmadd_ps(kr, kr, _mm256_fmadd_ps(v_three, kr, v_three));
        const __m256 c2 = _mm256_mul_ps(
            _mm256_mul_ps(poly, c0), _mm256_mul_ps(inv_rho2, inv_rho2));

        const __m256 vqi = _mm256_loadu_ps(qi + m);
        const __m256 vqj = _mm256_loadu_ps(qj + m);

        _mm256_storeu_ps(phi_i + m, _mm256_fmadd_ps(vqj, c0, _mm256_loadu_ps(phi_i + m)));
        _mm256_storeu_ps(phi_j + m, _mm256_fmadd_ps(vqi, c0, _mm256_loadu_ps(phi_j + m)));

        const __m256 w1i = _mm256_mul_ps(vqj, c1);
        const __m256 w1j = _mm256_mul_ps(vqi, c1);
        _mm256_storeu_ps(ef_i + 0 * M + m, _mm256_fmadd_ps(w1i, vrx, _mm256_loadu_ps(ef_i + 0 * M + m)));
        _mm256_storeu_ps(ef_i + 1 * M + m, _mm256_fmadd_ps(w1i, vry, _mm256_loadu_ps(ef_i + 1 * M + m)));
        _mm256_storeu_ps(ef_i + 2 * M + m, _mm256_fmadd_ps(w1i, vrz, _mm256_loadu_ps(ef_i + 2 * M + m)));
        _mm256_storeu_ps(ef_j + 0 * M + m, _mm256_fnmadd_ps(w1j, vrx, _mm256_loadu_ps(ef_j + 0 * M + m)));
        _mm256_storeu_ps(ef_j + 1 * M + m, _mm256_fnmadd_ps(w1j, vry, _mm256_loadu_ps(ef_j + 1 * M + m)));
        _mm256_storeu_ps(ef_j + 2 * M + m, _mm256_fnmadd_ps(w1j, vrz, _mm256_loadu_ps(ef_j + 2 * M + m)));

        const __m256 w2i = _mm256_mul_ps(vqj, c2);
        const __m256 w2j = _mm256_mul_ps(vqi, c2);
        _mm256_storeu_ps(efg_i + 0 * M + m, _mm256_fmadd_ps(w2i, vd0, _mm256_loadu_ps(efg_i + 0 * M + m)));
        _mm256_storeu_ps(efg_i + 1 * M + m, _mm256_fmadd_ps(w2i, vd1, _mm256_loadu_ps(efg_i + 1 * M + m)));
        _mm256_storeu_ps(efg_i + 2 * M + m, _mm256_fmadd_ps(w2i, vd2, _mm256_loadu_ps(efg_i + 2 * M + m)));
        _mm256_storeu_ps(efg_i + 3 * M + m, _mm256_fmadd_ps(w2i, vd3, _mm256_loadu_ps(efg_i + 3 * M + m)));
        _mm256_storeu_ps(efg_i + 4 * M + m, _mm256_fmadd_ps(w2i, vd4, _mm256_loadu_ps(efg_i + 4 * M + m)));
        _mm256_storeu_ps(efg_i + 5 * M + m, _mm256_fmadd_ps(w2i, vd5, _mm256_loadu_ps(efg_i + 5 * M + m)));
        _mm256_storeu_ps(efg_j + 0 * M + m, _mm256_fmadd_ps(w2j, vd0, _mm256_loadu_ps(efg_j + 0 * M + m)));
        _mm256_storeu_ps(efg_j + 1 * M + m, _mm256_fmadd_ps(w2j, vd1, _mm256_loadu_ps(efg_j + 1 * M + m)));
        _mm256_storeu_ps(efg_j + 2 * M + m, _mm256_fmadd_ps(w2j, vd2, _mm256_loadu_ps(efg_j + 2 * M + m)));
        _mm256_storeu_ps(efg_j + 3 * M + m, _mm256_fmadd_ps(w2j, vd3, _mm256_loadu_ps(efg_j + 3 * M + m)));
        _mm256_storeu_ps(efg_j + 4 * M + m, _mm256_fmadd_ps(w2j, vd4, _mm256_loadu_ps(efg_j + 4 * M + m)));
        _mm256_storeu_ps(efg_j + 5 * M + m, _mm256_fmadd_ps(w2j, vd5, _mm256_loadu_ps(efg_j + 5 * M + m)));
      }
      for (; m < M; ++m) {
        const float rho = std::sqrt(r2 + lr.sigma2[m]);
        const float inv_rho = 1.0f / rho;
        const float inv_rho2 = inv_rho * inv_rho;
        float c0, c1, c2;
        if (m < n_un) {
          c0 = inv_rho;
          c1 = c0 * inv_rho2;
          c2 = 3.0f * c1 * inv_rho2;
        } else {
          const float kr = lr.kappa[m] * rho;
          c0 = std::exp(-kr) * inv_rho;
          c1 = (1.0f + kr) * c0 * inv_rho2;
          c2 = (3.0f + 3.0f * kr + kr * kr) * c0 * inv_rho2 * inv_rho2;
        }
        const float qim = qi[m], qjm = qj[m];
        phi_i[m] += qjm * c0;
        phi_j[m] += qim * c0;
        const float w1i = qjm * c1, w1j = qim * c1;
        ef_i[0 * M + m] += w1i * rx;
        ef_i[1 * M + m] += w1i * ry;
        ef_i[2 * M + m] += w1i * rz;
        ef_j[0 * M + m] -= w1j * rx;
        ef_j[1 * M + m] -= w1j * ry;
        ef_j[2 * M + m] -= w1j * rz;
        const float w2i = qjm * c2, w2j = qim * c2;
        efg_i[0 * M + m] += w2i * d0;
        efg_i[1 * M + m] += w2i * d1;
        efg_i[2 * M + m] += w2i * d2;
        efg_i[3 * M + m] += w2i * d3;
        efg_i[4 * M + m] += w2i * d4;
        efg_i[5 * M + m] += w2i * d5;
        efg_j[0 * M + m] += w2j * d0;
        efg_j[1 * M + m] += w2j * d1;
        efg_j[2 * M + m] += w2j * d2;
        efg_j[3 * M + m] += w2j * d3;
        efg_j[4 * M + m] += w2j * d4;
        efg_j[5 * M + m] += w2j * d5;
      }
    }
  }
}
#endif

template <typename T>
bool build_packed_model(
    PackedModel<T>& model, int32_t hidden_dim, int32_t radial_centers,
    int32_t num_layers, double cutoff, double radial_width,
    const double* centers, const double* embedding_weight,
    const double* const* layer_edge_w0, const double* const* layer_edge_b0,
    const double* const* layer_edge_w2, const double* const* layer_edge_b2,
    const double* const* layer_mix_u, const double* const* layer_mix_w,
    const double* const* layer_mix_a, const double* const* layer_mix_b,
    const double* const* layer_upd_w0, const double* const* layer_upd_b0,
    const double* const* layer_upd_w2, const double* const* layer_upd_b2,
    const double* atom_w0, const double* atom_b0, const double* atom_w2,
    const double* atom_b2, const double* dipole_w, const double* quad_w) {
  const int32_t H = hidden_dim;
  const int32_t K = radial_centers;
  const int32_t H2 = 2 * H;
  const int32_t H5 = 5 * H;
  const int32_t edge_in = H2 + K;

  model.hidden_dim = H;
  model.radial_centers = K;
  model.num_layers = num_layers;
  model.cutoff = static_cast<T>(cutoff);
  model.inv_radial_width = static_cast<T>(1.0 / radial_width);
  if (!copy_pack_checked<T>(centers, static_cast<size_t>(K), model.centers)) {
    return false;
  }
  if (!copy_pack_checked<T>(embedding_weight, static_cast<size_t>(9) * H,
                            model.embedding)) {
    return false;
  }

  model.layers.resize(static_cast<size_t>(num_layers));
  for (int32_t l = 0; l < num_layers; ++l) {
    if (!layer_edge_w0[l] || !layer_edge_b0[l] || !layer_edge_w2[l] ||
        !layer_edge_b2[l] || !layer_mix_u[l] || !layer_mix_w[l] ||
        !layer_mix_a[l] || !layer_mix_b[l] || !layer_upd_w0[l] ||
        !layer_upd_b0[l] || !layer_upd_w2[l] || !layer_upd_b2[l]) {
      return false;
    }
    PackedLayer<T>& pl = model.layers[l];
    pl.propagate_tensors = (l > 0);
    pl.edge_out_dim = pl.propagate_tensors ? H5 : 3 * H;

    pl.w_src_T.resize(static_cast<size_t>(H) * H2);
    pl.w_dst_T.resize(static_cast<size_t>(H) * H2);
    pl.w_rad_T.resize(static_cast<size_t>(K) * H2);
    const double* w0 = layer_edge_w0[l];
    for (int32_t m = 0; m < H2; ++m) {
      const double* row = w0 + static_cast<size_t>(m) * edge_in;
      for (int32_t c = 0; c < H; ++c) {
        if (!std::isfinite(row[c]) || !std::isfinite(row[H + c])) return false;
        pl.w_src_T[static_cast<size_t>(c) * H2 + m] = static_cast<T>(row[c]);
        pl.w_dst_T[static_cast<size_t>(c) * H2 + m] = static_cast<T>(row[H + c]);
      }
      for (int32_t k = 0; k < K; ++k) {
        if (!std::isfinite(row[H2 + k])) return false;
        pl.w_rad_T[static_cast<size_t>(k) * H2 + m] = static_cast<T>(row[H2 + k]);
      }
    }
    finalize_b_layout<T>(pl.w_src_T, H, H2);
    finalize_b_layout<T>(pl.w_dst_T, H, H2);
    finalize_b_layout<T>(pl.w_rad_T, K, H2);

    if (!copy_pack_checked<T>(layer_edge_b0[l], static_cast<size_t>(H2),
                              pl.edge_b0) ||
        !transpose_pack_checked<T>(layer_edge_w2[l], pl.edge_out_dim, H2,
                                   pl.edge_w2_T) ||
        !copy_pack_checked<T>(layer_edge_b2[l],
                              static_cast<size_t>(pl.edge_out_dim),
                              pl.edge_b2)) {
      return false;
    }

    pl.mix_uw_T.resize(static_cast<size_t>(H) * H2);
    pl.mix_ab_T.resize(static_cast<size_t>(H) * H2);
    for (int32_t out_c = 0; out_c < H; ++out_c) {
      for (int32_t in_c = 0; in_c < H; ++in_c) {
        const size_t idx = static_cast<size_t>(out_c) * H + in_c;
        const double vu = layer_mix_u[l][idx];
        const double vw = layer_mix_w[l][idx];
        const double va = layer_mix_a[l][idx];
        const double vb = layer_mix_b[l][idx];
        if (!std::isfinite(vu) || !std::isfinite(vw) || !std::isfinite(va) ||
            !std::isfinite(vb)) {
          return false;
        }
        pl.mix_uw_T[static_cast<size_t>(in_c) * H2 + out_c] = static_cast<T>(vu);
        pl.mix_uw_T[static_cast<size_t>(in_c) * H2 + H + out_c] =
            static_cast<T>(vw);
        pl.mix_ab_T[static_cast<size_t>(in_c) * H2 + out_c] = static_cast<T>(va);
        pl.mix_ab_T[static_cast<size_t>(in_c) * H2 + H + out_c] =
            static_cast<T>(vb);
      }
    }
    finalize_b_layout<T>(pl.mix_uw_T, H, H2);
    finalize_b_layout<T>(pl.mix_ab_T, H, H2);

    if (!transpose_pack_checked<T>(layer_upd_w0[l], H2, H5, pl.upd_w0_T) ||
        !copy_pack_checked<T>(layer_upd_b0[l], static_cast<size_t>(H2),
                              pl.upd_b0) ||
        !transpose_pack_checked<T>(layer_upd_w2[l], H5, H2, pl.upd_w2_T) ||
        !copy_pack_checked<T>(layer_upd_b2[l], static_cast<size_t>(H5),
                              pl.upd_b2)) {
      return false;
    }
  }

  const int32_t atom_out_dim = model.is_v2 ? 4 : 2;
  return transpose_pack_checked<T>(atom_w0, H, H, model.atom_w0_T) &&
         copy_pack_checked<T>(atom_b0, static_cast<size_t>(H), model.atom_b0) &&
         transpose_pack_checked<T>(atom_w2, atom_out_dim, H, model.atom_w2_T) &&
         copy_pack_checked<T>(atom_b2, static_cast<size_t>(atom_out_dim),
                              model.atom_b2) &&
         copy_pack_checked<T>(dipole_w, static_cast<size_t>(H), model.dipole_w) &&
         copy_pack_checked<T>(quad_w, static_cast<size_t>(H), model.quad_w);
}

template <typename T>
bool build_packed_lr_blocks(
    PackedModel<T>& model, int32_t hidden_dim, int32_t lr_channels,
    int32_t num_lr_layers, const double* const* lr_charge_w,
    const double* const* lr_charge_b, const double* const* lr_sigma,
    const double* const* lr_kappa, const double* const* lr_s_w0,
    const double* const* lr_s_b0, const double* const* lr_s_w2,
    const double* const* lr_s_b2, const double* const* lr_v_proj,
    const double* const* lr_v_gate_w, const double* const* lr_v_gate_b,
    const double* const* lr_t_proj, const double* const* lr_t_gate_w,
    const double* const* lr_t_gate_b) {
  const int32_t H = hidden_dim;
  const int32_t M = lr_channels;
  const int32_t HM = H + M;
  model.lr_channels = M;
  model.lr_layers.resize(static_cast<size_t>(num_lr_layers));
  for (int32_t l = 0; l < num_lr_layers; ++l) {
    if (!lr_charge_w[l] || !lr_charge_b[l] || !lr_sigma[l] || !lr_kappa[l] ||
        !lr_s_w0[l] || !lr_s_b0[l] || !lr_s_w2[l] || !lr_s_b2[l] ||
        !lr_v_proj[l] || !lr_v_gate_w[l] || !lr_v_gate_b[l] || !lr_t_proj[l] ||
        !lr_t_gate_w[l] || !lr_t_gate_b[l]) {
      return false;
    }
    PackedLRBlock<T>& b = model.lr_layers[l];
    b.lr_channels = M;
    b.n_unscreened = M / 2;
    b.sigma2.resize(static_cast<size_t>(M));
    b.kappa.resize(static_cast<size_t>(M));
    for (int32_t m = 0; m < M; ++m) {
      const double s_val = lr_sigma[l][m];
      const double k_val = lr_kappa[l][m];
      if (!std::isfinite(s_val) || s_val <= 0.0 || !std::isfinite(k_val) ||
          k_val < 0.0) {
        return false;
      }
      b.sigma2[m] = static_cast<T>(s_val * s_val);
      b.kappa[m] = static_cast<T>(k_val);
    }
    if (!transpose_pack_checked<T>(lr_charge_w[l], M, H, b.charge_w_T) ||
        !copy_pack_checked<T>(lr_charge_b[l], static_cast<size_t>(M), b.charge_b) ||
        !transpose_pack_checked<T>(lr_s_w0[l], H, HM, b.s_w0_T) ||
        !copy_pack_checked<T>(lr_s_b0[l], static_cast<size_t>(H), b.s_b0) ||
        !transpose_pack_checked<T>(lr_s_w2[l], H, H, b.s_w2_T) ||
        !copy_pack_checked<T>(lr_s_b2[l], static_cast<size_t>(H), b.s_b2) ||
        !transpose_pack_checked<T>(lr_v_proj[l], H, M, b.v_proj_T) ||
        !transpose_pack_checked<T>(lr_v_gate_w[l], H, H, b.v_gate_w_T) ||
        !copy_pack_checked<T>(lr_v_gate_b[l], static_cast<size_t>(H), b.v_gate_b) ||
        !transpose_pack_checked<T>(lr_t_proj[l], H, M, b.t_proj_T) ||
        !transpose_pack_checked<T>(lr_t_gate_w[l], H, H, b.t_gate_w_T) ||
        !copy_pack_checked<T>(lr_t_gate_b[l], static_cast<size_t>(H), b.t_gate_b)) {
      return false;
    }
  }
  return true;
}

}  // namespace

struct DeepXTBLocalEqPlan {
  bool use_fp32 = false;
  PackedModel<float> model_f32;
  PackedModel<double> model_f64;
};

extern "C" {

int32_t deepxtb_local_eq_abi_version(void) { return kAbiVersion; }

int32_t deepxtb_local_eq_has_avx2(void) { return DEEPXTB_HAS_AVX2; }

int32_t deepxtb_local_eq_v1_create(
    int32_t hidden_dim, int32_t radial_centers, int32_t num_layers,
    double cutoff, double radial_width, const double* centers,
    const double* embedding_weight, const double* const* layer_edge_w0,
    const double* const* layer_edge_b0, const double* const* layer_edge_w2,
    const double* const* layer_edge_b2, const double* const* layer_mix_u,
    const double* const* layer_mix_w, const double* const* layer_mix_a,
    const double* const* layer_mix_b, const double* const* layer_upd_w0,
    const double* const* layer_upd_b0, const double* const* layer_upd_w2,
    const double* const* layer_upd_b2, const double* atom_w0,
    const double* atom_b0, const double* atom_w2, const double* atom_b2,
    const double* dipole_w, const double* quad_w, int32_t use_fp32,
    DeepXTBLocalEqPlan** out_plan) {
  if (!out_plan) return kStatusInvalidArg;
  *out_plan = nullptr;
  if (hidden_dim < 1 || radial_centers < 1 || num_layers < 1 ||
      !std::isfinite(cutoff) || cutoff <= 0.5 || !std::isfinite(radial_width) ||
      radial_width <= 0.0 || !centers || !embedding_weight || !layer_edge_w0 ||
      !layer_edge_b0 || !layer_edge_w2 || !layer_edge_b2 || !layer_mix_u ||
      !layer_mix_w || !layer_mix_a || !layer_mix_b || !layer_upd_w0 ||
      !layer_upd_b0 || !layer_upd_w2 || !layer_upd_b2 || !atom_w0 || !atom_b0 ||
      !atom_w2 || !atom_b2 || !dipole_w || !quad_w ||
      (use_fp32 != 0 && use_fp32 != 1)) {
    return kStatusInvalidArg;
  }

  DeepXTBLocalEqPlan* plan = new (std::nothrow) DeepXTBLocalEqPlan();
  if (!plan) return kStatusAllocError;
  plan->use_fp32 = (use_fp32 != 0);

  try {
    bool ok = false;
    if (plan->use_fp32) {
      ok = build_packed_model(
          plan->model_f32, hidden_dim, radial_centers, num_layers, cutoff,
          radial_width, centers, embedding_weight, layer_edge_w0, layer_edge_b0,
          layer_edge_w2, layer_edge_b2, layer_mix_u, layer_mix_w, layer_mix_a,
          layer_mix_b, layer_upd_w0, layer_upd_b0, layer_upd_w2, layer_upd_b2,
          atom_w0, atom_b0, atom_w2, atom_b2, dipole_w, quad_w);
    } else {
      ok = build_packed_model(
          plan->model_f64, hidden_dim, radial_centers, num_layers, cutoff,
          radial_width, centers, embedding_weight, layer_edge_w0, layer_edge_b0,
          layer_edge_w2, layer_edge_b2, layer_mix_u, layer_mix_w, layer_mix_a,
          layer_mix_b, layer_upd_w0, layer_upd_b0, layer_upd_w2, layer_upd_b2,
          atom_w0, atom_b0, atom_w2, atom_b2, dipole_w, quad_w);
    }
    if (!ok) {
      delete plan;
      return kStatusInvalidArg;
    }
  } catch (const std::bad_alloc&) {
    delete plan;
    return kStatusAllocError;
  } catch (...) {
    delete plan;
    return kStatusInvalidArg;
  }

  *out_plan = plan;
  return kStatusOk;
}

void deepxtb_local_eq_v1_destroy(DeepXTBLocalEqPlan* plan) { delete plan; }

int32_t deepxtb_local_eq_v1_predict(DeepXTBLocalEqPlan* plan, int32_t natom,
                                    const int32_t* atomic_numbers,
                                    const double* positions_bohr,
                                    double* out_values, int32_t out_len) {
  if (!plan) return kStatusInvalidArg;
  try {
    if (plan->use_fp32) {
      return plan->model_f32.predict(natom, atomic_numbers, positions_bohr,
                                     out_values, out_len);
    }
    return plan->model_f64.predict(natom, atomic_numbers, positions_bohr,
                                   out_values, out_len);
  } catch (const std::bad_alloc&) {
    return kStatusAllocError;
  } catch (...) {
    return kStatusInvalidArg;
  }
}

int32_t deepxtb_local_eq_v2_create(
    int32_t hidden_dim, int32_t radial_centers, int32_t num_layers,
    int32_t lr_channels, int32_t num_lr_layers, double cutoff,
    double radial_width, const double* centers, const double* embedding_weight,
    const double* const* layer_edge_w0, const double* const* layer_edge_b0,
    const double* const* layer_edge_w2, const double* const* layer_edge_b2,
    const double* const* layer_mix_u, const double* const* layer_mix_w,
    const double* const* layer_mix_a, const double* const* layer_mix_b,
    const double* const* layer_upd_w0, const double* const* layer_upd_b0,
    const double* const* layer_upd_w2, const double* const* layer_upd_b2,
    const double* const* lr_charge_w, const double* const* lr_charge_b,
    const double* const* lr_sigma, const double* const* lr_kappa,
    const double* const* lr_s_w0, const double* const* lr_s_b0,
    const double* const* lr_s_w2, const double* const* lr_s_b2,
    const double* const* lr_v_proj, const double* const* lr_v_gate_w,
    const double* const* lr_v_gate_b, const double* const* lr_t_proj,
    const double* const* lr_t_gate_w, const double* const* lr_t_gate_b,
    const double* atom_w0, const double* atom_b0, const double* atom_w2,
    const double* atom_b2, const double* dipole_w, const double* quad_w,
    int32_t use_fp32, DeepXTBLocalEqPlan** out_plan) {
  if (!out_plan) return kStatusInvalidArg;
  *out_plan = nullptr;
  if (hidden_dim < 1 || radial_centers < 1 || num_layers < 1 ||
      lr_channels < 1 || num_lr_layers < 1 || num_lr_layers > num_layers ||
      !std::isfinite(cutoff) || cutoff <= 0.5 || !std::isfinite(radial_width) ||
      radial_width <= 0.0 || !centers || !embedding_weight || !layer_edge_w0 ||
      !layer_edge_b0 || !layer_edge_w2 || !layer_edge_b2 || !layer_mix_u ||
      !layer_mix_w || !layer_mix_a || !layer_mix_b || !layer_upd_w0 ||
      !layer_upd_b0 || !layer_upd_w2 || !layer_upd_b2 || !lr_charge_w ||
      !lr_charge_b || !lr_sigma || !lr_kappa || !lr_s_w0 || !lr_s_b0 ||
      !lr_s_w2 || !lr_s_b2 || !lr_v_proj || !lr_v_gate_w || !lr_v_gate_b ||
      !lr_t_proj || !lr_t_gate_w || !lr_t_gate_b || !atom_w0 || !atom_b0 ||
      !atom_w2 || !atom_b2 || !dipole_w || !quad_w ||
      (use_fp32 != 0 && use_fp32 != 1)) {
    return kStatusInvalidArg;
  }

  DeepXTBLocalEqPlan* plan = new (std::nothrow) DeepXTBLocalEqPlan();
  if (!plan) return kStatusAllocError;
  plan->use_fp32 = (use_fp32 != 0);

  try {
    bool ok = false;
    if (plan->use_fp32) {
      plan->model_f32.is_v2 = true;
      ok = build_packed_model(
               plan->model_f32, hidden_dim, radial_centers, num_layers, cutoff,
               radial_width, centers, embedding_weight, layer_edge_w0,
               layer_edge_b0, layer_edge_w2, layer_edge_b2, layer_mix_u,
               layer_mix_w, layer_mix_a, layer_mix_b, layer_upd_w0,
               layer_upd_b0, layer_upd_w2, layer_upd_b2, atom_w0, atom_b0,
               atom_w2, atom_b2, dipole_w, quad_w) &&
           build_packed_lr_blocks(
               plan->model_f32, hidden_dim, lr_channels, num_lr_layers,
               lr_charge_w, lr_charge_b, lr_sigma, lr_kappa, lr_s_w0, lr_s_b0,
               lr_s_w2, lr_s_b2, lr_v_proj, lr_v_gate_w, lr_v_gate_b, lr_t_proj,
               lr_t_gate_w, lr_t_gate_b);
    } else {
      plan->model_f64.is_v2 = true;
      ok = build_packed_model(
               plan->model_f64, hidden_dim, radial_centers, num_layers, cutoff,
               radial_width, centers, embedding_weight, layer_edge_w0,
               layer_edge_b0, layer_edge_w2, layer_edge_b2, layer_mix_u,
               layer_mix_w, layer_mix_a, layer_mix_b, layer_upd_w0,
               layer_upd_b0, layer_upd_w2, layer_upd_b2, atom_w0, atom_b0,
               atom_w2, atom_b2, dipole_w, quad_w) &&
           build_packed_lr_blocks(
               plan->model_f64, hidden_dim, lr_channels, num_lr_layers,
               lr_charge_w, lr_charge_b, lr_sigma, lr_kappa, lr_s_w0, lr_s_b0,
               lr_s_w2, lr_s_b2, lr_v_proj, lr_v_gate_w, lr_v_gate_b, lr_t_proj,
               lr_t_gate_w, lr_t_gate_b);
    }
    if (!ok) {
      delete plan;
      return kStatusInvalidArg;
    }
  } catch (const std::bad_alloc&) {
    delete plan;
    return kStatusAllocError;
  } catch (...) {
    delete plan;
    return kStatusInvalidArg;
  }

  *out_plan = plan;
  return kStatusOk;
}

void deepxtb_local_eq_v2_destroy(DeepXTBLocalEqPlan* plan) { delete plan; }

int32_t deepxtb_local_eq_v2_predict(DeepXTBLocalEqPlan* plan, int32_t natom,
                                    const int32_t* atomic_numbers,
                                    const double* positions_bohr,
                                    double* out_values, int32_t out_len) {
  return deepxtb_local_eq_v1_predict(plan, natom, atomic_numbers,
                                     positions_bohr, out_values, out_len);
}

}  // extern "C"
