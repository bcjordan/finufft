// Vectorize aligned pairs only for single precision in one and two dimensions.
// Reuse the stencil across transforms with common nonuniform coordinates.

#include <cstdint>
#include <cufinufft/spreadinterp.hpp>
#include <poet/poet.hpp>

#ifndef CUFINUFFT_DIM
#error "CUFINUFFT_DIM must be defined to 1, 2, or 3 (set by CMake)"
#endif

namespace cufinufft {
namespace spreadinterp {

template<int ns>
__device__ __forceinline__ void dot_row_nowrap_f32(
    const cuda_complex<float> *__restrict__ row_ptr, const float *__restrict__ ker_x,
    float &acc_re, float &acc_im) {
  acc_re               = 0.0f;
  acc_im               = 0.0f;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  if (aligned16) {
    constexpr int npairs = ns / 2;
    const float4 *p4     = reinterpret_cast<const float4 *>(row_ptr);
#pragma unroll
    for (int k = 0; k < npairs; ++k) {
      const float4 v = __ldg(p4 + k);
      const float k0 = ker_x[2 * k];
      const float k1 = ker_x[2 * k + 1];
      acc_re         = cudaFMA(v.x, k0, acc_re);
      acc_im         = cudaFMA(v.y, k0, acc_im);
      acc_re         = cudaFMA(v.z, k1, acc_re);
      acc_im         = cudaFMA(v.w, k1, acc_im);
    }
    if constexpr (ns & 1) {
      const auto v   = loadReadOnly(row_ptr + (ns - 1));
      const float kl = ker_x[ns - 1];
      acc_re         = cudaFMA(v.real(), kl, acc_re);
      acc_im         = cudaFMA(v.imag(), kl, acc_im);
    }
  } else {
    {
      const auto v0  = loadReadOnly(row_ptr);
      const float k0 = ker_x[0];
      acc_re         = cudaFMA(v0.real(), k0, acc_re);
      acc_im         = cudaFMA(v0.imag(), k0, acc_im);
    }
    constexpr int npairs = (ns - 1) / 2;
    const float4 *p4     = reinterpret_cast<const float4 *>(row_ptr + 1);
#pragma unroll
    for (int k = 0; k < npairs; ++k) {
      const float4 v = __ldg(p4 + k);
      const float k0 = ker_x[1 + 2 * k];
      const float k1 = ker_x[2 + 2 * k];
      acc_re         = cudaFMA(v.x, k0, acc_re);
      acc_im         = cudaFMA(v.y, k0, acc_im);
      acc_re         = cudaFMA(v.z, k1, acc_re);
      acc_im         = cudaFMA(v.w, k1, acc_im);
    }
    if constexpr ((ns & 1) == 0) {
      const auto vl  = loadReadOnly(row_ptr + (ns - 1));
      const float kl = ker_x[ns - 1];
      acc_re         = cudaFMA(vl.real(), kl, acc_re);
      acc_im         = cudaFMA(vl.imag(), kl, acc_im);
    }
  }
}

template<typename T, int KEREVALMETH, int ndim, int ns, bool HAS_PERM, bool MULTI_TRANS>
__global__ FINUFFT_FLATTEN void interp_nupts_driven(
    cufinufft_gpu_data<T> p, cuda_complex<T> *__restrict__ c,
    const cuda_complex<T> *__restrict__ fw, int blksize) {
  const T es_c              = p.es_c;
  const T es_beta           = p.es_beta;
  const T sigma             = p.sigma;
  const int nf0             = p.nf123[0];
  const int nf1             = p.nf123[1];
  const int nf2             = p.nf123[2];
  const std::int64_t nf_tot = MULTI_TRANS ? (std::int64_t(nf0) * nf1 * nf2) : 0;
  const int ntr             = MULTI_TRANS ? blksize : 1;

  for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < p.M;
       i += blockDim.x * gridDim.x) {
    const auto nuptsidx = HAS_PERM ? loadReadOnly(p.idxnupts + i) : i;

    auto [ker, start]   = get_kerval_and_startpos_nuptsdriven<T, KEREVALMETH, ndim, ns>(
        nuptsidx, p.xyz, p.nf123, sigma, es_c, es_beta);

    if constexpr (std::is_same_v<T, float> && ndim <= 2) {
      const bool nowrap_x = (start[0] + ns <= nf0);
      for (int t = 0; t < ntr; ++t) {
        const cuda_complex<float> *__restrict__ fwt =
            MULTI_TRANS ? (fw + std::int64_t(t) * nf_tot) : fw;
        float out_re = 0.0f, out_im = 0.0f;
        if constexpr (ndim == 1) {
          if (nowrap_x) {
            dot_row_nowrap_f32<ns>(fwt + start[0], &ker[0][0], out_re, out_im);
          } else {
            for (int x0 = 0, ix = start[0]; x0 < ns;
                 ++x0, ix       = (ix + 1 >= nf0) ? 0 : ix + 1) {
              const auto v = loadReadOnly(fwt + ix);
              out_re       = cudaFMA(v.real(), ker[0][x0], out_re);
              out_im       = cudaFMA(v.imag(), ker[0][x0], out_im);
            }
          }
        } else {
          const bool nowrap_y = (start[1] + ns <= nf1);
          if (nowrap_x && nowrap_y) {
            const cuda_complex<float> *base = fwt + start[1] * nf0 + start[0];
#pragma unroll
            for (int y0 = 0; y0 < ns; ++y0) {
              float rx, ix_;
              dot_row_nowrap_f32<ns>(base + y0 * nf0, &ker[0][0], rx, ix_);
              const float ky = ker[1][y0];
              out_re         = cudaFMA(rx, ky, out_re);
              out_im         = cudaFMA(ix_, ky, out_im);
            }
          } else {
            for (int y0 = 0, iy = start[1]; y0 < ns;
                 ++y0, iy       = (iy + 1 >= nf1) ? 0 : iy + 1) {
              const int inidx0 = iy * nf0;
              float rx = 0.0f, ix_ = 0.0f;
              if (nowrap_x) {
                dot_row_nowrap_f32<ns>(fwt + inidx0 + start[0], &ker[0][0], rx, ix_);
              } else {
                for (int x0 = 0, ix = start[0]; x0 < ns;
                     ++x0, ix       = (ix + 1 >= nf0) ? 0 : ix + 1) {
                  const auto v = loadReadOnly(fwt + inidx0 + ix);
                  rx           = cudaFMA(v.real(), ker[0][x0], rx);
                  ix_          = cudaFMA(v.imag(), ker[0][x0], ix_);
                }
              }
              const float ky = ker[1][y0];
              out_re         = cudaFMA(rx, ky, out_re);
              out_im         = cudaFMA(ix_, ky, out_im);
            }
          }
        }
        cuda_complex<float> *ct = MULTI_TRANS ? (c + std::int64_t(t) * p.M) : c;
        storeCacheStreaming(ct + nuptsidx, cuda_complex<float>{out_re, out_im});
      }
    } else {
      // Compact register-lean path for 3D (FP32/FP64) and 1D/2D FP64
      if constexpr (ndim == 3) {
        cuda::std::array<int, ns> xidx;
        for (int x0 = 0, ix = start[0]; x0 < ns; ++x0, ix = (ix + 1 >= nf0) ? 0 : ix + 1)
          xidx[x0] = ix;
        const int nf01 = nf0 * nf1;
        for (int t = 0; t < ntr; ++t) {
          const cuda_complex<T> *__restrict__ fwt =
              MULTI_TRANS ? (fw + std::int64_t(t) * nf_tot) : fw;
          cuda_complex<T> cnow{0, 0};
          for (int z0 = 0, iz = start[2]; z0 < ns;
               ++z0, iz       = (iz + 1 >= nf2) ? 0 : iz + 1) {
            const int inidx0 = iz * nf01;
            cuda_complex<T> cnowy{0, 0};
            for (int y0 = 0, iy = start[1]; y0 < ns;
                 ++y0, iy       = (iy + 1 >= nf1) ? 0 : iy + 1) {
              const int inidx1 = inidx0 + iy * nf0;
              cuda_complex<T> cnowx{0, 0};
              for (int x0 = 0; x0 < ns; ++x0)
                cnowx += loadReadOnly(fwt + inidx1 + xidx[x0]) * ker[0][x0];
              cnowy += cnowx * ker[1][y0];
            }
            cnow += cnowy * ker[2][z0];
          }
          cuda_complex<T> *ct = MULTI_TRANS ? (c + std::int64_t(t) * p.M) : c;
          storeCacheStreaming(ct + nuptsidx, cnow);
        }
      } else {
        for (int t = 0; t < ntr; ++t) {
          const cuda_complex<T> *__restrict__ fwt =
              MULTI_TRANS ? (fw + std::int64_t(t) * nf_tot) : fw;
          cuda_complex<T> cnow{0, 0};
          if constexpr (ndim == 1) {
            for (int x0 = 0, ix = start[0]; x0 < ns;
                 ++x0, ix       = (ix + 1 >= nf0) ? 0 : ix + 1)
              cnow += loadReadOnly(fwt + ix) * ker[0][x0];
          } else {
            for (int y0 = 0, iy = start[1]; y0 < ns;
                 ++y0, iy       = (iy + 1 >= nf1) ? 0 : iy + 1) {
              const int inidx0 = iy * nf0;
              cuda_complex<T> cnowx{0, 0};
              for (int x0 = 0, ix = start[0]; x0 < ns;
                   ++x0, ix       = (ix + 1 >= nf0) ? 0 : ix + 1)
                cnowx += loadReadOnly(fwt + inidx0 + ix) * ker[0][x0];
              cnow += cnowx * ker[1][y0];
            }
          }
          cuda_complex<T> *ct = MULTI_TRANS ? (c + std::int64_t(t) * p.M) : c;
          storeCacheStreaming(ct + nuptsidx, cnow);
        }
      }
    }
  }
}

template<typename T, int ndim, int ns>
void interp_nupts_driven_launch(const cufinufft_plan_t<T> &d_plan, cuda_complex<T> *c,
                                const cuda_complex<T> *fw, int blksize) {
  const dim3 threadsPerBlock{d_plan.gpu.interp_block_threads(d_plan.M), 1u, 1u};
  const dim3 blocks{(d_plan.M + threadsPerBlock.x - 1) / threadsPerBlock.x, 1, 1};
  const bool has_perm = !d_plan.idxnupts.empty();

  auto dispatch_kern  = [&](auto k1, auto k0) {
    if (d_plan.opts.gpu_kerevalmeth == 1)
      k1<<<blocks, threadsPerBlock, 0, d_plan.stream>>>(d_plan, c, fw, blksize);
    else
      k0<<<blocks, threadsPerBlock, 0, d_plan.stream>>>(d_plan, c, fw, blksize);
    THROW_IF_CUDA_ERROR();
  };

  if (has_perm) {
    if (blksize == 1)
      dispatch_kern(interp_nupts_driven<T, 1, ndim, ns, true, false>,
                    interp_nupts_driven<T, 0, ndim, ns, true, false>);
    else
      dispatch_kern(interp_nupts_driven<T, 1, ndim, ns, true, true>,
                    interp_nupts_driven<T, 0, ndim, ns, true, true>);
  } else {
    if (blksize == 1)
      dispatch_kern(interp_nupts_driven<T, 1, ndim, ns, false, false>,
                    interp_nupts_driven<T, 0, ndim, ns, false, false>);
    else
      dispatch_kern(interp_nupts_driven<T, 1, ndim, ns, false, true>,
                    interp_nupts_driven<T, 0, ndim, ns, false, true>);
  }
}

template<typename T, int Ndim> struct InterpNuptsDrivenCaller {
  const cufinufft_plan_t<T> &p;
  cuda_complex<T> *c;
  const cuda_complex<T> *fw;
  int blksize;
  template<int Ns> void operator()() const {
    interp_nupts_driven_launch<T, Ndim, Ns>(p, c, fw, blksize);
  }
};

template<typename T, int Ndim>
void do_interp_nupts_driven(const cufinufft_plan_t<T> &p, cuda_complex<T> *c,
                            const cuda_complex<T> *fw, int blksize) {
  using namespace finufft::common;
  InterpNuptsDrivenCaller<T, Ndim> caller{p, c, fw, blksize};
  using NsSeq = poet::inclusive_range<MIN_NSPREAD, MAX_NSPREAD<T>>;
  poet::dispatch(caller, std::make_tuple(poet::dispatch_param<NsSeq>{p.spopts.nspread}));
}

template void do_interp_nupts_driven<float, CUFINUFFT_DIM>(
    const cufinufft_plan_t<float> &, cuda_complex<float> *, const cuda_complex<float> *,
    int);
template void do_interp_nupts_driven<double, CUFINUFFT_DIM>(
    const cufinufft_plan_t<double> &, cuda_complex<double> *,
    const cuda_complex<double> *, int);

} // namespace spreadinterp
} // namespace cufinufft
