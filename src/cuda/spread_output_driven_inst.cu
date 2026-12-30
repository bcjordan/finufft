// Output-driven spreading. Each thread owns fixed stencil residues modulo ns.
// A given tile cell therefore has a single writer for every point in a batch.

#include "spreadinterp_common.cuh"
#include <cstdint>
#include <cufinufft/spreadinterp.hpp>
#include <poet/poet.hpp>

#ifndef CUFINUFFT_DIM
#error "CUFINUFFT_DIM must be defined to 1, 2, or 3 (set by CMake)"
#endif

namespace cufinufft {
namespace spreadinterp {

template<typename T, int KEREVALMETH, int ndim, int ns>
__global__ FINUFFT_FLATTEN void spread_output_driven(
    cufinufft_gpu_data<T> p, const cuda_complex<T> *c, cuda_complex<T> *fw, int np) {
  extern __shared__ __align__(16) char sharedbuf[];

  T sigma   = p.sigma;
  T es_c    = p.es_c;
  T es_beta = p.es_beta;

  const std::int64_t t = blockIdx.y;
  c += t * p.M;
  fw += t * p.nf;

  auto info         = compute_subprob_block_info<T, ndim>(p, blockIdx.x);
  auto &binsizes    = info.binsizes;
  auto &offset      = info.offset;
  const int ptstart = info.ptstart;
  const int nupts   = info.nupts;

  constexpr int ns_2  = (ns + 1) / 2;
  constexpr T ns_2f   = T(ns * 0.5);
  constexpr int total = (ndim == 1) ? ns : ((ndim == 2) ? (ns * ns) : (ns * ns * ns));

  auto [padded_size, local_subgrid_size] = get_padded_subgrid_info<ndim, ns>(binsizes);

  using kernel_data = cuda::std::array<cuda::std::array<T, ns>, ndim>;
  // Keep the most strictly aligned arrays first, even for an odd point count.
  auto *local_subgrid = reinterpret_cast<cuda_complex<T> *>(sharedbuf);
  auto *nupts_sm      = local_subgrid + local_subgrid_size;
  auto *kerevals      = reinterpret_cast<kernel_data *>(nupts_sm + np);
  auto *shift         = reinterpret_cast<cuda::std::array<int, ndim> *>(kerevals + np);

  // set local_subgrid to zero
  for (int i = threadIdx.x; i < local_subgrid_size; i += blockDim.x) {
    local_subgrid[i] = cuda_complex<T>{0, 0};
  }

  __syncthreads();

  const int pitch0  = padded_size[0];
  const int pitch01 = ndim == 3 ? pitch0 * padded_size[1] : 0;
  // Append one residue byte per point and dimension after the original arrays.
  constexpr auto point_bytes = sizeof(kernel_data) + sizeof(cuda_complex<T>) +
                               sizeof(cuda::std::array<int, ndim>);
  auto *shift_mod = reinterpret_cast<cuda::std::array<uint8_t, ndim> *>(
      sharedbuf + local_subgrid_size * sizeof(cuda_complex<T>) + np * point_bytes);

  for (int batch_begin = 0; batch_begin < nupts; batch_begin += np) {
    const int batch_size  = min(np, nupts - batch_begin);
    const int total_evals = batch_size * ndim;
    for (int q = threadIdx.x; q < total_evals; q += blockDim.x) {
      const int i = q / ndim;
      const int d = q % ndim;
      const int nuptsidx = loadReadOnly(p.idxnupts + ptstart + batch_begin + i);
      const T rescaled   = fold_rescale(loadReadOnly(p.xyz[d] + nuptsidx), p.nf123[d]);
      const int s        = int(std::ceil(rescaled - ns_2f));
      T tmp_ker[ns];
      eval_kernel_1d<T, KEREVALMETH, ns>(tmp_ker, rescaled, s, sigma, es_c, es_beta);
      #pragma unroll
      for (int j = 0; j < ns; ++j) kerevals[i][d][j] = tmp_ker[j];
      const int a = (s - offset[d]) + ns_2;
      shift[i][d] = a;
      shift_mod[i][d] = static_cast<uint8_t>(a % ns);
      if (d == 0) {
        nupts_sm[i] = loadReadOnly(c + nuptsidx);
      }
    }
    __syncthreads();

    if constexpr (std::is_same_v<T, float>) {
      // FP32: Romein residue-class ownership with register accumulation across consecutive hits
      for (int r = threadIdx.x; r < total; r += blockDim.x) {
        if constexpr (ndim == 1) {
          const int r0 = r;
          int prev_idx = -1;
          T acc_re = T(0), acc_im = T(0);
          for (int i = 0; i < batch_size; i++) {
            int s0 = r0 - int(shift_mod[i][0]); if (s0 < 0) s0 += ns;
            const int idxout = shift[i][0] + s0;
            const T kv = kerevals[i][0][s0];
            const auto cnow = nupts_sm[i];
            if (idxout == prev_idx) {
              acc_re = cudaFMA(cnow.real(), kv, acc_re);
              acc_im = cudaFMA(cnow.imag(), kv, acc_im);
            } else {
              if (prev_idx >= 0) local_subgrid[prev_idx] += cuda_complex<T>{acc_re, acc_im};
              prev_idx = idxout;
              acc_re = cnow.real() * kv;
              acc_im = cnow.imag() * kv;
            }
          }
          if (prev_idx >= 0) local_subgrid[prev_idx] += cuda_complex<T>{acc_re, acc_im};
        } else if constexpr (ndim == 2) {
          const int r0 = r % ns;
          const int r1 = r / ns;
          int prev_idx = -1;
          T acc_re = T(0), acc_im = T(0);
          for (int i = 0; i < batch_size; i++) {
            int s0 = r0 - int(shift_mod[i][0]); if (s0 < 0) s0 += ns;
            int s1 = r1 - int(shift_mod[i][1]); if (s1 < 0) s1 += ns;
            const int idxout = (shift[i][0] + s0) + pitch0 * (shift[i][1] + s1);
            const T kv = kerevals[i][0][s0] * kerevals[i][1][s1];
            const auto cnow = nupts_sm[i];
            if (idxout == prev_idx) {
              acc_re = cudaFMA(cnow.real(), kv, acc_re);
              acc_im = cudaFMA(cnow.imag(), kv, acc_im);
            } else {
              if (prev_idx >= 0) local_subgrid[prev_idx] += cuda_complex<T>{acc_re, acc_im};
              prev_idx = idxout;
              acc_re = cnow.real() * kv;
              acc_im = cnow.imag() * kv;
            }
          }
          if (prev_idx >= 0) local_subgrid[prev_idx] += cuda_complex<T>{acc_re, acc_im};
        } else {
          const int r0 = r % ns;
          const int q  = r / ns;
          const int r1 = q % ns;
          const int r2 = q / ns;
          int prev_idx = -1;
          T acc_re = T(0), acc_im = T(0);
          for (int i = 0; i < batch_size; i++) {
            int s0 = r0 - int(shift_mod[i][0]); if (s0 < 0) s0 += ns;
            int s1 = r1 - int(shift_mod[i][1]); if (s1 < 0) s1 += ns;
            int s2 = r2 - int(shift_mod[i][2]); if (s2 < 0) s2 += ns;
            const int idxout = (shift[i][0] + s0) + pitch0 * (shift[i][1] + s1) + pitch01 * (shift[i][2] + s2);
            const T kv = kerevals[i][0][s0] * kerevals[i][1][s1] * kerevals[i][2][s2];
            const auto cnow = nupts_sm[i];
            if (idxout == prev_idx) {
              acc_re = cudaFMA(cnow.real(), kv, acc_re);
              acc_im = cudaFMA(cnow.imag(), kv, acc_im);
            } else {
              if (prev_idx >= 0) local_subgrid[prev_idx] += cuda_complex<T>{acc_re, acc_im};
              prev_idx = idxout;
              acc_re = cnow.real() * kv;
              acc_im = cnow.imag() * kv;
            }
          }
          if (prev_idx >= 0) local_subgrid[prev_idx] += cuda_complex<T>{acc_re, acc_im};
        }
      }
    } else {
      // FP64: Romein i-outer (zero divergence, single broadcast of nupts_sm/shift per point)
      for (int i = 0; i < batch_size; i++) {
        const auto cnow = nupts_sm[i];
        const int a0 = shift[i][0];
        const int m0 = int(shift_mod[i][0]);
        const int a1 = (ndim >= 2) ? shift[i][1] : 0;
        const int m1 = (ndim >= 2) ? int(shift_mod[i][1]) : 0;
        const int a2 = (ndim >= 3) ? shift[i][2] : 0;
        const int m2 = (ndim >= 3) ? int(shift_mod[i][2]) : 0;

        for (int r = threadIdx.x; r < total; r += blockDim.x) {
          if constexpr (ndim == 1) {
            int s0 = r - m0; if (s0 < 0) s0 += ns;
            const T kv = kerevals[i][0][s0];
            const int idxout = a0 + s0;
            const auto cur = local_subgrid[idxout];
            local_subgrid[idxout] = cuda_complex<T>{
                cudaFMA(cnow.real(), kv, cur.real()),
                cudaFMA(cnow.imag(), kv, cur.imag())};
          } else if constexpr (ndim == 2) {
            const int r0 = r % ns;
            const int r1 = r / ns;
            int s0 = r0 - m0; if (s0 < 0) s0 += ns;
            int s1 = r1 - m1; if (s1 < 0) s1 += ns;
            const T kv = kerevals[i][0][s0] * kerevals[i][1][s1];
            const int idxout = (a0 + s0) + pitch0 * (a1 + s1);
            const auto cur = local_subgrid[idxout];
            local_subgrid[idxout] = cuda_complex<T>{
                cudaFMA(cnow.real(), kv, cur.real()),
                cudaFMA(cnow.imag(), kv, cur.imag())};
          } else {
            const int r0 = r % ns;
            const int q  = r / ns;
            const int r1 = q % ns;
            const int r2 = q / ns;
            int s0 = r0 - m0; if (s0 < 0) s0 += ns;
            int s1 = r1 - m1; if (s1 < 0) s1 += ns;
            int s2 = r2 - m2; if (s2 < 0) s2 += ns;
            const T kv = kerevals[i][0][s0] * kerevals[i][1][s1] * kerevals[i][2][s2];
            const int idxout = (a0 + s0) + pitch0 * (a1 + s1) + pitch01 * (a2 + s2);
            const auto cur = local_subgrid[idxout];
            local_subgrid[idxout] = cuda_complex<T>{
                cudaFMA(cnow.real(), kv, cur.real()),
                cudaFMA(cnow.imag(), kv, cur.imag())};
          }
        }
      }
    }
    __syncthreads();
  }
  // Skip padding beyond the periodic halo of a partial last bin.
  shared_mem_copy_helper<T, ndim, ns>(
      binsizes, offset, p.nf123, [fw, local_subgrid](int local, int global) {
        atomicAddComplexGlobal<T>(fw + global, local_subgrid[local]);
      });
}

// Output-driven spreading CPU driver
template<typename T, int ndim, int ns>
void spread_output_driven_launch(const cufinufft_plan_t<T> &d_plan,
                                 const cuda_complex<T> *c, cuda_complex<T> *fw,
                                 int blksize) {
  if (d_plan.totalnumsubprob == 0) return;
  constexpr int bufsz = (ndim == 1) ? ns : ((ndim == 2) ? (ns * ns) : (ns * ns * ns));
  const auto sharedplanorysize = d_plan.shared_memory_required();
  const int raw_threads = std::max(bufsz, d_plan.opts.gpu_np);
  const int nthreads    = std::min(256, ((raw_threads + 31) / 32) * 32);

  const auto launch = [&](auto kernel) {
    cufinufft_set_shared_memory(kernel, d_plan);
    for (std::int64_t t = 0; t < blksize; t += 65535) {
      const dim3 grid(d_plan.totalnumsubprob, std::min<std::int64_t>(65535, blksize - t));
      kernel<<<grid, nthreads, sharedplanorysize, d_plan.stream>>>(
          d_plan, c + t * d_plan.M, fw + t * d_plan.nf, d_plan.opts.gpu_np);
      THROW_IF_CUDA_ERROR();
    }
  };
  (d_plan.opts.gpu_kerevalmeth == 1) ? launch(spread_output_driven<T, 1, ndim, ns>)
                                     : launch(spread_output_driven<T, 0, ndim, ns>);
}

template<typename T, int Ndim> struct SpreadOutputDrivenCaller {
  const cufinufft_plan_t<T> &p;
  const cuda_complex<T> *c;
  cuda_complex<T> *fw;
  int blksize;
  template<int Ns> void operator()() const {
    spread_output_driven_launch<T, Ndim, Ns>(p, c, fw, blksize);
  }
};

template<typename T, int Ndim>
void do_spread_output_driven(const cufinufft_plan_t<T> &p, const cuda_complex<T> *c,
                             cuda_complex<T> *fw, int blksize) {
  using namespace finufft::common;
  SpreadOutputDrivenCaller<T, Ndim> caller{p, c, fw, blksize};
  using NsSeq = poet::inclusive_range<MIN_NSPREAD, MAX_NSPREAD<T>>;
  poet::dispatch(caller, std::make_tuple(poet::dispatch_param<NsSeq>{p.spopts.nspread}));
}

template void do_spread_output_driven<float, CUFINUFFT_DIM>(
    const cufinufft_plan_t<float> &, const cuda_complex<float> *, cuda_complex<float> *,
    int);
template void do_spread_output_driven<double, CUFINUFFT_DIM>(
    const cufinufft_plan_t<double> &, const cuda_complex<double> *,
    cuda_complex<double> *, int);

} // namespace spreadinterp
} // namespace cufinufft
