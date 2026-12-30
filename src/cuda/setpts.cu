// "setpts" stage: cufinufft_plan_t<T>::setpts and the type-1/2 helper.
// Mirrors CPU src/setpts.cpp.

#include <cstdint>
#include <iostream>

#include <cufinufft/contrib/helper_cuda.h>

#include <cufinufft.h>
#include <cufinufft/fft.hpp>
#include <cufinufft/heuristics.hpp>

#include <cufinufft/spreadinterp.hpp>
#include <cufinufft/types.hpp>
#include <cufinufft/utils.hpp>

#include <finufft_common/constants.h>
#include <finufft_errors.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>


template<typename T>
__device__ __forceinline__ void fast_sincos(T x, T *s, T *c) {
  if constexpr (std::is_same_v<T, float>) {
    sincosf(x, s, c);
  } else {
    sincos(x, s, c);
  }
}

template<typename T, int ndim>
static __global__ void t3_prephase_kernel(
    int M, const T *__restrict__ dx, const T *__restrict__ dy, const T *__restrict__ dz,
    T D0, T D1, T D2, T realsign, cuda_complex<T> *__restrict__ prephase) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < M;
       i += blockDim.x * gridDim.x) {
    T phase = D0 * cufinufft::loadReadOnly(dx + i);
    if constexpr (ndim >= 2) phase = cufinufft::spreadinterp::cudaFMA(D1, cufinufft::loadReadOnly(dy + i), phase);
    if constexpr (ndim == 3) phase = cufinufft::spreadinterp::cudaFMA(D2, cufinufft::loadReadOnly(dz + i), phase);
    T sv, cv;
    fast_sincos(phase, &sv, &cv);
    cufinufft::storeCacheStreaming(prephase + i, cuda_complex<T>{cv, sv * realsign});
  }
}

template<typename T, int ndim, bool WITH_PHASE>
static __global__ void t3_deconv_fused_kernel(
    int N, const T *__restrict__ p0, const T *__restrict__ p1, const T *__restrict__ p2,
    const T *__restrict__ ds, const T *__restrict__ dt, const T *__restrict__ du,
    T c0, T c1, T c2, T d0, T d1, T d2, T realsign,
    cuda_complex<T> *__restrict__ deconv) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
       i += blockDim.x * gridDim.x) {
    T phiHat = cufinufft::loadReadOnly(p0 + i);
    if constexpr (ndim >= 2) phiHat *= cufinufft::loadReadOnly(p1 + i);
    if constexpr (ndim == 3) phiHat *= cufinufft::loadReadOnly(p2 + i);
    const T inv_phi = T(1) / phiHat;
    if constexpr (WITH_PHASE) {
      T phase = c0 * (cufinufft::loadReadOnly(ds + i) + d0);
      if constexpr (ndim >= 2) phase = cufinufft::spreadinterp::cudaFMA(c1, cufinufft::loadReadOnly(dt + i) + d1, phase);
      if constexpr (ndim == 3) phase = cufinufft::spreadinterp::cudaFMA(c2, cufinufft::loadReadOnly(du + i) + d2, phase);
      T sv, cv;
      fast_sincos(phase, &sv, &cv);
      cufinufft::storeCacheStreaming(deconv + i, cuda_complex<T>{cv * inv_phi, (realsign * sv) * inv_phi});
    } else {
      cufinufft::storeCacheStreaming(deconv + i, cuda_complex<T>{inv_phi, T(0)});
    }
  }
}

template<typename T>
void cufinufft_plan_t<T>::setpts_type12(int M_, const T *d_kx, const T *d_ky,
                                        const T *d_kz)
/*
    "setNUpts" stage (in single or double precision).

    In this stage, we
        (1) set the number and locations of nonuniform points
        (2) allocate gpu arrays with size determined by number of nupts
        (3) rescale x,y,z coordinates for spread/interp (on gpu, rescaled
            coordinates are stored)
        (4) determine the spread/interp properties that only relates to the
            locations of nupts (see spreadinterp.cu for what has been done in
            function cuspread_<method>_prop() )

        See ../docs/cppdoc.md for main user-facing documentation.
        Here is the old developer docs, which are useful only to translate
        the argument names from the user-facing ones:

    Input:
    M                 number of nonuniform points
    d_kx, d_ky, d_kz  gpu array of x,y,z locations of sources (each a size M
                      T array) in [-pi, pi). set h_kz to "NULL" if dimension
                      is less than 3. same for h_ky for dimension 1.
    N, d_s, d_t, d_u  not used for type1, type2. set to 0 and NULL.

    Input/Output:
    d_plan            pointer to a CUFINUFFT_PLAN_S. Variables and arrays inside
                      the plan are set and allocated.

        Returned value:
        a status flag: 0 if success, otherwise an error occurred

Notes: the type T means either single or double, matching the
    precision of the library version called.

    Melody Shih 07/25/19; Barnett 2/16/21 moved out docs.
*/
{
  M = M_;

  // With no NU points, or no modes on a type 1/2 plan, nothing is sorted or
  // spread; the output is still zeroed but we can skip the rest of the setpts stage.
  std::int64_t nmodes = 1;
  for (int idim = 0; idim < dim; ++idim) nmodes *= std::int64_t(mstu[idim]);
  if (M == 0 || (type != 3 && nmodes == 0)) return;

  allocate_nupts();

  kxyz = {d_kx, d_ky, d_kz};

  indexSort();

  if (opts.debug) {
    printf("[cufinufft] plan->M=%d\n", M);
  }
}

template<typename T>
void cufinufft_plan_t<T>::setpts(int nj, const T *d_kx, const T *d_ky, const T *d_kz,
                                 int nk, const T *d_s, const T *d_t, const T *d_u) {
  DeviceSwitcher switcher(opts.gpu_device_id);
  // type 1 and type 2 setpts
  if (type == 1 || type == 2) {
    return setpts_type12(nj, d_kx, d_ky, d_kz);
  }
  // type 3 setpts

  // This code follows the same implementation of the CPU code in finufft and uses similar
  // variables names where possible. However, the use of GPU routines and paradigms make
  // it harder to follow. To understand the code, it is recommended to read the CPU code
  // first.

  cuda::std::array<const T *, 3> d_kxyz = {d_kx, d_ky, d_kz};
  cuda::std::array<const T *, 3> d_stu  = {d_s, d_t, d_u};

  M = nj;
  N = nk;
  if (N < 0) {
    fprintf(stderr, "[cufinufft] Invalid N (%d): cannot be negative.\n", N);
    throw finufft::exception(FINUFFT_ERR_NUM_NU_PTS_INVALID);
  }
  if (N > MAX_NF) {
    fprintf(stderr, "[cufinufft] Invalid N (%d): cannot be greater than %d.\n", N,
            MAX_NF);
    throw finufft::exception(FINUFFT_ERR_NUM_NU_PTS_INVALID);
  }
  // With no NU points or no type-3 targets we can skip the rest of the setpts stage,
  if (M == 0 || N == 0) return;
  if (dim > 0 && d_s == nullptr) {
    fprintf(stderr, "[%s] Error: d_s is nullptr but dim > 0.\n", __func__);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }

  if (dim > 1 && d_t == nullptr) {
    fprintf(stderr, "[%s] Error: d_t is nullptr but dim > 1.\n", __func__);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }

  if (dim > 2 && d_u == nullptr) {
    fprintf(stderr, "[%s] Error: d_u is nullptr but dim > 2.\n", __func__);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }

  using namespace cufinufft::utils;
  // int64: set_nhg_type3's nf can overflow CUFINUFFT_BIGINT (int32) for a single large
  // dimension, so nf123 must stay wide until the MAX_NF check below.
  cuda::std::array<std::int64_t, 3> nf123_wide{1, 1, 1};
  for (int idim = 0; idim < dim; ++idim) {
    // special treatment of M==0/N==0, because arraywidcen doesn't work in that case
    if (M>0) {
      const auto [xx, cc] = arraywidcen<T>(M, d_kxyz[idim], thrust_policy(), stream);
      type3_params.X[idim]          = xx;
      type3_params.C[idim]          = cc;
    } else {
      type3_params.X[idim] = type3_params.C[idim] = 0;
    }
    if (N>0) {
      const auto [SS, DD] = arraywidcen<T>(N, d_stu[idim], thrust_policy(), stream);
      type3_params.S[idim]          = SS;
      type3_params.D[idim]          = DD;
    } else {
      type3_params.S[idim] = type3_params.D[idim] = 0;
    }
    const auto [nfnf, hh, gamgam] = set_nhg_type3(type3_params.S[idim], type3_params.X[idim]);
    nf123_wide[idim]              = nfnf;
    type3_params.h[idim]          = hh;
    type3_params.gam[idim]        = gamgam;
  }
  if (opts.debug) {
    printf("[%s]", __func__);
    printf("\tM=%d N=%d\n", M, N);
    printf("\tX1=%.3g C1=%.3g S1=%.3g D1=%.3g gam1=%g nf1=%lld h1=%.3g\t\n",
           type3_params.X[0], type3_params.C[0], type3_params.S[0], type3_params.D[0],
           type3_params.gam[0], (long long)nf123_wide[0], type3_params.h[0]);
    if (dim > 1) {
      printf("\tX2=%.3g C2=%.3g S2=%.3g D2=%.3g gam2=%g nf2=%lld h2=%.3g\n",
             type3_params.X[1], type3_params.C[1], type3_params.S[1], type3_params.D[1],
             type3_params.gam[1], (long long)nf123_wide[1], type3_params.h[1]);
    }
    if (dim > 2) {
      printf("\tX3=%.3g C3=%.3g S3=%.3g D3=%.3g gam3=%g nf3=%lld h3=%.3g\n",
             type3_params.X[2], type3_params.C[2], type3_params.S[2], type3_params.D[2],
             type3_params.gam[2], (long long)nf123_wide[2], type3_params.h[2]);
    }
  }
  // FIXME: MAX_NF might be too small...
  // Guard the fwBatch allocation, nf * batchsize. Checked multiply first: the int64
  // product can overflow before the comparison (issue #890).
  const auto nf_wide = cufinufft::spreadinterp::nf_product_checked(nf123_wide, dim);
  // Only known here: nf123 comes from the type-3 params computed above. The outer plan is
  // spread-only, so this resolves to 1 unless the user set gpu_maxbatchsize.
  batchsize = cufinufft::common::choose_batchsize<T>(gpu, opts, ntransf, nf_wide);
  if (batchsize > MAX_NF / nf_wide) { // fwBatch is nf*batchsize
    fprintf(stderr,
            "[%s t3] fwBatch would be bigger than MAX_NF, not attempting malloc!\n",
            __func__);
    throw finufft::exception(FINUFFT_ERR_MAXNALLOC);
  }
  // Safe to narrow now: nf_wide <= MAX_NF/batchsize and every factor is positive.
  for (int idim = 0; idim < dim; ++idim) nf123[idim] = CUFINUFFT_BIGINT(nf123_wide[idim]);
  nf = CUFINUFFT_BIGINT(nf_wide);

  for (int idim = 0; idim < dim; ++idim) {
    resize_discard(kxyzp[idim], M);
    kxyz[idim] = dethrust(kxyzp[idim]);
    resize_discard(STUp[idim], N);
    STU[idim] = dethrust(STUp[idim]);
  }
  resize_discard(prephase, M);
  resize_discard(deconv, N);

  // NOTE: init-captures are not allowed for extended __host__ __device__ lambdas

  for (int idim = 0; idim < dim; ++idim) {
    const auto ig = T(1) / type3_params.gam[idim];
    const auto C  = -type3_params.C[idim];
    thrust::transform(
        thrust_policy(), d_kxyz[idim], d_kxyz[idim] + M, dethrust(kxyzp[idim]),
        [ig, C] __host__ __device__(const T x) -> T { return (x + C) * ig; });
  }
  if (type3_params.D[0] != 0 || type3_params.D[1] != 0 || type3_params.D[2] != 0) {
    const auto D        = type3_params.D;
    const auto realsign = iflag >= 0 ? T(1) : T(-1);
    const unsigned grid = unsigned((M + 255) / 256);
    if (dim == 1)
      t3_prephase_kernel<T, 1><<<grid, 256, 0, stream>>>(M, d_kx, nullptr, nullptr, D[0], D[1], D[2], realsign, dethrust(prephase));
    else if (dim == 2)
      t3_prephase_kernel<T, 2><<<grid, 256, 0, stream>>>(M, d_kx, d_ky, nullptr, D[0], D[1], D[2], realsign, dethrust(prephase));
    else
      t3_prephase_kernel<T, 3><<<grid, 256, 0, stream>>>(M, d_kx, d_ky, d_kz, D[0], D[1], D[2], realsign, dethrust(prephase));
    THROW_IF_CUDA_ERROR();
  }

  for (int idim = 0; idim < dim; ++idim) {
    const auto scale = type3_params.h[idim] * type3_params.gam[idim];
    const auto D     = -type3_params.D[idim];
    thrust::transform(thrust_policy(), d_stu[idim], d_stu[idim] + N, dethrust(STUp[idim]),
                      [scale, D] __host__
                      __device__(const T s) -> T { return scale * (s + D); });
  }
  { // here we declare phi_hat1, phi_hat2, and phi_hat3
    // and the precomputed data for the fseries kernel
    using namespace cufinufft::common;

    std::array<T, 3 * MAX_NQUAD> nuft_precomp_z{};
    std::array<T, 3 * MAX_NQUAD> nuft_precomp_f{};
    gpu_scratch<T> d_nuft_precomp_z(3 * MAX_NQUAD, alloc);
    gpu_scratch<T> d_nuft_precomp_f(3 * MAX_NQUAD, alloc);
    cuda::std::array<gpu_array<T>, 3> phi_hat123(
        {gpu_array<T>{0, alloc}, gpu_array<T>{0, alloc}, gpu_array<T>{0, alloc}});
    for (int idim = 0; idim < dim; ++idim) phi_hat123[idim].resize(N);
    for (int idim = 0; idim < dim; ++idim)
      onedim_nuft_kernel_precomp<T>(nuft_precomp_f.data() + idim * MAX_NQUAD,
                                    nuft_precomp_z.data() + idim * MAX_NQUAD, spopts);
    // copy the precomputed data to the device
    checkCudaErrors(
        cudaMemcpyAsync(d_nuft_precomp_z.data(), nuft_precomp_z.data(),
                        sizeof(nuft_precomp_z), cudaMemcpyHostToDevice, stream));
    checkCudaErrors(
        cudaMemcpyAsync(d_nuft_precomp_f.data(), nuft_precomp_f.data(),
                        sizeof(nuft_precomp_f), cudaMemcpyHostToDevice, stream));
    nuft_kernel_compute(dim, {N, N, N}, d_nuft_precomp_f.data(), d_nuft_precomp_z.data(),
                        STU, phi_hat123, spopts.nspread, stream);

    const auto is_c_finite = std::isfinite(type3_params.C[0]) &&
                             std::isfinite(type3_params.C[1]) &&
                             std::isfinite(type3_params.C[2]);
    const auto is_c_nonzero =
        type3_params.C[0] != 0 || type3_params.C[1] != 0 || type3_params.C[2] != 0;

    const unsigned gridN = unsigned((N + 255) / 256);
    const T *p0 = dethrust(phi_hat123[0]);
    const T *p1 = dim > 1 ? dethrust(phi_hat123[1]) : nullptr;
    const T *p2 = dim > 2 ? dethrust(phi_hat123[2]) : nullptr;
    const T realsign = iflag >= 0 ? T(1) : T(-1);
    if (is_c_finite && is_c_nonzero) {
      const T c0 = type3_params.C[0], c1 = type3_params.C[1], c2 = type3_params.C[2];
      const T d0 = -type3_params.D[0], d1 = -type3_params.D[1], d2 = -type3_params.D[2];
      if (dim == 1)
        t3_deconv_fused_kernel<T, 1, true><<<gridN, 256, 0, stream>>>(N, p0, p1, p2, d_s, nullptr, nullptr, c0, c1, c2, d0, d1, d2, realsign, dethrust(deconv));
      else if (dim == 2)
        t3_deconv_fused_kernel<T, 2, true><<<gridN, 256, 0, stream>>>(N, p0, p1, p2, d_s, d_t, nullptr, c0, c1, c2, d0, d1, d2, realsign, dethrust(deconv));
      else
        t3_deconv_fused_kernel<T, 3, true><<<gridN, 256, 0, stream>>>(N, p0, p1, p2, d_s, d_t, d_u, c0, c1, c2, d0, d1, d2, realsign, dethrust(deconv));
    } else {
      if (dim == 1)
        t3_deconv_fused_kernel<T, 1, false><<<gridN, 256, 0, stream>>>(N, p0, p1, p2, d_s, nullptr, nullptr, T(0), T(0), T(0), T(0), T(0), T(0), realsign, dethrust(deconv));
      else if (dim == 2)
        t3_deconv_fused_kernel<T, 2, false><<<gridN, 256, 0, stream>>>(N, p0, p1, p2, d_s, d_t, nullptr, T(0), T(0), T(0), T(0), T(0), T(0), realsign, dethrust(deconv));
      else
        t3_deconv_fused_kernel<T, 3, false><<<gridN, 256, 0, stream>>>(N, p0, p1, p2, d_s, d_t, d_u, T(0), T(0), T(0), T(0), T(0), T(0), realsign, dethrust(deconv));
    }
    THROW_IF_CUDA_ERROR();
    // exiting the block frees the memory allocated for phi_hat1, phi_hat2, and phi_hat3
    // and the precomputed data for the fseries kernel
    // since GPU memory is expensive, we should free it as soon as possible
  }

  allocate_subprob_state();

  setpts_type12(M, kxyz[0], kxyz[1], kxyz[2]);
  {
    int t2modes[]               = {nf123[0], nf123[1], nf123[2]};
    cufinufft_opts t2opts       = opts;
    t2opts.gpu_spreadinterponly = 0;
    t2opts.gpu_method           = 0;
    // The outer plan owns the batch decision; the inner type 2 must process each batch
    // in one go rather than subdividing it again (it would need an fw buffer per
    // sub-batch, and the outer spread already materialized the whole batch).
    t2opts.gpu_maxbatchsize = batchsize;
    // This cache belongs to a single outer plan. Precision, dimension, sign,
    // device, stream, tolerance, kernel options and bin policy are fixed there.
    // Never reinterpret a larger grid as a smaller one: mode strides differ.
    const bool compatible = t2_plan && t2_plan->mstu == nf123 &&
                            t2_plan->ntransf == batchsize;
    if (!compatible) {
      t2_plan.reset();
      t2_plan = std::make_unique<cufinufft_plan_t<T>>(2, dim, t2modes, iflag, batchsize,
                                                      tol, t2opts);
    }
    // STU may have moved even when its length is unchanged. Re-sort unconditionally.
    t2_plan->setpts_type12(N, STU[0], STU[1], STU[2]);
    if (t2_plan->spopts.spread_direction != 2) {
      fprintf(stderr, "[%s] inner t2 plan cufinufft_setpts_12 wrong direction\n",
              __func__);
    }
  }
}
template void cufinufft_plan_t<float>::setpts(
    int nj, const float *d_kx, const float *d_ky, const float *d_kz, int nk,
    const float *d_s, const float *d_t, const float *d_u);
template void cufinufft_plan_t<double>::setpts(
    int nj, const double *d_kx, const double *d_ky, const double *d_kz, int nk,
    const double *d_s, const double *d_t, const double *d_u);
