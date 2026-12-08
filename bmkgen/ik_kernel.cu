// Fused batched damped-least-squares IK = kin.Chain.solve_batch (modes pose / pos / axis, no constraints), one row
// per thread (CUDA) or per loop iteration (C++), the whole iteration loop in registers / local memory.
// Built by bmkgen/kin_fast.py: nvcc -> libikcuda.so (BMKGEN_IK=cuda) and g++ -x c++ -> libikcpu.so (BMKGEN_IK=cpu).
// Same algorithm and float64 as the numpy version (results equal up to rounding; tests/test_kin_fast.py).
//
// consts C (double): [0] n  [1] mode (0 pose, 1 pos, 2 axis)  [2] iters  [3] w_rot  [4] damping  [5] max_step
//   [6] null_gain  [7] done_pos  [8] done_rot (rad)  [9] stall_iters  [10] null_until
//   then T_pre n*12 (3x4 row major), axes n*3, rev n, T_post 12, act n, lo n, hi n, q_rest n (already clipped)
#include <math.h>
#include <string.h>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

#define NMAX 16
#define HDR 11

struct Cst {
  int n, mode, iters, stall_iters;
  double w_rot, damp, max_step, null_gain, done_pos, done_rot, null_until;
  const double *T_pre, *axes, *rev, *T_post, *act, *lo, *hi, *q_rest;
};

HD Cst unpack(const double* C) {
  Cst c;
  c.n = (int)C[0]; c.mode = (int)C[1]; c.iters = (int)C[2]; c.w_rot = C[3]; c.damp = C[4]; c.max_step = C[5];
  c.null_gain = C[6]; c.done_pos = C[7]; c.done_rot = C[8]; c.stall_iters = (int)C[9]; c.null_until = C[10];
  const double* p = C + HDR;
  c.T_pre = p; p += 12 * c.n;
  c.axes = p; p += 3 * c.n;
  c.rev = p; p += c.n;
  c.T_post = p; p += 12;
  c.act = p; p += c.n;
  c.lo = p; p += c.n;
  c.hi = p; p += c.n;
  c.q_rest = p;
  return c;
}

// 3x4 affine product out = a @ b
HD void mul34(const double* a, const double* b, double* o) {
  for (int r = 0; r < 3; r++) {
    for (int k = 0; k < 4; k++) {
      double s = a[r * 4 + 0] * b[0 * 4 + k] + a[r * 4 + 1] * b[1 * 4 + k] + a[r * 4 + 2] * b[2 * 4 + k];
      if (k == 3) s += a[r * 4 + 3];
      o[r * 4 + k] = s;
    }
  }
}

// scipy Rotation.from_matrix(M).as_rotvec()
HD void rotvec(const double* M, double* v) {
  double tr = M[0] + M[4] + M[8];
  double q[4];
  int ch;
  // scipy: argmax over (M00, M11, M22, trace) - first maximum wins
  {
    double d[4] = {M[0], M[4], M[8], tr};
    ch = 0;
    for (int i = 1; i < 4; i++)
      if (d[i] > d[ch]) ch = i;
  }
  if (ch != 3) {
    int i = ch, j = (i + 1) % 3, k = (j + 1) % 3;
    q[i] = 1 - tr + 2 * M[i * 3 + i];
    q[j] = M[j * 3 + i] + M[i * 3 + j];
    q[k] = M[k * 3 + i] + M[i * 3 + k];
    q[3] = M[k * 3 + j] - M[j * 3 + k];
  } else {
    q[0] = M[2 * 3 + 1] - M[1 * 3 + 2];
    q[1] = M[0 * 3 + 2] - M[2 * 3 + 0];
    q[2] = M[1 * 3 + 0] - M[0 * 3 + 1];
    q[3] = 1 + tr;
  }
  double nq = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (int i = 0; i < 4; i++) q[i] /= nq;
  if (q[3] < 0) for (int i = 0; i < 4; i++) q[i] = -q[i];
  double nv = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
  double ang = 2 * atan2(nv, q[3]);
  double sc = ang <= 1e-3 ? 2 + ang * ang / 12 + 7 * ang * ang * ang * ang / 2880 : ang / sin(ang / 2);
  v[0] = sc * q[0]; v[1] = sc * q[1]; v[2] = sc * q[2];
}

// residual at q: e (m), J (m x n, row major, stride NMAX), pe, re.  rot: (9) target rotation or (3) approach
HD int residual(const Cst& c, const double* q, const double* pt, const double* rot, double* e, double* J,
                double* pe, double* re) {
  const int n = c.n;
  double T[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, tmp[12], Mo[12];
  double ax[NMAX][3], org[NMAX][3];
  for (int i = 0; i < n; i++) {
    mul34(T, c.T_pre + 12 * i, tmp);
    const double* a = c.axes + 3 * i;
    double x = q[i];
    if (c.rev[i] > 0.5) {
      // I + s K + (1-c) K^2, K = skew(a)
      double s = sin(x), cc = 1 - cos(x);
      double K[9] = {0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0};
      double K2[9];
      for (int r = 0; r < 3; r++)
        for (int k = 0; k < 3; k++)
          K2[r * 3 + k] = K[r * 3 + 0] * K[0 * 3 + k] + K[r * 3 + 1] * K[1 * 3 + k] + K[r * 3 + 2] * K[2 * 3 + k];
      for (int r = 0; r < 3; r++) {
        for (int k = 0; k < 3; k++) Mo[r * 4 + k] = (r == k ? 1.0 : 0.0) + s * K[r * 3 + k] + cc * K2[r * 3 + k];
        Mo[r * 4 + 3] = 0;
      }
    } else {
      for (int r = 0; r < 3; r++) {
        for (int k = 0; k < 3; k++) Mo[r * 4 + k] = (r == k ? 1.0 : 0.0);
        Mo[r * 4 + 3] = x * a[r];
      }
    }
    mul34(tmp, Mo, T);
    for (int r = 0; r < 3; r++) {
      ax[i][r] = T[r * 4 + 0] * a[0] + T[r * 4 + 1] * a[1] + T[r * 4 + 2] * a[2];
      org[i][r] = T[r * 4 + 3];
    }
  }
  double ee[12];
  mul34(T, c.T_post, ee);
  double p[3] = {ee[3], ee[7], ee[11]};
  double ep[3] = {pt[0] - p[0], pt[1] - p[1], pt[2] - p[2]};
  *pe = sqrt(ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2]);
  for (int r = 0; r < 3; r++) e[r] = ep[r];
  for (int i = 0; i < n; i++) {
    double d[3] = {p[0] - org[i][0], p[1] - org[i][1], p[2] - org[i][2]};
    const double* w = ax[i];
    if (c.rev[i] > 0.5) {
      J[0 * NMAX + i] = w[1] * d[2] - w[2] * d[1];
      J[1 * NMAX + i] = w[2] * d[0] - w[0] * d[2];
      J[2 * NMAX + i] = w[0] * d[1] - w[1] * d[0];
    } else {
      for (int r = 0; r < 3; r++) J[r * NMAX + i] = w[r];
    }
  }
  *re = 0;
  if (c.mode == 1) return 3;
  double er[3];
  if (c.mode == 0) {
    double M[9];   // rot_t @ R_ee^T
    for (int r = 0; r < 3; r++)
      for (int k = 0; k < 3; k++)
        M[r * 3 + k] = rot[r * 3 + 0] * ee[k * 4 + 0] + rot[r * 3 + 1] * ee[k * 4 + 1] + rot[r * 3 + 2] * ee[k * 4 + 2];
    rotvec(M, er);
    *re = sqrt(er[0] * er[0] + er[1] * er[1] + er[2] * er[2]);
  } else {         // axis: tool z onto rot (unit approach), free about it
    double z[3] = {ee[2], ee[6], ee[10]};
    double cdot = z[0] * rot[0] + z[1] * rot[1] + z[2] * rot[2];
    cdot = cdot < -1 ? -1 : (cdot > 1 ? 1 : cdot);
    double ang = acos(cdot);
    double x[3] = {z[1] * rot[2] - z[2] * rot[1], z[2] * rot[0] - z[0] * rot[2], z[0] * rot[1] - z[1] * rot[0]};
    double s = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (s < 1e-9 && cdot < 0) {
      double ref[3] = {0, 0, 0};
      if (fabs(z[0]) < 0.9) ref[0] = 1; else ref[1] = 1;
      x[0] = z[1] * ref[2] - z[2] * ref[1]; x[1] = z[2] * ref[0] - z[0] * ref[2]; x[2] = z[0] * ref[1] - z[1] * ref[0];
      s = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    }
    for (int r = 0; r < 3; r++) er[r] = s > 1e-12 ? x[r] / (s > 1e-12 ? s : 1e-12) * ang : 0.0;
    *re = ang;
  }
  for (int r = 0; r < 3; r++) e[3 + r] = c.w_rot * er[r];
  for (int i = 0; i < n; i++)
    for (int r = 0; r < 3; r++) J[(3 + r) * NMAX + i] = c.rev[i] > 0.5 ? c.w_rot * ax[i][r] : 0.0;
  return 6;
}

// solve A x = b in place (A m x m SPD, Cholesky; m <= 6)
HD void chol_solve(double* A, int m, double* b) {
  for (int j = 0; j < m; j++) {
    double s = A[j * 6 + j];
    for (int k = 0; k < j; k++) s -= A[j * 6 + k] * A[j * 6 + k];
    s = sqrt(s > 1e-300 ? s : 1e-300);
    A[j * 6 + j] = s;
    for (int i = j + 1; i < m; i++) {
      double t = A[i * 6 + j];
      for (int k = 0; k < j; k++) t -= A[i * 6 + k] * A[j * 6 + k];
      A[i * 6 + j] = t / s;
    }
  }
  for (int i = 0; i < m; i++) {
    double t = b[i];
    for (int k = 0; k < i; k++) t -= A[i * 6 + k] * b[k];
    b[i] = t / A[i * 6 + i];
  }
  for (int i = m - 1; i >= 0; i--) {
    double t = b[i];
    for (int k = i + 1; k < m; k++) t -= A[k * 6 + i] * b[k];
    b[i] = t / A[i * 6 + i];
  }
}

HD void solve_row(const Cst& c, const double* pt, const double* rot, const double* q0, double* qo, double* peo,
                  double* reo, double* itso) {
  const int n = c.n;
  double q[NMAX], bq[NMAX], e[6], J[6 * NMAX], A[36], pe, re;
  for (int i = 0; i < n; i++) {
    double v = q0[i];
    v = v < c.lo[i] ? c.lo[i] : (v > c.hi[i] ? c.hi[i] : v);
    q[i] = v; bq[i] = v;
  }
  double best = INFINITY;
  int stall = 0, it = 0;
  for (; it < c.iters; it++) {
    int m = residual(c, q, pt, rot, e, J, &pe, &re);
    double score = pe + c.w_rot * re;
    if (score < best - 1e-5) {
      best = score; stall = 0;
      for (int i = 0; i < n; i++) bq[i] = q[i];
    } else {
      stall++;
    }
    if ((pe <= c.done_pos && re <= c.done_rot) || stall >= c.stall_iters) break;
    for (int r = 0; r < m; r++)
      for (int i = 0; i < n; i++) J[r * NMAX + i] *= c.act[i];
    for (int r = 0; r < m; r++)
      for (int k = 0; k <= r; k++) {
        double s = 0;
        for (int i = 0; i < n; i++) s += J[r * NMAX + i] * J[k * NMAX + i];
        if (r == k) s += c.damp * c.damp;
        A[r * 6 + k] = s; A[k * 6 + r] = s;
      }
    double L[36];
    double y[6];
    for (int r = 0; r < 36; r++) L[r] = A[r];
    for (int r = 0; r < m; r++) y[r] = e[r];
    chol_solve(L, m, y);
    double dq[NMAX];
    for (int i = 0; i < n; i++) {
      double s = 0;
      for (int r = 0; r < m; r++) s += J[r * NMAX + i] * y[r];
      dq[i] = s;
    }
    if (c.null_gain > 0) {
      double z[NMAX], w[6];
      double g = pe > c.null_until ? c.null_gain : 0.0;
      for (int i = 0; i < n; i++) z[i] = g * (c.q_rest[i] - q[i]) * c.act[i];
      for (int r = 0; r < m; r++) {
        double s = 0;
        for (int i = 0; i < n; i++) s += J[r * NMAX + i] * z[i];
        w[r] = s;
      }
      for (int r = 0; r < 36; r++) L[r] = A[r];
      chol_solve(L, m, w);
      for (int i = 0; i < n; i++) {
        double s = 0;
        for (int r = 0; r < m; r++) s += J[r * NMAX + i] * w[r];
        dq[i] += z[i] - s;
      }
    }
    double mx = 0;
    for (int i = 0; i < n; i++) mx = fabs(dq[i]) > mx ? fabs(dq[i]) : mx;
    double f = c.max_step / (mx > 1e-12 ? mx : 1e-12);
    f = f < 1.0 ? f : 1.0;
    for (int i = 0; i < n; i++) {
      double v = q[i] + dq[i] * f;
      q[i] = v < c.lo[i] ? c.lo[i] : (v > c.hi[i] ? c.hi[i] : v);
    }
  }
  // final: best iterate vs the last one
  double pe1, re1, pe2, re2;
  residual(c, bq, pt, rot, e, J, &pe1, &re1);
  residual(c, q, pt, rot, e, J, &pe2, &re2);
  bool better = (pe2 + c.w_rot * re2) < (pe1 + c.w_rot * re1);
  for (int i = 0; i < n; i++) qo[i] = better ? q[i] : bq[i];
  *peo = better ? pe2 : pe1;
  *reo = better ? re2 : re1;
  *itso = (double)it;
}

// in  = C (nC) | P (3N) | R (rs N) | Q0 (n N);  out = Q (n N) | pe (N) | re (N) | iterations (N)
#ifdef __CUDACC__
#include <cuda_runtime.h>

__global__ void ik_kernel(const double* in, int nC, int N, int rs, double* out) {
  extern __shared__ double sC[];
  for (int i = threadIdx.x; i < nC; i += blockDim.x) sC[i] = in[i];
  __syncthreads();
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= N) return;
  Cst c = unpack(sC);
  const int n = c.n;
  const double* P = in + nC;
  const double* R = P + 3 * (size_t)N;
  const double* Q0 = R + (size_t)rs * N;
  double* Q = out;
  double* pe = Q + (size_t)n * N;
  solve_row(c, P + 3 * r, R + (size_t)rs * r, Q0 + (size_t)n * r, Q + (size_t)n * r, pe + r, pe + N + r,
            pe + 2 * (size_t)N + r);
}

static double* g_buf = 0;
static size_t g_cap = 0;

extern "C" int ik_init(int dev) {
  int cnt = 0;
  if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt == 0) return -1;
  if (dev >= 0 && dev < cnt && cudaSetDevice(dev) != cudaSuccess) return -2;
  return cudaFree(0) == cudaSuccess ? 0 : -3;
}

extern "C" int ik_solve(const double* in, int nC, int N, int rs, double* out) {
  int n = (int)in[0];
  size_t nin = (size_t)nC + (size_t)N * (3 + rs + n), nout = (size_t)N * (n + 3);
  if (nin + nout > g_cap) {
    if (g_buf) cudaFree(g_buf);
    g_cap = (nin + nout) * 2 + 4096;
    if (cudaMalloc(&g_buf, g_cap * sizeof(double)) != cudaSuccess) { g_buf = 0; g_cap = 0; return -1; }
  }
  double* din = g_buf;
  double* dout = g_buf + nin;
  if (cudaMemcpy(din, in, nin * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return -2;
  int B = 64;
  ik_kernel<<<(N + B - 1) / B, B, nC * sizeof(double)>>>(din, nC, N, rs, dout);
  if (cudaGetLastError() != cudaSuccess) return -3;
  if (cudaMemcpy(out, dout, nout * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return -4;
  return 0;
}
#else
extern "C" int ik_init(int dev) { (void)dev; return 0; }

extern "C" int ik_solve(const double* in, int nC, int N, int rs, double* out) {
  Cst c = unpack(in);
  const int n = c.n;
  const double* P = in + nC;
  const double* R = P + 3 * (size_t)N;
  const double* Q0 = R + (size_t)rs * N;
  double* pe = out + (size_t)n * N;
  for (int r = 0; r < N; r++)
    solve_row(c, P + 3 * r, R + (size_t)rs * r, Q0 + (size_t)n * r, out + (size_t)n * r, pe + r, pe + N + r,
              pe + 2 * (size_t)N + r);
  return 0;
}
#endif
