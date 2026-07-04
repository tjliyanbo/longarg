#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#if defined(__loongarch_sx) || defined(__loongarch_sx__) || defined(__LSX__) || defined(__lsx__)
#include <lsxintrin.h>
#define GBAS_HAVE_LSX 1
#else
#define GBAS_HAVE_LSX 0
typedef struct {
  float f[4];
} __m128;
#endif

#if defined(_WIN32)
#define GBAS_EXPORT __declspec(dllexport)
#else
#define GBAS_EXPORT __attribute__((visibility("default")))
#endif

GBAS_EXPORT void gbas_ae_reset(uint32_t seed);
GBAS_EXPORT float gbas_ae_train_step(const float* x, float lr);
GBAS_EXPORT float gbas_ae_score(const float* x);

#if defined(__GNUC__)
#define GBAS_NOVEC __attribute__((optimize("no-tree-vectorize")))
#else
#define GBAS_NOVEC
#endif

enum {
  FE_RAW = 8,
  FE_METRICS = 6,
  FE_DEV = 6,
  FE_OUT = 13,
  AE_IN = 13,
  AE_H1 = 128,
  AE_H2 = 64,
  AE_B = 32
};

typedef struct {
  int window_size;
  int count;
  int cursor;
  float* ring;
  float sum[FE_METRICS];
  float sumsq[FE_METRICS];
} feat_state_t;

typedef struct {
  int loaded;
  int tree_count;
  int node_count;
  int feat_dim;
  float c_norm;
  float inv_tree_count;
  float inv_c_norm;
  int* roots;
  int* feature;
  float* split;
  int* left;
  int* right;
  int* size;
  float* leaf_extra;
  unsigned char* is_leaf;
} if_state_t;

typedef struct {
  uint32_t state;
} gbas_rng_t;

static int g_force_scalar = 0;

static uint64_t gbas_now_ns(void) {
#if defined(CLOCK_MONOTONIC)
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#else
  return (uint64_t)clock() * (1000000000ull / (uint64_t)CLOCKS_PER_SEC);
#endif
}

static uint32_t gbas_rng_next_u32(gbas_rng_t* r) {
  uint32_t x = r->state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  r->state = x;
  return x;
}

static float gbas_rng_uniform(gbas_rng_t* r, float lo, float hi) {
  uint32_t u = gbas_rng_next_u32(r);
  float t = (float)((double)u / (double)UINT32_MAX);
  return lo + (hi - lo) * t;
}

static float clampf(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

static float sigmoidf(float x) {
  if (x >= 0.0f) {
    float z = expf(-x);
    return 1.0f / (1.0f + z);
  }
  float z = expf(x);
  return z / (1.0f + z);
}

static float absf_local(float x) {
  return x >= 0.0f ? x : -x;
}

static float c_factor_local(int n) {
  if (n <= 1) return 0.0f;
  return 2.0f * (logf((float)(n - 1)) + 0.5772156649f) - (2.0f * (float)(n - 1) / (float)n);
}

static __m128 vsetzero_f32(void) {
#if GBAS_HAVE_LSX
  __m128i z = __lsx_vldi(0);
  return (__m128)z;
#else
  __m128 v;
  v.f[0] = v.f[1] = v.f[2] = v.f[3] = 0.0f;
  return v;
#endif
}

static __m128 vload_f32(const float* p) {
#if GBAS_HAVE_LSX
  __m128i v = __lsx_vld((void*)p, 0);
  return (__m128)v;
#else
  __m128 v;
  v.f[0] = p[0];
  v.f[1] = p[1];
  v.f[2] = p[2];
  v.f[3] = p[3];
  return v;
#endif
}

static void vstore_f32(float* p, __m128 v) {
#if GBAS_HAVE_LSX
  __m128i vi = (__m128i)v;
  __builtin_memcpy(p, &vi, 16);
#else
  p[0] = v.f[0];
  p[1] = v.f[1];
  p[2] = v.f[2];
  p[3] = v.f[3];
#endif
}

static __m128 vadd_f32(__m128 a, __m128 b) {
#if GBAS_HAVE_LSX
  return __lsx_vfadd_s(a, b);
#else
  __m128 v;
  v.f[0] = a.f[0] + b.f[0];
  v.f[1] = a.f[1] + b.f[1];
  v.f[2] = a.f[2] + b.f[2];
  v.f[3] = a.f[3] + b.f[3];
  return v;
#endif
}

static __m128 vmul_f32(__m128 a, __m128 b) {
#if GBAS_HAVE_LSX
  return __lsx_vfmul_s(a, b);
#else
  __m128 v;
  v.f[0] = a.f[0] * b.f[0];
  v.f[1] = a.f[1] * b.f[1];
  v.f[2] = a.f[2] * b.f[2];
  v.f[3] = a.f[3] * b.f[3];
  return v;
#endif
}

static __m128 vfmadd_f32(__m128 a, __m128 b, __m128 c) {
#if GBAS_HAVE_LSX
  return __lsx_vfmadd_s(a, b, c);
#else
  __m128 v;
  v.f[0] = a.f[0] * b.f[0] + c.f[0];
  v.f[1] = a.f[1] * b.f[1] + c.f[1];
  v.f[2] = a.f[2] * b.f[2] + c.f[2];
  v.f[3] = a.f[3] * b.f[3] + c.f[3];
  return v;
#endif
}

static __m128 vmax_f32(__m128 a, __m128 b) {
#if GBAS_HAVE_LSX
  return __lsx_vfmax_s(a, b);
#else
  __m128 v;
  v.f[0] = a.f[0] > b.f[0] ? a.f[0] : b.f[0];
  v.f[1] = a.f[1] > b.f[1] ? a.f[1] : b.f[1];
  v.f[2] = a.f[2] > b.f[2] ? a.f[2] : b.f[2];
  v.f[3] = a.f[3] > b.f[3] ? a.f[3] : b.f[3];
  return v;
#endif
}

static GBAS_NOVEC float dot_f32_scalar(const float* w, const float* x, int n) {
  float s = 0.0f;
  for (int i = 0; i < n; i++) s += w[i] * x[i];
  return s;
}

static float dot_f32(const float* w, const float* x, int n) {
#if GBAS_HAVE_LSX
  if (!g_force_scalar) {
    __m128 acc = vsetzero_f32();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
      __m128 vw = vload_f32(w + i);
      __m128 vx = vload_f32(x + i);
      acc = vfmadd_f32(vw, vx, acc);
    }
    float tmp[4];
    vstore_f32(tmp, acc);
    float s = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < n; i++) s += w[i] * x[i];
    return s;
  }
#endif
  return dot_f32_scalar(w, x, n);
}

static feat_state_t g_feat = {0};
static if_state_t g_if = {0};

static GBAS_NOVEC void zscore_scalar_6(const float* raw, const float* mu, const float* sigma, float* z) {
  for (int i = 0; i < FE_METRICS; i++) z[i] = (raw[i] - mu[i]) / sigma[i];
}

static GBAS_NOVEC void relu_scalar(float* v, int n) {
  for (int i = 0; i < n; i++) {
    if (v[i] < 0.0f) v[i] = 0.0f;
  }
}

static void feat_release(void) {
  if (g_feat.ring != NULL) {
    free(g_feat.ring);
    g_feat.ring = NULL;
  }
  g_feat.window_size = 0;
  g_feat.count = 0;
  g_feat.cursor = 0;
  for (int i = 0; i < FE_METRICS; i++) {
    g_feat.sum[i] = 0.0f;
    g_feat.sumsq[i] = 0.0f;
  }
}

static int feat_init(int window_size) {
  if (window_size <= 0) return 0;
  feat_release();
  g_feat.ring = (float*)calloc((size_t)window_size * (size_t)FE_METRICS, sizeof(float));
  if (g_feat.ring == NULL) return 0;
  g_feat.window_size = window_size;
  return 1;
}

static int feat_ready(void) {
  return g_feat.window_size > 0 && g_feat.count >= g_feat.window_size;
}

static int feat_push_compute(const float* raw, float* out_features, float* out_devi) {
  if (g_feat.window_size <= 0 || g_feat.ring == NULL) return 0;

  int slot = g_feat.cursor;
  for (int m = 0; m < FE_METRICS; m++) {
    float* col = g_feat.ring + (m * g_feat.window_size);
    float v = raw[m];
    if (g_feat.count >= g_feat.window_size) {
      float old = col[slot];
      g_feat.sum[m] -= old;
      g_feat.sumsq[m] -= old * old;
    }
    col[slot] = v;
    g_feat.sum[m] += v;
    g_feat.sumsq[m] += v * v;
  }

  if (g_feat.count < g_feat.window_size) g_feat.count += 1;
  g_feat.cursor = (g_feat.cursor + 1) % g_feat.window_size;
  if (!feat_ready()) return 0;

  float mu[FE_METRICS];
  float sigma[FE_METRICS];
  float z[FE_METRICS];
  const float eps = 1e-9f;
  const float inv_n = 1.0f / (float)g_feat.window_size;

  for (int i = 0; i < FE_METRICS; i++) {
    mu[i] = g_feat.sum[i] * inv_n;
    float var = (g_feat.sumsq[i] * inv_n) - (mu[i] * mu[i]);
    if (var < eps) var = eps;
    sigma[i] = sqrtf(var);
  }

#if GBAS_HAVE_LSX
  if (!g_force_scalar) {
    __m128 raw0 = vload_f32(raw);
    __m128 mu0 = vload_f32(mu);
    __m128 sg0 = vload_f32(sigma);
    __m128 num0 = __lsx_vfsub_s(raw0, mu0);
    __m128 z0 = __lsx_vfdiv_s(num0, sg0);
    vstore_f32(z, z0);
    for (int i = 4; i < FE_METRICS; i++) z[i] = (raw[i] - mu[i]) / sigma[i];
  } else {
    zscore_scalar_6(raw, mu, sigma, z);
  }
#else
  zscore_scalar_6(raw, mu, sigma, z);
#endif

  out_features[0] = z[0];
  out_features[1] = z[1];
  out_features[2] = z[2];
  out_features[3] = z[3];
  out_features[4] = z[4];
  out_features[5] = z[5];
  out_features[6] = z[3] * z[0];
  out_features[7] = z[3] * z[2];
  out_features[8] = z[0] * z[1];
  out_features[9] = z[1] * z[2];
  out_features[10] = z[3] * z[4];
  out_features[11] = raw[6];
  out_features[12] = raw[7];

  out_devi[0] = absf_local(z[0]);
  out_devi[1] = absf_local(z[1]);
  out_devi[2] = absf_local(z[2]);
  out_devi[3] = absf_local(z[3]);
  out_devi[4] = absf_local(z[4]);
  out_devi[5] = absf_local(z[5]);
  return 1;
}

static void if_release(void) {
  if (g_if.roots != NULL) free(g_if.roots);
  if (g_if.feature != NULL) free(g_if.feature);
  if (g_if.split != NULL) free(g_if.split);
  if (g_if.left != NULL) free(g_if.left);
  if (g_if.right != NULL) free(g_if.right);
  if (g_if.size != NULL) free(g_if.size);
  if (g_if.leaf_extra != NULL) free(g_if.leaf_extra);
  if (g_if.is_leaf != NULL) free(g_if.is_leaf);
  g_if.loaded = 0;
  g_if.tree_count = 0;
  g_if.node_count = 0;
  g_if.feat_dim = 0;
  g_if.c_norm = 0.0f;
  g_if.inv_tree_count = 0.0f;
  g_if.inv_c_norm = 0.0f;
  g_if.roots = NULL;
  g_if.feature = NULL;
  g_if.split = NULL;
  g_if.left = NULL;
  g_if.right = NULL;
  g_if.size = NULL;
  g_if.leaf_extra = NULL;
  g_if.is_leaf = NULL;
}

static int if_load_forest(
  int tree_count,
  int node_count,
  int feat_dim,
  float c_norm,
  const int* roots,
  const int* feature,
  const float* split,
  const int* left,
  const int* right,
  const int* size
) {
  if (tree_count <= 0 || node_count <= 0 || feat_dim <= 0 || roots == NULL || feature == NULL ||
      split == NULL || left == NULL || right == NULL || size == NULL) {
    return 0;
  }
  if_release();

  g_if.roots = (int*)malloc((size_t)tree_count * sizeof(int));
  g_if.feature = (int*)malloc((size_t)node_count * sizeof(int));
  g_if.split = (float*)malloc((size_t)node_count * sizeof(float));
  g_if.left = (int*)malloc((size_t)node_count * sizeof(int));
  g_if.right = (int*)malloc((size_t)node_count * sizeof(int));
  g_if.size = (int*)malloc((size_t)node_count * sizeof(int));
  g_if.leaf_extra = (float*)malloc((size_t)node_count * sizeof(float));
  g_if.is_leaf = (unsigned char*)malloc((size_t)node_count * sizeof(unsigned char));
  if (g_if.roots == NULL || g_if.feature == NULL || g_if.split == NULL ||
      g_if.left == NULL || g_if.right == NULL || g_if.size == NULL ||
      g_if.leaf_extra == NULL || g_if.is_leaf == NULL) {
    if_release();
    return 0;
  }

  for (int i = 0; i < tree_count; i++) g_if.roots[i] = roots[i];
  for (int i = 0; i < node_count; i++) {
    g_if.feature[i] = feature[i];
    g_if.split[i] = split[i];
    g_if.left[i] = left[i];
    g_if.right[i] = right[i];
    g_if.size[i] = size[i];
    g_if.is_leaf[i] = (unsigned char)((feature[i] < 0 || left[i] < 0 || right[i] < 0) ? 1 : 0);
    g_if.leaf_extra[i] = (g_if.is_leaf[i] && size[i] > 1) ? c_factor_local(size[i]) : 0.0f;
  }

  g_if.loaded = 1;
  g_if.tree_count = tree_count;
  g_if.node_count = node_count;
  g_if.feat_dim = feat_dim;
  g_if.c_norm = c_norm;
  g_if.inv_tree_count = 1.0f / (float)tree_count;
  g_if.inv_c_norm = 1.0f / c_norm;
  return 1;
}

static float if_path_length_one_fast(const float* x, int root_idx) {
  int idx = root_idx;
  int depth = 0;
  while (idx >= 0) {
    if (g_if.is_leaf[idx]) return (float)depth + g_if.leaf_extra[idx];
    int feat = g_if.feature[idx];
    if (feat >= g_if.feat_dim) return (float)depth;
    int left = g_if.left[idx];
    int right = g_if.right[idx];
    idx = (x[feat] < g_if.split[idx]) ? left : right;
    depth += 1;
  }
  return (float)depth;
}

static void if_accumulate_tree_block4(
  const float* batch_x,
  int feat_dim,
  int batch_size,
  int batch_offset,
  int root_idx,
  float* path_sum
) {
  int lane_count = batch_size - batch_offset;
  if (lane_count > 4) lane_count = 4;
  if (lane_count <= 0) return;

  int idx[4];
  int depth[4];
  const float* xptr[4];
  for (int lane = 0; lane < lane_count; lane++) {
    idx[lane] = root_idx;
    depth[lane] = 0;
    xptr[lane] = batch_x + (size_t)(batch_offset + lane) * (size_t)feat_dim;
  }

  int active = lane_count;
  while (active > 0) {
    active = 0;
    for (int lane = 0; lane < lane_count; lane++) {
      int node = idx[lane];
      if (node < 0) continue;
      if (g_if.is_leaf[node]) {
        path_sum[batch_offset + lane] += (float)depth[lane] + g_if.leaf_extra[node];
        idx[lane] = -1;
        continue;
      }
      int feat = g_if.feature[node];
      if (feat < 0 || feat >= feat_dim) {
        path_sum[batch_offset + lane] += (float)depth[lane];
        idx[lane] = -1;
        continue;
      }
      idx[lane] = (xptr[lane][feat] < g_if.split[node]) ? g_if.left[node] : g_if.right[node];
      depth[lane] += 1;
      if (idx[lane] >= 0) {
        active += 1;
      } else {
        path_sum[batch_offset + lane] += (float)depth[lane];
      }
    }
  }
}

static int if_score_batch(const float* batch_x, int batch_size, int feat_dim, float* out_scores) {
  if (!g_if.loaded || batch_x == NULL || out_scores == NULL || batch_size <= 0) return 0;
  if (feat_dim != g_if.feat_dim || g_if.c_norm <= 0.0f) return 0;

  float stack_path[64];
  float* path_sum = stack_path;
  int use_heap = 0;
  if (batch_size > 64) {
    path_sum = (float*)malloc((size_t)batch_size * sizeof(float));
    if (path_sum == NULL) return 0;
    use_heap = 1;
  }
  for (int b = 0; b < batch_size; b++) path_sum[b] = 0.0f;

  if (batch_size == 1) {
    const float* x = batch_x;
    float h = 0.0f;
    for (int t = 0; t < g_if.tree_count; t++) h += if_path_length_one_fast(x, g_if.roots[t]);
    path_sum[0] = h;
  } else {
    for (int t = 0; t < g_if.tree_count; t++) {
      int root = g_if.roots[t];
      for (int b = 0; b < batch_size; b += 4) {
        if_accumulate_tree_block4(batch_x, feat_dim, batch_size, b, root, path_sum);
      }
    }
  }

  for (int b = 0; b < batch_size; b++) {
    float eh = path_sum[b] * g_if.inv_tree_count;
    float s = exp2f(-eh * g_if.inv_c_norm);
    out_scores[b] = clampf(s, 0.0f, 1.0f);
  }
  if (use_heap) free(path_sum);
  return 1;
}

static void relu_inplace(float* v, int n) {
#if GBAS_HAVE_LSX
  if (!g_force_scalar) {
    __m128 z = vsetzero_f32();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
      __m128 a = vload_f32(v + i);
      __m128 m = vmax_f32(a, z);
      vstore_f32(v + i, m);
    }
    for (; i < n; i++) {
      if (v[i] < 0.0f) v[i] = 0.0f;
    }
  } else {
    relu_scalar(v, n);
  }
#else
  relu_scalar(v, n);
#endif
}

static void relu_grad(const float* z, float* g, int n) {
  for (int i = 0; i < n; i++) {
    g[i] = z[i] > 0.0f ? 1.0f : 0.0f;
  }
}

typedef struct {
  float w1[AE_H1][AE_IN];
  float b1[AE_H1];
  float w2[AE_H2][AE_H1];
  float b2[AE_H2];
  float w3[AE_B][AE_H2];
  float b3[AE_B];
  float w4[AE_H2][AE_B];
  float b4[AE_H2];
  float w5[AE_H1][AE_H2];
  float b5[AE_H1];
  float w6[AE_IN][AE_H1];
  float b6[AE_IN];
  int mse_n;
  float mse_mu;
  float mse_m2;
} ae_model_t;

static ae_model_t g_ae;
static int g_inited = 0;

static void ae_init(uint32_t seed) {
  gbas_rng_t r;
  r.state = seed ? seed : 1u;

  for (int i = 0; i < AE_H1; i++) {
    g_ae.b1[i] = 0.0f;
    for (int j = 0; j < AE_IN; j++) g_ae.w1[i][j] = gbas_rng_uniform(&r, -0.277f, 0.277f);
  }
  for (int i = 0; i < AE_H2; i++) {
    g_ae.b2[i] = 0.0f;
    for (int j = 0; j < AE_H1; j++) g_ae.w2[i][j] = gbas_rng_uniform(&r, -0.088f, 0.088f);
  }
  for (int i = 0; i < AE_B; i++) {
    g_ae.b3[i] = 0.0f;
    for (int j = 0; j < AE_H2; j++) g_ae.w3[i][j] = gbas_rng_uniform(&r, -0.125f, 0.125f);
  }
  for (int i = 0; i < AE_H2; i++) {
    g_ae.b4[i] = 0.0f;
    for (int j = 0; j < AE_B; j++) g_ae.w4[i][j] = gbas_rng_uniform(&r, -0.176f, 0.176f);
  }
  for (int i = 0; i < AE_H1; i++) {
    g_ae.b5[i] = 0.0f;
    for (int j = 0; j < AE_H2; j++) g_ae.w5[i][j] = gbas_rng_uniform(&r, -0.125f, 0.125f);
  }
  for (int i = 0; i < AE_IN; i++) {
    g_ae.b6[i] = 0.0f;
    for (int j = 0; j < AE_H1; j++) g_ae.w6[i][j] = gbas_rng_uniform(&r, -0.088f, 0.088f);
  }

  g_ae.mse_n = 0;
  g_ae.mse_mu = 0.0f;
  g_ae.mse_m2 = 0.0f;
  g_inited = 1;
}

static float ae_mse(const float* x, const float* y) {
  float s = 0.0f;
  for (int i = 0; i < AE_IN; i++) {
    float d = y[i] - x[i];
    s += d * d;
  }
  return s / (float)AE_IN;
}

static void ae_update_mse_stats(float mse) {
  g_ae.mse_n += 1;
  if (g_ae.mse_n == 1) {
    g_ae.mse_mu = mse;
    g_ae.mse_m2 = 1e-6f;
    return;
  }
  float delta = mse - g_ae.mse_mu;
  g_ae.mse_mu += delta / (float)g_ae.mse_n;
  float delta2 = mse - g_ae.mse_mu;
  g_ae.mse_m2 += delta * delta2;
}

static void ae_forward(const float* x, float* z1, float* a1, float* z2, float* a2, float* z3, float* a3, float* z4, float* a4, float* z5, float* a5, float* y) {
  for (int i = 0; i < AE_H1; i++) z1[i] = dot_f32(g_ae.w1[i], x, AE_IN) + g_ae.b1[i];
  for (int i = 0; i < AE_H1; i++) a1[i] = z1[i];
  relu_inplace(a1, AE_H1);

  for (int i = 0; i < AE_H2; i++) z2[i] = dot_f32(g_ae.w2[i], a1, AE_H1) + g_ae.b2[i];
  for (int i = 0; i < AE_H2; i++) a2[i] = z2[i];
  relu_inplace(a2, AE_H2);

  for (int i = 0; i < AE_B; i++) z3[i] = dot_f32(g_ae.w3[i], a2, AE_H2) + g_ae.b3[i];
  for (int i = 0; i < AE_B; i++) a3[i] = z3[i];
  relu_inplace(a3, AE_B);

  for (int i = 0; i < AE_H2; i++) z4[i] = dot_f32(g_ae.w4[i], a3, AE_B) + g_ae.b4[i];
  for (int i = 0; i < AE_H2; i++) a4[i] = z4[i];
  relu_inplace(a4, AE_H2);

  for (int i = 0; i < AE_H1; i++) z5[i] = dot_f32(g_ae.w5[i], a4, AE_H2) + g_ae.b5[i];
  for (int i = 0; i < AE_H1; i++) a5[i] = z5[i];
  relu_inplace(a5, AE_H1);

  for (int i = 0; i < AE_IN; i++) y[i] = dot_f32(g_ae.w6[i], a5, AE_H1) + g_ae.b6[i];
}

GBAS_EXPORT int gbas_accel_caps(void) {
  int caps = 0;
  if (GBAS_HAVE_LSX) caps |= 1;
  caps |= 2;
  caps |= 4;
  caps |= 8;
  caps |= 16;
  return caps;
}

GBAS_EXPORT void gbas_set_mode(int mode) {
  g_force_scalar = (mode == 1) ? 1 : 0;
}

GBAS_EXPORT int gbas_get_mode(void) {
  return g_force_scalar ? 1 : 0;
}

static void bench_prepare_forest(int tree_count, int depth, int feat_dim, gbas_rng_t* rng) {
  int nodes_per_tree = (1 << (depth + 1)) - 1;
  int total_nodes = tree_count * nodes_per_tree;
  int* roots = (int*)malloc((size_t)tree_count * sizeof(int));
  int* feature = (int*)malloc((size_t)total_nodes * sizeof(int));
  float* split = (float*)malloc((size_t)total_nodes * sizeof(float));
  int* left = (int*)malloc((size_t)total_nodes * sizeof(int));
  int* right = (int*)malloc((size_t)total_nodes * sizeof(int));
  int* size = (int*)malloc((size_t)total_nodes * sizeof(int));
  if (roots == NULL || feature == NULL || split == NULL || left == NULL || right == NULL || size == NULL) {
    if (roots) free(roots);
    if (feature) free(feature);
    if (split) free(split);
    if (left) free(left);
    if (right) free(right);
    if (size) free(size);
    return;
  }

  for (int t = 0; t < tree_count; t++) {
    int base = t * nodes_per_tree;
    roots[t] = base;
    for (int i = 0; i < nodes_per_tree; i++) {
      int idx = base + i;
      int level = 0;
      int tmp = i + 1;
      while (tmp > 1) {
        tmp >>= 1;
        level += 1;
      }
      int is_leaf = (level >= depth);
      if (is_leaf) {
        feature[idx] = -1;
        split[idx] = 0.0f;
        left[idx] = -1;
        right[idx] = -1;
        size[idx] = 1 + (int)(gbas_rng_uniform(rng, 0.0f, 1.0f) * 63.0f);
      } else {
        feature[idx] = (int)(gbas_rng_uniform(rng, 0.0f, 1.0f) * (float)feat_dim);
        if (feature[idx] >= feat_dim) feature[idx] = feat_dim - 1;
        split[idx] = gbas_rng_uniform(rng, -2.0f, 2.0f);
        int li = 2 * i + 1;
        int ri = 2 * i + 2;
        left[idx] = (li < nodes_per_tree) ? (base + li) : -1;
        right[idx] = (ri < nodes_per_tree) ? (base + ri) : -1;
        size[idx] = 64;
      }
    }
  }

  if_load_forest(tree_count, total_nodes, feat_dim, c_factor_local(64), roots, feature, split, left, right, size);
  free(roots);
  free(feature);
  free(split);
  free(left);
  free(right);
  free(size);
}

GBAS_EXPORT int gbas_bench(int loops, int mode, int window_size, int if_batch, double* out_us5) {
  if (loops <= 0 || window_size <= 0 || if_batch <= 0 || out_us5 == NULL) return 0;
  g_force_scalar = (mode == 1) ? 1 : 0;

  gbas_rng_t rng;
  rng.state = 123u;

  float raw[FE_RAW];
  float feats[FE_OUT];
  float devi[FE_DEV];
  float batch_x[FE_OUT * 32];
  float batch_out[32];
  if (if_batch > 32) if_batch = 32;

  for (int i = 0; i < FE_RAW; i++) raw[i] = 0.0f;
  for (int i = 0; i < FE_OUT; i++) feats[i] = 0.0f;
  for (int i = 0; i < FE_DEV; i++) devi[i] = 0.0f;

  uint64_t t0, t1;

  feat_init(window_size);
  for (int i = 0; i < window_size; i++) {
    for (int k = 0; k < FE_RAW; k++) raw[k] = gbas_rng_uniform(&rng, -1.0f, 1.0f);
    feat_push_compute(raw, feats, devi);
  }

  t0 = gbas_now_ns();
  for (int i = 0; i < loops; i++) {
    raw[0] = 46.0f + gbas_rng_uniform(&rng, -1.5f, 1.5f);
    raw[1] = 1.2f + fabsf(gbas_rng_uniform(&rng, -0.2f, 0.2f));
    raw[2] = 18.0f + gbas_rng_uniform(&rng, -1.0f, 1.0f);
    raw[3] = 32.0f + gbas_rng_uniform(&rng, -2.0f, 2.0f);
    raw[4] = 44.0f + gbas_rng_uniform(&rng, -2.0f, 2.0f);
    raw[5] = 24.0f + gbas_rng_uniform(&rng, -0.5f, 0.5f);
    raw[6] = 1.0f;
    raw[7] = 1.0f;
    feat_push_compute(raw, feats, devi);
  }
  t1 = gbas_now_ns();
  out_us5[0] = ((double)(t1 - t0) / 1000.0) / (double)loops;

  ae_init(20260629u);
  t0 = gbas_now_ns();
  for (int i = 0; i < loops; i++) {
    for (int k = 0; k < AE_IN; k++) feats[k] = gbas_rng_uniform(&rng, -2.0f, 2.0f);
    (void)gbas_ae_score(feats);
  }
  t1 = gbas_now_ns();
  out_us5[1] = ((double)(t1 - t0) / 1000.0) / (double)loops;

  ae_init(20260629u);
  t0 = gbas_now_ns();
  for (int i = 0; i < loops; i++) {
    for (int k = 0; k < AE_IN; k++) feats[k] = gbas_rng_uniform(&rng, -2.0f, 2.0f);
    (void)gbas_ae_train_step(feats, 0.010f);
  }
  t1 = gbas_now_ns();
  out_us5[2] = ((double)(t1 - t0) / 1000.0) / (double)loops;

  bench_prepare_forest(100, 8, FE_OUT, &rng);
  for (int b = 0; b < if_batch; b++) {
    for (int k = 0; k < FE_OUT; k++) batch_x[b * FE_OUT + k] = gbas_rng_uniform(&rng, -2.5f, 2.5f);
  }
  t0 = gbas_now_ns();
  for (int i = 0; i < loops; i++) {
    if_score_batch(batch_x, if_batch, FE_OUT, batch_out);
  }
  t1 = gbas_now_ns();
  out_us5[3] = ((double)(t1 - t0) / 1000.0) / ((double)loops * (double)if_batch);

  out_us5[4] = out_us5[0] + out_us5[1] + out_us5[3];
  return 1;
}

GBAS_EXPORT int gbas_feat_reset(int window_size) {
  return feat_init(window_size);
}

GBAS_EXPORT int gbas_feat_push_compute(const float* raw, float* out_features, float* out_devi) {
  return feat_push_compute(raw, out_features, out_devi);
}

GBAS_EXPORT void gbas_if_reset(void) {
  if_release();
}

GBAS_EXPORT int gbas_if_load_forest(
  int tree_count,
  int node_count,
  int feat_dim,
  float c_norm,
  const int* roots,
  const int* feature,
  const float* split,
  const int* left,
  const int* right,
  const int* size
) {
  return if_load_forest(tree_count, node_count, feat_dim, c_norm, roots, feature, split, left, right, size);
}

GBAS_EXPORT int gbas_if_score_batch(const float* batch_x, int batch_size, int feat_dim, float* out_scores) {
  return if_score_batch(batch_x, batch_size, feat_dim, out_scores);
}

GBAS_EXPORT void gbas_ae_reset(uint32_t seed) {
  ae_init(seed);
}

GBAS_EXPORT float gbas_ae_train_step(const float* x, float lr) {
  if (!g_inited) ae_init(20260629u);
  float z1[AE_H1], a1[AE_H1];
  float z2[AE_H2], a2[AE_H2];
  float z3[AE_B], a3[AE_B];
  float z4[AE_H2], a4[AE_H2];
  float z5[AE_H1], a5[AE_H1];
  float y[AE_IN];
  ae_forward(x, z1, a1, z2, a2, z3, a3, z4, a4, z5, a5, y);
  float mse = ae_mse(x, y);
  ae_update_mse_stats(mse);

  float dy[AE_IN];
  float scale = 2.0f / (float)AE_IN;
  for (int i = 0; i < AE_IN; i++) dy[i] = (y[i] - x[i]) * scale;

  float da5[AE_H1];
  for (int j = 0; j < AE_H1; j++) da5[j] = 0.0f;
  for (int i = 0; i < AE_IN; i++) {
    float dyi = dy[i];
    for (int j = 0; j < AE_H1; j++) da5[j] += g_ae.w6[i][j] * dyi;
  }

  float g5[AE_H1];
  relu_grad(z5, g5, AE_H1);
  float dz5[AE_H1];
  for (int i = 0; i < AE_H1; i++) dz5[i] = da5[i] * g5[i];

  float da4[AE_H2];
  for (int j = 0; j < AE_H2; j++) da4[j] = 0.0f;
  for (int i = 0; i < AE_H1; i++) {
    float d = dz5[i];
    for (int j = 0; j < AE_H2; j++) da4[j] += g_ae.w5[i][j] * d;
  }

  float g4[AE_H2];
  relu_grad(z4, g4, AE_H2);
  float dz4[AE_H2];
  for (int i = 0; i < AE_H2; i++) dz4[i] = da4[i] * g4[i];

  float da3[AE_B];
  for (int j = 0; j < AE_B; j++) da3[j] = 0.0f;
  for (int i = 0; i < AE_H2; i++) {
    float d = dz4[i];
    for (int j = 0; j < AE_B; j++) da3[j] += g_ae.w4[i][j] * d;
  }

  float g3[AE_B];
  relu_grad(z3, g3, AE_B);
  float dz3[AE_B];
  for (int i = 0; i < AE_B; i++) dz3[i] = da3[i] * g3[i];

  float da2[AE_H2];
  for (int j = 0; j < AE_H2; j++) da2[j] = 0.0f;
  for (int i = 0; i < AE_B; i++) {
    float d = dz3[i];
    for (int j = 0; j < AE_H2; j++) da2[j] += g_ae.w3[i][j] * d;
  }

  float g2[AE_H2];
  relu_grad(z2, g2, AE_H2);
  float dz2[AE_H2];
  for (int i = 0; i < AE_H2; i++) dz2[i] = da2[i] * g2[i];

  float da1[AE_H1];
  for (int j = 0; j < AE_H1; j++) da1[j] = 0.0f;
  for (int i = 0; i < AE_H2; i++) {
    float d = dz2[i];
    for (int j = 0; j < AE_H1; j++) da1[j] += g_ae.w2[i][j] * d;
  }

  float g1[AE_H1];
  relu_grad(z1, g1, AE_H1);
  float dz1[AE_H1];
  for (int i = 0; i < AE_H1; i++) dz1[i] = da1[i] * g1[i];

  for (int i = 0; i < AE_IN; i++) {
    float gi = dy[i];
    g_ae.b6[i] -= lr * gi;
    for (int j = 0; j < AE_H1; j++) g_ae.w6[i][j] -= lr * gi * a5[j];
  }
  for (int i = 0; i < AE_H1; i++) {
    float gi = dz5[i];
    g_ae.b5[i] -= lr * gi;
    for (int j = 0; j < AE_H2; j++) g_ae.w5[i][j] -= lr * gi * a4[j];
  }
  for (int i = 0; i < AE_H2; i++) {
    float gi = dz4[i];
    g_ae.b4[i] -= lr * gi;
    for (int j = 0; j < AE_B; j++) g_ae.w4[i][j] -= lr * gi * a3[j];
  }
  for (int i = 0; i < AE_B; i++) {
    float gi = dz3[i];
    g_ae.b3[i] -= lr * gi;
    for (int j = 0; j < AE_H2; j++) g_ae.w3[i][j] -= lr * gi * a2[j];
  }
  for (int i = 0; i < AE_H2; i++) {
    float gi = dz2[i];
    g_ae.b2[i] -= lr * gi;
    for (int j = 0; j < AE_H1; j++) g_ae.w2[i][j] -= lr * gi * a1[j];
  }
  for (int i = 0; i < AE_H1; i++) {
    float gi = dz1[i];
    g_ae.b1[i] -= lr * gi;
    for (int j = 0; j < AE_IN; j++) g_ae.w1[i][j] -= lr * gi * x[j];
  }
  return mse;
}

GBAS_EXPORT float gbas_ae_score(const float* x) {
  if (!g_inited) ae_init(20260629u);
  float z1[AE_H1], a1[AE_H1];
  float z2[AE_H2], a2[AE_H2];
  float z3[AE_B], a3[AE_B];
  float z4[AE_H2], a4[AE_H2];
  float z5[AE_H1], a5[AE_H1];
  float y[AE_IN];
  ae_forward(x, z1, a1, z2, a2, z3, a3, z4, a4, z5, a5, y);
  float mse = ae_mse(x, y);
  if (g_ae.mse_n < 5) return 0.0f;
  float var = g_ae.mse_m2 / (float)(g_ae.mse_n - 1);
  if (var < 1e-9f) var = 1e-9f;
  float sigma = sqrtf(var);
  float z = (mse - g_ae.mse_mu) / sigma;
  float s = sigmoidf((z - 1.0f) * 1.3f);
  return clampf(s, 0.0f, 1.0f);
}
