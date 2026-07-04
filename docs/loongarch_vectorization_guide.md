# 龙芯架构下 GBAS 算法向量化加速实现过程指南

本文档基于 GBAS（智能故障预警）演示软件的现有代码实现，详细描述了如何针对龙芯（LoongArch）架构，利用 LSX (Loongson SIMD Extension) 指令集进行算法下沉与向量化加速的完整实现过程。

## 1. 优化背景与路径选择

GBAS 的核心算法包含两个部分：
- **自编码器 (AE)**：涉及大量的矩阵乘加运算和 ReLU 激活。
- **隔离森林 (IF)**：涉及二叉树遍历与分支判定。
- **特征工程 (Feature Engineering)**：包含滑动窗口的均值、方差计算及 Z-score 归一化。

**初始状态**：所有逻辑在 Python (`gbas_demo.py`) 中实现，存在明显的性能瓶颈。
**优化路径**：
1. **下沉到 C 语言**：使用 C 语言编写原生加速库 (`gbas_accel.c`)，通过 `ctypes` 与 Python 交互，消除 Python 解释器开销。
2. **编译器优化**：通过开启 `-march=loongarch64 -mlsx` 等编译选项，启用龙芯特定优化。
3. **显式 SIMD 向量化**：对规则密集型计算（AE、特征工程）引入 LSX 内建函数（Intrinsic）进行数据并行计算。
4. **分支与访存优化**：对非规则计算（IF 树遍历）采用标量分块与预计算等策略。

---

## 2. 编译选项级优化

在编译 C 扩展库时，显式指定龙芯架构并开启 SIMD 和快速数学计算支持：

```bash
gcc -O3 -fPIC -shared -march=loongarch64 -mlsx -ffast-math -fno-math-errno gbas_accel.c -o libgbas_accel.so
```
- `-march=loongarch64 -mlsx`：使能 128 位向量扩展指令集。
- `-ffast-math -fno-math-errno`：放宽 IEEE 754 浮点严格限制，加速底层数学运算（如 `exp2f`、`logf`）。

---

## 3. LSX 向量化原语封装

为了保证代码在不支持 LSX 的平台也能编译运行，`gbas_accel.c` 抽象了一套基础的向量化算子包装层。

```124:172:d:\trae_prjects\longarg\gbas_accel.c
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
```

这些封装函数利用了 `<lsxintrin.h>` 中的指令（如 `__lsx_vldi`, `__lsx_vld`, `__lsx_vfadd_s`），每次可处理 4 个 32 位浮点数 (float32)。

---

## 4. 核心算子的 SIMD 向量化实现

### 4.1 自编码器 (AE) 点积优化
AE 的前向与反向传播涉及大量的矩阵-向量乘法。在计算神经元输出时，将标量的 `w[i] * x[i]` 替换为 FMA（融合乘加）指令。

```219:237:d:\trae_prjects\longarg\gbas_accel.c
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
```
通过 `__lsx_vfmadd_s` 一次性完成 4 个元素的乘加操作，最后将 SIMD 寄存器内的 4 个值求和并处理余数，极大提高了算术吞吐量。

### 4.2 ReLU 激活函数的批量化
ReLU 本质是 `max(0, x)`。在 SIMD 下可以避免分支预测开销，直接使用 `__lsx_vfmax_s` 与零向量求最大值。

```533:552:d:\trae_prjects\longarg\gbas_accel.c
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
```

### 4.3 特征工程的批量 Z-Score 计算
对于传感器收集的多维特征，在减去均值并除以标准差时，通过 `__lsx_vfsub_s` 和 `__lsx_vfdiv_s` 实现向量化。

```313:327:d:\trae_prjects\longarg\gbas_accel.c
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
```

---

## 5. 非规则计算（隔离森林 IF）的特殊优化策略

隔离森林由于依赖树结构遍历，存在强烈的控制流发散（Control-flow divergence），不适合强行使用 SIMD 指令。项目中的实际测试表明：在小 Batch（如 N=16）下，强行使用 LSX gather 比较或分桶重组会导致性能大幅倒退。因此采用了以下替代优化策略：

### 5.1 预计算与标量下沉
- 将树模型从 Python 转换为平铺数组传递给 C 层，消除 FFI 开销。
- 在构建/加载树时，预计算叶子节点的惩罚代价（`leaf_extra`），避免推理时调用耗时的 `logf` 函数。

### 5.2 标量四路并行展开 (Scalar Block-4)
在不使用 SIMD 向量指令的前提下，通过标量代码手动解开 4 个样本的并行处理，利用 CPU 的乱序执行和多发射能力。

```447:494:d:\trae_prjects\longarg\gbas_accel.c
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
```
通过这种逻辑组织，既规避了 SIMD 在分支散发上的性能惩罚，又将 IF 耗时有效压低（测试从 ~13us 降至 ~6.9us）。

---

## 6. 基准测试与验证闭环

为验证龙芯向量化加速的实际收益，代码在 Python 层 (`gbas_demo.py`) 内置了详尽的基准测试 (`run_benchmark`)。
- **验证模式**：
  1. 纯 Python 模式
  2. 原生标量模式 (`mode = 1`)
  3. 原生向量化模式 (`mode = 0`)
- **收益总结**：
  - 从 Python 迁移至 C 原生实现带来了约 **8.5~9倍** 的整体提升。
  - 对于规则计算（AE 评分与训练），LSX 向量化版本比原生标量版本快约 **2倍**。
  - 对于 IF 推理，小批量数据下采用 4 路标量并行展开取得了最佳性能平衡。

## 7. 总结

在龙芯架构下，并非所有代码都适合强行套用 SIMD 向量化。本方案展示了一个务实的优化路径：
1. **规则计算**：大胆使用 LSX Intrinsics（如 `__lsx_vfmadd_s`、`__lsx_vfmax_s`）实现细粒度数据并行。
2. **分支密集计算**：谨慎对待，通过预计算、消除数学库调用和标量多路展开，最大化指令流水线效率。
3. **架构协同**：结合编译器优化（`-O3 -mlsx -ffast-math`）和算法的内存连续性设计，获得全局最优性能。
