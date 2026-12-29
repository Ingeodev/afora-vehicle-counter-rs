// YUV 4:2:0 (NV12 de NVDEC o I420 del decodificador por software) -> tensor NCHW f32
// normalizado, un frame por lanzamiento. Luma de `sh` filas con `pitch`; detrás, la croma:
// NV12 intercalada con `pitch`, o I420 en U y V separados con `pitch / 2`.
//
// Repite el camino CPU: cada muestra pasa a RGB u8 (BT.601, croma del píxel más cercano,
// como swscale sin escalar) y se escala como fast_image_resize, en dos pasadas separables
// (vertical y horizontal) con redondeo a u8 entre ellas. `filter`: 0 = triángulo con soporte
// escalado al reducir (ResizeFilter::Bilinear), 1 = cúbico de OpenCV a = -0.75 sin escalar
// (ResizeFilter::Cubic), 2 = triángulo sin escalar (ResizeFilter::Linear). El relleno del
// letterbox es gris 114, igual que en CPU.

__device__ __forceinline__ float kernel_weight(int filter, float x) {
    x = fabsf(x);
    if (filter == 1) {
        const float A = -0.75f;
        if (x < 1.0f) return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
        if (x < 2.0f) return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
        return 0.0f;
    }
    return x < 1.0f ? 1.0f - x : 0.0f;
}

__device__ __forceinline__ float u8(float v) {
    return fminf(fmaxf(rintf(v), 0.0f), 255.0f);
}

// Ventana de muestras de la salida `o` en un eje de `n` muestras: [lo, hi), con su escala.
__device__ __forceinline__ void window(int filter, float scale, int o, int n, float* center, float* ss, int* lo, int* hi) {
    *ss = (filter == 0) ? fmaxf(scale, 1.0f) : 1.0f;
    float support = ((filter == 1) ? 2.0f : 1.0f) * *ss;
    *center = (o + 0.5f) * scale;
    *lo = max(0, (int)floorf(*center - support));
    *hi = min(n, (int)ceilf(*center + support));
}

extern "C" __global__ void nv12_a_tensor(
    const unsigned char* __restrict__ src, int pitch, int sw, int sh, int full_range, int planar,
    float* __restrict__ dst, int side, int new_w, int new_h, int pad_x, int pad_y, int filter,
    float m0, float m1, float m2, float s0, float s1, float s2)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= side || y >= side) return;

    float r = 114.0f, g = 114.0f, b = 114.0f;
    int lx = x - pad_x, ly = y - pad_y;
    if (lx >= 0 && ly >= 0 && lx < new_w && ly < new_h) {
        const unsigned char* chroma = src + (size_t)pitch * sh;
        int cpitch = pitch / 2;
        size_t v_offset = (size_t)cpitch * ((sh + 1) / 2);

        float cx, ssx, cy, ssy;
        int x0, x1, y0, y1;
        window(filter, (float)sw / new_w, lx, sw, &cx, &ssx, &x0, &x1);
        window(filter, (float)sh / new_h, ly, sh, &cy, &ssy, &y0, &y1);
        float wx_sum = 0.0f, wy_sum = 0.0f;
        for (int i = x0; i < x1; ++i) wx_sum += kernel_weight(filter, (i - cx + 0.5f) / ssx);
        for (int j = y0; j < y1; ++j) wy_sum += kernel_weight(filter, (j - cy + 0.5f) / ssy);

        // Como fast_image_resize con u8: primero la pasada vertical, después la horizontal.
        float ar = 0.0f, ag = 0.0f, ab = 0.0f;
        for (int i = x0; i < x1; ++i) {
            float wx = kernel_weight(filter, (i - cx + 0.5f) / ssx) / wx_sum;
            if (wx == 0.0f) continue;
            float vr = 0.0f, vg = 0.0f, vb = 0.0f;
            for (int j = y0; j < y1; ++j) {
                float wy = kernel_weight(filter, (j - cy + 0.5f) / ssy) / wy_sum;
                if (wy == 0.0f) continue;
                float yy = src[(size_t)j * pitch + i], uu, vv;
                if (planar) {
                    size_t c = (size_t)(j >> 1) * cpitch + (i >> 1);
                    uu = chroma[c];
                    vv = chroma[v_offset + c];
                } else {
                    const unsigned char* c = chroma + (size_t)(j >> 1) * pitch + (i & ~1);
                    uu = c[0];
                    vv = c[1];
                }
                uu -= 128.0f;
                vv -= 128.0f;
                if (!full_range) {
                    // Rango de video (16-235, 16-240) llevado a rango completo.
                    yy = 1.164383f * (yy - 16.0f);
                    uu *= 1.138393f;
                    vv *= 1.138393f;
                }
                vr += wy * u8(yy + 1.402f * vv);
                vg += wy * u8(yy - 0.344136f * uu - 0.714136f * vv);
                vb += wy * u8(yy + 1.772f * uu);
            }
            ar += wx * u8(vr);
            ag += wx * u8(vg);
            ab += wx * u8(vb);
        }
        r = u8(ar);
        g = u8(ag);
        b = u8(ab);
    }
    size_t plane = (size_t)side * side, o = (size_t)y * side + x;
    dst[o] = (r / 255.0f - m0) / s0;
    dst[plane + o] = (g / 255.0f - m1) / s1;
    dst[2 * plane + o] = (b / 255.0f - m2) / s2;
}
