// YUV 4:2:0 (NV12 de NVDEC o I420 del decodificador por software) -> tensor NCHW f32
// normalizado, un frame por lanzamiento. Luma de `sh` filas con `pitch`; detrás, la croma:
// NV12 intercalada con `pitch`, o I420 en U y V separados con `pitch / 2`.
// Cada píxel de salida promedia el área de la fuente que cubre (como la convolución bilineal
// del preprocesador CPU al reducir), con la croma del píxel más cercano, y convierte con
// BT.601 como swscale. El relleno del letterbox es gris 114, igual que en CPU.
extern "C" __global__ void nv12_a_tensor(
    const unsigned char* __restrict__ src, int pitch, int sw, int sh, int full_range, int planar,
    float* __restrict__ dst, int side, int new_w, int new_h, int pad_x, int pad_y,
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
        float fx = (float)sw / new_w, fy = (float)sh / new_h;
        int nx = max(1, (int)ceilf(fx)), ny = max(1, (int)ceilf(fy));
        float yy = 0.0f, uu = 0.0f, vv = 0.0f;
        for (int j = 0; j < ny; ++j) {
            int sy = min(sh - 1, (int)((ly + (j + 0.5f) / ny) * fy));
            for (int i = 0; i < nx; ++i) {
                int sx = min(sw - 1, (int)((lx + (i + 0.5f) / nx) * fx));
                yy += src[(size_t)sy * pitch + sx];
                if (planar) {
                    size_t c = (size_t)(sy >> 1) * cpitch + (sx >> 1);
                    uu += chroma[c];
                    vv += chroma[v_offset + c];
                } else {
                    const unsigned char* c = chroma + (size_t)(sy >> 1) * pitch + (sx & ~1);
                    uu += c[0];
                    vv += c[1];
                }
            }
        }
        float n = (float)(nx * ny);
        yy /= n;
        uu = uu / n - 128.0f;
        vv = vv / n - 128.0f;
        if (!full_range) {
            // Rango de video (16-235, 16-240) llevado a rango completo.
            yy = 1.164383f * (yy - 16.0f);
            uu *= 1.138393f;
            vv *= 1.138393f;
        }
        r = fminf(fmaxf(yy + 1.402f * vv, 0.0f), 255.0f);
        g = fminf(fmaxf(yy - 0.344136f * uu - 0.714136f * vv, 0.0f), 255.0f);
        b = fminf(fmaxf(yy + 1.772f * uu, 0.0f), 255.0f);
    }
    size_t plane = (size_t)side * side, o = (size_t)y * side + x;
    dst[o] = (r / 255.0f - m0) / s0;
    dst[plane + o] = (g / 255.0f - m1) / s1;
    dst[2 * plane + o] = (b / 255.0f - m2) / s2;
}
