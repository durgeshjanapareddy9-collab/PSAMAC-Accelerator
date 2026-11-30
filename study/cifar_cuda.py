"""Optional CUDA execution for the same integer lookup-table inference."""

import cupy as cp
import numpy as np


CONVOLVE = cp.RawKernel(r'''
extern "C" __global__ void lookup(const unsigned char* x, const int* table,
                                 const int* base, int* result,
                                 int batch, int inputs, int height, int width,
                                 int outputs, int out_h, int out_w,
                                 int kernel, int stride, int pad) {
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= batch * out_h * out_w * outputs) return;
    const int o = index % outputs;
    const int col = (index / outputs % out_w) * stride - pad;
    const int row = (index / (outputs * out_w) % out_h) * stride - pad;
    const int n = index / (outputs * out_w * out_h);
    const int kernel_area = kernel * kernel;
    int value = base[o];
    for (int c = 0; c < inputs; ++c) {
        for (int ky = 0; ky < kernel; ++ky) {
            const int y = row + ky;
            if (y < 0 || y >= height) continue;
            for (int kx = 0; kx < kernel; ++kx) {
                const int pos = col + kx;
                if (pos < 0 || pos >= width) continue;
                const unsigned char a = x[((n * inputs + c) * height + y) * width + pos];
                if (!a) continue;
                const int k = c * kernel_area + ky * kernel + kx;
                value += table[(k * 256 + a) * outputs + o];
            }
        }
    }
    result[index] = value;
}
''', "lookup")


class Inference:
    def __init__(self, quantized, table, lut_kernel):
        self.q = quantized
        self.layers = {}
        for name, layer in quantized.items():
            if isinstance(layer, dict) and "wq" in layer:
                values, base = lut_kernel(layer["wq"], table)
                self.layers[name] = (cp.asarray(values), cp.asarray(base), cp.asarray(layer["bq"]))

    def conv(self, x, name):
        layer = self.q[name]
        values, base, bias = self.layers[name]
        x = cp.ascontiguousarray(x, dtype=cp.uint8)
        n, channels, height, width = x.shape
        k, stride, pad, outputs = (layer[key] for key in ("k", "stride", "pad", "out"))
        out_h = (height + 2 * pad - k) // stride + 1
        out_w = (width + 2 * pad - k) // stride + 1
        result = cp.empty((n, out_h, out_w, outputs), dtype=cp.int32)
        dims = tuple(np.int32(d) for d in (n, channels, height, width, outputs,
                                           out_h, out_w, k, stride, pad))
        CONVOLVE(((result.size + 127) // 128,), (128,), (x, values, base, result, *dims))
        return (result + bias).transpose(0, 3, 1, 2)

    def predict(self, images):
        def requant(acc, mult):
            return cp.clip(cp.rint(acc * mult), 0, 255).astype(cp.uint8)

        q = self.q
        s = q["s"]
        stem = q["stem"]
        x = requant(self.conv(cp.asarray(images), "stem"), stem["s_in"] * stem["s_w"] / s["stem"])
        for k in range(3):
            c1_name, c2_name, sc_name = f"b{k}.c1", f"b{k}.c2", f"b{k}.sc"
            c1, c2 = q[c1_name], q[c2_name]
            h = requant(self.conv(x, c1_name), c1["s_in"] * c1["s_w"] / s[f"b{k}.h"])
            scale = c2["s_in"] * c2["s_w"]
            acc = self.conv(h, c2_name)
            if sc_name in q:
                sc = q[sc_name]
                residual = self.conv(x, sc_name) * (sc["s_in"] * sc["s_w"] / scale)
            else:
                residual = x * (q[f"b{k}.s_x"] / scale)
            x = requant(acc + cp.rint(residual).astype(cp.int64), scale / s[f"b{k}.out"])
        pooled = cp.rint(x.mean(axis=(2, 3), dtype=cp.float64)).astype(cp.uint8)
        return cp.asnumpy(self.conv(pooled[:, :, None, None], "fc")[:, :, 0, 0].argmax(axis=1))
