// FP32 only. No subgroups, atomics, images, half precision or vendor extensions.
#define B 8
__kernel void gemm(__global const float *a, __global const float *b,
                   __global const float *bias, __global float *y,
                   int m, int n, int k, int add_bias, int relu) {
    int col = get_global_id(0), row = get_global_id(1);
    int x = get_local_id(0), z = get_local_id(1);
    __local float left[B][B], right[B][B];
    float sum = 0;
    for (int t = 0; t < k; t += B) {
        left[z][x] = row<m && t+x<k ? a[row*k+t+x] : 0;
        right[z][x] = col<n && t+z<k ? b[(t+z)*n+col] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < B; ++j) sum += left[z][j]*right[j][x];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row<m && col<n) {
        if (add_bias) sum += bias[col];
        y[row*n+col] = relu ? fmax(0.0f, sum) : sum;
    }
}

__kernel void pointwise(__global const float *a, __global const float *b,
                        __global float *y, int op, int width) {
    int i = get_global_id(0);
    y[i] = op == 0 ? a[i]+b[i%width] :
           op == 1 ? a[i]*b[i%width] : fmax(0.0f, a[i]);
}

#define W 64
__kernel void normalize(__global const float *a, __global float *y,
                        int width, float epsilon) {
    int lane = get_local_id(0), base = get_group_id(0)*width;
    __local float s[W];
    float peak = -INFINITY, sum = 0;
    if (epsilon == 0) {
        for (int j=lane; j<width; j+=W) peak = fmax(peak, a[base+j]);
        s[lane] = peak;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int d=W/2; d; d/=2) {
            if (lane<d) s[lane] = fmax(s[lane], s[lane+d]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        peak = s[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int j=lane; j<width; j+=W) {
        float v = a[base+j];
        sum += epsilon == 0 ? exp(v-peak) : v*v;
    }
    s[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d=W/2; d; d/=2) {
        if (lane<d) s[lane] += s[lane+d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int j=lane; j<width; j+=W) {
        float v = a[base+j];
        y[base+j] = epsilon == 0 ? exp(v-peak)/s[0] : v*rsqrt(s[0]/width+epsilon);
    }
}

// One work group per query and 64 output channels. Keep only 64 logits live.
__kernel void attend(__global const float *q, __global const float *k,
                     __global const float *v, __global float *out,
                     int keys, int depth, int channels) {
    int i = get_group_id(0), lane = get_local_id(0);
    int col = get_group_id(1)*W+lane;
    __local float scores[W], peak, denom, rescale;
    if (!lane) { peak = -INFINITY; denom = 0; }
    float acc = 0;
    for (int start=0; start<keys; start+=W) {
        int count = min(W, keys-start);
        float dotval = 0;
        if (lane<count)
            for (int j=0; j<depth; ++j)
                dotval += q[i*depth+j]*k[(start+lane)*depth+j];
        scores[lane] = dotval*rsqrt((float)depth);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!lane) {
            float prev = peak;
            for (int j=0; j<count; ++j) peak = fmax(peak, scores[j]);
            rescale = exp(prev-peak);
            denom *= rescale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        scores[lane] = exp(scores[lane]-peak);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!lane)
            for (int j=0; j<count; ++j) denom += scores[j];
        acc *= rescale;
        if (col<channels)
            for (int j=0; j<count; ++j) acc += scores[j]*v[(start+j)*channels+col];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (col<channels) out[i*channels+col] = acc/denom;
}

// Weight-only signed int8. Adjacent lanes read adjacent output columns.
__kernel void packed_linear(__global const float *x, __global const char *w,
                            __global const float *scale, __global float *out,
                            int depth, int width) {
    int col = get_global_id(0), row = get_global_id(1);
    float sum = 0;
    for (int j=0; j<depth; ++j)
        sum += x[row*depth+j]*(float)w[j*width+col];
    out[row*width+col] = sum*scale[col];
}
