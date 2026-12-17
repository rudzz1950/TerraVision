// Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Proprietary


extern "C" __global__ void draw(int w,int h,int back,int *offset,int *ids,
 const float *p,float *image,const float *grad,float *dp){
 int x=blockIdx.x*8+threadIdx.x, y=blockIdx.y*8+threadIdx.y;
 if(x>=w||y>=h)return;
 int tile=blockIdx.y*gridDim.x+blockIdx.x, k=(y*w+x)*3;
 float T=1, c[3]={0,0,0};
 for(int j=offset[tile];j<offset[tile+1]&&T>.001f;j++){
    int id=ids[j]*9;
    const float *s=p+id;
    float u=x-s[0],v=y-s[1],f=s[2]*u+s[3]*v,g=s[3]*u+s[4]*v;
    float e=-.5f*(u*f+v*g);
    if(e<-5.f)continue;
    float a=s[5]*__expf(e);
    if(a<.002f)continue;
    float da=0;
    float one_m_a=fmaxf(1.f-a,1e-4f);
    for(int left=0;left<3;left++){
        c[left]+=T*a*s[6+left];
        if(back){
            float d=grad[k+left];
            atomicAdd(dp+id+6+left,d*T*a);
            da+=d*(T*s[6+left]-(image[k+left]-c[left])/one_m_a);
        }
    }
    if(back){
        float d=da*a;
        atomicAdd(dp+id,d*f);
        atomicAdd(dp+id+1,d*g);
        atomicAdd(dp+id+2,-.5f*d*u*u);
        atomicAdd(dp+id+3,-d*u*v);
        atomicAdd(dp+id+4,-.5f*d*v*v);
        atomicAdd(dp+id+5,d/fmaxf(s[5],1e-6f));
    }
    T*=1-a;
 }
 if(!back)for(int left=0;left<3;left++)image[k+left]=c[left];
}

// Joint RGB + expected depth + accumulated opacity front-to-back rasterizer.
// Stride 10 per Gaussian: [x, y, conic_xx, conic_xy, conic_yy, alpha, r, g, b, z].
extern "C" __global__ void draw_rgbd(
    int w, int h, int back, int *offset, int *ids,
    const float *p, float *image, float *depth_out, float *alpha_out,
    const float *grad_img, const float *grad_depth, float *dp) {
    int x = blockIdx.x * 8 + threadIdx.x;
    int y = blockIdx.y * 8 + threadIdx.y;
    if (x >= w || y >= h) return;
    int tile = blockIdx.y * gridDim.x + blockIdx.x;
    int pix = y * w + x;
    int k = pix * 3;
    float T = 1.f;
    float c[3] = {0.f, 0.f, 0.f};
    float d_acc = 0.f;
    float gd = back ? grad_depth[pix] : 0.f;
    float final_d = back ? depth_out[pix] : 0.f;
    for (int j = offset[tile]; j < offset[tile + 1] && T > .001f; j++) {
        int id = ids[j] * 10;
        const float *s = p + id;
        float u = x - s[0], v = y - s[1];
        float f = s[2] * u + s[3] * v;
        float g = s[3] * u + s[4] * v;
        float e = -.5f * (u * f + v * g);
        if (e < -5.f) continue;
        float a = s[5] * __expf(e);
        if (a < .002f) continue;
        float one_m_a = fmaxf(1.f - a, 1e-4f);
        float da = 0.f;
        for (int ch = 0; ch < 3; ch++) {
            c[ch] += T * a * s[6 + ch];
            if (back) {
                float d = grad_img[k + ch];
                atomicAdd(dp + id + 6 + ch, d * T * a);
                da += d * (T * s[6 + ch] - (image[k + ch] - c[ch]) / one_m_a);
            }
        }
        d_acc += T * a * s[9];
        if (back && gd != 0.f) {
            atomicAdd(dp + id + 9, gd * T * a);
            da += gd * (T * s[9] - (final_d - d_acc) / one_m_a);
        }
        if (back) {
            float d = da * a;
            atomicAdd(dp + id, d * f);
            atomicAdd(dp + id + 1, d * g);
            atomicAdd(dp + id + 2, -.5f * d * u * u);
            atomicAdd(dp + id + 3, -d * u * v);
            atomicAdd(dp + id + 4, -.5f * d * v * v);
            atomicAdd(dp + id + 5, d / fmaxf(s[5], 1e-6f));
        }
        T *= 1.f - a;
    }
    if (!back) {
        for (int ch = 0; ch < 3; ch++) image[k + ch] = c[ch];
        depth_out[pix] = d_acc;
        alpha_out[pix] = 1.f - T;
    }
}

// Compute the screen tile bounds and number of tile references per Gaussian.
extern "C" __global__ void bounds(int n, int nx, int ny, int stride, const float *p,
                                  const float *radius, int *out, long long *counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = p[stride * i], y = p[stride * i + 1], r = radius[i];
    int left = min(nx, max(0, __float2int_rd((x - r) / 8)));
    int right = min(nx, max(0, __float2int_rd((x + r) / 8) + 1));
    int top = min(ny, max(0, __float2int_rd((y - r) / 8)));
    int bottom = min(ny, max(0, __float2int_rd((y + r) / 8) + 1));
    out[i] = left;
    out[n + i] = top;
    out[2 * n + i] = right - left;
    counts[i] = (long long)(right - left) * (bottom - top);
}
