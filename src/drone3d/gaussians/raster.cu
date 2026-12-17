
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
    for(int left=0;left<3;left++){
        c[left]+=T*a*s[6+left];
        if(back){
            float d=grad[k+left];
            atomicAdd(dp+id+6+left,d*T*a);
            da+=d*(T*s[6+left]-(image[k+left]-c[left])/(1-a));
        }
    }
    if(back){
        float d=da*a;
        atomicAdd(dp+id,d*f);
        atomicAdd(dp+id+1,d*g);
        atomicAdd(dp+id+2,-.5f*d*u*u);
        atomicAdd(dp+id+3,-d*u*v);
        atomicAdd(dp+id+4,-.5f*d*v*v);
        atomicAdd(dp+id+5,d/s[5]);
    }
    T*=1-a;
 }
 if(!back)for(int left=0;left<3;left++)image[k+left]=c[left];
}

// Compute the screen tile bounds and number of tile references per Gaussian.
extern "C" __global__ void bounds(int n, int nx, int ny, const float *p,
                                  const float *radius, int *out, long long *counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = p[9*i], y = p[9*i+1], r = radius[i];
    int left = min(nx, max(0, __float2int_rd((x-r)/8)));
    int right = min(nx, max(0, __float2int_rd((x+r)/8)+1));
    int top = min(ny, max(0, __float2int_rd((y-r)/8)));
    int bottom = min(ny, max(0, __float2int_rd((y+r)/8)+1));
    out[i] = left;
    out[n+i] = top;
    out[2*n+i] = right-left;
    counts[i] = (long long)(right-left)*(bottom-top);
}
