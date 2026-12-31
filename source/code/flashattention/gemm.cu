// Educational row-major FP32 GEMM. nvcc -O3 -std=c++17 -arch=sm_80 gemm.cu -o gemm
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#define CK(call) do { cudaError_t err=(call); if(err!=cudaSuccess){ \
  std::fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(err)); std::exit(1); } } while(0)

template<bool Coalesced>
__global__ void scalar(const float* a,const float* b,float* c,int n){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    int r=Coalesced?y:x, col=Coalesced?x:y;
    if(r>=n || col>=n) return;
    float s=0;
    for(int k=0;k<n;k++) s+=a[r*n+k]*b[k*n+col];
    c[r*n+col]=s;
}

template<bool Wide,int H,int W>
__device__ void loadTile(float (&tile)[H][W],const float* src,int n,int r,int c,int id){
    constexpr int L=Wide?4:1;
    for(int p=id*L;p<H*W;p+=256*L){
        int i=p/W,j=p%W;
        if(Wide && n%4==0 && r+i<n && c+j+3<n){
            float4 v=*reinterpret_cast<const float4*>(src+(r+i)*n+c+j);
            tile[i][j]=v.x; tile[i][j+1]=v.y;
            tile[i][j+2]=v.z; tile[i][j+3]=v.w;
        }else{
            #pragma unroll
            for(int q=0;q<L;q++)
                tile[i][j+q]=(r+i<n && c+j+q<n)?src[(r+i)*n+c+j+q]:0.0f;
        }
    }
}

template<int R,int C,bool Wide>
__global__ void tiled(const float* a,const float* b,float* c,int n){
    constexpr int T=16;
    __shared__ float A[T*R][T], B[T][T*C];
    const int x=threadIdx.x,y=threadIdx.y,id=y*T+x;
    int row=blockIdx.y*T*R,col=blockIdx.x*T*C;
    float acc[R][C]={};
    for(int base=0;base<n;base+=T){
        loadTile<Wide>(A,a,n,row,base,id);
        loadTile<Wide>(B,b,n,base,col,id);
        __syncthreads();
        #pragma unroll
        for(int k=0;k<T;k++){
            float aa[R],bb[C];
            #pragma unroll
            for(int i=0;i<R;i++) aa[i]=A[y+i*T][k];
            #pragma unroll
            for(int j=0;j<C;j++) bb[j]=B[k][x+j*T];
            #pragma unroll
            for(int i=0;i<R;i++){
                #pragma unroll
                for(int j=0;j<C;j++) acc[i][j]+=aa[i]*bb[j];
            }
        }
        __syncthreads();
    }
    for(int i=0;i<R;i++)
        for(int j=0;j<C;j++){
            int r=row+y+i*T,s=col+x+j*T;
            if(r<n && s<n) c[r*n+s]=acc[i][j];
        }
}

int main(int argc,char** argv){
    int n=argc>1?std::atoi(argv[1]):259;
    if(n<1 || n>8192) return 2;
    size_t size=size_t(n)*n,bytes=size*sizeof(float);
    std::vector<float> a(size),b(size),c(size);
    for(size_t i=0;i<size;i++){
        a[i]=float(int((i*17+i/7)%31)-15)/16;
        b[i]=float(int((i*13+i/5)%29)-14)/16;
    }
    float *A,*B,*C;
    CK(cudaMalloc(&A,bytes)); CK(cudaMalloc(&B,bytes)); CK(cudaMalloc(&C,bytes));
    CK(cudaMemcpy(A,a.data(),bytes,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(B,b.data(),bytes,cudaMemcpyHostToDevice));
    cudaEvent_t start,stop;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
    auto divup=[&](int d){return (n+d-1)/d;};
    dim3 bs(32,8),gs(divup(32),divup(8)),bt(16,16);
    dim3 g1(divup(16),divup(16)),g2(divup(16),divup(32)),g3(divup(32),divup(32));
    for(int v=1;v<=6;v++){
        auto launch=[&](){
            switch(v){
                case 1:scalar<false><<<gs,bs>>>(A,B,C,n);break;
                case 2:scalar<true><<<gs,bs>>>(A,B,C,n);break;
                case 3:tiled<1,1,false><<<g1,bt>>>(A,B,C,n);break;
                case 4:tiled<2,1,false><<<g2,bt>>>(A,B,C,n);break;
                case 5:tiled<2,2,false><<<g3,bt>>>(A,B,C,n);break;
                case 6:tiled<2,2,true><<<g3,bt>>>(A,B,C,n);break;
            }
            CK(cudaGetLastError());
        };
        CK(cudaMemset(C,0xff,bytes));
        launch(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(c.data(),C,bytes,cudaMemcpyDeviceToHost));
        size_t checks=n<=512?size:4096;
        for(size_t t=0;t<checks;t++){
            size_t p=checks==size?t:(t==0?size-1:(t*104729)%size);
            size_t r=p/n,j=p%n;
            double ref=0;
            for(int k=0;k<n;k++) ref+=double(a[r*n+k])*b[k*n+j];
            if(!std::isfinite(c[p]) || std::abs(c[p]-ref)>1e-4){
                std::fprintf(stderr,"v%d mismatch at %zu: %.9g vs %.9g\n",v,p,c[p],ref);
                return 3;
            }
        }
        float ms[5];
        for(int i=0;i<5;i++){
            CK(cudaEventRecord(start)); launch(); CK(cudaEventRecord(stop));
            CK(cudaEventSynchronize(stop)); CK(cudaEventElapsedTime(&ms[i],start,stop));
        }
        std::sort(ms,ms+5);
        std::printf("v%d  n=%d  checked=%zu  median=%.5f ms  %.2f GFLOP/s\n",
                    v,n,checks,ms[2],2.0*n*n*n/(ms[2]*1e6));
    }
    CK(cudaEventDestroy(start)); CK(cudaEventDestroy(stop));
    CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
}
