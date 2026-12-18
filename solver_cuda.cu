#define _POSIX_C_SOURCE 200809L
#include <cuda_runtime.h>
#include "grid.h"
#include "profile.h"
#define GEOMETRY __device__
#include "geometry.h"

enum { BLOCK=256, WARPS=BLOCK/32, REDUCE_BLOCKS=16 };

typedef struct {
    int nx, ny, stride, i0, j0, m, n;
    double hx, hy, eps, cx, cy;
    double *w, *b, *diag, *inverse, *r, *p, *ap;
} DeviceGrid;

typedef struct {
    int sizes[4], offsets[4], peers[4], count;
    double *device, *send, *recv;
} Halo;

void check(cudaError_t result, const char *operation)
{
    if (result != cudaSuccess) {
        fprintf(stderr,"%s: %s\n",operation,cudaGetErrorString(result));
        MPI_Abort(MPI_COMM_WORLD,1);
    }
}

#define CUDA(operation) check((operation),#operation)

__device__ double shuffle_down(double x, int offset)
{
    return __hiloint2double(__shfl_down(__double2hiint(x),offset),
                            __shfl_down(__double2loint(x),offset));
}

__device__ void reduce_warp(double4 x, double4 *partials)
{
    for (int offset=16; offset>0; offset/=2) {
        x.x+=shuffle_down(x.x,offset);
        x.y+=shuffle_down(x.y,offset);
        x.z+=shuffle_down(x.z,offset);
        x.w+=shuffle_down(x.w,offset);
    }
    if (threadIdx.x%32==0)
        partials[blockIdx.x*(blockDim.x/32)+threadIdx.x/32]=x;
}

__global__ void reduce_partials(const double4 *in, int count, double4 *out)
{
    double4 sum={0,0,0,0};
    for (int k=blockIdx.x*blockDim.x+threadIdx.x; k<count; k+=blockDim.x*gridDim.x) {
        double4 x=in[k];
        sum.x+=x.x; sum.y+=x.y; sum.z+=x.z; sum.w+=x.w;
    }
    reduce_warp(sum,out);
}

__device__ bool interior(DeviceGrid g, int i, int j)
{
    return i>0 && i<=g.nx && j>0 && j<=g.ny;
}

__global__ void setup_grid(DeviceGrid g, int count)
{
    for (int k=blockIdx.x*blockDim.x+threadIdx.x; k<count; k+=blockDim.x*gridDim.x) {
        g.w[k]=0;
        g.p[k]=0;
        int i=k/g.stride, j=k-i*g.stride;
        if (!interior(g,i,j)) continue;
        int gi=g.i0+i-1, gj=g.j0+j-1;
        double x=-1+gi*g.hx, y=gj*g.hy;
        double fraction=cell_fraction(x,y,g.hx,g.hy);
        double q=(1-fraction)/(g.eps*g.eps);
        double diag=2*g.cx+2*g.cy+q;
        double b=fraction+q*sin(x+y);
        if (gi==1) b+=g.cx*sin(-1+y);
        if (gi==g.m-1) b+=g.cx*sin(1+y);
        if (gj==1) b+=g.cy*sin(x);
        if (gj==g.n-1) b+=g.cy*sin(x+1);
        g.diag[k]=diag;
        g.inverse[k]=1/diag;
        g.b[k]=b;
    }
}

__global__ void initialize(DeviceGrid g, int count, double4 *partials)
{
    double sum=0;
    for (int k=blockIdx.x*blockDim.x+threadIdx.x; k<count; k+=blockDim.x*gridDim.x) {
        int i=k/g.stride, j=k-i*g.stride;
        if (!interior(g,i,j)) continue;
        double b=g.b[k], z=b*g.inverse[k];
        g.r[k]=b; g.p[k]=z;
        sum+=b*z;
    }
    reduce_warp(make_double4(sum,0,0,0),partials);
}

__device__ double stencil(DeviceGrid g, const double *v, int k)
{
    return g.diag[k]*v[k]-g.cx*(v[k-g.stride]+v[k+g.stride])
                        -g.cy*(v[k-1]+v[k+1]);
}

__global__ void apply(DeviceGrid g, int count, double4 *partials)
{
    double sum=0;
    for (int k=blockIdx.x*blockDim.x+threadIdx.x; k<count; k+=blockDim.x*gridDim.x) {
        int i=k/g.stride, j=k-i*g.stride;
        if (!interior(g,i,j)) continue;
        double value=stencil(g,g.p,k);
        g.ap[k]=value;
        sum+=g.p[k]*value;
    }
    reduce_warp(make_double4(sum,0,0,0),partials);
}

__global__ void update(DeviceGrid g, int count, double alpha, double4 *partials)
{
    double change=0, next=0;
    for (int k=blockIdx.x*blockDim.x+threadIdx.x; k<count; k+=blockDim.x*gridDim.x) {
        int i=k/g.stride, j=k-i*g.stride;
        if (!interior(g,i,j)) continue;
        double dw=alpha*g.p[k], r=g.r[k]-alpha*g.ap[k];
        g.w[k]+=dw; g.r[k]=r;
        change+=dw*dw;
        next+=r*(r*g.inverse[k]);
    }
    reduce_warp(make_double4(change,next,0,0),partials);
}

__global__ void direction(DeviceGrid g, int count, double beta)
{
    for (int k=blockIdx.x*blockDim.x+threadIdx.x; k<count; k+=blockDim.x*gridDim.x) {
        int i=k/g.stride, j=k-i*g.stride;
        if (interior(g,i,j)) g.p[k]=g.r[k]*g.inverse[k]+beta*g.p[k];
    }
}

__global__ void diagnostics(DeviceGrid g, int count, double4 *partials)
{
    double4 sum={0,0,0,0};
    for (int k=blockIdx.x*blockDim.x+threadIdx.x; k<count; k+=blockDim.x*gridDim.x) {
        int i=k/g.stride, j=k-i*g.stride;
        if (!interior(g,i,j)) continue;
        double w=g.w[k], b=g.b[k], aw=stencil(g,g.w,k);
        double e=b-aw;
        sum.x+=e*e; sum.y+=b*b;
        sum.z+=0.5*w*aw-b*w; sum.w+=w*w;
    }
    reduce_warp(sum,partials);
}

__global__ void transfer_edge(double *v, double *buf, int size, int first,
                              int stride, int unpack)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=size) return;
    if (unpack) v[first+i*stride]=buf[i];
    else buf[i]=v[first+i*stride];
}

void exchange(Grid *g, Halo *h, double *v, double *times)
{
    if (!h->count) return;
    int s=g->stride, nx=g->nx, ny=g->ny;
    int first[4]={s+1,nx*s+1,s+1,s+ny};
    int ghost[4]={1,(nx+1)*s+1,s,s+ny+1};
    int stride[4]={1,1,s,s};
    MPI_Request requests[8];
    int used=0;

    double phase=MPI_Wtime();
    for (int side=0; side<4; ++side) {
        int size=h->sizes[side];
        if (!size) continue;
        transfer_edge<<<(size+BLOCK-1)/BLOCK,BLOCK>>>(
            v,h->device+h->offsets[side],size,first[side],stride[side],0);
    }
    CUDA(cudaDeviceSynchronize());
    times[HALO]+=MPI_Wtime()-phase;
    phase=MPI_Wtime();
    CUDA(cudaMemcpy(h->send,h->device,h->count*sizeof(double),cudaMemcpyDeviceToHost));
    times[D2H]+=MPI_Wtime()-phase;

    phase=MPI_Wtime();
    for (int side=0; side<4; ++side) {
        int size=h->sizes[side], off=h->offsets[side];
        if (!size) continue;
        MPI_Irecv(h->recv+off,size,MPI_DOUBLE,h->peers[side],side^1,g->comm,requests+used++);
        MPI_Isend(h->send+off,size,MPI_DOUBLE,h->peers[side],side,g->comm,requests+used++);
    }
    MPI_Waitall(used,requests,MPI_STATUSES_IGNORE);
    times[HALO]+=MPI_Wtime()-phase;

    phase=MPI_Wtime();
    CUDA(cudaMemcpy(h->device,h->recv,h->count*sizeof(double),cudaMemcpyHostToDevice));
    times[H2D]+=MPI_Wtime()-phase;
    phase=MPI_Wtime();
    for (int side=0; side<4; ++side) {
        int size=h->sizes[side];
        if (!size) continue;
        transfer_edge<<<(size+BLOCK-1)/BLOCK,BLOCK>>>(
            v,h->device+h->offsets[side],size,ghost[side],stride[side],1);
    }
    CUDA(cudaDeviceSynchronize());
    times[HALO]+=MPI_Wtime()-phase;
}

void sum(Grid *g, double4 *partials, int blocks, int count, int category,
         double phase, double *result, double *times)
{
    int teams=blocks<REDUCE_BLOCKS?blocks:REDUCE_BLOCKS;
    reduce_partials<<<teams,BLOCK>>>(partials,blocks*WARPS,partials+blocks*WARPS);
    CUDA(cudaDeviceSynchronize());
    times[category]+=MPI_Wtime()-phase;
    double4 buffer[REDUCE_BLOCKS*WARPS];
    phase=MPI_Wtime();
    CUDA(cudaMemcpy(buffer,partials+blocks*WARPS,teams*WARPS*sizeof(double4),
                    cudaMemcpyDeviceToHost));
    times[D2H]+=MPI_Wtime()-phase;
    phase=MPI_Wtime();
    double local[4]={0,0,0,0};
    for (int i=0; i<teams*WARPS; ++i) {
        local[0]+=buffer[i].x; local[1]+=buffer[i].y;
        local[2]+=buffer[i].z; local[3]+=buffer[i].w;
    }
    times[DOT]+=MPI_Wtime()-phase;
    phase=MPI_Wtime();
    MPI_Allreduce(local,result,count,MPI_DOUBLE,MPI_SUM,g->comm);
    times[COLLECTIVE]+=MPI_Wtime()-phase;
}

int select_device(Grid *g)
{
    MPI_Comm local;
    int rank, size, devices;
    MPI_Comm_split_type(g->comm,MPI_COMM_TYPE_SHARED,g->rank,MPI_INFO_NULL,&local);
    MPI_Comm_rank(local,&rank);
    MPI_Comm_size(local,&size);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices || (devices>1 && rank>=devices)) {
        fprintf(stderr,"Rank %d: %d visible devices for %d local ranks\n",g->rank,devices,size);
        MPI_Abort(g->comm,1);
    }
    int device=devices==1?0:rank;
    CUDA(cudaSetDevice(device));
    char bus[32]={0};
    CUDA(cudaDeviceGetPCIBusId(bus,sizeof(bus),device));
    char *ids=(char *)calloc(size,sizeof(bus));
    if (!ids) MPI_Abort(g->comm,1);
    MPI_Allgather(bus,sizeof(bus),MPI_CHAR,ids,sizeof(bus),MPI_CHAR,local);
    for (int i=0; i<size; ++i)
        if (i!=rank && !strcmp(bus,ids+i*sizeof(bus))) {
            fprintf(stderr,"Multiple ranks selected GPU %s on the same node\n",bus);
            MPI_Abort(g->comm,1);
        }
    free(ids);
    MPI_Comm_free(&local);
    fprintf(stderr,"Rank %d: device %d, PCI %s\n",g->rank,device,bus);
    return device;
}

int main(int argc, char **argv)
{
    double started=wall_time(), times[PHASES]={0};
    MPI_Init(&argc,&argv);
    if (argc<3 || atoi(argv[1])<2 || atoi(argv[2])<2 ||
        ((long long)atoi(argv[1])+1)*((long long)atoi(argv[2])+1)>2147483647LL) {
        fprintf(stderr,"Usage: gpu M N [delta] [limit] [solution.csv]\n");
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    Grid g;
    MPI_Comm_rank(MPI_COMM_WORLD,&g.rank);
    MPI_Comm_size(MPI_COMM_WORLD,&g.processes);
    int m=atoi(argv[1]), n=atoi(argv[2]);
    double delta=argc>3?atof(argv[3]):1e-10;
    int limit=(m-1)*(n-1), fixed=getenv("BENCH_FIXED")!=NULL;
    if (argc>4 && atoi(argv[4])<limit) limit=atoi(argv[4]);
    partition(m,n,g.processes,g.dims);
    if (!g.dims[0]) {
        if (!g.rank) fprintf(stderr,"No partition satisfies the domain constraints\n");
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    int periods[2]={0,0};
    MPI_Cart_create(MPI_COMM_WORLD,2,g.dims,periods,0,&g.comm);
    MPI_Cart_coords(g.comm,g.rank,2,g.coords);
    MPI_Cart_shift(g.comm,0,1,&g.left,&g.right);
    MPI_Cart_shift(g.comm,1,1,&g.down,&g.up);
    split(m,g.dims[0],g.coords[0],&g.nx,&g.i0);
    split(n,g.dims[1],g.coords[1],&g.ny,&g.j0);
    g.stride=g.ny+2;

    int device=select_device(&g);
    struct cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop,device));
    size_t free_bytes, total_bytes;
    CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
    int count=(g.nx+2)*g.stride;
    int blocks=(count-1)/BLOCK+1, max_blocks=prop.multiProcessorCount*64;
    if (blocks>max_blocks) blocks=max_blocks;
    size_t bytes=(size_t)count*sizeof(double);
    size_t partial_bytes=(size_t)(blocks+REDUCE_BLOCKS)*WARPS*sizeof(double4);

    Halo halo={};
    int peers[4]={g.left,g.right,g.down,g.up};
    for (int side=0; side<4; ++side) {
        halo.peers[side]=peers[side];
        halo.offsets[side]=halo.count;
        halo.sizes[side]=peers[side]==MPI_PROC_NULL?0:(side<2?g.ny:g.nx);
        halo.count+=halo.sizes[side];
    }
    size_t halo_bytes=halo.count*sizeof(double);
    size_t device_bytes=7*bytes+partial_bytes+halo_bytes, peak_bytes;
    if (device_bytes>free_bytes) {
        fprintf(stderr,"Rank %d: need %zu bytes, %zu bytes free on %s\n",
                g.rank,device_bytes,free_bytes,prop.name);
        MPI_Abort(g.comm,1);
    }
    unsigned long long local_bytes=device_bytes, max_bytes;
    MPI_Reduce(&local_bytes,&max_bytes,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,0,g.comm);
    peak_bytes=g.rank==0?(size_t)max_bytes:device_bytes;

    double *data;
    double4 *partials;
    CUDA(cudaMalloc((void **)&data,7*bytes));
    CUDA(cudaMalloc((void **)&partials,partial_bytes));
    if (halo.count) {
        CUDA(cudaMalloc((void **)&halo.device,halo_bytes));
        CUDA(cudaMallocHost((void **)&halo.send,halo_bytes));
        CUDA(cudaMallocHost((void **)&halo.recv,halo_bytes));
    }
    double hx=2.0/m, hy=1.0/n, h=fmax(hx,hy), eps=h*h;
    DeviceGrid dg={g.nx,g.ny,g.stride,g.i0,g.j0,m,n,hx,hy,eps,1/(hx*hx),1/(hy*hy),
                   data,data+count,data+2LL*count,data+3LL*count,data+4LL*count,
                   data+5LL*count,data+6LL*count};
    MPI_Barrier(g.comm);
    times[STARTUP]=wall_time()-started;
    double phase=MPI_Wtime();
    setup_grid<<<blocks,BLOCK>>>(dg,count);
    CUDA(cudaDeviceSynchronize());
    times[SETUP]=MPI_Wtime()-phase;
    MPI_Barrier(g.comm);
    double t0=MPI_Wtime(), values[4];
    initialize<<<blocks,BLOCK>>>(dg,count,partials);
    sum(&g,partials,blocks,1,INIT,t0,values,times);
    double rho=values[0], step=0;
    int iterations=0, converged=(rho==0), broken=0;
    for (int it=0; it<limit && !converged; ++it) {
        exchange(&g,&halo,dg.p,times);
        phase=MPI_Wtime();
        apply<<<blocks,BLOCK>>>(dg,count,partials);
        sum(&g,partials,blocks,1,STENCIL,phase,values,times);
        double pap=values[0];
        if (!(pap>0) || !isfinite(pap) || !(rho>0) || !isfinite(rho)) { broken=1; break; }
        double alpha=rho/pap;
        phase=MPI_Wtime();
        update<<<blocks,BLOCK>>>(dg,count,alpha,partials);
        sum(&g,partials,blocks,2,UPDATE,phase,values,times);
        iterations=it+1;
        step=sqrt(hx*hy*values[0]);
        double next=values[1];
        converged=(!fixed && step<delta) || next==0;
        if (!isfinite(step) || !isfinite(next)) { broken=1; converged=0; break; }
        if (converged) break;
        phase=MPI_Wtime();
        direction<<<blocks,BLOCK>>>(dg,count,next/rho);
        CUDA(cudaDeviceSynchronize());
        times[DIRECTION]+=MPI_Wtime()-phase;
        rho=next;
    }
    double elapsed=MPI_Wtime()-t0;
    exchange(&g,&halo,dg.w,times);
    phase=MPI_Wtime();
    diagnostics<<<blocks,BLOCK>>>(dg,count,partials);
    sum(&g,partials,blocks,4,CHECK,phase,values,times);
    double relative=sqrt(values[0]/fmax(values[1],1e-300));
    int ok=(fixed?iterations==limit:converged) && !broken && isfinite(relative)
           && isfinite(values[2]) && isfinite(values[3]);
    if (argc>5) {
        phase=MPI_Wtime();
        double *solution=(double *)malloc(bytes);
        if (!solution) MPI_Abort(g.comm,1);
        CUDA(cudaMemcpy(solution,dg.w,bytes,cudaMemcpyDeviceToHost));
        times[D2H]+=MPI_Wtime()-phase;
        phase=MPI_Wtime();
        save(&g,m,n,solution,argv[5]);
        free(solution);
        times[FINISH]+=MPI_Wtime()-phase;
    }
    phase=wall_time();
    if (halo.count) {
        CUDA(cudaFreeHost(halo.recv));
        CUDA(cudaFreeHost(halo.send));
        CUDA(cudaFree(halo.device));
    }
    CUDA(cudaFree(partials));
    CUDA(cudaFree(data));
    MPI_Comm_free(&g.comm);
    MPI_Finalize();
    times[FINISH]+=wall_time()-phase;
    if (!g.rank) {
        printf("gpu,%d,%d,%d,1,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.17g,%s,%d,%d",
               m,n,g.processes,iterations,elapsed,delta,eps,step,relative,
               hx*hy*values[2],ok?"ok":"failed",g.dims[0],g.dims[1]);
        print_profile(wall_time()-started,times,sqrt(hx*hy*values[3]),peak_bytes,total_bytes);
        if (!ok) fprintf(stderr,"PCG did not complete\n");
    }
    return ok?0:2;
}
