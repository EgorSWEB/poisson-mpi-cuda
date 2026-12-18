#define _POSIX_C_SOURCE 200809L
#include "grid.h"
#include "profile.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#define GEOMETRY
#include "geometry.h"

void exchange(Grid *g, double *v, double *times)
{
    double phase=MPI_Wtime();
    int s = g->stride, nx = g->nx, ny = g->ny;
    MPI_Sendrecv(v+s+1, ny, MPI_DOUBLE, g->left, 0,
                 v+(nx+1)*s+1, ny, MPI_DOUBLE, g->right, 0,
                 g->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(v+nx*s+1, ny, MPI_DOUBLE, g->right, 1,
                 v+1, ny, MPI_DOUBLE, g->left, 1,
                 g->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(v+s+1, 1, g->column, g->down, 2,
                 v+s+ny+1, 1, g->column, g->up, 2,
                 g->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(v+s+ny, 1, g->column, g->up, 3,
                 v+s, 1, g->column, g->down, 3,
                 g->comm, MPI_STATUS_IGNORE);
    times[HALO]+=MPI_Wtime()-phase;
}

void apply(Grid *g, double cx, double cy, const double *diag,
           double *v, double *av, double *times, int category)
{
    exchange(g, v, times);
    double phase=MPI_Wtime();
    int s = g->stride;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i=1; i<=g->nx; ++i)
        for (int j=1; j<=g->ny; ++j) {
            size_t k = (size_t)i*s+j;
            av[k] = diag[k]*v[k] - cx*(v[k-s]+v[k+s])
                                    - cy*(v[k-1]+v[k+1]);
        }
    times[category]+=MPI_Wtime()-phase;
}

void sum(Grid *g, const double *local, double *global, int count, double *times)
{
    double phase=MPI_Wtime();
    MPI_Allreduce(local,global,count,MPI_DOUBLE,MPI_SUM,g->comm);
    times[COLLECTIVE]+=MPI_Wtime()-phase;
}

double dot(Grid *g, const double *a, const double *b, double *times)
{
    double phase=MPI_Wtime(), local=0, global;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:local) schedule(static)
#endif
    for (int i=1; i<=g->nx; ++i)
        for (int j=1; j<=g->ny; ++j) {
            size_t k = (size_t)i*g->stride+j;
            local += a[k]*b[k];
        }
    times[DOT]+=MPI_Wtime()-phase;
    sum(g,&local,&global,1,times);
    return global;
}

int main(int argc, char **argv)
{
    double started=wall_time(), times[PHASES]={0};
    int fixed=getenv("BENCH_FIXED")!=NULL;
#ifdef _OPENMP
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD,1);
#else
    MPI_Init(&argc,&argv);
#endif
    if (argc < 3 || atoi(argv[1]) < 2 || atoi(argv[2]) < 2) {
        fprintf(stderr,"Usage: mpi|hybrid M N [delta] [limit] [solution.csv]\n");
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    int threads=1;
    const char *mode="mpi";
#ifdef _OPENMP
    mode="hybrid";
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single
        threads=omp_get_num_threads();
    }
#endif
    Grid g;
    MPI_Comm_rank(MPI_COMM_WORLD,&g.rank);
    MPI_Comm_size(MPI_COMM_WORLD,&g.processes);
    int m=atoi(argv[1]), n=atoi(argv[2]);
    double delta=argc>3?atof(argv[3]):1e-10;
    int limit=(m-1)*(n-1);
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
    MPI_Type_vector(g.nx,1,g.stride,MPI_DOUBLE,&g.column);
    MPI_Type_commit(&g.column);
    size_t count=(size_t)(g.nx+2)*(g.ny+2);
    double *data=calloc(8*count,sizeof(double));
    if (!data) MPI_Abort(g.comm,1);
    double *w=data, *b=w+count, *diag=b+count, *r=diag+count;
    double *z=r+count, *p=z+count, *ap=p+count, *aw=ap+count;
    double hx=2.0/m, hy=1.0/n, h=fmax(hx,hy), eps=h*h;
    double cx=1/(hx*hx), cy=1/(hy*hy);
    MPI_Barrier(g.comm);
    times[STARTUP]=wall_time()-started;
    double t0=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i=1;i<=g.nx;++i) {
        int gi=g.i0+i-1;
        double x=-1.0+gi*hx;
        for (int j=1;j<=g.ny;++j) {
            int gj=g.j0+j-1;
            double y=gj*hy;
            size_t k=(size_t)i*g.stride+j;
            double fraction=cell_fraction(x,y,hx,hy);
            double q=(1-fraction)/(eps*eps);
            diag[k]=2*cx+2*cy+q;
            b[k]=fraction+q*sin(x+y);
            if (gi==1) b[k]+=cx*sin(-1+y);
            if (gi==m-1) b[k]+=cx*sin(1+y);
            if (gj==1) b[k]+=cy*sin(x);
            if (gj==n-1) b[k]+=cy*sin(x+1);
        }
    }
    times[SETUP]=MPI_Wtime()-t0;
    MPI_Barrier(g.comm);
    t0=MPI_Wtime();
    double phase=t0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i=1;i<=g.nx;++i)
        for (int j=1;j<=g.ny;++j) {
            size_t k=(size_t)i*g.stride+j;
            r[k]=b[k]; z[k]=r[k]/diag[k]; p[k]=z[k];
        }
    times[INIT]=MPI_Wtime()-phase;
    double rho=dot(&g,r,z,times),step=0;
    int iterations=0,converged=(rho==0),broken=0;
    for (int it=0;it<limit && !converged;++it) {
        apply(&g,cx,cy,diag,p,ap,times,STENCIL);
        double pap=dot(&g,p,ap,times);
        if (!(pap>0) || !isfinite(pap) || !(rho>0) || !isfinite(rho)) { broken=1; break; }
        double alpha=rho/pap;
        double change=0, next_local=0, global[2];
        phase=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for reduction(+:change,next_local) schedule(static)
#endif
        for (int i=1;i<=g.nx;++i)
            for (int j=1;j<=g.ny;++j) {
                size_t k=(size_t)i*g.stride+j;
                double dw=alpha*p[k];
                w[k]+=dw; r[k]-=alpha*ap[k]; z[k]=r[k]/diag[k];
                change+=dw*dw; next_local+=r[k]*z[k];
            }
        times[UPDATE]+=MPI_Wtime()-phase;
        double local[2]={change,next_local};
        sum(&g,local,global,2,times);
        iterations=it+1;
        step=sqrt(hx*hy*global[0]);
        double next=global[1];
        converged=(!fixed && step<delta) || next==0;
        if (!isfinite(step) || !isfinite(next)) { broken=1; converged=0; break; }
        if (converged) break;
        double beta=next/rho;
        phase=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i=1;i<=g.nx;++i)
            for (int j=1;j<=g.ny;++j) {
                size_t k=(size_t)i*g.stride+j;
                p[k]=z[k]+beta*p[k];
            }
        times[DIRECTION]+=MPI_Wtime()-phase;
        rho=next;
    }
    double elapsed=MPI_Wtime()-t0;
    apply(&g,cx,cy,diag,w,aw,times,CHECK);
    phase=MPI_Wtime();
    double res=0, normb=0, energy=0, normw=0, global[4];
#ifdef _OPENMP
#pragma omp parallel for reduction(+:res,normb,energy,normw) schedule(static)
#endif
    for (int i=1;i<=g.nx;++i)
        for (int j=1;j<=g.ny;++j) {
            size_t k=(size_t)i*g.stride+j;
            double e=b[k]-aw[k];
            normw+=w[k]*w[k];
            res+=e*e; normb+=b[k]*b[k];
            energy+=.5*w[k]*aw[k]-b[k]*w[k];
        }
    times[CHECK]+=MPI_Wtime()-phase;
    double local[4]={res,normb,energy,normw};
    sum(&g,local,global,4,times);
    double relative=sqrt(global[0]/fmax(global[1],1e-300));
    int ok=(fixed?iterations==limit:converged) && !broken && isfinite(relative)
           && isfinite(global[2]) && isfinite(global[3]);
    phase=wall_time();
    if (argc>5) save(&g,m,n,w,argv[5]);
    if (!ok && !g.rank) fprintf(stderr,"PCG did not converge\n");
    free(data);
    MPI_Type_free(&g.column);
    MPI_Comm_free(&g.comm);
    MPI_Finalize();
    times[FINISH]=wall_time()-phase;
    if (!g.rank) {
        printf("%s,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.17g,%s,%d,%d",
               mode,m,n,g.processes,threads,iterations,elapsed,delta,eps,step,relative,
               hx*hy*global[2],ok?"ok":"failed",g.dims[0],g.dims[1]);
        print_profile(wall_time()-started,times,sqrt(hx*hy*global[3]),0,0);
    }
    return ok?0:2;
}
