#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>

typedef struct {
    MPI_Comm comm;
    MPI_Datatype column;
    int rank, processes, dims[2], coords[2];
    int nx, ny, i0, j0, stride;
    int left, right, down, up;
} Grid;

void split(int intervals, int parts, int coord, int *length, int *first)
{
    int base = intervals / parts, rest = intervals % parts;
    int cells = base + (coord < rest);
    int start = coord * base + (coord < rest ? coord : rest);
    *first = start + 1;
    *length = cells - (coord == parts-1);
}

void partition(int m, int n, int processes, int dims[2])
{
    double best = 1e100;
    dims[0] = dims[1] = 0;
    for (int px = 1; px <= processes; ++px) {
        if (processes % px) continue;
        int py = processes / px;
        int xmin = m/px + 1, xmax = xmin + (m%px != 0);
        int ymin = n/py + 1, ymax = ymin + (n%py != 0);
        if (px >= m || py >= n) continue;
        double shape = fmax((double)xmax/ymin, (double)ymax/xmin);
        if (shape <= 2.0 && shape < best) {
            best = shape;
            dims[0] = px;
            dims[1] = py;
        }
    }
}

void exchange(Grid *g, double *v)
{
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
}

void apply(Grid *g, double cx, double cy, const double *diag,
           double *v, double *av)
{
    exchange(g, v);
    int s = g->stride;
#pragma omp parallel for schedule(static)
    for (int i=1; i<=g->nx; ++i)
        for (int j=1; j<=g->ny; ++j) {
            size_t k = (size_t)i*s+j;
            av[k] = diag[k]*v[k] - cx*(v[k-s]+v[k+s])
                                    - cy*(v[k-1]+v[k+1]);
        }
}

double dot(Grid *g, const double *a, const double *b)
{
    double local = 0.0, global;
#pragma omp parallel for reduction(+:local) schedule(static)
    for (int i=1; i<=g->nx; ++i)
        for (int j=1; j<=g->ny; ++j) {
            size_t k = (size_t)i*g->stride+j;
            local += a[k]*b[k];
        }
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, g->comm);
    return global;
}

void save(Grid *g, int m, int n, double *w, const char *name)
{
    int amount = g->nx*g->ny;
    double *packed = malloc((size_t)amount*sizeof(double));
    if (!packed) MPI_Abort(g->comm, 1);
    for (int i=1; i<=g->nx; ++i)
        for (int j=1; j<=g->ny; ++j)
            packed[(i-1)*g->ny+j-1] = w[(size_t)i*g->stride+j];
    int *counts = NULL, *offsets = NULL;
    double *blocks = NULL;
    char host[MPI_MAX_PROCESSOR_NAME] = {0}, *hosts = NULL;
    int host_length;
    MPI_Get_processor_name(host, &host_length);
    if (g->rank == 0) {
        counts = malloc(g->processes*sizeof(int));
        offsets = malloc(g->processes*sizeof(int));
        blocks = malloc((size_t)(m-1)*(n-1)*sizeof(double));
        hosts = calloc((size_t)g->processes, MPI_MAX_PROCESSOR_NAME);
        if (!counts || !offsets || !blocks || !hosts) MPI_Abort(g->comm, 1);
        int offset=0;
        for (int rank=0; rank<g->processes; ++rank) {
            int c[2], nx, ny, i0, j0;
            MPI_Cart_coords(g->comm, rank, 2, c);
            split(m, g->dims[0], c[0], &nx, &i0);
            split(n, g->dims[1], c[1], &ny, &j0);
            counts[rank]=nx*ny; offsets[rank]=offset; offset+=nx*ny;
        }
    }
    MPI_Gatherv(packed, amount, MPI_DOUBLE, blocks, counts, offsets,
                MPI_DOUBLE, 0, g->comm);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts,
               MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, g->comm);
    if (g->rank == 0) {
        double *full = calloc((size_t)(m+1)*(n+1),sizeof(double));
        char *layout = malloc(strlen(name)+20);
        if (!full || !layout) MPI_Abort(g->comm, 1);
        sprintf(layout, "%s.domains.csv", name);
        FILE *f=fopen(name,"w"), *lf=fopen(layout,"w");
        if (!f || !lf) { perror(name); MPI_Abort(g->comm,1); }
        fprintf(lf,"rank,coord_x,coord_y,first_i,first_j,nx,ny,domain_nx,domain_ny,host\n");
        for (int rank=0; rank<g->processes; ++rank) {
            int c[2], nx, ny, i0, j0;
            MPI_Cart_coords(g->comm,rank,2,c);
            split(m,g->dims[0],c[0],&nx,&i0);
            split(n,g->dims[1],c[1],&ny,&j0);
            fprintf(lf,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%s\n",rank,c[0],c[1],i0,j0,nx,ny,
                    m/g->dims[0]+(c[0]<m%g->dims[0])+1,
                    n/g->dims[1]+(c[1]<n%g->dims[1])+1,
                    hosts+(size_t)rank*MPI_MAX_PROCESSOR_NAME);
            for (int i=0;i<nx;++i)
                for (int j=0;j<ny;++j)
                    full[(size_t)(i0+i)*(n+1)+j0+j]=blocks[offsets[rank]+i*ny+j];
        }
        fprintf(f,"x,y,u,inside\n");
        for (int i=0;i<=m;++i)
            for (int j=0;j<=n;++j) {
                double x=-1.0+2.0*i/m, y=(double)j/n;
                double value=(i==0 || i==m || j==0 || j==n)?sin(x+y):full[(size_t)i*(n+1)+j];
                fprintf(f,"%.17g,%.17g,%.17g,%d\n",x,y,value,x*x+y*y<=1+1e-14);
            }
        if (fclose(f) || fclose(lf)) MPI_Abort(g->comm,1);
        free(full); free(layout);
    }
    free(packed); free(counts); free(offsets); free(blocks); free(hosts);
}

double primitive(double x)
{
    x = fmax(-1.0, fmin(1.0, x));
    return 0.5 * (x * sqrt(fmax(0.0, 1.0-x*x)) + asin(x));
}

double area_half(double a, double b, double c, double d)
{
    double full = sqrt(fmax(0.0, 1.0-d*d));
    double edge = sqrt(fmax(0.0, 1.0-c*c));
    double l = a, r = fmin(b, full), s = 0.0;
    if (r > l) s += (r-l)*(d-c);
    l = fmax(a, full);
    r = fmin(b, edge);
    if (r > l) s += primitive(r)-primitive(l)-c*(r-l);
    return s;
}

double cell_area(double a, double b, double c, double d)
{
    double s = 0.0;
    if (a < 0.0) s += area_half(fmax(0.0, -b), -a, c, d);
    if (b > 0.0) s += area_half(fmax(0.0, a), b, c, d);
    return fmax(0.0, fmin((b-a)*(d-c), s));
}


int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD,1);
    if (argc < 3 || atoi(argv[1]) < 2 || atoi(argv[2]) < 2) {
        fprintf(stderr,"Usage: hybrid M N [delta] [limit] [solution.csv]\n");
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    int threads=1;
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single
        threads=omp_get_num_threads();
    }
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
    double t0=MPI_Wtime();
#pragma omp parallel for schedule(static)
    for (int i=1;i<=g.nx;++i) {
        int gi=g.i0+i-1;
        double x=-1.0+gi*hx;
        for (int j=1;j<=g.ny;++j) {
            int gj=g.j0+j-1;
            double y=gj*hy;
            size_t k=(size_t)i*g.stride+j;
            double fraction=cell_area(x-hx/2,x+hx/2,y-hy/2,y+hy/2)/(hx*hy);
            fraction=fmax(0.0,fmin(1.0,fraction));
            double q=(1-fraction)/(eps*eps);
            diag[k]=2*cx+2*cy+q;
            b[k]=fraction+q*sin(x+y);
            if (gi==1) b[k]+=cx*sin(-1+y);
            if (gi==m-1) b[k]+=cx*sin(1+y);
            if (gj==1) b[k]+=cy*sin(x);
            if (gj==n-1) b[k]+=cy*sin(x+1);
        }
    }
    double local_setup=MPI_Wtime()-t0, setup;
    MPI_Reduce(&local_setup,&setup,1,MPI_DOUBLE,MPI_MAX,0,g.comm);
    MPI_Barrier(g.comm);
    t0=MPI_Wtime();
#pragma omp parallel for schedule(static)
    for (int i=1;i<=g.nx;++i)
        for (int j=1;j<=g.ny;++j) {
            size_t k=(size_t)i*g.stride+j;
            r[k]=b[k]; z[k]=r[k]/diag[k]; p[k]=z[k];
        }
    double rho=dot(&g,r,z),step=0;
    int iterations=0,converged=(rho==0),broken=0;
    for (int it=0;it<limit && !converged;++it) {
        apply(&g,cx,cy,diag,p,ap);
        double pap=dot(&g,p,ap);
        if (!(pap>0) || !isfinite(pap) || !(rho>0) || !isfinite(rho)) { broken=1; break; }
        double alpha=rho/pap;
        double change=0, next_local=0, global[2];
#pragma omp parallel for reduction(+:change,next_local) schedule(static)
        for (int i=1;i<=g.nx;++i)
            for (int j=1;j<=g.ny;++j) {
                size_t k=(size_t)i*g.stride+j;
                double dw=alpha*p[k];
                w[k]+=dw; r[k]-=alpha*ap[k]; z[k]=r[k]/diag[k];
                change+=dw*dw; next_local+=r[k]*z[k];
            }
        double local[2]={change,next_local};
        MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_SUM,g.comm);
        iterations=it+1;
        step=sqrt(hx*hy*global[0]);
        double next=global[1];
        converged=(step<delta || next==0);
        if (!isfinite(step) || !isfinite(next)) { broken=1; converged=0; break; }
        if (converged) break;
        double beta=next/rho;
#pragma omp parallel for schedule(static)
        for (int i=1;i<=g.nx;++i)
            for (int j=1;j<=g.ny;++j) {
                size_t k=(size_t)i*g.stride+j;
                p[k]=z[k]+beta*p[k];
            }
        rho=next;
    }
    double local_time=MPI_Wtime()-t0,elapsed;
    MPI_Reduce(&local_time,&elapsed,1,MPI_DOUBLE,MPI_MAX,0,g.comm);
    apply(&g,cx,cy,diag,w,aw);
    double res=0, normb=0, energy=0, global[3];
#pragma omp parallel for reduction(+:res,normb,energy) schedule(static)
    for (int i=1;i<=g.nx;++i)
        for (int j=1;j<=g.ny;++j) {
            size_t k=(size_t)i*g.stride+j;
            double e=b[k]-aw[k];
            res+=e*e; normb+=b[k]*b[k];
            energy+=.5*w[k]*aw[k]-b[k]*w[k];
        }
    double local[3]={res,normb,energy};
    MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_SUM,g.comm);
    double relative=sqrt(global[0]/fmax(global[1],1e-300));
    int ok=converged && !broken && isfinite(relative) && isfinite(global[2]);
    if (!g.rank) printf("hybrid,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.17g,%s,%d,%d\n",
        m,n,g.processes,threads,iterations,elapsed,setup,delta,eps,step,relative,
        hx*hy*global[2],ok?"ok":"failed",g.dims[0],g.dims[1]);
    if (argc>5) save(&g,m,n,w,argv[5]);
    if (!ok && !g.rank) fprintf(stderr,"PCG did not converge\n");
    free(data);
    MPI_Type_free(&g.column);
    MPI_Comm_free(&g.comm);
    MPI_Finalize();
    return ok?0:2;
}
