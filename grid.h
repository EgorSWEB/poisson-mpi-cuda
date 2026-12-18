#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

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

void save(Grid *g, int m, int n, double *w, const char *name)
{
    int amount = g->nx*g->ny;
    double *packed = (double *)malloc((size_t)amount*sizeof(double));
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
        counts = (int *)malloc(g->processes*sizeof(int));
        offsets = (int *)malloc(g->processes*sizeof(int));
        blocks = (double *)malloc((size_t)(m-1)*(n-1)*sizeof(double));
        hosts = (char *)calloc((size_t)g->processes, MPI_MAX_PROCESSOR_NAME);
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
        double *full = (double *)calloc((size_t)(m+1)*(n+1),sizeof(double));
        char *layout = (char *)malloc(strlen(name)+20);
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

