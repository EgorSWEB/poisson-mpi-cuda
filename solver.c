#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

double timer(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
#endif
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

void apply(int m, int n, double cx, double cy,
           const double *diag, const double *v, double *av)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i=1; i<m; ++i) {
        for (int j=1; j<n; ++j) {
            size_t k = (size_t)i * (n + 1) + j;
            av[k] = diag[k] * v[k]
                  - cx * (v[k - (n + 1)] + v[k + (n + 1)])
                  - cy * (v[k - 1] + v[k + 1]);
        }
    }
}

double dot(int m, int n, const double *a, const double *b)
{
    double s=0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:s) schedule(static)
#endif
    for (int i=1; i<m; ++i)
        for (int j=1; j<n; ++j) {
            size_t k = (size_t)i * (n + 1) + j;
            s += a[k]*b[k];
        }
    return s;
}

int main(int argc, char **argv)
{
    int m = atoi(argv[1]);
    int n = atoi(argv[2]);
    double delta = 1e-10;
    if (argc > 3) delta = atof(argv[3]);

    int limit = (m - 1) * (n - 1);
    if (argc > 4) {
        int requested = atoi(argv[4]);
        if (requested < limit) limit = requested;
    }

    size_t count = (size_t)(m + 1) * (n + 1);
    double *data=calloc(8*count,sizeof(double));
    if (!data) { fprintf(stderr,"Not enough memory\n"); return 1; }
    double *w = data;
    double *b = w + count;
    double *diag = b + count;
    double *r = diag + count;
    double *z = r + count;
    double *p = z + count;
    double *ap = p + count;
    double *aw = ap + count;
    double hx = 2.0 / m;
    double hy = 1.0 / n;
    double h = fmax(hx, hy);
    double eps = h * h;
    double cx = 1.0 / (hx * hx);
    double cy = 1.0 / (hy * hy);
    int threads=1;
    const char *mode="seq";
#ifdef _OPENMP
    mode="omp";
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single
        threads=omp_get_num_threads();
    }
#endif
    double t0=timer();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i=1; i<m; ++i) {
        double x=-1.0+i*hx;
        for (int j=1; j<n; ++j) {
            double y=j*hy;
            size_t k = (size_t)i * (n + 1) + j;
            double fraction=cell_area(x-hx/2,x+hx/2,y-hy/2,y+hy/2)/(hx*hy);
            fraction=fmax(0.0,fmin(1.0,fraction));
            double q=(1.0-fraction)/(eps*eps);
            diag[k]=2*cx+2*cy+q;
            b[k]=fraction+q*sin(x+y);
            if (i==1) b[k]+=cx*sin(-1.0+y);
            if (i==m-1) b[k]+=cx*sin(1.0+y);
            if (j==1) b[k]+=cy*sin(x);
            if (j==n-1) b[k]+=cy*sin(x+1.0);
        }
    }
    double setup=timer()-t0;
    t0=timer();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i=1; i<m; ++i)
        for (int j=1; j<n; ++j) {
            size_t k = (size_t)i * (n + 1) + j;
            r[k] = b[k];
            z[k] = r[k] / diag[k];
            p[k] = z[k];
        }
    double rho = dot(m, n, r, z);
    double step = 0.0;
    int iterations = 0;
    int converged = (rho == 0.0);
    int broken = 0;
    for (int it=0; it<limit && !converged; ++it) {
        apply(m,n,cx,cy,diag,p,ap);
        double pap=dot(m,n,p,ap);
        if (!(pap>0.0) || !isfinite(pap) || !(rho>0.0) || !isfinite(rho)) {
            broken = 1;
            break;
        }
        double alpha = rho / pap;
        double change = 0.0;
        double next = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:change,next) schedule(static)
#endif
        for (int i=1; i<m; ++i)
            for (int j=1; j<n; ++j) {
                size_t k = (size_t)i * (n + 1) + j;
                double dw=alpha*p[k];
                w[k] += dw;
                r[k] -= alpha * ap[k];
                z[k] = r[k] / diag[k];
                change += dw * dw;
                next += r[k] * z[k];
            }
        iterations=it+1;
        step=sqrt(hx*hy*change);
        converged=(step<delta || next==0.0);
        if (!isfinite(step) || !isfinite(next)) {
            broken = 1;
            converged = 0;
            break;
        }
        if (converged) break;
        double beta=next/rho;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i=1; i<m; ++i)
            for (int j=1; j<n; ++j) {
                size_t k = (size_t)i * (n + 1) + j;
                p[k]=z[k]+beta*p[k];
            }
        rho=next;
    }
    double elapsed=timer()-t0;
    apply(m,n,cx,cy,diag,w,aw);
    double res=0.0, normb=0.0, energy=0.0;
    for (int i=1; i<m; ++i)
        for (int j=1; j<n; ++j) {
            size_t k = (size_t)i * (n + 1) + j;
            double e=b[k]-aw[k];
            res += e * e;
            normb += b[k] * b[k];
            energy+=0.5*w[k]*aw[k]-b[k]*w[k];
        }
    double relative=sqrt(res/fmax(normb,1e-300));
    int ok=converged && !broken && isfinite(relative) && isfinite(energy);
    printf("%s,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.17g,%s\n",
           mode,m,n,threads,iterations,elapsed,setup,delta,eps,step,relative,
           hx*hy*energy,ok?"ok":"failed");
    if (argc>5) {
        FILE *f=fopen(argv[5],"w");
        if (!f) { perror(argv[5]); free(data); return 1; }
        fprintf(f,"x,y,u,inside\n");
        for (int i=0; i<=m; ++i)
            for (int j=0; j<=n; ++j) {
                double x=-1.0+i*hx, y=j*hy;
                double value=(i==0 || i==m || j==0 || j==n)?sin(x+y):w[(size_t)i*(n+1)+j];
                fprintf(f,"%.17g,%.17g,%.17g,%d\n",x,y,value,x*x+y*y<=1.0+1e-14);
            }
        if (fclose(f)) { free(data); return 1; }
    }
    if (!ok) fprintf(stderr,"PCG did not converge in %d iterations\n",iterations);
    free(data);
    return ok?0:2;
}
