GEOMETRY double primitive(double x)
{
    x = fmax(-1.0, fmin(1.0, x));
    return 0.5 * (x * sqrt(fmax(0.0, 1.0-x*x)) + asin(x));
}

GEOMETRY double area_half(double a, double b, double c, double d)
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

GEOMETRY double cell_area(double a, double b, double c, double d)
{
    double s = 0.0;
    if (a < 0.0) s += area_half(fmax(0.0, -b), -a, c, d);
    if (b > 0.0) s += area_half(fmax(0.0, a), b, c, d);
    return fmax(0.0, fmin((b-a)*(d-c), s));
}

GEOMETRY double cell_fraction(double x, double y, double hx, double hy)
{
    double far_x=fabs(x)+hx/2, far_y=y+hy/2;
    if (far_x*far_x+far_y*far_y<=1.0) return 1.0;
    double near_x=fmax(0.0,fabs(x)-hx/2), near_y=y-hy/2;
    if (near_x*near_x+near_y*near_y>=1.0) return 0.0;
    return fmax(0.0,fmin(1.0,cell_area(x-hx/2,x+hx/2,y-hy/2,y+hy/2)/(hx*hy)));
}
