// Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Proprietary

#include <pybind11/numpy.h>
#include <cmath>
#include <limits>

namespace py = pybind11;
using Index = py::ssize_t;
template<class T> using Array = py::array_t<T, py::array::c_style>;

template<class T, class U>
void same_grid(const Array<T>& a, const Array<U>& b) {
    if (a.ndim() != 2 || b.ndim() != 2 || a.shape(0) != b.shape(0) || a.shape(1) != b.shape(1))
        throw py::value_error("Expected equal two-dimensional grids");
}

// Retain the two lowest matching costs, preserving the first depth on ties.
void sweep(Array<uint8_t> a, Array<uint8_t> b, Array<uint8_t> c,
           Array<float> best, Array<float> depth, float plane) {
    same_grid(a,b);
    same_grid(a,c);
    same_grid(a,best);
    same_grid(a,depth);
    auto score = best.mutable_data();
    auto z = depth.mutable_data();
    auto x = a.data(), y = b.data(), w = c.data();
    py::gil_scoped_release release;
    for (Index i=0; i<a.size(); ++i) {
        float cost = .5f * (x[i]+y[i]+w[i]-std::max({x[i],y[i],w[i]}));
        if (cost < score[i]) {
            score[i] = cost;
            z[i] = plane;
        }
    }
}

Array<int> support(Array<double> error, Array<double> cycle, double rel, double px) {
    same_grid(error,cycle);
    auto e = error.unchecked<2>(), c = cycle.unchecked<2>();
    Array<int> result(error.shape(0));
    auto votes = result.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        for (Index i=0; i<e.shape(0); ++i) {
            int count = 0;
            for (Index j=0; j<e.shape(1); ++j)
                count += (e(i,j)<=rel) & (c(i,j)<=px);
            votes(i) = count;
        }
    }
    return result;
}

// Rasterize projected donors in offset-major order to match NumPy's tie handling.
void raster(Array<float> q, Array<int64_t> pixels, Array<bool> mask,
            Array<float> depth, Array<int> origin, int64_t base) {
    same_grid(mask,depth);
    same_grid(mask,origin);
    auto xyz = q.unchecked<2>();
    auto ids = pixels.unchecked<1>();
    if (xyz.shape(1)!=3 || ids.shape(0)!=xyz.shape(0) || base<0 ||
        base>std::numeric_limits<int>::max()-mask.size())
        throw py::value_error("Invalid donor batch or image index");
    auto zbuf = depth.mutable_unchecked<2>();
    auto src = origin.mutable_unchecked<2>();
    auto holes = mask.unchecked<2>();
    const Index h=mask.shape(0), w=mask.shape(1);
    py::gil_scoped_release release;
    for (int dx=0; dx<=1; ++dx) {
        for (int dy=0; dy<=1; ++dy) {
            for (Index i=0; i<ids.shape(0); ++i) {
                float z=xyz(i,2);
                if (!(z>.1f && xyz(i,0)>=0 && xyz(i,1)>=0 &&
                      xyz(i,0)<w*z && xyz(i,1)<h*z)) continue;
                float u=xyz(i,0)/z, v=xyz(i,1)/z;
                Index x=Index(u)+dx, y=Index(v)+dy;
                if (x>=w || y>=h || !holes(y,x) || z>zbuf(y,x)) continue;
                double a=double(x)-u, b=double(y)-v;
                if (a*a+b*b<1.01 && ids(i)>=0 && ids(i)<h*w) {
                    zbuf(y,x)=z;
                    src(y,x)=int(base+ids(i));
                }
            }
        }
    }
}

PYBIND11_MODULE(_native, m) {
    using py::arg;
    m.def("sweep", &sweep, arg("a"), arg("b"), arg("c"), arg("best").noconvert(),
          arg("depth").noconvert(), arg("plane"));
    m.def("support", &support);
    m.def("raster", &raster, arg("q"), arg("pixels"), arg("mask"),
          arg("depth").noconvert(), arg("origin").noconvert(), arg("base"));
}
