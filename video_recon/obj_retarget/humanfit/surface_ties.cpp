// NumPy's native argsort preserves the reference's platform-specific tie order.
// Only ambiguous nearest-face queries reach this compatibility kernel.
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::array_t<npy_intp> select_faces(Array points, Array triangles, Array radii, int threads) {
    auto p = points.unchecked<2>();
    auto tri = triangles.unchecked<3>();
    auto radius = radii.unchecked<1>();
    const npy_intp count = p.shape(0), nf = tri.shape(0);
    if (p.shape(1) != 3 || tri.shape(1) != 3 || tri.shape(2) != 3 || radius.shape(0) != count || nf < 1 || threads < 1)
        throw std::invalid_argument("invalid surface query arrays");
    py::array_t<npy_intp> result({count, npy_intp(2)});
    auto out = result.mutable_unchecked<2>();
    PyArray_Descr *dtype = PyArray_DescrFromType(NPY_DOUBLE);
    auto argsort = dtype->f->argsort[NPY_QUICKSORT];
    Py_DECREF(dtype);
    std::vector<double> bounds(nf * 6);
    for (npy_intp f = 0; f < nf; ++f)
        for (int d = 0; d < 3; ++d) {
            bounds[f*6+d] = std::min({tri(f,0,d),tri(f,1,d),tri(f,2,d)});
            bounds[f*6+d+3] = std::max({tri(f,0,d),tri(f,1,d),tri(f,2,d)});
        }
    py::gil_scoped_release release;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<double> distances(nf);
        std::vector<npy_intp> faces(nf), order(nf);
        #pragma omp for schedule(static)
        for (npy_intp i = 0; i < count; ++i) {
            npy_intp size = 0;
            for (npy_intp f = 0; f < nf; ++f) {
                bool hit = true;
                for (int d = 0; d < 3; ++d)
                    hit &= bounds[f*6+d] <= p(i,d)+radius(i) && bounds[f*6+d+3] >= p(i,d)-radius(i);
                if (!hit) continue;
                double ab[3], ac[3], ap[3], bp[3], cp[3], q[3];
                double d1=0, d2=0, d3=0, d4=0, d5=0, d6=0;
                for (int d = 0; d < 3; ++d) {
                    ab[d]=tri(f,1,d)-tri(f,0,d); ac[d]=tri(f,2,d)-tri(f,0,d);
                    ap[d]=p(i,d)-tri(f,0,d); bp[d]=p(i,d)-tri(f,1,d); cp[d]=p(i,d)-tri(f,2,d);
                    d1+=ab[d]*ap[d]; d2+=ac[d]*ap[d]; d3+=ab[d]*bp[d];
                    d4+=ac[d]*bp[d]; d5+=ab[d]*cp[d]; d6+=ac[d]*cp[d];
                }
                double vc=d1*d4-d3*d2, vb=d5*d2-d1*d6, va=d3*d6-d5*d4;
                if (d1 < 1e-13 && d2 < 1e-13)
                    for (int d=0;d<3;++d) q[d]=tri(f,0,d);
                else if (d3 > -1e-13 && d4 <= d3)
                    for (int d=0;d<3;++d) q[d]=tri(f,1,d);
                else if (vc < 1e-13 && d1 > -1e-13 && d3 < 1e-13) {
                    double t=d1/(d1-d3);
                    for (int d=0;d<3;++d) q[d]=tri(f,0,d)+t*ab[d];
                } else if (d6 > -1e-13 && d5 <= d6)
                    for (int d=0;d<3;++d) q[d]=tri(f,2,d);
                else if (vb < 1e-13 && d2 > -1e-13 && d6 < 1e-13) {
                    double t=d2/(d2-d6);
                    for (int d=0;d<3;++d) q[d]=tri(f,0,d)+t*ac[d];
                } else if (va < 1e-13 && d4-d3 > -1e-13 && d5-d6 > -1e-13) {
                    double t=(d4-d3)/((d4-d3)+(d5-d6));
                    for (int d=0;d<3;++d) q[d]=tri(f,1,d)+t*(tri(f,2,d)-tri(f,1,d));
                } else {
                    double inv=1./(va+vb+vc), u=vb*inv, w=vc*inv;
                    for (int d=0;d<3;++d) q[d]=tri(f,0,d)+ab[d]*u+ac[d]*w;
                }
                double distance=0;
                for (int d=0;d<3;++d) { double delta=p(i,d)-q[d]; distance+=delta*delta; }
                distances[size]=distance; faces[size]=f; order[size]=size; ++size;
            }
            argsort(distances.data(), order.data(), size, nullptr);
            out(i,0)=size ? faces[order[0]] : -1;
            out(i,1)=size ? faces[order[std::min(npy_intp(1),size-1)]] : -1;
        }
    }
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    if (_import_array() < 0) throw py::error_already_set();
    m.def("select_faces", &select_faces, py::arg("points"), py::arg("triangles"), py::arg("radii"), py::arg("threads") = 64);
}
