// Python view of x1_core for the tools, the desktop and the nodes that are still in Python.
#include "x1_core/geometry.hpp"
#include "x1_core/grasp.hpp"
#include "x1_core/kernels.hpp"
#include "x1_core/motion.hpp"


#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace x1;
using namespace pybind11::literals;
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

static int arm_of(const std::string &name) {
  if (name == "left")
    return LEFT;
  if (name == "right")
    return RIGHT;
  throw py::value_error("选择 left/right");
}

static Points points_of(const py::handle &h) {
  const auto a = Array<double>::ensure(h);
  if (!a)
    throw py::error_already_set();
  if (a.size() == 0)
    return Points(0, 3);
  if (a.ndim() != 2 || a.shape(1) != 3)
    throw py::value_error("点须为 N x 3");
  return Eigen::Map<const Points>(a.data(), a.shape(0), 3);
}

static Path path_of(const py::handle &h) {
  const auto a = Array<double>::ensure(h);
  if (!a)
    throw py::error_already_set();
  if (a.size() == 0 || a.size() % 6)
    throw py::value_error("轨迹每行须有六个关节角");
  return Eigen::Map<const Path>(a.data(), a.size() / 6, 6);
}

// x1_rua.l0.geometry.Box. Shapes are copied, so pass link boxes by name where speed matters.
static Box box_of(const py::handle &h) {
  Box b;
  b.name = h.attr("name").cast<std::string>();
  const Points center = points_of(h.attr("center"));
  const auto axes = h.attr("axes").cast<Array<double>>();
  if (axes.ndim() != 3 || axes.shape(1) != 3 || axes.shape(2) != 3 || axes.shape(0) != center.rows() || !center.rows())
    throw py::value_error("包围盒位姿尺寸不一致");
  using Row3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
  for (int i = 0; i < center.rows(); ++i) {
    b.center.push_back(center.row(i).transpose());
    b.axes.push_back(Eigen::Map<const Row3>(axes.data() + 9 * i));
  }
  b.half = h.attr("half").cast<Eigen::Vector3d>();
  b.link = h.attr("link").cast<int>();
  b.cylinder = h.attr("cylinder").cast<bool>();
  if (const py::object v = h.attr("surface"); !v.is_none())
    b.surface = std::make_shared<const Points>(points_of(v));
  if (const py::object v = h.attr("support"); !v.is_none())
    b.support = std::make_shared<const Points>(points_of(v));
  if (const py::object v = h.attr("planes"); !v.is_none())
    b.planes = std::make_shared<const Planes>(v.cast<Planes>());
  return b;
}

static Held held_of(const py::handle &h) {
  const auto t = h.cast<py::tuple>();
  Held out;
  out.name = t[0].cast<std::string>();
  out.local.matrix() = t[1].cast<Eigen::Matrix4d>();
  out.extent = t[2].cast<Eigen::Vector3d>();
  return out;
}

// Arrays that stay alive with the robot, without copying them.
template <class M> static py::array view(const std::shared_ptr<const M> &m) {
  auto keep = new std::shared_ptr<const M>(m);
  py::array_t<double> a({m->rows(), m->cols()}, m->data(),
                        py::capsule(keep, [](void *p) { delete static_cast<std::shared_ptr<const M> *>(p); }));
  a.attr("setflags")(false);
  return a;
}

// (name, center, axes, half, link, surface, support, cylinder, planes), the fields of the Python Box.
static py::tuple box_tuple(const Box &b) {
  const py::ssize_t n = b.size();
  py::array_t<double> center({n, py::ssize_t(3)}), axes({n, py::ssize_t(3), py::ssize_t(3)});
  auto c = center.mutable_unchecked<2>();
  auto r = axes.mutable_unchecked<3>();
  for (py::ssize_t i = 0; i < n; ++i)
    for (int j = 0; j < 3; ++j) {
      c(i, j) = b.center[i][j];
      for (int k = 0; k < 3; ++k)
        r(i, j, k) = b.axes[i](j, k);
    }
  const py::object none = py::none();
  return py::make_tuple(b.name, center, axes, Eigen::Vector3d(b.half), b.link, b.surface ? py::object(view(b.surface)) : none,
                        b.support ? py::object(view(b.support)) : none, b.cylinder,
                        b.planes ? py::object(view(b.planes)) : none);
}

PYBIND11_MODULE(x1_core, m) {
  m.def("continuous", [](const Array<double> &rows, double limit) {
    return rows.ndim() == 2 && rows.shape(1) == 6 && rows.shape(0) > 0 && x1_continuous(rows.data(), rows.size(), limit) != 0;
  });
  m.def("points", [](const py::array &depth, const Array<bool> &mask, const Array<double> &rays, const Array<double> &offset) {
    const bool single = depth.dtype().is(py::dtype::of<float>());
    const py::array z = single ? py::array(Array<float>::ensure(depth)) : py::array(Array<double>::ensure(depth));
    if (z.ndim() != 2 || mask.size() != z.size() || rays.size() != 9 || offset.size() != 3)
      throw py::value_error("深度与掩膜尺寸不一致");
    std::vector<double> xyz(3 * z.size());
    const size_t n = x1_points(z.data(), int(z.itemsize()), reinterpret_cast<const uint8_t *>(mask.data()), int(z.shape(0)),
                               int(z.shape(1)), rays.data(), offset.data(), xyz.data());
    py::array_t<double> out({py::ssize_t(n), py::ssize_t(3)});
    std::copy_n(xyz.data(), 3 * n, out.mutable_data());
    return out;
  });
  m.def("rasterize_box", [](const Array<double> &tris, const Array<double> &rot, const Array<double> &trans, int link_id,
                            double fx, double fy, double cx, double cy, double z_near, py::array_t<float, py::array::c_style> near,
                            py::array_t<float, py::array::c_style> far, py::array_t<int32_t, py::array::c_style> owner,
                            py::array_t<float, py::array::c_style> scratch_near,
                            py::array_t<float, py::array::c_style> scratch_far) {
    if (tris.size() % 9 || rot.size() != 9 || trans.size() != 3 || near.ndim() != 2 || far.size() != near.size() ||
        owner.size() != near.size() || scratch_near.size() != near.size() || scratch_far.size() != near.size())
      throw py::value_error("投影缓冲区尺寸不一致");
    x1_rasterize_box(tris.data(), tris.size() / 9, rot.data(), trans.data(), link_id, int(near.shape(0)), int(near.shape(1)),
                     fx, fy, cx, cy, z_near, near.mutable_data(), far.mutable_data(), owner.mutable_data(),
                     scratch_near.mutable_data(), scratch_far.mutable_data());
  });
  m.def("box_gap", [](const py::object &a, const py::object &b) { return py::array(py::cast(box_gap(box_of(a), box_of(b)))); });
  m.def("mesh_separation", [](const py::object &a, const py::object &b, const std::vector<double> &gaps) {
    auto out = gaps;
    mesh_separation(box_of(a), box_of(b), out);
    return py::array(py::cast(out));
  });
  m.def("cloud_gaps", [](const py::object &box, const py::object &points, bool refine) {
    return py::array(py::cast(cloud_gaps(box_of(box), Cloud(points_of(points)), refine, nullptr)));
  });

  py::class_<Robot>(m, "Robot")
      .def(py::init<const std::string &>())
      .def("limits",
           [](const Robot &r, const std::string &arm) {
             const auto &c = r.kin.chains[arm_of(arm)];
             return py::make_tuple(c.lower, c.upper);
           })
      .def("fk",
           [](const Robot &r, const std::string &arm, const Joints &q, const Eigen::Vector3d &tip, bool lift) {
             Jacobian jac;
             const Eigen::Matrix4d t = r.kin.chains[arm_of(arm)].fk(q, tip, lift, &jac).matrix();
             return py::make_tuple(t, jac);
           })
      .def("body_boxes",
           [](const Robot &r) {
             py::list out;
             for (const auto &b : r.body())
               out.append(box_tuple(b));
             return out;
           })
      .def("arm_boxes",
           [](const Robot &r, const std::string &arm, const py::object &q, double opening, const py::object &held,
              std::optional<double> stroke, const std::vector<double> &gap) {
             std::optional<Held> body;
             if (!held.is_none() && py::len(held))
               body = held_of(held);
             py::list out;
             for (const auto &b : r.arm_boxes(arm_of(arm), path_of(q), opening, body ? &*body : nullptr, stroke, gap))
               out.append(box_tuple(b));
             return out;
           })
      .def("finger",
           [](const Robot &r, const std::string &jaw, bool pad) {
             const Shape &s = r.finger(arm_of(jaw), pad);
             return py::make_tuple(Eigen::Vector3d(s.mid), Eigen::Vector3d(s.half), s.surface, s.support, s.planes);
           })
      .def("front", [](const Robot &r, const std::string &arm) { return r.front(arm_of(arm)); })
      .def("link",
           [](const Robot &r, const std::string &asset) {
             const Shape &s = r.link(asset);
             return py::make_tuple(Eigen::Vector3d(s.mid), Eigen::Vector3d(s.half), s.surface, s.support, s.planes);
           })
      .def("inverse",
           [](const Robot &r, const std::string &arm, const Joints &seed, const Eigen::Matrix4d &goal,
              const Eigen::Vector3d &tip) { return inverse(r.kin.chains[arm_of(arm)], seed, Eigen::Isometry3d(goal), tip); })
      .def("track",
           [](const Robot &r, const std::string &arm, const Joints &seed, const std::vector<Eigen::Matrix4d> &poses,
              const Eigen::Vector3d &tip) {
             std::vector<Eigen::Isometry3d> all;
             for (const auto &m : poses)
               all.emplace_back(m);
             return track(r.kin.chains[arm_of(arm)], seed, all, tip);
           })
      .def("trace", [](const Robot &, const py::dict &knots, bool gentle) {
        std::map<int, Path> paths;
        for (const auto &item : knots)
          paths[arm_of(item.first.cast<std::string>())] = path_of(item.second);
        std::map<int, Path> samples;
        {
          py::gil_scoped_release release;
          samples = trace(paths, gentle);
        }
        py::dict out;
        for (auto &[arm, rows] : samples)
          out[py::str(arm_name(arm))] = py::cast(std::move(rows));
        return out;
      })
      .def("claw_rest",
           [](const Robot &r, const std::string &arm, const Eigen::Vector3d &tip, double radius,
              const Eigen::Vector3d &approach) { return claw_rest(r, arm_of(arm), tip, radius, approach); })
      .def("grasps", [](const Robot &r, const std::string &arm, const Eigen::Vector3d &tip, const std::string &shape,
                        const Eigen::Vector3d &center, const Eigen::Vector3d &size, double wall, std::optional<double> yaw,
                        std::optional<double> pitch, const std::vector<std::array<double, 3>> &bands) {
        py::list out;
        for (const auto &g : grasps(r, arm_of(arm), tip, {shape, center, size, wall, yaw, pitch, 0, bands}))
          out.append(py::dict("pose"_a = Eigen::Matrix4d(g.pose().matrix()), "point"_a = Eigen::Vector3d(g.point), "yaw"_a = g.yaw,
                              "pitch"_a = g.pitch, "back"_a = g.back, "line"_a = g.line, "width"_a = g.width, "leans"_a = g.leans));
        return out;
      }, "arm"_a, "tip"_a, "shape"_a, "center"_a, "size"_a, "wall"_a, "yaw"_a, "pitch"_a,
         "bands"_a = py::tuple());
  m.attr("GRIP_END_X") = GRIP_END_X;
  m.attr("PLAN_MARGIN") = PLAN_MARGIN;
  m.attr("PAD_EDGE") = PAD_EDGE;
}
