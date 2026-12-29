// Compares the optimizer's gradient with finite differences. Usage: x1_gradient <assets>
#include "x1_core/motion.hpp"

#include <chrono>
#include <cstdio>
#include <random>

using namespace x1;

static Box box(const std::string &name, Eigen::Vector3d center, Eigen::Vector3d half, bool cylinder = false) {
  Box b;
  b.name = name;
  b.center = {center};
  b.axes = {Eigen::Matrix3d::Identity()};
  b.half = half;
  b.cylinder = cylinder;
  return b;
}

int main(int, char **argv) {
  const Robot robot(argv[1]);
  World world;
  world.table = box("table", {0.716, 0, 0.085}, {0.35, 0.74, 0.04});
  world.objects = {box("O1", {0.69, 0.33, 0.225}, {0.034, 0.034, 0.1}, true), box("O2", {0.70, -0.32, 0.17}, {0.035, 0.035, 0.045}, true)};
  for (int i = 0; i < 6; ++i)
    world.fixtures.push_back(box("wall", {0.60, 0.20 + 0.01 * i, 0.20}, {0.005, 0.005, 0.06}));
  world.obstacles = std::make_shared<const Cloud>(Points(0, 3));
  world.stroke = 0.0975;
  Row row;
  row << 0, 0.05, -0.10, 0.05, 0, 0, 1, 0, 0.05, -0.10, 0.05, 0, 0, 1;
  const Eigen::Vector3d tip(0.135, 0, 0);
  double worst = 0;
  for (const bool both : {false, true}) {
    std::vector<int> arms{LEFT};
    if (both)
      arms.push_back(RIGHT);
    const Model model(robot, world, row, arms, {{LEFT, "O1"}, {RIGHT, "O2"}});
    Problem p{model, tip, Config(6 * arms.size()), {}, {}, {}, {}, FREE_SPEED, 0.02, {}};
    Config entry(6 * arms.size());
    for (size_t n = 0; n < arms.size(); ++n) {
      p.start.segment<6>(6 * n) = row.segment<6>(7 * arms[n]);
      Grasp g;
      g.pivot = world.objects[arms[n]].center[0];
      g.back = 0.01;
      g.at << (n ? -0.2 : 0.2), 0.1, 0.01;
      g.low << -0.8, 0, 0;
      g.high << 0.8, 0.4, 0.03;
      g.target = &world.objects[arms[n]];
      g.ahead = 0.08;
      Ending e;
      e.grasp = g;
      e.length = 0.13;
      e.joints = inverse(model.chain(n), p.start.segment<6>(6 * n), g.pose(g.at), tip).at(0);
      e.entry = e.joints;
      for (int k = 1; k <= 26; ++k)
        refine(model.chain(n), tip, g.pose(g.at, 0.005 * k), e.entry);
      entry.segment<6>(6 * n) = e.entry;
      p.ends.push_back(e);
    }
    p.route = {p.start, entry};
    Optimizer opt(p);
    std::mt19937 random(3);
    std::normal_distribution<double> noise(0, 0.03);
    for (int trial = 0; trial < 6; ++trial) {
      Eigen::VectorXd x = opt.initial(), g, unused;
      for (auto &v : x)
        v += trial ? noise(random) : 0;
      const double f = opt.evaluate(x, g);
      const auto begin = std::chrono::steady_clock::now();
      for (int i = 0; i < 20; ++i)
        opt.evaluate(x, g);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / 20;
      double error = 0;
      int at = 0;
      for (int i = 0; i < x.size(); ++i) {
        Eigen::VectorXd y = x;
        constexpr double h = 1e-6;
        y[i] += h;
        const double hi = opt.evaluate(y, unused);
        y[i] -= 2 * h;
        const double d = (hi - opt.evaluate(y, unused)) / (2 * h);
        if (std::abs(d - g[i]) > error)
          error = std::abs(d - g[i]), at = i;
      }
      const double relative = error / g.cwiseAbs().maxCoeff();
      worst = std::max(worst, relative);
      std::printf("arms %zu trial %d cost %.3f variables %ld evaluate %.0f us, largest error %.2e at %d (relative %.1e)\n", arms.size(),
                  trial, f, long(x.size()), us, error, at, relative);
    }
  }
  return worst < 1e-3 ? 0 : 1;
}
