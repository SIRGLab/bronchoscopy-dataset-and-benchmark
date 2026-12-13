#include <cmath>
#include <cstdio>
#include <random>

#include "bronchovo/metrics.hpp"

using namespace bronchovo;

static int failures = 0;
#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);     \
      ++failures;                                                     \
    }                                                                 \
  } while (0)

static Mat3 random_rot(std::mt19937& g) {
  std::normal_distribution<double> n(0, 1);
  return quat_to_rot(n(g), n(g), n(g), n(g));
}

int main() {
  std::mt19937 g(7);
  std::uniform_real_distribution<double> u(-1, 1);

  // SVD reconstructs random matrices, including rank-deficient ones.
  for (int trial = 0; trial < 500; ++trial) {
    Mat3 A;
    for (auto& a : A) a = u(g);
    if (trial % 5 == 0) for (int c = 0; c < 3; ++c) A[6 + c] = 2 * A[c] - A[3 + c];
    Mat3 U, V;
    Vec3 S;
    svd3(A, U, S, V);
    Mat3 US{};
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) US[3 * r + c] = U[3 * r + c] * S[c];
    Mat3 B = matmul(US, transpose(V));
    double err = 0;
    for (int k = 0; k < 9; ++k) err = std::fmax(err, std::fabs(A[k] - B[k]));
    if (!(err < 1e-9)) std::printf("trial %d err %g S %g %g %g\n", trial, err, S[0], S[1], S[2]);
    CHECK(err < 1e-9);
    CHECK(S[0] >= S[1] && S[1] >= S[2] && S[2] >= -1e-12);
  }

  // Umeyama recovers a known similarity.
  {
    Mat3 R = random_rot(g);
    double s = 2.5;
    Vec3 t{10, -3, 4};
    std::vector<Vec3> src, dst;
    for (int k = 0; k < 50; ++k) {
      Vec3 p{u(g) * 20, u(g) * 20, u(g) * 20};
      Vec3 q = matvec(R, p);
      src.push_back(p);
      dst.push_back({s * q[0] + t[0], s * q[1] + t[1], s * q[2] + t[2]});
    }
    Similarity S = umeyama(src, dst, true);
    CHECK(std::fabs(S.s - s) < 1e-9);
    CHECK(rotation_error_deg(S.R, R) < 1e-6);
    CHECK(norm({S.t[0] - t[0], S.t[1] - t[1], S.t[2] - t[2]}) < 1e-8);
  }

  // A trajectory equal to the ground truth up to a similarity has zero ATE,
  // and the identical trajectory has zero RPE.
  {
    std::vector<Pose> Q, P;
    Pose T;
    Mat3 Ra = random_rot(g);
    for (int k = 0; k < 200; ++k) {
      Pose step;
      step.R = euler_xyz_deg_to_rot(u(g) * 2, u(g) * 2, u(g) * 2);
      step.t = {u(g), u(g), 1.0};
      T = compose(T, step);
      Q.push_back(T);
      Pose p;
      p.R = matmul(Ra, T.R);
      Vec3 rt = matvec(Ra, T.t);
      p.t = {0.5 * rt[0] + 3, 0.5 * rt[1] - 1, 0.5 * rt[2] + 7};
      P.push_back(p);
    }
    CHECK(ate_rmse(Q, P) < 1e-8);
    RPE r = rpe(Q, Q, 1);
    CHECK(r.trans_rmse < 1e-12 && r.rot_mean < 1e-5);
  }

  // Angular errors.
  {
    Mat3 R = euler_xyz_deg_to_rot(0, 0, 30);
    CHECK(std::fabs(rotation_angle_deg(R) - 30) < 1e-9);
    CHECK(std::fabs(angle_between_deg({1, 0, 0}, {0, 2, 0}) - 90) < 1e-9);
    auto c = success_curve({1, 10, NAN}, {2, 3, 1}, {5, 20});
    CHECK(std::fabs(c[0] - 100.0 / 3) < 1e-9 && std::fabs(c[1] - 200.0 / 3) < 1e-9);
  }

  if (failures == 0) std::printf("all C++ tests passed\n");
  return failures == 0 ? 0 : 1;
}
