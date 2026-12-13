#include "bronchovo/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace bronchovo {

static constexpr double kPi = 3.14159265358979323846;
static double rad2deg(double r) { return r * 180.0 / kPi; }

Mat3 matmul(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += A[3 * i + k] * B[3 * k + j];
      C[3 * i + j] = s;
    }
  return C;
}

Mat3 transpose(const Mat3& A) {
  return {A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]};
}

Vec3 matvec(const Mat3& A, const Vec3& v) {
  return {A[0] * v[0] + A[1] * v[1] + A[2] * v[2], A[3] * v[0] + A[4] * v[1] + A[5] * v[2],
          A[6] * v[0] + A[7] * v[1] + A[8] * v[2]};
}

double det(const Mat3& A) {
  return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
         A[2] * (A[3] * A[7] - A[4] * A[6]);
}

double norm(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

Pose compose(const Pose& a, const Pose& b) {
  Pose c;
  c.R = matmul(a.R, b.R);
  Vec3 rt = matvec(a.R, b.t);
  for (int i = 0; i < 3; ++i) c.t[i] = rt[i] + a.t[i];
  return c;
}

Pose inverse(const Pose& a) {
  Pose b;
  b.R = transpose(a.R);
  Vec3 t = matvec(b.R, a.t);
  for (int i = 0; i < 3; ++i) b.t[i] = -t[i];
  return b;
}

Pose relative_motion(const Pose& Ti, const Pose& Tj) { return compose(inverse(Tj), Ti); }

Mat3 quat_to_rot(double x, double y, double z, double w) {
  double n = std::sqrt(x * x + y * y + z * z + w * w);
  x /= n; y /= n; z /= n; w /= n;
  return {1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),
          2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
          2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)};
}

Mat3 euler_xyz_deg_to_rot(double roll, double pitch, double yaw) {
  double a = roll * kPi / 180, b = pitch * kPi / 180, c = yaw * kPi / 180;
  Mat3 Rx{1, 0, 0, 0, std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a)};
  Mat3 Ry{std::cos(b), 0, std::sin(b), 0, 1, 0, -std::sin(b), 0, std::cos(b)};
  Mat3 Rz{std::cos(c), -std::sin(c), 0, std::sin(c), std::cos(c), 0, 0, 0, 1};
  return matmul(Rz, matmul(Ry, Rx));  // extrinsic x, then y, then z
}

// Symmetric 3x3 eigen-decomposition by cyclic Jacobi rotations.
static void jacobi_eig(Mat3 A, Vec3& w, Mat3& V) {
  V = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = A[1] * A[1] + A[2] * A[2] + A[5] * A[5];
    if (off < 1e-30) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        double apq = A[3 * p + q];
        if (std::fabs(apq) < 1e-300) continue;
        double app = A[3 * p + p], aqq = A[3 * q + q];
        double theta = (aqq - app) / (2 * apq);
        double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < 3; ++k) {  // A = J^T A J
          double akp = A[3 * k + p], akq = A[3 * k + q];
          A[3 * k + p] = c * akp - s * akq;
          A[3 * k + q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          double apk = A[3 * p + k], aqk = A[3 * q + k];
          A[3 * p + k] = c * apk - s * aqk;
          A[3 * q + k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          double vkp = V[3 * k + p], vkq = V[3 * k + q];
          V[3 * k + p] = c * vkp - s * vkq;
          V[3 * k + q] = s * vkp + c * vkq;
        }
      }
  }
  w = {A[0], A[4], A[8]};
}

void svd3(const Mat3& A, Mat3& U, Vec3& S, Mat3& V) {
  Mat3 AtA = matmul(transpose(A), A);
  Vec3 w;
  Mat3 Vr;
  jacobi_eig(AtA, w, Vr);
  int idx[3] = {0, 1, 2};
  std::sort(idx, idx + 3, [&](int a, int b) { return w[a] > w[b]; });
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r) V[3 * r + c] = Vr[3 * r + idx[c]];
  if (det(V) < 0)
    for (int r = 0; r < 3; ++r) V[3 * r + 2] = -V[3 * r + 2];
  Mat3 AV = matmul(A, V);
  for (int c = 0; c < 3; ++c) {
    Vec3 col{AV[c], AV[3 + c], AV[6 + c]};
    S[c] = norm(col);
  }
  // U columns: AV / sigma, completed to an orthonormal basis when rank deficient.
  Vec3 u[3];
  for (int c = 0; c < 3; ++c) u[c] = {AV[c], AV[3 + c], AV[6 + c]};
  auto normalize = [](Vec3& v) {
    double n = norm(v);
    for (auto& x : v) x /= n;
  };
  auto cross = [](const Vec3& a, const Vec3& b) {
    return Vec3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  };
  const double eps = 1e-12 * std::max(S[0], 1e-300);
  if (S[0] < 1e-300) {
    U = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    return;
  }
  normalize(u[0]);
  if (S[1] > eps) {
    normalize(u[1]);
  } else {
    Vec3 e = std::fabs(u[0][0]) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    u[1] = cross(u[0], e);
    normalize(u[1]);
  }
  Vec3 u2 = cross(u[0], u[1]);
  if (S[2] > eps) {
    normalize(u[2]);
    double sgn = (u2[0] * u[2][0] + u2[1] * u[2][1] + u2[2] * u[2][2]) >= 0 ? 1.0 : -1.0;
    for (int k = 0; k < 3; ++k) u[2][k] = sgn * u2[k];  // exactly orthogonal, same direction as A v_2
  } else {
    u[2] = u2;
  }
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r) U[3 * r + c] = u[c][r];
}

Similarity umeyama(const std::vector<Vec3>& src, const std::vector<Vec3>& dst, bool with_scale) {
  if (src.size() != dst.size() || src.empty()) throw std::invalid_argument("umeyama: size mismatch");
  const double n = static_cast<double>(src.size());
  Vec3 ms{0, 0, 0}, md{0, 0, 0};
  for (size_t k = 0; k < src.size(); ++k)
    for (int i = 0; i < 3; ++i) {
      ms[i] += src[k][i] / n;
      md[i] += dst[k][i] / n;
    }
  Mat3 C{};
  double var_s = 0;
  for (size_t k = 0; k < src.size(); ++k) {
    Vec3 a, b;
    for (int i = 0; i < 3; ++i) {
      a[i] = src[k][i] - ms[i];
      b[i] = dst[k][i] - md[i];
      var_s += a[i] * a[i] / n;
    }
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) C[3 * i + j] += b[i] * a[j] / n;
  }
  Mat3 U, V;
  Vec3 D;
  svd3(C, U, D, V);
  double d = (det(U) * det(V) < 0) ? -1.0 : 1.0;
  Mat3 S{1, 0, 0, 0, 1, 0, 0, 0, d};
  Similarity out;
  out.R = matmul(U, matmul(S, transpose(V)));
  out.s = with_scale ? (D[0] + D[1] + d * D[2]) / std::max(var_s, 1e-12) : 1.0;
  Vec3 Rm = matvec(out.R, ms);
  for (int i = 0; i < 3; ++i) out.t[i] = md[i] - out.s * Rm[i];
  return out;
}

double rotation_angle_deg(const Mat3& R) {
  double c = (R[0] + R[4] + R[8] - 1.0) / 2.0;
  return rad2deg(std::acos(std::clamp(c, -1.0, 1.0)));
}

double rotation_error_deg(const Mat3& R_est, const Mat3& R_true) {
  return rotation_angle_deg(matmul(R_est, transpose(R_true)));
}

double angle_between_deg(const Vec3& a, const Vec3& b) {
  double n = std::max(norm(a) * norm(b), 1e-12);
  double c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / n;
  return rad2deg(std::acos(std::clamp(c, -1.0, 1.0)));
}

RPE rpe(const std::vector<Pose>& Q, const std::vector<Pose>& P, int delta) {
  RPE r;
  const size_t n = std::min(Q.size(), P.size());
  if (n <= static_cast<size_t>(delta)) return r;
  std::vector<double> rot;
  double se = 0;
  for (size_t t = 0; t + delta < n; ++t) {
    Pose dQ = compose(inverse(Q[t]), Q[t + delta]);
    Pose dP = compose(inverse(P[t]), P[t + delta]);
    Pose E = compose(inverse(dQ), dP);
    se += E.t[0] * E.t[0] + E.t[1] * E.t[1] + E.t[2] * E.t[2];
    rot.push_back(rotation_angle_deg(E.R));
  }
  const double m = static_cast<double>(rot.size());
  r.trans_rmse = std::sqrt(se / m);
  for (double x : rot) r.rot_mean += x / m;
  for (double x : rot) r.rot_std += (x - r.rot_mean) * (x - r.rot_mean) / m;
  r.rot_std = std::sqrt(r.rot_std);
  return r;
}

double ate_rmse(const std::vector<Pose>& Q, const std::vector<Pose>& P) {
  const size_t n = std::min(Q.size(), P.size());
  std::vector<Vec3> src, dst;
  for (size_t k = 0; k < n; ++k) {
    src.push_back(P[k].t);
    dst.push_back(Q[k].t);
  }
  Similarity S = umeyama(src, dst, true);
  double se = 0;
  for (size_t k = 0; k < n; ++k) {
    Vec3 p = matvec(S.R, P[k].t);
    for (int i = 0; i < 3; ++i) p[i] = S.s * p[i] + S.t[i];
    // F = Q^-1 (S P): its translation is R_Q^T (p - t_Q).
    Vec3 d{p[0] - Q[k].t[0], p[1] - Q[k].t[1], p[2] - Q[k].t[2]};
    Vec3 f = matvec(transpose(Q[k].R), d);
    se += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
  }
  return std::sqrt(se / static_cast<double>(n));
}

std::vector<double> success_curve(const std::vector<double>& rot_err, const std::vector<double>& trans_err,
                                  const std::vector<double>& thresholds) {
  std::vector<double> out;
  const double n = static_cast<double>(std::max<size_t>(rot_err.size(), 1));
  for (double th : thresholds) {
    size_t c = 0;
    for (size_t k = 0; k < rot_err.size(); ++k) {
      double e = std::max(rot_err[k], trans_err[k]);
      if (!std::isnan(e) && e < th) ++c;
    }
    out.push_back(100.0 * static_cast<double>(c) / n);
  }
  return out;
}

std::vector<Pose> load_trajectory(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<Pose> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    double fr, x, y, z, qx, qy, qz, qw;
    if (!(ss >> fr >> x >> y >> z >> qx >> qy >> qz >> qw)) continue;
    Pose p;
    p.R = quat_to_rot(qx, qy, qz, qw);
    p.t = {x, y, z};
    out.push_back(p);
  }
  return out;
}

}  // namespace bronchovo
