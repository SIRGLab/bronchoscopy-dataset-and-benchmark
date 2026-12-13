// bronchovo: C++ implementation of the bronchoscopy VO / pose-estimation metrics.
//
//  * SE(3) algebra, quaternions, closed-form 3x3 SVD (Jacobi)
//  * Kabsch-Umeyama similarity alignment (EM-camera calibration, ATE alignment)
//  * IROS 2023: RPE eq. (2)-(3), ATE eq. (4)-(5)
//  * JMRR 2024: rotation / translation-direction angular errors eq. (3)-(4),
//    success rate over thresholds
//
// Header-only declarations; implementation in src/metrics.cpp.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace bronchovo {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;  // row-major

struct Pose {
  Mat3 R{1, 0, 0, 0, 1, 0, 0, 0, 1};
  Vec3 t{0, 0, 0};
};

// --- basic algebra ---------------------------------------------------------
Mat3 matmul(const Mat3& A, const Mat3& B);
Mat3 transpose(const Mat3& A);
Vec3 matvec(const Mat3& A, const Vec3& v);
double det(const Mat3& A);
double norm(const Vec3& v);

Pose compose(const Pose& a, const Pose& b);  // a * b
Pose inverse(const Pose& a);
Pose relative_motion(const Pose& Ti, const Pose& Tj);  // inv(Tj) * Ti

Mat3 quat_to_rot(double qx, double qy, double qz, double qw);
Mat3 euler_xyz_deg_to_rot(double roll, double pitch, double yaw);  // extrinsic x-y-z

// --- SVD and alignment -----------------------------------------------------
// A = U diag(S) V^T with U, V orthogonal and S sorted descending.
void svd3(const Mat3& A, Mat3& U, Vec3& S, Mat3& V);

struct Similarity {
  double s = 1.0;
  Mat3 R{1, 0, 0, 0, 1, 0, 0, 0, 1};
  Vec3 t{0, 0, 0};
};
// dst ~ s R src + t in the least-squares sense.
Similarity umeyama(const std::vector<Vec3>& src, const std::vector<Vec3>& dst, bool with_scale = true);

// --- metrics ---------------------------------------------------------------
double rotation_angle_deg(const Mat3& R);
double rotation_error_deg(const Mat3& R_est, const Mat3& R_true);
double angle_between_deg(const Vec3& a, const Vec3& b);

struct RPE {
  double trans_rmse = 0, rot_mean = 0, rot_std = 0;
};
RPE rpe(const std::vector<Pose>& Q, const std::vector<Pose>& P, int delta = 1);
double ate_rmse(const std::vector<Pose>& Q, const std::vector<Pose>& P);

// Percentage of pairs with max(rot, trans) error below each threshold; NaN counts as failure.
std::vector<double> success_curve(const std::vector<double>& rot_err, const std::vector<double>& trans_err,
                                  const std::vector<double>& thresholds);

// --- I/O ---------------------------------------------------------------------
// Rows "frame x y z qx qy qz qw" (IROS ground-truth / TUM-like trajectories).
std::vector<Pose> load_trajectory(const std::string& path);

}  // namespace bronchovo
