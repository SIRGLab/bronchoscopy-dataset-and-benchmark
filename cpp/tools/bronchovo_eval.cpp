// Command-line trajectory evaluation (IROS 2023 metrics).
//   bronchovo_eval <ground_truth.txt> <estimate.txt>
// Both files hold rows "frame x y z qx qy qz qw".
#include <cstdio>
#include <exception>

#include "bronchovo/metrics.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s ground_truth.txt estimate.txt\n", argv[0]);
    return 2;
  }
  try {
    auto Q = bronchovo::load_trajectory(argv[1]);
    auto P = bronchovo::load_trajectory(argv[2]);
    auto r = bronchovo::rpe(Q, P, 1);
    double ate = bronchovo::ate_rmse(Q, P);
    std::printf("{\"frames\": %zu, \"ate_rmse\": %.10g, \"rpe_trans_rmse\": %.10g, "
                "\"rpe_rot_mean\": %.10g, \"rpe_rot_std\": %.10g}\n",
                Q.size() < P.size() ? Q.size() : P.size(), ate, r.trans_rmse, r.rot_mean, r.rot_std);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
