#ifndef OFFLINE_TRAJECTORY_CSV_H
#define OFFLINE_TRAJECTORY_CSV_H

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace offline_trajectory {
inline const std::vector<std::string>& jointNames() {
    static const std::vector<std::string> names = {
        "r_hip_yaw_joint",
        "r_hip_roll_joint",
        "r_hip_pitch_joint",
        "r_knee_joint",
        "r_ankle_pitch_joint",
        "r_ankle_roll_joint",
        "l_hip_yaw_joint",
        "l_hip_roll_joint",
        "l_hip_pitch_joint",
        "l_knee_joint",
        "l_ankle_pitch_joint",
        "l_ankle_roll_joint",
        "r_arm_pitch_joint",
        "r_arm_roll_joint",
        "r_elbow_pitch_joint",
        "r_forearm_roll_joint",
        "l_arm_pitch_joint",
        "l_arm_roll_joint",
        "l_elbow_pitch_joint",
        "l_forearm_roll_joint",
        "head_roll_joint",
        "head_pitch_joint",
        "head_yaw_joint",
        "r_forearm_link_joint",
        "r_hand_roll_joint",
        "r_hand_pitch_joint",
        "l_forearm_link_joint",
        "l_hand_roll_joint",
        "l_hand_pitch_joint"
    };
    return names;
}
struct Sample { double time; std::vector<double> q; };
inline std::vector<std::string> split(std::string line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line.back() == ',') throw std::runtime_error("Empty CSV field");
    std::vector<std::string> cells;
    std::istringstream input(line);
    std::string cell;
    while (std::getline(input, cell, ',')) cells.push_back(cell);
    return cells;
}
inline double number(const std::string& s) {
    size_t n = 0;
    const double v = std::stod(s, &n);
    if (n != s.size() || !std::isfinite(v)) throw std::runtime_error("Invalid numeric field");
    return v;
}
inline std::vector<Sample> load(const std::string& path) {
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("Cannot open/read CSV: " + path);
    auto expected = jointNames();
    expected.insert(expected.begin(), "time");
    if (split(line) != expected) throw std::runtime_error("CSV header must match exact Gazebo bridge joint order");
    std::vector<Sample> result;
    while (std::getline(input, line)) {
        if (result.size() >= 120001) throw std::runtime_error("Too many trajectory samples");
        const auto cells = split(line);
        if (cells.size() != expected.size()) throw std::runtime_error("Expected time and 29 joint positions");
        Sample s;
        s.time = number(cells[0]);
        for (size_t j = 1; j < cells.size(); ++j) s.q.push_back(number(cells[j]));
        if (result.empty()) {
            if (std::abs(s.time) > 1e-9) throw std::runtime_error("Trajectory must start at t=0");
        } else {
            const double dt = s.time - result.back().time;
            if (dt < 0.004999 || dt > 0.100001) throw std::runtime_error("Time spacing must be 5-100 ms (200 Hz maximum)");
        }
        if (s.time > 600.0) throw std::runtime_error("Trajectory longer than 600 s");
        result.push_back(s);
    }
    if (result.size() < 2) throw std::runtime_error("At least two samples required");
    return result;
}
} // namespace offline_trajectory
#endif
