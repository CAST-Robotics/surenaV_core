#include "RobotManager.h"
#include "OfflineTrajectoryCsv.h"
#include <sensor_msgs/JointState.h>
#include <ros/topic.h>
#include <urdf/model.h>
#include <algorithm>
#include <unordered_map>
#include <chrono>
#include <thread>
#include <limits>
#include <cstdint>

// Open-loop reference playback. Existing calibration is an operational prerequisite.
bool RobotManager::playJointTrajectoryCallback(
    robot_manager::PlayJointTrajectory::Request& req,
    robot_manager::PlayJointTrajectory::Response& res) {
    res.success = false;
    static std::mutex replay_mutex;
    std::unique_lock<std::mutex> replay_lock(replay_mutex, std::try_to_lock);
    if (!replay_lock.owns_lock()) {
        res.message = "Offline replay already active";
        return true;
    }
    const bool hardware = !simulation;
    if (hardware == ros::Time::isSimTime()) {
        res.message = "Gazebo needs simulation time; hardware needs wall time";
        return true;
    }
    ros::NodeHandle private_nh("~");
    std::vector<double> qc_min, qc_max;
    bool qc_limits_configured = false;
    if (hardware) {
        // Existing joint workspace limits are always checked below. Optional
        // calibrated motor bounds must be supplied as a complete pair.
        const bool has_min = private_nh.hasParam("acrobatic_qc_min");
        const bool has_max = private_nh.hasParam("acrobatic_qc_max");
        if (has_min || has_max) {
            if (!private_nh.getParam("acrobatic_qc_min", qc_min) ||
                !private_nh.getParam("acrobatic_qc_max", qc_max) ||
                qc_min.size() != 29 || qc_max.size() != 29) {
                res.message = "Invalid 29-channel QC min/max bounds";
                return true;
            }
            for (size_t j = 0; j < 29; ++j) {
                if (!std::isfinite(qc_min[j]) || !std::isfinite(qc_max[j]) ||
                    qc_min[j] > qc_max[j] ||
                    qc_min[j] < std::numeric_limits<int32_t>::min() ||
                    qc_max[j] > std::numeric_limits<int32_t>::max()) {
                    res.message = "Invalid QC min/max bounds";
                    return true;
                }
            }
            qc_limits_configured = true;
        }
    }

    std::unique_lock<std::mutex> command_lock(
    command_mutex_, std::try_to_lock);

    if (!command_lock.owns_lock()) {
        res.success = false;
        res.message = "RobotManager busy";
        return true;
    }
    size_t sent = 0;
    bool hardware_buffers_touched = false;
    try {
        using namespace offline_trajectory;
        const auto samples = load(req.csv_path);
        const auto& names = jointNames();
        if (hardware) {
            // Same position bounds as the repository's surenaV.urdf, without
            // requiring robot_description on the parameter server. These are
            // model bounds, not independently verified hardware limits.
            // The calibrated GaitManager::checkAngle() also checks all 12 legs below.
            constexpr double lower = -1.57;
            constexpr double upper = 1.57;
            for (const auto& sample : samples) {
                for (size_t j = 0; j < names.size(); ++j) {
                    const double q = sample.q[j];
                    if (!std::isfinite(q) || q < lower - 1e-7 || q > upper + 1e-7)
                        throw std::runtime_error("Joint position limit: " + names[j]);
                }
            }
        } else {
            urdf::Model model;
            if (!model.initParam("/robot_description")) throw std::runtime_error("Missing/invalid robot_description");
            for (size_t j = 0; j < names.size(); ++j) {
                const auto joint = model.getJoint(names[j]);
                if (!joint || !joint->limits || joint->type != urdf::Joint::REVOLUTE)
                    throw std::runtime_error("Missing revolute joint limits: " + names[j]);
                const auto& lim = *joint->limits;
                if (!std::isfinite(lim.lower) || !std::isfinite(lim.upper) ||
                    lim.lower > lim.upper ||
                    (!std::isfinite(lim.velocity) || lim.velocity <= 0))
                    throw std::runtime_error("Invalid URDF joint limits: " + names[j]);
                for (size_t k = 0; k < samples.size(); ++k) {
                    const double q = samples[k].q[j];
                    if (q < lim.lower - 1e-7 || q > lim.upper + 1e-7)
                        throw std::runtime_error("Joint position limit: " + names[j]);
                    if (k && std::abs(q - samples[k-1].q[j]) /
                        (samples[k].time - samples[k-1].time) > lim.velocity + 1e-7)
                        throw std::runtime_error("Joint velocity limit: " + names[j]);
                }
            }
        }
        if (hardware) {
            // Operational prerequisite: complete the original SURENA homing
            // procedure in this RobotManager instance before hardware replay.
            // No changes to home(), qcInitial() or encoder calibration.
            // No wait for new encoder or physical joint-state messages here.
            // The existing converter still reads cached encoder data and homeOffset_.
            // A cold start without valid cached data is not a calibrated QC test.
            // Validate the entire reference before touching the command buffers.
            for (const auto& sample : samples) {
                for (int j = 0; j < 12; ++j) {
                    double difference = 0.0;
                    if (!gait_manager_->checkAngle(j, sample.q[j], difference))
                        throw std::runtime_error("Gait workspace limit: " + names[j]);
                }
                for (size_t j = 23; j < 29; ++j)
                    if (std::abs(sample.q[j]) > 1e-9)
                        throw std::runtime_error("Hardware replay currently requires neutral wrists");
                for (int side = 0; side < 2; ++side) {
                    const int j = 6 * side;
                    double yaw = 0.0, inner = 0.0, outer = 0.0;
                    gait_manager_->yawMechanism(yaw, sample.q[j], 0.03435, 0.088, side != 0);
                    gait_manager_->ankleMechanism(inner, outer, sample.q[j+4], sample.q[j+5], side != 0);
                    if (!std::isfinite(yaw) || !std::isfinite(inner) || !std::isfinite(outer))
                        throw std::runtime_error("Invalid gait mechanism reference");
                }
            }
            for (size_t j = 0; j < 29; ++j)
                if (std::abs(samples.front().q[j]) > 1e-6 ||
                    std::abs(samples.back().q[j]) > 1e-6)
                    throw std::runtime_error("Hardware replay requires a home-to-home reference");
            for (size_t k = 1; k < samples.size(); ++k)
                if (std::abs(samples[k].time - samples[k-1].time - 0.005) > 1e-6)
                    throw std::runtime_error("Hardware replay requires 200 Hz reference samples");
        } else if (combined_gazebo_pub_.getNumSubscribers() == 0) {
            throw std::runtime_error("No Gazebo bridge subscriber");
        }
        if (!hardware) {
            const auto state = ros::topic::waitForMessage<sensor_msgs::JointState>(
                "/surenaV/joint_states", *nh_, ros::Duration(3.0));
            if (!state || state->name.size() != state->position.size() ||
                state->name.size() != state->velocity.size())
                throw std::runtime_error("No complete joint state; unpause Gazebo and verify standing");
            const auto now = ros::Time::now();
            if (now.isZero() || state->header.stamp.isZero() ||
                std::abs((now-state->header.stamp).toSec()) > 0.2)
                throw std::runtime_error("Joint state timestamp is stale or invalid");
            std::unordered_map<std::string, size_t> index;
            for (size_t i = 0; i < state->name.size(); ++i) index.emplace(state->name[i], i);
            for (size_t j = 0; j < names.size(); ++j) {
                const auto it = index.find(names[j]);
                if (it == index.end()) throw std::runtime_error("Missing joint state: " + names[j]);
                const size_t i = it->second;
                if (!std::isfinite(state->position[i]) || !std::isfinite(state->velocity[i]) ||
                    std::abs(state->position[i] - samples.front().q[j]) > 0.02 ||
                    std::abs(state->velocity[i]) > 0.05)
                    throw std::runtime_error("Initial joint state not stationary/near reference: " + names[j]);
            }
        }
        if (hardware) {
            // No simultaneous scenario, homing, keyboard or hand requests are
            // permitted. The original publisher is void/try-lock based; this
            // branch does not claim delivery acknowledgement or a safety stop.
            // External protective stop and fall arrest must already be verified.
            // Start the monotonic schedule only after completing preflight.
            const auto start = std::chrono::steady_clock::now();
            for (size_t k = 0; k < samples.size(); ++k) {
                const auto& sample = samples[k];
                const auto target = start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(sample.time));
                std::this_thread::sleep_until(target);
                if (!ros::ok() ||
                    std::chrono::steady_clock::now() - target >= std::chrono::milliseconds(5))
                    throw std::runtime_error("Hardware replay interrupted or missed deadline; use existing protective stop");
                const double* gait_qc = gait_manager_->getGaitMotorCommands();
                const auto fingers = hand_manager_->getFingerMotorCommands();
                if (gait_qc[12] != 0.0 || gait_qc[16] != 0.0 ||
                    fingers.size() != 8 || fingers[6] != 0.0 || fingers[7] != 0.0)
                    throw std::runtime_error("Existing arm swing/finger command not idle");
                // These existing converters update shared command buffers. An
                // external command-exclusion/protective-stop procedure must be
                // in force throughout replay, including after any fault. No
                // automatic rollback, homing or recovery is performed here.
                hardware_buffers_touched = true;
                double legs[12];
                std::copy_n(sample.q.begin(), 12, legs);
                if (!gait_manager_->computeLowerLimbJointMotion(legs, static_cast<int>(k)))
                    throw std::runtime_error("Lower-limb conversion failed");
                gait_manager_->sendGaitMotorCommands();
                const auto& q = sample.q;
                Eigen::VectorXd right(7), left(7);
                right << q[12], q[13], q[14], q[15], q[23], q[24], q[25];
                left  << q[16], q[17], q[18], q[19], q[26], q[27], q[28];
                const Eigen::Vector3d head(-q[20], -q[21], -q[22]);
                hand_manager_->sendHandMotorCommands(right, left, head);
                hand_manager_->sendHeadMotorCommands(head);
                // Screen the exact values consumed by the existing publisher.
                gait_qc = gait_manager_->getGaitMotorCommands();
                const auto hand_qc = hand_manager_->getHandMotorCommands();
                const auto head_qc = hand_manager_->getHeadMotorCommands();
                if (hand_qc.size() != 29 || head_qc.size() != 3)
                    throw std::runtime_error("Invalid converted command arrays");
                for (size_t j = 0; j < 29; ++j) {
                    const double v = j < 12 ? gait_qc[j] :
                        (j >= 20 && j < 23 ? head_qc[j-20] : hand_qc[j]);
                    if (!std::isfinite(v) ||
                        v < std::numeric_limits<int32_t>::min() ||
                        v > std::numeric_limits<int32_t>::max() ||
                        (qc_limits_configured && (v < qc_min[j] || v > qc_max[j])))
                        throw std::runtime_error("QC min/max check failed: " + names[j]);
                }
                // The original function acquires command_mutex_ itself.
                // Release only around that call, then reacquire for conversion.
                command_lock.unlock();
                publishCombinedMotorCommands();
                ++sent; // attempts, not confirmed transmissions
                if (!command_lock.try_lock())
                    throw std::runtime_error("Command publisher contention; use existing protective stop");
            }
            res.success = true;
            res.message = "Hardware QC publish attempts: " + std::to_string(sent) +
                "; delivery and dynamic stability not verified";
            ROS_INFO("%s", res.message.c_str());
            return true;
        }
        // Startup check only, no sensor feedback used to alter commands.
        // Verify clock advances before publishing the first command.
        const ros::Time clock_before = ros::Time::now();
        const ros::WallTime deadline = ros::WallTime::now() + ros::WallDuration(3.0);
        while (ros::ok() && ros::Time::now() <= clock_before && ros::WallTime::now() < deadline)
            ros::WallDuration(0.001).sleep();
        if (!ros::ok() || ros::Time::now() <= clock_before)
            throw std::runtime_error("Simulation clock not advancing");
        const ros::Time start = ros::Time::now();
        ros::Time last = start;
        for (const auto& sample : samples) {
            const ros::Time target = start + ros::Duration(sample.time);
            const ros::WallTime timeout = ros::WallTime::now() + ros::WallDuration(3.0);
            while (ros::ok()) {
                const ros::Time t = ros::Time::now();
                if (t < last) throw std::runtime_error("Simulation clock reset");
                last = t;
                if (t >= target) break;
                if (ros::WallTime::now() >= timeout) throw std::runtime_error("Simulation clock stopped or stalled");
                ros::WallDuration(0.0005).sleep();
            }
            if (!ros::ok() || combined_gazebo_pub_.getNumSubscribers() == 0)
                throw std::runtime_error("ROS shutdown or bridge disconnected");
            if ((ros::Time::now() - target).toSec() > 0.05)
                throw std::runtime_error("Trajectory timing overrun; do not burst delayed commands");
            combined_gazebo_command_msg_.data = sample.q;
            combined_gazebo_pub_.publish(combined_gazebo_command_msg_);
            ++sent;
        }
        res.success = true;
        res.message = "Published " + std::to_string(sent) + " samples; dynamic stability not verified";
        ROS_INFO("%s", res.message.c_str());
    } catch (const std::exception& e) {
        res.message = std::string(e.what()) + (hardware ? "; QC publish attempts: " : "; samples sent: ") + std::to_string(sent);
        if (hardware && hardware_buffers_touched)
            res.message += "; command buffers may have changed: use the existing validated protective stop; do not resume other motion services until checked";
        ROS_ERROR("%s", res.message.c_str());
        // Never jump to home after an interrupted trajectory. Reset simulation if needed.
    }
    return true;
}
