#include "RobotManager.h"
#include "OfflineTrajectoryCsv.h"
#include <sensor_msgs/JointState.h>
#include <ros/topic.h>
#include <urdf/model.h>
#include <algorithm>
#include <unordered_map>

// Simulation only. Reference playback, not a balance controller.
bool RobotManager::playJointTrajectoryCallback(
    robot_manager::PlayJointTrajectory::Request& req,
    robot_manager::PlayJointTrajectory::Response& res) {
    res.success = false;
    if (!simulation || !ros::Time::isSimTime()) {
        res.message = "Playback requires RobotManager simulation=true and /use_sim_time=true";
        return true;
    }
    
    std::unique_lock<std::mutex> command_lock(
    command_mutex_, std::try_to_lock);

    if (!command_lock.owns_lock()) {
        res.success = false;
        res.message = "RobotManager busy";
        return true;
    }
    size_t sent = 0;
    try {
        using namespace offline_trajectory;
        const auto samples = load(req.csv_path);
        const auto& names = jointNames();
        urdf::Model model;
        if (!model.initParam("/robot_description")) throw std::runtime_error("Missing/invalid robot_description");
        for (size_t j = 0; j < names.size(); ++j) {
            const auto joint = model.getJoint(names[j]);
            if (!joint || !joint->limits || joint->type != urdf::Joint::REVOLUTE)
                throw std::runtime_error("Missing revolute joint limits: " + names[j]);
            const auto& lim = *joint->limits;
            if (!std::isfinite(lim.lower) || !std::isfinite(lim.upper) ||
                !std::isfinite(lim.velocity) || lim.lower > lim.upper || lim.velocity <= 0)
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
        if (combined_gazebo_pub_.getNumSubscribers() == 0)
            throw std::runtime_error("No Gazebo bridge subscriber");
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
        res.message = std::string(e.what()) + "; samples sent: " + std::to_string(sent);
        ROS_ERROR("%s", res.message.c_str());
        // Never jump to home after an interrupted trajectory. Reset simulation if needed.
    }
    return true;
}
