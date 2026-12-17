#pragma once
#ifndef FINGER_CONTROL_H
#define FINGER_CONTROL_H

#include <ros/ros.h>
#include <ros/package.h>
#include <std_msgs/Int32MultiArray.h>
#include <std_msgs/Empty.h>
#include <array>
#include <vector>
#include <string>
#include <fstream>
#include <map>
#include <mutex>
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <thread>

using namespace std;
using json = nlohmann::json;

// Finger Motor Data Structure: 29 + 0-4 Right Hand motor commands + 5-9 Left Hand motor commands
// 0: close , 180: open

// Hand selection enum
enum class HandSelection {
    RIGHT_HAND = 0,
    LEFT_HAND = 1,
};

struct FingerScenario {
    std::string name;
    std::vector<uint8_t> target_positions;   // 0-180
    
    FingerScenario() {
        target_positions.resize(5, 0);
    }
};

class FingerControl {
public:
    FingerControl(ros::NodeHandle* nh);
    
    // Scenario management
    bool executeScenario(const std::string& name, HandSelection hand = HandSelection::RIGHT_HAND);
    
    // Direct control
    bool setDirectControl(const std::vector<uint8_t>& target_positions,
                          HandSelection hand = HandSelection::RIGHT_HAND);
    
    // Utility method to convert string to HandSelection
    static HandSelection stringToHandSelection(const std::string& hand_str);

    const std::vector<double>& getFingerCommands() const;

    std::vector<double> finger_commands_ = std::vector<double>(10);

private:
    double mapFingerPosition(int motor_index, int normalized_position) const;

    ros::NodeHandle* nh_;
    ros::Publisher publish_trigger_pub_;

    std::map<std::string, FingerScenario> scenarios_;
    std::mutex scenarios_mutex_;
    std::array<int, 10> normalized_positions_ = {{90, 90, 90, 90, 90, 90, 90, 90, 90, 90}};

    // Motors 0-4: right hand. Motors 5-9: left hand.
    // Store numeric min/max; use -1 when closed is at max and open is at min.
    std::array<double, 10> motor_min_positions_ = {{70, 0, 0, 0, 0, 10, 0, 10, 20, 40}};
    std::array<double, 10> motor_max_positions_ = {{180, 180, 180, 120, 180, 100, 120, 170, 130, 180}};
    std::array<int, 10> motor_directions_ = {{1, 1, 1, -1, -1, -1, -1, -1, 1, 1}};
};

#endif // FINGER_CONTROL_H
