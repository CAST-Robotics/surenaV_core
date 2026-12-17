#include "FingerControl.h"

// Finger Motor Data Structure: 29 + 0-4 Right Hand motor commands + 5-9 Left Hand motor commands
// 0: close , 180: open

FingerControl::FingerControl(ros::NodeHandle* nh) : nh_(nh) {
    for (int i = 0; i < 10; ++i) {
        finger_commands_[i] = mapFingerPosition(i, normalized_positions_[i]);
    }

    // Initialize ROS communication
    publish_trigger_pub_ = nh->advertise<std_msgs::Empty>("robot_manager/publish_trigger", 1);
    
    // Load scenarios from JSON file
    std::string scenarios_path = ros::package::getPath("hand_planner") + "/config/finger_scenarios.json";
    std::ifstream fr(scenarios_path);
    json scenarios_json = json::parse(fr);
    
    for (auto& [name, scenario_data] : scenarios_json["scenarios"].items()) {
        FingerScenario scenario;
        scenario.name = name;
        scenario.target_positions = scenario_data["target_positions"].get<std::vector<uint8_t>>();
        scenarios_[name] = scenario;
    }
}

bool FingerControl::executeScenario(const std::string& name, HandSelection hand) {
    ros::Rate rate_(200);
    std::lock_guard<std::mutex> lock(scenarios_mutex_);
    auto it = scenarios_.find(name);
    if (it == scenarios_.end()) {
        ROS_ERROR("Scenario '%s' not found", name.c_str());
        return false;
    }
    const FingerScenario& scenario = it->second;
    bool success = setDirectControl(scenario.target_positions, hand);
    return success;
}

bool FingerControl::setDirectControl(const std::vector<uint8_t>& target_positions, HandSelection hand) {
    ros::Rate rate_(200);
    // Validate input sizes
    if (target_positions.size() != 5) {
        ROS_ERROR("Invalid target positions size: %zu (expected: 5)", target_positions.size());
        return false;
    }

    int offset = (hand == HandSelection::RIGHT_HAND) ? 0 : 5;

    // Keep interpolation in the normalized range.
    std::array<int, 5> current_positions;
    std::array<int, 5> targets;
    for (int i = 0; i < 5; ++i) {
        current_positions[i] = normalized_positions_[i + offset];
        targets[i] = std::min(static_cast<int>(target_positions[i]), 180);
    }

    // Calculate maximum number of steps required
    int max_steps = 0;
    for (int i = 0; i < 5; ++i) {
        int difference = std::abs(targets[i] - current_positions[i]);
        max_steps = std::max(max_steps, difference);
    }

    // Gradually move all fingers toward their targets
    for (int step = 1; step <= max_steps; ++step) {

        for (int i = 0; i < 5; ++i) {

            int start = current_positions[i];
            int target = targets[i];
            int difference = target - start;

            // Move by one degree per step
            int motor_index = i + offset;
            if (std::abs(difference) > step - 1) {
                normalized_positions_[motor_index] = start + (difference > 0 ? step : -step);
            } else {
                normalized_positions_[motor_index] = target;
            }
            finger_commands_[motor_index] = mapFingerPosition(motor_index, normalized_positions_[motor_index]);
        }

        // Publish updated finger commands
        publish_trigger_pub_.publish(std_msgs::Empty());
        rate_.sleep();
        if (!ros::ok()) {
            return false;
        }
    }

    return true;
}

double FingerControl::mapFingerPosition(int motor_index, int normalized_position) const {
    const double min_position = motor_min_positions_[motor_index];
    const double max_position = motor_max_positions_[motor_index];
    const bool reversed = motor_directions_[motor_index] < 0;
    const double closed_position = reversed ? max_position : min_position;
    const double open_position = reversed ? min_position : max_position;
    return closed_position + (open_position - closed_position) * (normalized_position / 180.0);
}

HandSelection FingerControl::stringToHandSelection(const std::string& hand_str) {
    // Convert to lowercase for case-insensitive comparison
    std::string lower_hand = hand_str;
    std::transform(lower_hand.begin(), lower_hand.end(), lower_hand.begin(), ::tolower);
    
    if (lower_hand == "right") {
        return HandSelection::RIGHT_HAND;
    } else if (lower_hand == "left") {
        return HandSelection::LEFT_HAND;
    } else {
        ROS_WARN("Invalid hand selection: '%s', defaulting to RIGHT_HAND", hand_str.c_str());
        return HandSelection::RIGHT_HAND;  // Default to right hand
    }
}

const std::vector<double>& FingerControl::getFingerCommands() const {
    return finger_commands_;
}
