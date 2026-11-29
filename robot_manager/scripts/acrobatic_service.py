#!/usr/bin/env python3
"""Select a stored trajectory; relay only to RobotManager (Gazebo-only replay)."""
import sys
from pathlib import Path
import rospy
from robot_manager.srv import AcrobaticMotion, AcrobaticMotionResponse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'gait_planner/scripts'))
from acrobatic_planner import busy_lock, replay


def execute(req):
    try:
        with busy_lock():
            response=replay(req.motion,req.support)
        return AcrobaticMotionResponse(response.success,response.message)
    except Exception as exc:
        return AcrobaticMotionResponse(False,str(exc))


if __name__=='__main__':
    rospy.init_node('acrobatic_motion_server')
    rospy.Service('/acrobatic_motion',AcrobaticMotion,execute)
    rospy.loginfo('Stored trajectory service ready: /acrobatic_motion (Gazebo only)')
    rospy.spin()
