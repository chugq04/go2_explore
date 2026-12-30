#ifndef FAST_LIO_ROS_COMPAT_H
#define FAST_LIO_ROS_COMPAT_H

// Keep the mapping, preprocessing and IMU algorithms shared by ROS1 and ROS2.
#ifdef FAST_LIO_ROS2
#include <algorithm>
#include <cassert>
#include <cmath>
#include <type_traits>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include <fast_lio/msg/pose6_d.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <std_srvs/srv/trigger.hpp>

namespace sensor_msgs {
using Imu = msg::Imu;
using PointCloud2 = msg::PointCloud2;
using ImuConstPtr = Imu::ConstSharedPtr;
}
namespace nav_msgs {
using Odometry = msg::Odometry;
using Path = msg::Path;
}
namespace geometry_msgs {
using Quaternion = msg::Quaternion;
using PoseStamped = msg::PoseStamped;
}
namespace fast_lio { using Pose6D = msg::Pose6D; }

using LioImuPtr = sensor_msgs::Imu::SharedPtr;
using LioCloudConstPtr = sensor_msgs::PointCloud2::ConstSharedPtr;
using LioLivoxConstPtr = livox_ros_driver2::msg::CustomMsg::ConstSharedPtr;
using LioStamp = builtin_interfaces::msg::Time;
template<class Message>
using LioPublisher = typename rclcpp::Publisher<Message>::SharedPtr;
template<class Message>
inline void lio_publish(const LioPublisher<Message>& publisher, const Message& msg) {
    publisher->publish(msg);
}
inline double lio_seconds(const LioStamp& stamp) {
    return rclcpp::Time(stamp).seconds();
}
inline LioStamp lio_stamp(double seconds) {
    return rclcpp::Time(static_cast<int64_t>(std::llround(seconds * 1e9)));
}

// Translate the existing ROS1 parameter names to ROS2's dotted names.
class LioParameters {
public:
    explicit LioParameters(rclcpp::Node::SharedPtr node) : node_(node) {}
    template<class T>
    void param(std::string name, T& value, const T& fallback) {
        std::replace(name.begin(), name.end(), '/', '.');
        using ParamType = typename std::conditional<std::is_same<T, float>::value,
                                                     double, T>::type;
        value = static_cast<T>(node_->declare_parameter<ParamType>(name, fallback));
    }
private:
    rclcpp::Node::SharedPtr node_;
};

#define ROS_WARN(...) RCLCPP_WARN(rclcpp::get_logger("laser_mapping"), __VA_ARGS__)
#define ROS_ERROR(...) RCLCPP_ERROR(rclcpp::get_logger("laser_mapping"), __VA_ARGS__)
#define ROS_INFO(...) RCLCPP_INFO(rclcpp::get_logger("laser_mapping"), __VA_ARGS__)
#define ROS_ASSERT(condition) assert(condition)

#else
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/Quaternion.h>
#include <geometry_msgs/PoseStamped.h>
#include <livox_ros_driver/CustomMsg.h>
#include <fast_lio/Pose6D.h>
#include <tf/transform_broadcaster.h>
#include <eigen_conversions/eigen_msg.h>

using LioImuPtr = sensor_msgs::Imu::Ptr;
using LioCloudConstPtr = sensor_msgs::PointCloud2::ConstPtr;
using LioLivoxConstPtr = livox_ros_driver::CustomMsg::ConstPtr;
using LioStamp = ros::Time;
template<class Message> using LioPublisher = ros::Publisher;
template<class Message>
inline void lio_publish(const ros::Publisher& publisher, const Message& msg) {
    publisher.publish(msg);
}
inline double lio_seconds(const LioStamp& stamp) { return stamp.toSec(); }
inline LioStamp lio_stamp(double seconds) { return ros::Time().fromSec(seconds); }
#endif
#endif
