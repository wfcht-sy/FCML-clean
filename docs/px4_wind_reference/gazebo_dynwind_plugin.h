#ifndef ROTORS_GAZEBO_PLUGINS_GAZEBO_DYNWIND_PLUGIN_H
#define ROTORS_GAZEBO_PLUGINS_GAZEBO_DYNWIND_PLUGIN_H

#include <string>
#include <gazebo/common/common.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/transport/transport.hh>
#include <common.h>
#include "Wind.pb.h"

namespace gazebo {

typedef const boost::shared_ptr<const physics_msgs::msgs::Wind> WindPtr;

// 默认值
static const std::string kDefaultNamespace = "";
static const std::string kDefaultFrameId = "world";

// [Neural-Fly 参数] 定义两种阵风强度的比例系数
// Normal Mode: 对应论文 8.5 + 2.4sin(t) -> Ratio ~ 0.3
static const double kGustRatioNormal = 0.3; 
// Strong Mode: 对应论文 3.1 + 1.8sin(t) -> Ratio ~ 0.6
static const double kGustRatioStrong = 0.6;

class GazeboDynWindPlugin : public WorldPlugin {
 public:
  GazeboDynWindPlugin()
      : WorldPlugin(),
        namespace_(kDefaultNamespace),
        wind_pub_topic_("world_wind"),
        // 初始化向量
        current_wind_velocity_(ignition::math::Vector3d(0, 0, 0)),
        mean_wind_velocity_(ignition::math::Vector3d(0, 0, 0)),
        gust_parameters_(ignition::math::Vector3d(0, 0, 0)),
        frame_id_(kDefaultFrameId),
        pub_interval_(0.5),
        node_handle_(NULL) {}

  virtual ~GazeboDynWindPlugin();

 protected:
  void Load(physics::WorldPtr world, sdf::ElementPtr sdf);
  void OnUpdate(const common::UpdateInfo& /*_info*/);

 private:
  // 回调函数重命名，反映真实的物理含义
  void OnMeanWindMsg(ConstWindPtr &_msg);
  void OnGustParamsMsg(ConstWindPtr &_msg);

  event::ConnectionPtr update_connection_;
  physics::WorldPtr world_;

  std::string namespace_;
  std::string frame_id_;
  std::string wind_pub_topic_;

  double pub_interval_;
  common::Time last_time_;

  // 订阅者
  transport::SubscriberPtr mean_wind_sub_;
  transport::SubscriberPtr gust_params_sub_;

  // [修改] 内部变量重命名
  ignition::math::Vector3d current_wind_velocity_; // 最终输出的风速 V
  ignition::math::Vector3d mean_wind_velocity_;    // 平均风速 (Bias)
  ignition::math::Vector3d gust_parameters_;       // 阵风参数 (Freq & Mode)

  transport::NodePtr node_handle_;
  transport::PublisherPtr wind_pub_;

  physics_msgs::msgs::Wind wind_msg;
};
}

#endif // ROTORS_GAZEBO_PLUGINS_GAZEBO_DYNWIND_PLUGIN_H