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

// Default values
static const std::string kDefaultNamespace = "";
static const std::string kDefaultFrameId = "world";

// Gust input is an amplitude; time variation uses sin(t).

class GazeboDynWindPlugin : public WorldPlugin {
 public:
  GazeboDynWindPlugin()
      : WorldPlugin(),
        namespace_(kDefaultNamespace),
        wind_pub_topic_("world_wind"),
        // Initialize vectors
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
  // Callbacks for mean wind and gust parameters
  void OnMeanWindMsg(ConstWindPtr &_msg);
  void OnGustParamsMsg(ConstWindPtr &_msg);

  event::ConnectionPtr update_connection_;
  physics::WorldPtr world_;

  std::string namespace_;
  std::string frame_id_;
  std::string wind_pub_topic_;

  double pub_interval_;
  common::Time last_time_;

  // Subscribers
  transport::SubscriberPtr mean_wind_sub_;
  transport::SubscriberPtr gust_params_sub_;

  // Internal state variables
  ignition::math::Vector3d current_wind_velocity_; // Final output wind velocity V
  ignition::math::Vector3d mean_wind_velocity_;    // Mean wind velocity (bias)
  ignition::math::Vector3d gust_parameters_;       // Gust amplitude

  transport::NodePtr node_handle_;
  transport::PublisherPtr wind_pub_;

  physics_msgs::msgs::Wind wind_msg;
};
}

#endif // ROTORS_GAZEBO_PLUGINS_GAZEBO_DYNWIND_PLUGIN_H
