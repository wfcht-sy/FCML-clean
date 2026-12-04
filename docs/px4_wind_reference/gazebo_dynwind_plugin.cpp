
#include "gazebo_dynwind_plugin.h"

namespace gazebo {

GazeboDynWindPlugin::~GazeboDynWindPlugin() {
}

void GazeboDynWindPlugin::Load(physics::WorldPtr world, sdf::ElementPtr sdf) {
  world_ = world;

  // 1. Initialize node
  if (sdf->HasElement("robotNamespace")) {
    namespace_ = sdf->GetElement("robotNamespace")->Get<std::string>();
  } else {
    gzerr << "[gazebo_dynwind_plugin] Please specify a robotNamespace.\n";
  }

  node_handle_ = transport::NodePtr(new transport::Node());
  node_handle_->Init(namespace_);

  // 2. Read SDF parameters
  getSdfParam<std::string>(sdf, "windPubTopic", wind_pub_topic_, wind_pub_topic_);
  double pub_rate = 2.0;
  getSdfParam<double>(sdf, "publishRate", pub_rate, pub_rate);
  pub_interval_ = (pub_rate > 0.0) ? 1/pub_rate : 0.0;
  getSdfParam<std::string>(sdf, "frameId", frame_id_, frame_id_);

  // 3. Connect update event
  update_connection_ = event::Events::ConnectWorldUpdateBegin(boost::bind(&GazeboDynWindPlugin::OnUpdate, this, _1));

  // 4. [Publish] Advertise computed wind velocity (for visualization or sensor readback)
  wind_pub_ = node_handle_->Advertise<physics_msgs::msgs::Wind>("~/" + wind_pub_topic_, 10);

  // 5. [Subscribe] Subscribe to control commands
  // mean_wind_cmd: receive mean wind velocity (bias)
  mean_wind_sub_ = node_handle_->Subscribe("~/mean_wind_cmd", &GazeboDynWindPlugin::OnMeanWindMsg, this);

  // gust_params_cmd: receive gust amplitude
  gust_params_sub_ = node_handle_->Subscribe("~/gust_params_cmd", &GazeboDynWindPlugin::OnGustParamsMsg, this);

#if GAZEBO_MAJOR_VERSION >= 9
  last_time_ = world_->SimTime();
#else
  last_time_ = world_->GetSimTime();
#endif
}

void GazeboDynWindPlugin::OnUpdate(const common::UpdateInfo& _info) {
#if GAZEBO_MAJOR_VERSION >= 9
  common::Time now = world_->SimTime();
#else
  common::Time now = world_->GetSimTime();
#endif
  if ((now - last_time_).Double() < pub_interval_ || pub_interval_ == 0.0) {
    return;
  }
  last_time_ = now;

  double t = now.Double();

  // [Core physics] V_total = V_mean + V_gust
  auto calc_wind_component = [&](double mean_val, double gust_param) {
      const double gust_amplitude = std::abs(gust_param);

      if (gust_amplitude < 1e-4) {
          return mean_val;
      }

      const double gust_component = gust_amplitude * std::sin(t);
      return mean_val + gust_component;
  };

  current_wind_velocity_.X() = calc_wind_component(mean_wind_velocity_.X(), gust_parameters_.X());
  current_wind_velocity_.Y() = calc_wind_component(mean_wind_velocity_.Y(), gust_parameters_.Y());
  current_wind_velocity_.Z() = calc_wind_component(mean_wind_velocity_.Z(), gust_parameters_.Z());

  // Build and publish message
  gazebo::msgs::Vector3d* wind_v = new gazebo::msgs::Vector3d();
  wind_v->set_x(current_wind_velocity_.X());
  wind_v->set_y(current_wind_velocity_.Y());
  wind_v->set_z(current_wind_velocity_.Z());

  wind_msg.set_frame_id(frame_id_);
  wind_msg.set_time_usec(now.Double() * 1e6);
  wind_msg.set_allocated_velocity(wind_v);

  wind_pub_->Publish(wind_msg);
}

// [Callback] Mean wind velocity
void GazeboDynWindPlugin::OnMeanWindMsg(ConstWindPtr &_msg) {
  mean_wind_velocity_.X() = _msg->linear_velocity().x();
  mean_wind_velocity_.Y() = _msg->linear_velocity().y();
  mean_wind_velocity_.Z() = _msg->linear_velocity().z();
}

// [Callback] Gust parameters
void GazeboDynWindPlugin::OnGustParamsMsg(ConstWindPtr &_msg) {
  gust_parameters_.X() = _msg->linear_velocity().x();
  gust_parameters_.Y() = _msg->linear_velocity().y();
  gust_parameters_.Z() = _msg->linear_velocity().z();
}

GZ_REGISTER_WORLD_PLUGIN(GazeboDynWindPlugin);
}
