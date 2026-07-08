
#include "gazebo_dynwind_plugin.h"

namespace gazebo {

GazeboDynWindPlugin::~GazeboDynWindPlugin() {
}

void GazeboDynWindPlugin::Load(physics::WorldPtr world, sdf::ElementPtr sdf) {
  world_ = world;

  // 1. 初始化 Node
  if (sdf->HasElement("robotNamespace")) {
    namespace_ = sdf->GetElement("robotNamespace")->Get<std::string>();
  } else {
    gzerr << "[gazebo_dynwind_plugin] Please specify a robotNamespace.\n";
  }

  node_handle_ = transport::NodePtr(new transport::Node());
  node_handle_->Init(namespace_);

  // 2. 读取 SDF 参数
  getSdfParam<std::string>(sdf, "windPubTopic", wind_pub_topic_, wind_pub_topic_);
  double pub_rate = 2.0;
  getSdfParam<double>(sdf, "publishRate", pub_rate, pub_rate);
  pub_interval_ = (pub_rate > 0.0) ? 1/pub_rate : 0.0;
  getSdfParam<std::string>(sdf, "frameId", frame_id_, frame_id_);

  // 3. 连接更新事件
  update_connection_ = event::Events::ConnectWorldUpdateBegin(boost::bind(&GazeboDynWindPlugin::OnUpdate, this, _1));

  // 4. [Publish] 发布最终计算出的风速 (用于可视化或传感器读取)
  wind_pub_ = node_handle_->Advertise<physics_msgs::msgs::Wind>("~/" + wind_pub_topic_, 10);

  // 5. [Subscribe] 订阅控制指令 (Topic 名称已更新)
  // mean_wind_cmd: 接收平均风速 (Bias)
  mean_wind_sub_ = node_handle_->Subscribe("~/mean_wind_cmd", &GazeboDynWindPlugin::OnMeanWindMsg, this);
  
  // gust_params_cmd: 接收阵风参数 (Frequency & Mode)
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

  // [核心物理逻辑] V_total = V_mean + V_gust
  auto calc_wind_component = [&](double mean_val, double gust_param) {
      double abs_freq = std::abs(gust_param);
      
      // 模式1: 恒定风
      if (abs_freq < 1e-4) {
          return mean_val;
      }

      // 模式2: 时变风
      // gust_param > 0 -> Ratio = 0.3 (Normal)
      // gust_param < 0 -> Ratio = 0.6 (Strong)
      double ratio = (gust_param > 0) ? kGustRatioNormal : kGustRatioStrong;
      
      // 仅当有平均风速时才叠加阵风，避免零风速下的纯震荡
      double gust_component = (mean_wind_velocity_.Length() > 1e-3) 
                              ? mean_val * ratio * std::sin(t * abs_freq) 
                              : 0.0;

      return mean_val + gust_component;
  };

  current_wind_velocity_.X() = calc_wind_component(mean_wind_velocity_.X(), gust_parameters_.X());
  current_wind_velocity_.Y() = calc_wind_component(mean_wind_velocity_.Y(), gust_parameters_.Y());
  current_wind_velocity_.Z() = calc_wind_component(mean_wind_velocity_.Z(), gust_parameters_.Z());

  // 构造并发布消息
  gazebo::msgs::Vector3d* wind_v = new gazebo::msgs::Vector3d();
  wind_v->set_x(current_wind_velocity_.X());
  wind_v->set_y(current_wind_velocity_.Y());
  wind_v->set_z(current_wind_velocity_.Z());

  wind_msg.set_frame_id(frame_id_);
  wind_msg.set_time_usec(now.Double() * 1e6);
  wind_msg.set_allocated_velocity(wind_v);

  wind_pub_->Publish(wind_msg);
}

// [Callback] 平均风速
void GazeboDynWindPlugin::OnMeanWindMsg(ConstWindPtr &_msg) {
  mean_wind_velocity_.X() = _msg->linear_velocity().x();
  mean_wind_velocity_.Y() = _msg->linear_velocity().y();
  mean_wind_velocity_.Z() = _msg->linear_velocity().z();
}

// [Callback] 阵风参数
void GazeboDynWindPlugin::OnGustParamsMsg(ConstWindPtr &_msg) {
  gust_parameters_.X() = _msg->linear_velocity().x();
  gust_parameters_.Y() = _msg->linear_velocity().y();
  gust_parameters_.Z() = _msg->linear_velocity().z();
}

GZ_REGISTER_WORLD_PLUGIN(GazeboDynWindPlugin);
}