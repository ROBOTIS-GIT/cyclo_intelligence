// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>

#include <cv_bridge/cv_bridge.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <web_video_server/multipart_stream.hpp>
#include <web_video_server/streamer.hpp>

#include "preview_jpeg.hpp"

namespace cyclo_web_preview
{
using sensor_msgs::msg::CompressedImage;
using sensor_msgs::msg::Image;
using Clock = std::chrono::steady_clock;

// Use the server's core API. Linking the other streamers' plugin library here
// would register their snapshot factories under the wrong plugin loader.
class PreviewStreamer final : public web_video_server::StreamerBase,
  public std::enable_shared_from_this<PreviewStreamer>
{
public:
  using StreamerBase::StreamerBase;

  void start() override
  {
    auto node = lock_node();
    if (!node) {
      stop();
      return;
    }
    stream_.send_initial_header();
    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    // Prefer compressed transport, including cameras with a custom topic
    // name. A raw-only publisher can use the same preview encoder.
    const auto topics = node->get_topic_names_and_types();
    const auto publishes = [&topics](const std::string & name, const char * type) {
        const auto it = topics.find(name);
        return it != topics.end() &&
               std::find(it->second.begin(), it->second.end(), type) != it->second.end();
      };
    const auto compressed = topic_ + "/compressed";
    if (!publishes(compressed, "sensor_msgs/msg/CompressedImage") &&
      publishes(topic_, "sensor_msgs/msg/Image"))
    {
      subscription_ = node->create_subscription<Image>(
        topic_, qos, [weak = weak_from_this()](Image::ConstSharedPtr frame) {
          if (auto self = weak.lock()) {
            self->send(frame);
          }
        });
      return;
    }
    subscription_ = node->create_subscription<CompressedImage>(
      publishes(topic_, "sensor_msgs/msg/CompressedImage") ? topic_ : compressed, qos,
      [weak = weak_from_this()](CompressedImage::ConstSharedPtr frame) {
        if (auto self = weak.lock()) {
          self->send(frame);
        }
      });
  }

  void stop() override {stopped_ = true;}
  bool is_inactive() override {return stopped_;}
  // Source driven. Never re-encode or repeat an old frame on a timer.
  void restream_frame(std::chrono::duration<double>) override {}

private:
  bool encode(const CompressedImage::ConstSharedPtr & frame, PreviewJpeg::Bytes & jpeg)
  {
    return codec_.encode(frame->data, jpeg);
  }

  bool encode(const Image::ConstSharedPtr & frame, PreviewJpeg::Bytes & jpeg)
  {
    return codec_.encode(cv_bridge::toCvShare(frame, "bgr8")->image, jpeg);
  }

  template<typename Frame>
  void send(const Frame & frame)
  {
    const auto now = Clock::now();
    if (stopped_ || !rate_.accept(now)) {
      return;
    }
    try {
      PreviewJpeg::Bytes jpeg;
      if (encode(frame, jpeg)) {
        stream_.send_part_and_clear(now, "image/jpeg", jpeg);
      }
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_WARN_ONCE(logger_, "Cannot convert preview image: %s", e.what());
    } catch (const cv::Exception & e) {
      RCLCPP_WARN_ONCE(logger_, "Cannot encode preview image: %s", e.what());
    } catch (const boost::system::system_error &) {
      stop();  // Client disconnected. Server cleanup releases the subscription.
    }
  }

  web_video_server::MultipartStream stream_{connection_};
  std::atomic<bool> stopped_{false};
  PreviewRate rate_;
  PreviewJpeg codec_;
  rclcpp::SubscriptionBase::SharedPtr subscription_;
};

class PreviewFactory final : public web_video_server::StreamerFactoryInterface
{
public:
  std::string get_type() override {return "cyclo_preview";}

  std::shared_ptr<web_video_server::StreamerInterface> create_streamer(
    const async_web_server_cpp::HttpRequest & request,
    async_web_server_cpp::HttpConnectionPtr connection,
    rclcpp::Node::WeakPtr node) override
  {
    return std::make_shared<PreviewStreamer>(request, connection, node);
  }
};
}  // namespace cyclo_web_preview

PLUGINLIB_EXPORT_CLASS(cyclo_web_preview::PreviewFactory, web_video_server::StreamerFactoryInterface)
