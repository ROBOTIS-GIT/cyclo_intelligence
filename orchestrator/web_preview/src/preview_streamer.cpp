// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <pluginlib/class_list_macros.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <web_video_server/multipart_stream.hpp>
#include <web_video_server/streamer.hpp>

#include "preview_jpeg.hpp"

namespace cyclo_web_preview
{
using sensor_msgs::msg::CompressedImage;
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
    subscription_ = node->create_subscription<CompressedImage>(
      topic_ + "/compressed", rclcpp::SensorDataQoS().keep_last(1),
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
  void send(const CompressedImage::ConstSharedPtr & frame)
  {
    const auto now = Clock::now();
    if (stopped_ || !rate_.accept(now)) {
      return;
    }
    try {
      std::vector<unsigned char> jpeg;
      if (codec_.encode(frame->data, height_, jpeg)) {
        stream_.send_part_and_clear(now, "image/jpeg", jpeg);
      } else {
        // Keep an unexpected camera resolution or PNG stream viewable.
        const auto type = frame->format.find("png") != std::string::npos ?
          "image/png" : "image/jpeg";
        stream_.send_part(now, type, boost::asio::buffer(frame->data), frame);
      }
    } catch (const boost::system::system_error &) {
      stop();  // Client disconnected. Server cleanup releases the subscription.
    }
  }

  const int height_ = request_.get_query_param_value_or_default<int>("height", 0);
  web_video_server::MultipartStream stream_{connection_};
  std::atomic<bool> stopped_{false};
  PreviewRate rate_;
  PreviewJpeg codec_;
  rclcpp::Subscription<CompressedImage>::SharedPtr subscription_;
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
