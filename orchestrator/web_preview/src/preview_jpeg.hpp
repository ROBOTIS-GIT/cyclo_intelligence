// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <turbojpeg.h>
#include <boost/endian/conversion.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace cyclo_web_preview
{

class PreviewRate
{
public:
  bool accept(std::chrono::steady_clock::time_point now)
  {
    // Advance a fixed schedule, allowing jitter on a nominal 15 Hz source.
    // Reset after a pause rather than encoding a backlog.
    constexpr auto period = std::chrono::nanoseconds(1000000000 / 15);
    if (now + period / 3 < next_) {
      return false;
    }
    if (now > next_ + period / 2) {
      next_ = now;
    }
    next_ += period;
    return true;
  }

private:
  std::chrono::steady_clock::time_point next_{};
};

inline cv::Size preview_size(int width, int height)
{
  constexpr int max_width = 640;
  if (width <= max_width) {
    return {width, height};
  }
  // Round once from the source aspect ratio, even when the decoder scales first.
  const int rows = static_cast<int>((int64_t{height} * max_width + width / 2) / width);
  return {max_width, std::max(1, rows)};
}

class PreviewJpeg
{
public:
  using Bytes = std::vector<unsigned char>;

  bool encode(const Bytes & input, Bytes & output)
  {
    if (!decoder_ || !encoder_ || input.empty()) {
      return false;
    }
    int w, h, sampling, color;
    if (tjDecompressHeader3(decoder_.get(), input.data(), input.size(),
      &w, &h, &sampling, &color) != 0)
    {
      // PNG stores its dimensions in the IHDR chunk. Bound the decoded
      // allocation before passing a compressed frame to OpenCV.
      if (input.size() < 24 || boost::endian::load_big_u32(input.data()) != 0x89504e47 ||
        !valid_size(boost::endian::load_big_u32(input.data() + 16),
        boost::endian::load_big_u32(input.data() + 20)))
      {
        return false;
      }
      return encode(cv::imdecode(input, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION), output);
    }
    if (!valid_size(w, h)) {
      return false;
    }
    const auto target = preview_size(w, h);
    const auto decode = decode_size(w, h, target);
    if (color == TJCS_YCbCr && decode == target) {
      return encode_yuv(input, target.width, target.height, sampling, output);
    }

    // For other ratios decode at the smallest supported scale covering the
    // target, then resize the entire frame once. Never enlarge a decoded frame.
    decoded_.create(decode, CV_8UC3);
    if (tjDecompress2(decoder_.get(), input.data(), input.size(), decoded_.data,
      decode.width, 0, decode.height, TJPF_BGR, TJFLAG_FASTDCT) != 0)
    {
      return false;
    }
    return encode_pixels(decoded_, target, output);
  }

  bool encode(const cv::Mat & image, Bytes & output)
  {
    return !image.empty() && encode_pixels(image, preview_size(image.cols, image.rows), output);
  }

private:
  static constexpr int quality = 60;

  static bool valid_size(uint32_t width, uint32_t height)
  {
    return width && height && uint64_t{width} * height <= 64 * 1024 * 1024;
  }

  static cv::Size decode_size(int w, int h, cv::Size target)
  {
    cv::Size best(w, h);
    if (best == target) {
      return best;
    }
    int count = 0;
    const auto factors = tjGetScalingFactors(&count);
    for (int i = 0; i < count; ++i) {
      const auto factor = factors[i];
      const cv::Size candidate(TJSCALED(w, factor), TJSCALED(h, factor));
      if (candidate.width >= target.width && candidate.height >= target.height &&
        candidate.width <= best.width && candidate.height <= best.height)
      {
        best = candidate;
      }
    }
    return best;
  }

  bool encode_pixels(const cv::Mat & image, cv::Size target, Bytes & output)
  {
    const bool resize = image.size() != target;
    if (resize) {
      cv::resize(image, resized_, target, 0, 0, cv::INTER_LINEAR);
    }
    return cv::imencode(".jpg", resize ? resized_ : image, output,
      {cv::IMWRITE_JPEG_QUALITY, quality});
  }

  // Exact decoder scales, including 1:1 and 1:2, need no RGB conversion.
  bool encode_yuv(const Bytes & input, int width, int height, int sampling, Bytes & output)
  {
    const auto size = tjBufSizeYUV2(width, 1, height, sampling);
    if (size == static_cast<unsigned long>(-1)) {
      return false;
    }
    yuv_.resize(size);
    if (tjDecompressToYUV2(decoder_.get(), input.data(), input.size(), yuv_.data(),
      width, 1, height, TJFLAG_FASTDCT) != 0)
    {
      return false;
    }
    unsigned long bytes = tjBufSize(width, height, sampling);
    if (bytes == static_cast<unsigned long>(-1)) {
      return false;
    }
    jpeg_.resize(bytes);
    auto * destination = jpeg_.data();
    if (tjCompressFromYUV(encoder_.get(), yuv_.data(), width, 1, height, sampling,
      &destination, &bytes, quality, TJFLAG_NOREALLOC | TJFLAG_FASTDCT) != 0)
    {
      return false;
    }
    output.assign(destination, destination + bytes);
    return true;
  }

  using Handle = std::unique_ptr<void, decltype(&tjDestroy)>;
  Handle decoder_{tjInitDecompress(), tjDestroy};
  Handle encoder_{tjInitCompress(), tjDestroy};
  Bytes yuv_;
  Bytes jpeg_;
  cv::Mat decoded_;
  cv::Mat resized_;
};

}  // namespace cyclo_web_preview
