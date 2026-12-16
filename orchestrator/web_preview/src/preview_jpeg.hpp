// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <turbojpeg.h>

#include <chrono>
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

class PreviewJpeg
{
public:
  // Only the two camera profiles are supported. Bound all scratch buffers
  // independently of JPEG headers and HTTP query parameters.
  bool encode(const std::vector<unsigned char> & input, int height,
    std::vector<unsigned char> & output)
  {
    if (!decoder_ || !encoder_ || input.empty() || (height != 360 && height != 480)) {
      return false;
    }
    int w, h, sampling, color;
    if (tjDecompressHeader3(decoder_.get(), input.data(), input.size(),
      &w, &h, &sampling, &color) != 0 || color != TJCS_YCbCr)
    {
      return false;
    }
    constexpr int width = 640;
    if (!((w == width && h == height) || (w == width * 2 && h == height * 2))) {
      return false;
    }

    // Decode 720p directly at 1/2 scale. Keep the original chroma sampling
    // and never allocate a full-size RGB image or convert through BGR.
    const auto size = tjBufSizeYUV2(width, 1, height, sampling);
    if (size > width * height * 3UL) {
      return false;
    }
    yuv_.resize(size);
    if (tjDecompressToYUV2(decoder_.get(), input.data(), input.size(), yuv_.data(),
      width, 1, height, TJFLAG_FASTDCT) != 0)
    {
      return false;
    }

    unsigned long bytes = tjBufSize(width, height, sampling);
    jpeg_.resize(bytes);
    auto * destination = jpeg_.data();
    if (tjCompressFromYUV(encoder_.get(), yuv_.data(), width, 1, height, sampling,
      &destination, &bytes, 60, TJFLAG_NOREALLOC | TJFLAG_FASTDCT) != 0)
    {
      return false;
    }
    // The HTTP write owns this frame while the codec reuses both buffers.
    output.assign(destination, destination + bytes);
    return true;
  }

private:
  using Handle = std::unique_ptr<void, decltype(&tjDestroy)>;
  Handle decoder_{tjInitDecompress(), tjDestroy};
  Handle encoder_{tjInitCompress(), tjDestroy};
  std::vector<unsigned char> yuv_;
  std::vector<unsigned char> jpeg_;
};

}  // namespace cyclo_web_preview
