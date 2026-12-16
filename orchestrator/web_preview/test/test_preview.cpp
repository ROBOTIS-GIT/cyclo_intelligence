// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "preview_jpeg.hpp"

namespace cyclo_web_preview
{

TEST(PreviewRate, PreservesJittered15HzAndSkipsExcessFrames)
{
  using namespace std::chrono_literals;
  PreviewRate rate;
  auto t = std::chrono::steady_clock::time_point{} + 1s;
  for (int i = 0; i < 150; ++i) {
    EXPECT_TRUE(rate.accept(t + (i % 2 ? 5ms : -5ms)));
    t += 66666667ns;
  }
  t += 2s;
  int sent = 0;
  for (int i = 0; i < 300; ++i) {
    sent += rate.accept(t);
    t += 33333333ns;
  }
  EXPECT_EQ(150, sent);
}

TEST(PreviewJpeg, PreservesSourceAndCameraAspectRatio)
{
  using Handle = std::unique_ptr<void, decltype(&tjDestroy)>;
  Handle compressor(tjInitCompress(), tjDestroy);
  Handle decoder(tjInitDecompress(), tjDestroy);
  PreviewJpeg codec;
  for (const int height : {360, 480}) {
    const int scale = height == 360 ? 2 : 1;
    const int w = 640 * scale;
    const int h = height * scale;
    const std::vector<unsigned char> pixels(w * h * 3, 127);
    for (const int sampling : {TJSAMP_420, TJSAMP_422, TJSAMP_444}) {
      std::vector<unsigned char> input(tjBufSize(w, h, sampling));
      unsigned long bytes = input.size();
      auto * data = input.data();
      ASSERT_EQ(0, tjCompress2(compressor.get(), pixels.data(), w, 0, h, TJPF_RGB,
        &data, &bytes, sampling, 95, TJFLAG_NOREALLOC));
      input.resize(bytes);
      const auto original = input;
      std::vector<unsigned char> output;
      ASSERT_TRUE(codec.encode(input, height, output));
      EXPECT_EQ(input, original);
      EXPECT_NE(output, original);
      int width, rows, subsampling, color;
      ASSERT_EQ(0, tjDecompressHeader3(decoder.get(), output.data(), output.size(),
        &width, &rows, &subsampling, &color));
      EXPECT_EQ(width, 640);
      EXPECT_EQ(rows, height);
      EXPECT_EQ(subsampling, sampling);
      EXPECT_FALSE(codec.encode(input, height == 360 ? 480 : 360, output));
    }
  }
}

TEST(PreviewJpeg, RejectsBadInputAndUnboundedSizes)
{
  PreviewJpeg codec;
  std::vector<unsigned char> output;
  EXPECT_FALSE(codec.encode({}, 360, output));
  EXPECT_FALSE(codec.encode({0xff, 0xd8, 0x00}, 480, output));
  EXPECT_FALSE(codec.encode({1}, 123456789, output));
  EXPECT_TRUE(output.empty());
}

}  // namespace cyclo_web_preview
