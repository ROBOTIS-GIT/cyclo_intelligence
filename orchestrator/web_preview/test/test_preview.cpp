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
      ASSERT_TRUE(codec.encode(input, output));
      EXPECT_EQ(input, original);
      EXPECT_NE(output, original);
      int width, rows, subsampling, color;
      ASSERT_EQ(0, tjDecompressHeader3(decoder.get(), output.data(), output.size(),
        &width, &rows, &subsampling, &color));
      EXPECT_EQ(width, 640);
      EXPECT_EQ(rows, height);
      EXPECT_EQ(subsampling, sampling);
    }
  }
}

TEST(PreviewJpeg, ResizesWholeFramesAndAdaptsToChangingResolution)
{
  PreviewJpeg codec;
  struct Case {int width, height, expected_width, expected_height;};
  for (const auto & c : std::vector<Case>{
      {1920, 1080, 640, 360}, {1280, 960, 640, 480}, {1280, 720, 640, 360},
      {800, 600, 640, 480}, {672, 376, 640, 358}, {641, 479, 640, 478},
      {640, 361, 640, 361}, {424, 240, 424, 240}, {321, 241, 321, 241},
      {480, 800, 480, 800}, {960, 1280, 640, 853}})
  {
    SCOPED_TRACE(std::to_string(c.width) + "x" + std::to_string(c.height));
    cv::Mat source(c.height, c.width, CV_8UC3, cv::Scalar::all(128));
    for (int i = 0; i < 4; ++i) {
      const cv::Rect corner(i & 1 ? c.width - 48 : 0, i & 2 ? c.height - 48 : 0, 48, 48);
      source(corner).setTo(cv::Scalar::all(20 + 70 * i));
    }
    PreviewJpeg::Bytes input, output;
    ASSERT_TRUE(cv::imencode(".jpg", source, input, {cv::IMWRITE_JPEG_QUALITY, 95}));
    const auto original = input;
    ASSERT_TRUE(codec.encode(input, output));
    EXPECT_EQ(input, original);
    const auto result = cv::imdecode(output, cv::IMREAD_GRAYSCALE);
    ASSERT_EQ(result.size(), cv::Size(c.expected_width, c.expected_height));
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(result.at<uchar>(i & 2 ? result.rows - 5 : 4, i & 1 ? result.cols - 5 : 4),
        20 + 70 * i, 8);
    }
  }
}

TEST(PreviewJpeg, ResizesPngAndRawImagesWithoutUpscaling)
{
  PreviewJpeg codec;
  for (const auto size : {cv::Size(320, 240), cv::Size(1024, 768)}) {
    cv::Mat source(size, CV_8UC3, cv::Scalar::all(80));
    PreviewJpeg::Bytes png, output;
    ASSERT_TRUE(cv::imencode(".png", source, png));
    const auto expected = size.width > 640 ? cv::Size(640, 480) : size;
    ASSERT_TRUE(codec.encode(png, output));
    ASSERT_EQ(cv::imdecode(output, cv::IMREAD_COLOR).size(), expected);
    ASSERT_TRUE(codec.encode(source, output));
    ASSERT_EQ(cv::imdecode(output, cv::IMREAD_COLOR).size(), expected);
  }
}

TEST(PreviewJpeg, RejectsBadInput)
{
  PreviewJpeg codec;
  PreviewJpeg::Bytes output;
  EXPECT_FALSE(codec.encode(PreviewJpeg::Bytes{}, output));
  EXPECT_FALSE(codec.encode(PreviewJpeg::Bytes{0xff, 0xd8, 0x00}, output));
  EXPECT_FALSE(codec.encode(cv::Mat(), output));
  EXPECT_TRUE(output.empty());
}

}  // namespace cyclo_web_preview
