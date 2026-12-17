cmake_minimum_required(VERSION 3.16)
project(cyclo_web_preview)

find_package(ament_cmake REQUIRED)
find_package(web_video_server REQUIRED)
if(web_video_server_VERSION VERSION_LESS "3.1.0")
  message(STATUS "No web_video_server 3.1 plugin API. Using the UI's stock MJPEG fallback.")
  ament_package()
  return()
endif()

find_package(Boost REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(libjpeg-turbo REQUIRED)
find_package(pluginlib REQUIRED)
find_package(sensor_msgs REQUIRED)

add_library(${PROJECT_NAME} SHARED src/preview_streamer.cpp)
target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_17)
target_link_libraries(${PROJECT_NAME} PRIVATE
  web_video_server::web_video_server cv_bridge::cv_bridge
  Boost::headers libjpeg-turbo::turbojpeg ${OpenCV_LIBS} ${sensor_msgs_TARGETS})
pluginlib_export_plugin_description_file(web_video_server plugins.xml)
install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION lib)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_preview test/test_preview.cpp)
  target_include_directories(test_preview PRIVATE src)
  target_link_libraries(test_preview Boost::headers libjpeg-turbo::turbojpeg ${OpenCV_LIBS})
endif()

ament_package()
