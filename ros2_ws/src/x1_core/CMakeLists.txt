cmake_minimum_required(VERSION 3.20)
project(x1_core CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
find_path(PUGIXML_INCLUDE pugixml.hpp REQUIRED)
find_library(PUGIXML_LIBRARY pugixml REQUIRED)
find_path(QHULL_INCLUDE libqhull_r/qhull_ra.h REQUIRED)
find_library(QHULL_LIBRARY qhull_r REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_path(PYBIND11_INCLUDE pybind11/pybind11.h REQUIRED) # 2.12 or newer for NumPy 2

add_library(x1_core SHARED src/aperture.cpp src/geometry.cpp src/grasp.cpp src/kernels.cpp src/kinematics.cpp src/motion.cpp)
target_compile_options(x1_core PRIVATE -Wall)
target_include_directories(x1_core PUBLIC include ${EIGEN3_INCLUDE_DIRS} PRIVATE ${PUGIXML_INCLUDE} ${QHULL_INCLUDE})
target_link_libraries(x1_core PRIVATE ${PUGIXML_LIBRARY} ${QHULL_LIBRARY} Threads::Threads)
# Loaded from .cache/native, also by processes without the ROS environment.
set_target_properties(x1_core PROPERTIES BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "$ORIGIN:$ORIGIN/../ros/root/usr/lib/x86_64-linux-gnu")

python3_add_library(x1_core_python MODULE src/python.cpp)
set_target_properties(x1_core_python PROPERTIES OUTPUT_NAME x1_core INSTALL_RPATH "$ORIGIN" BUILD_WITH_INSTALL_RPATH ON)
target_include_directories(x1_core_python BEFORE PRIVATE ${PYBIND11_INCLUDE})
target_link_libraries(x1_core_python PRIVATE x1_core)
