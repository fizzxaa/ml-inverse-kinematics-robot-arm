cmake_minimum_required(VERSION 3.16)
project(robot_arm)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ===== Eigen =====
find_package(Eigen3 REQUIRED)

# ===== ONNX Runtime (Homebrew path for Mac M2) =====
set(ONNXRUNTIME_ROOT /opt/homebrew/opt/onnxruntime)

include_directories(
    ${EIGEN3_INCLUDE_DIR}
    ${ONNXRUNTIME_ROOT}/include
    include
)

link_directories(${ONNXRUNTIME_ROOT}/lib)

add_executable(robot_arm
    src/main.cpp
    src/Kinematics.cpp
    src/TrajectoryPlanner.cpp
    src/MLInverseKinematics.cpp
    src/Benchmark.cpp
)

target_link_libraries(robot_arm
    Eigen3::Eigen
    onnxruntime
)