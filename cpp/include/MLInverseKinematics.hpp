#ifndef ML_INVERSE_KINEMATICS_HPP
#define ML_INVERSE_KINEMATICS_HPP
#pragma once

#include <onnxruntime/onnxruntime_cxx_api.h>
#include <Eigen/Dense>
#include <memory>
#include <vector>
#include <string>

class MLInverseKinematics
{
private:
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::unique_ptr<Ort::SessionOptions> session_options;
    std::unique_ptr<Ort::AllocatorWithDefaultOptions> allocator;

    std::string input_name;
    std::string output_name;

    // Normalization parameters
    std::vector<float> input_mean;
    std::vector<float> input_std;
    std::vector<float> output_mean;
    std::vector<float> output_std;

public:
    MLInverseKinematics(const std::string& model_path);
    ~MLInverseKinematics() = default;

    Eigen::Vector3d predict(double x, double y);
};

#endif