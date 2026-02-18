#include "MLInverseKinematics.hpp"
#include <iostream>

// ============================================
// Constructor
// ============================================

MLInverseKinematics::MLInverseKinematics(const std::string& model_path)
{
    env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "IK");
    session_options = std::make_unique<Ort::SessionOptions>();
    session_options->SetIntraOpNumThreads(1);
    session_options->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    session = std::make_unique<Ort::Session>(
        *env,
        model_path.c_str(),
        *session_options
    );

    allocator = std::make_unique<Ort::AllocatorWithDefaultOptions>();

    // Get input / output names
    input_name = session->GetInputNameAllocated(0, *allocator).get();
    output_name = session->GetOutputNameAllocated(0, *allocator).get();

    // ============================================
    // NORMALIZATION VALUES (MATCH PYTHON EXACTLY)
    // ============================================

    input_mean  = { -0.00016628f,  0.00104245f, 0.0f };
    input_std   = {  0.35399422f,  0.35244339f, 1.0f };

    output_mean = { -0.97945986f,  1.57249586f, 0.0f };
    output_std  = {  1.88759467f,  0.68555039f, 1.0f };
}


// ============================================
// Prediction
// ============================================

Eigen::Vector3d MLInverseKinematics::predict(double x, double y)
{
    // ===============================
    // 1. Normalize input
    // ===============================

    std::vector<float> input_tensor_values(3);

    input_tensor_values[0] = (x - input_mean[0]) / input_std[0];
    input_tensor_values[1] = (y - input_mean[1]) / input_std[1];
    input_tensor_values[2] = (0.0 - input_mean[2]) / input_std[2];

    std::array<int64_t, 2> input_shape{1, 3};

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        allocator->GetInfo(),
        input_tensor_values.data(),
        input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );

    // ===============================
    // 2. Run inference
    // ===============================

    const char* input_names[] = { input_name.c_str() };
    const char* output_names[] = { output_name.c_str() };

    auto output_tensors = session->Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1
    );

    float* output_data = output_tensors.front().GetTensorMutableData<float>();

    // ===============================
    // 3. Denormalize output
    // ===============================

    double q1 = output_data[0] * output_std[0] + output_mean[0];
    double q2 = output_data[1] * output_std[1] + output_mean[1];
    double q3 = output_data[2] * output_std[2] + output_mean[2];

    return Eigen::Vector3d(q1, q2, q3);
}