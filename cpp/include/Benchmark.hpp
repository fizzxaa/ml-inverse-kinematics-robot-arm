#ifndef BENCHMARK_HPP
#define BENCHMARK_HPP

#include "Kinematics.hpp"
#include "MLInverseKinematics.hpp"
#include <Eigen/Dense>

class Benchmark
{
public:
    Benchmark(Kinematics& analytic_solver,
            MLInverseKinematics& ml_solver);

    void run(int num_tests);

private:
    Kinematics& analytic;
    MLInverseKinematics& ml;

    double computePositionError(const Eigen::Vector3d& target,
                                const Eigen::Vector3d& predicted,
                                Kinematics& robot);
};

#endif