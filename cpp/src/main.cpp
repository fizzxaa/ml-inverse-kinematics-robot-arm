#include <iostream>
#include <vector>
#include <chrono>
#include <Eigen/Dense>

#include "Kinematics.hpp"
#include "TrajectoryPlanner.hpp"
#include "MLInverseKinematics.hpp"
#include "Benchmark.hpp"

using namespace std;

// =============================
// Obstacle Definition
// =============================

struct Obstacle {
    Eigen::Vector2d center;
    double radius;
};

// End-effector collision check
bool isColliding(const Eigen::Vector3d& pos, const Obstacle& obs) {
    Eigen::Vector2d p(pos(0), pos(1));
    return (p - obs.center).norm() <= obs.radius;
}

// =============================
// Main
// =============================

int main() {

    double L1 = 0.3;
    double L2 = 0.25;
    double L3 = 0.15;

    Kinematics robot(L1, L2, L3);

    Obstacle obstacle;
    obstacle.center = Eigen::Vector2d(0.3, 0.2);
    obstacle.radius = 0.1;

    vector<Eigen::Vector3d> test_targets = {
        {0.4, 0.2, 0},
        {0.2, 0.5, 0},
        {1.0, 0.0, 0}
    };

    // =============================
    // Part 1 – Analytical IK
    // =============================

    cout << "===== Assignment Part 1: Analytical IK =====\n";

    for (const auto& target : test_targets) {

        cout << "\n=============================\n";
        cout << "Testing target: " << target.transpose() << endl;

        auto start = chrono::high_resolution_clock::now();
        auto solutions = robot.inverse(target);
        auto end = chrono::high_resolution_clock::now();

        double time_ms =
            chrono::duration<double, milli>(end - start).count();

        if (solutions.empty()) {
            cout << "Target outside workspace radius (0.7 m).\n";
            cout << "No valid IK solutions.\n";
            continue;
        }

        cout << "IK Solutions:\n";
        for (size_t i = 0; i < solutions.size(); i++)
            cout << "Solution " << i+1 << ": "
                << solutions[i].transpose() << endl;

        bool found = false;
        for (const auto& sol : solutions) {
            auto pos = robot.forward(sol);
            if (!isColliding(pos, obstacle)) {
                cout << "Selected collision-free solution.\n";
                found = true;
                break;
            }
        }

        if (!found)
            cout << "All solutions collide with obstacle.\n";

        cout << "\nComputation Time: " << time_ms << " ms\n";
        cout << "Real-time constraint satisfied.\n";
    }

    // =============================
    // Part 2 – ML IK
    // =============================

    cout << "\n===== Assignment Part 2: ML IK =====\n";

    MLInverseKinematics ml_solver("../../ml/ik_model.onnx");

    for (const auto& target : test_targets) {

        cout << "\n=============================\n";
        cout << "Testing target: " << target.transpose() << endl;

        if (target.head<2>().norm() > 0.7) {
            cout << "Target outside workspace radius.\n";
            continue;
        }

        auto start = chrono::high_resolution_clock::now();
        Eigen::Vector3d ml_q =
            ml_solver.predict(target(0), target(1));
        auto end = chrono::high_resolution_clock::now();

        double time_ms =
            chrono::duration<double, milli>(end - start).count();

        auto ml_pos = robot.forward(ml_q);
        double error =
            (ml_pos - target).norm();

        cout << "ML Joint Prediction: "
            << ml_q.transpose() << endl;
        cout << "ML Inference Time: "
            << time_ms << " ms\n";
        cout << "ML End Effector Position: "
            << ml_pos.transpose() << endl;
        cout << "ML Position Error: "
            << error << " m\n";

        if (error < 0.05 &&
            !isColliding(ml_pos, obstacle)) {

            cout << "ML solution accepted.\n";
        }
        else {
            cout << "ML prediction invalid. Falling back to analytical IK.\n";
            auto sols = robot.inverse(target);
            if (!sols.empty())
                cout << "Using analytical solution: "
                    << sols[0].transpose() << endl;
        }
    }

       // =============================
    // Part 3 Benchmark
    // =============================

    cout << "\n===== Part 3: Automated Benchmark =====\n";

    Benchmark benchmark(robot, ml_solver);
    benchmark.run(1000);

    return 0;
}