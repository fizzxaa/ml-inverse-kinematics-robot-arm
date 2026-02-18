#include "Benchmark.hpp"
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <algorithm>
#include <cmath>

using namespace std;

// ===============================
// Simple Obstacle (same as main)
// ===============================
static bool isInCollision(const Eigen::Vector3d& pos)
{
    Eigen::Vector2d center(0.3, 0.2);
    double radius = 0.1;

    Eigen::Vector2d p(pos(0), pos(1));
    return (p - center).norm() <= radius;
}

// ===============================
// Constructor
// ===============================
Benchmark::Benchmark(Kinematics& analytic_solver,
                    MLInverseKinematics& ml_solver)
    : analytic(analytic_solver),
ml(ml_solver) {}

// ===============================
// Utility: Position Error
// ===============================
double Benchmark::computePositionError(
        const Eigen::Vector3d& target,
        const Eigen::Vector3d& predicted,
        Kinematics& robot)
{
    Eigen::Vector3d pos = robot.forward(predicted);
    return (pos - target).norm();
}

// ===============================
// Main Benchmark
// ===============================
void Benchmark::run(int num_tests)
{
    cout << "\n===== Benchmark Results =====\n";
    cout << "Tests: " << num_tests << "\n";

    // CSV logging (UPDATED HEADER)
    std::ofstream file("results.csv");
    file << "method,target_x,target_y,pred_x,pred_y,error,time,accurate,collision\n";

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-0.7, 0.7);

    int analytical_success = 0;
    int analytical_collision_free = 0;

    int ml_accuracy_success = 0;
    int ml_collision_free = 0;
    int ml_combined_success = 0;

    vector<double> analytical_times;
    vector<double> ml_times;
    vector<double> ml_errors;

    int valid_tests = 0;

    for(int i = 0; i < num_tests; i++)
    {
        Eigen::Vector3d target(dist(gen), dist(gen), 0.0);

        if(target.head<2>().norm() > 0.7)
            continue;

        valid_tests++;

        // =========================
        // Analytical
        // =========================
        auto start = chrono::high_resolution_clock::now();
        auto sols = analytic.inverse(target);
        auto end = chrono::high_resolution_clock::now();

        double analytical_time =
            chrono::duration<double, milli>(end - start).count();

        analytical_times.push_back(analytical_time);

        double analytical_error = 0.0;
        bool analytical_collision = false;
        bool analytical_accurate = false;

        Eigen::Vector3d analytical_pos(0,0,0);

        if(!sols.empty())
        {
            analytical_pos = analytic.forward(sols[0]);

            analytical_error =
                (analytical_pos - target).norm();

            analytical_collision =
                isInCollision(analytical_pos);

            analytical_accurate =
                (analytical_error < 0.05);

            if(analytical_accurate)
                analytical_success++;

            if(!analytical_collision)
                analytical_collision_free++;
        }

        file << "analytical,"
            << target(0) << ","
            << target(1) << ","
            << analytical_pos(0) << ","
            << analytical_pos(1) << ","
            << analytical_error << ","
            << analytical_time << ","
            << analytical_accurate << ","
            << analytical_collision << "\n";

        // =========================
        // ML
        // =========================
        start = chrono::high_resolution_clock::now();
        Eigen::Vector3d q_ml =
            ml.predict(target(0), target(1));
        end = chrono::high_resolution_clock::now();

        double ml_time =
            chrono::duration<double, milli>(end - start).count();

        ml_times.push_back(ml_time);

        Eigen::Vector3d pos_ml =
            analytic.forward(q_ml);

        double ml_error =
            (pos_ml - target).norm();

        ml_errors.push_back(ml_error);

        bool ml_accurate = (ml_error < 0.05);
        bool ml_collision = isInCollision(pos_ml);

        if(ml_accurate)
            ml_accuracy_success++;

        if(!ml_collision)
            ml_collision_free++;

        if(ml_accurate && !ml_collision)
            ml_combined_success++;

        file << "ml,"
            << target(0) << ","
            << target(1) << ","
            << pos_ml(0) << ","
            << pos_ml(1) << ","
            << ml_error << ","
            << ml_time << ","
            << ml_accurate << ","
            << ml_collision << "\n";
    }

    file.close();

    // =========================
    // Statistics
    // =========================
    auto computeStats = [](vector<double>& v)
    {
        double mean = 0;
        for(double x : v) mean += x;
        mean /= v.size();

        double var = 0;
        for(double x : v)
            var += (x - mean)*(x - mean);
        var /= v.size();

        double stddev = sqrt(var);

        double minv = *min_element(v.begin(), v.end());
        double maxv = *max_element(v.begin(), v.end());

        return tuple<double,double,double,double>(
            mean, stddev, minv, maxv);
    };

    auto [a_tmean, a_tstd, a_tmin, a_tmax] =
        computeStats(analytical_times);

    auto [ml_tmean, ml_tstd, ml_tmin, ml_tmax] =
        computeStats(ml_times);

    auto [ml_emean, ml_estd, ml_emin, ml_emax] =
        computeStats(ml_errors);

    // =========================
    // Print Results
    // =========================
    cout << "\n--- Analytical ---\n";
    cout << "Accuracy Success Rate: "
         << analytical_success * 100.0 / valid_tests << "%\n";

    cout << "Collision-Free Rate: "
         << analytical_collision_free * 100.0 / valid_tests << "%\n";

    cout << "Time Mean: "
        << a_tmean << " ms | Min: "
        << a_tmin << " | Max: "
        << a_tmax << "\n";

    cout << "\n--- ML ---\n";
    cout << "Accuracy Success Rate: "
         << ml_accuracy_success * 100.0 / valid_tests << "%\n";

    cout << "Collision-Free Rate: "
         << ml_collision_free * 100.0 / valid_tests << "%\n";

    cout << "Valid (Accurate + Safe) Rate: "
         << ml_combined_success * 100.0 / valid_tests << "%\n";

    cout << "\nError Mean: "
        << ml_emean
        << " | Std: " << ml_estd
        << " | Min: " << ml_emin
        << " | Max: " << ml_emax << "\n";

    cout << "\nTime Mean: "
        << ml_tmean
        << " ms | Min: "
        << ml_tmin
        << " | Max: "
        << ml_tmax << "\n";

    cout << "\nresults.csv generated successfully.\n";
}