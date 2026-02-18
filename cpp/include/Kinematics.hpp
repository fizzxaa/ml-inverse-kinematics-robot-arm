#ifndef KINEMATICS_HPP
#define KINEMATICS_HPP

#include <vector>
#include <Eigen/Dense>

class Kinematics
{
private:
    double L1, L2, L3;

public:
    Kinematics(double l1, double l2, double l3);

    Eigen::Vector3d forward(const Eigen::Vector3d& q) const;

    std::vector<Eigen::Vector3d> inverse(const Eigen::Vector3d& target) const;

    bool withinLimits(const Eigen::Vector3d& q) const;

    bool isInCollision(
        const Eigen::Vector3d& q,
        const Eigen::Vector2d& obstacle_center,
        double obstacle_radius) const;
};

#endif