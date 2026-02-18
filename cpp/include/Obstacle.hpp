#ifndef OBSTACLE_HPP
#define OBSTACLE_HPP

#include <Eigen/Dense>

class Obstacle
{
private:
    Eigen::Vector3d center;
    double radius;

public:
    Obstacle(const Eigen::Vector3d& c, double r);

    bool checkCollision(const Eigen::Vector3d& point) const;
};

#endif