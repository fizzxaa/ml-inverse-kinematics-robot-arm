#include "Obstacle.hpp"

Obstacle::Obstacle(const Eigen::Vector3d& c, double r)
    : center(c), radius(r) {}

bool Obstacle::checkCollision(const Eigen::Vector3d& point) const
{
    return (point - center).norm() <= radius;
}