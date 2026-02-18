#include "Kinematics.hpp"
#include <cmath>

Kinematics::Kinematics(double l1, double l2, double l3)
    : L1(l1), L2(l2), L3(l3) {}

Eigen::Vector3d Kinematics::forward(const Eigen::Vector3d& q) const
{
    double q1 = q(0);
    double q2 = q(1);
    double q3 = q(2);

    double x = L1*cos(q1)
            + L2*cos(q1 + q2)
            + L3*cos(q1 + q2 + q3);

    double y = L1*sin(q1)
            + L2*sin(q1 + q2)
            + L3*sin(q1 + q2 + q3);

    return Eigen::Vector3d(x, y, 0);
}

bool Kinematics::withinLimits(const Eigen::Vector3d& q) const
{
    double limit = M_PI;

    for(int i = 0; i < 3; i++)
    {
        if(q(i) < -limit || q(i) > limit)
            return false;
    }
    return true;
}

std::vector<Eigen::Vector3d>
Kinematics::inverse(const Eigen::Vector3d& target) const
{
    std::vector<Eigen::Vector3d> solutions;

    double x = target(0);
    double y = target(1);

    double r2 = x*x + y*y;

    double L2_eff = L2 + L3;

    double cos_q2 = (r2 - L1*L1 - L2_eff*L2_eff) / (2*L1*L2_eff);

    if(std::abs(cos_q2) > 1.0)
        return solutions;

    double sin_q2_pos = std::sqrt(1 - cos_q2*cos_q2);
    double sin_q2_neg = -sin_q2_pos;

    std::vector<double> q2_candidates = {
        atan2(sin_q2_pos, cos_q2),
        atan2(sin_q2_neg, cos_q2)
    };

    for(double q2 : q2_candidates)
    {
        double k1 = L1 + L2_eff*cos(q2);
        double k2 = L2_eff*sin(q2);

        double q1 = atan2(y, x) - atan2(k2, k1);

        double q3 = 0.0;

        Eigen::Vector3d sol(q1, q2, q3);

        if(withinLimits(sol))
            solutions.push_back(sol);
    }

    return solutions;
}


// ==============================
// Collision Utilities
// ==============================

static bool segmentCircleCollision(
    const Eigen::Vector2d& p1,
    const Eigen::Vector2d& p2,
    const Eigen::Vector2d& center,
    double radius)
{
    Eigen::Vector2d d = p2 - p1;
    Eigen::Vector2d f = p1 - center;

    double a = d.dot(d);
    double b = 2 * f.dot(d);
    double c = f.dot(f) - radius * radius;

    double discriminant = b*b - 4*a*c;

    if(discriminant < 0)
        return false;

    discriminant = std::sqrt(discriminant);

    double t1 = (-b - discriminant) / (2*a);
    double t2 = (-b + discriminant) / (2*a);

    if(t1 >= 0 && t1 <= 1) return true;
    if(t2 >= 0 && t2 <= 1) return true;

    return false;
}

bool Kinematics::isInCollision(
    const Eigen::Vector3d& q,
    const Eigen::Vector2d& obstacle_center,
    double obstacle_radius) const
{
    Eigen::Vector2d base(0, 0);

    double q1 = q(0);
    double q2 = q(1);
    double q3 = q(2);

    Eigen::Vector2d joint1(
        L1*cos(q1),
        L1*sin(q1)
    );

    Eigen::Vector2d joint2(
        L1*cos(q1) + L2*cos(q1 + q2),
        L1*sin(q1) + L2*sin(q1 + q2)
    );

    Eigen::Vector2d ee(
        L1*cos(q1) + L2*cos(q1 + q2) + L3*cos(q1 + q2 + q3),
        L1*sin(q1) + L2*sin(q1 + q2) + L3*sin(q1 + q2 + q3)
    );

    if(segmentCircleCollision(base, joint1, obstacle_center, obstacle_radius)) return true;
    if(segmentCircleCollision(joint1, joint2, obstacle_center, obstacle_radius)) return true;
    if(segmentCircleCollision(joint2, ee, obstacle_center, obstacle_radius)) return true;

    return false;
}