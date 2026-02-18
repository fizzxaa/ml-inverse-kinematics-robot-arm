#include "TrajectoryPlanner.hpp"
#include <cmath>
#include <algorithm>

TrajectoryPlanner::TrajectoryPlanner()
{
    q0 = qf = 0;
    T = 0;
}

void TrajectoryPlanner::generateCubic(double start,
                                    double end,
                                    double max_vel,
                                    double max_acc)
{
    q0 = start;
    qf = end;

    double distance = std::abs(qf - q0);

    double T_vel = distance / max_vel;
    double T_acc = std::sqrt(distance / max_acc);

    T = std::max(T_vel, T_acc);

    if(T < 0.1)
        T = 0.1;

    a0 = q0;
    a1 = 0;
    a2 = 3*(qf - q0)/(T*T);
    a3 = -2*(qf - q0)/(T*T*T);
}

double TrajectoryPlanner::getPosition(double t) const
{
    if(t > T) t = T;

    return a0 + a1*t + a2*t*t + a3*t*t*t;
}

double TrajectoryPlanner::getVelocity(double t) const
{
    if(t > T) t = T;

    return a1 + 2*a2*t + 3*a3*t*t;
}

double TrajectoryPlanner::getAcceleration(double t) const
{
    if(t > T) t = T;

    return 2*a2 + 6*a3*t;
}

double TrajectoryPlanner::getFinalTime() const
{
    return T;
}