#ifndef TRAJECTORY_PLANNER_HPP
#define TRAJECTORY_PLANNER_HPP

class TrajectoryPlanner
{
private:
    double q0, qf;
    double T;

    double a0, a1, a2, a3;

public:
    TrajectoryPlanner();

    void generateCubic(double start,
                    double end,
                    double max_vel,
                    double max_acc);

    double getPosition(double t) const;
    double getVelocity(double t) const;
    double getAcceleration(double t) const;

    double getFinalTime() const;
};

#endif