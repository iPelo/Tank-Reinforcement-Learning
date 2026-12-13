package rcai.sensors;

/**
 * Our own robot's state in the current turn, copied from the robot once per turn. The modules read it from here
 * instead of calling the robot, so they can be tested without a battle. Angles in radians.
 */
public final class Self {
    public long time;
    public int round, numRounds, others;
    public double x, y, heading, velocity, energy;
    public double gunHeat, gunHeading, gunTurnRemaining;
    public double radarHeading, radarTurnRemaining;
    public double width = 600, height = 600;

    public double diagonal() {
        return Math.hypot(width, height);
    }
}
