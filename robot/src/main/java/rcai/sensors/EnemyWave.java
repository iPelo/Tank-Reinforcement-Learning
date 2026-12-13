package rcai.sensors;

import rcai.Geom;

/**
 * A bullet an enemy probably fired, seen as a drop in its energy: a circle growing from where the enemy was, at the
 * bullet's speed. Bins are GuessFactors as in ObiWanCleanobi: 31 bins across the widest angle we can reach.
 */
public final class EnemyWave {
    public static final int BINS = 31;
    public static final int MIDDLE = BINS / 2;

    public final Enemy owner;
    public final double x, y, power, speed;
    public final long fireTime;
    /** Direction from the enemy to where we were when it aimed. */
    public final double aimBearing;
    /** Our lateral direction around the enemy when it aimed, +1 or -1. */
    public final int side;

    public EnemyWave(Enemy owner, double x, double y, long fireTime, double power, double aimBearing, int side) {
        this.owner = owner;
        this.x = x;
        this.y = y;
        this.fireTime = fireTime;
        this.power = power;
        this.speed = Geom.bulletSpeed(power);
        this.aimBearing = aimBearing;
        this.side = side;
    }

    public double radius(long now) {
        return (now - fireTime) * speed;
    }

    /** Pixels still to go before the wave reaches (px, py); negative once it has passed. */
    public double remaining(double px, double py, long now) {
        return Geom.distance(x, y, px, py) - radius(now);
    }

    /** The GuessFactor bin of a robot at (px, py) when the wave passes it. */
    public int bin(double px, double py) {
        double offset = Geom.normal(Geom.bearing(x, y, px, py) - aimBearing);
        int index = (int) Math.round(offset / Geom.maxEscapeAngle(speed) * side * MIDDLE + MIDDLE);
        return Math.max(0, Math.min(BINS - 1, index));
    }
}
