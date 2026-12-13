package rcai;

import robocode.util.Utils;

/**
 * Geometry and Robocode physics shared by the modules. Angles are Robocode's: radians, 0 = north (up), clockwise,
 * so a point at distance d in direction a from (x, y) is (x + d sin a, y + d cos a).
 */
public final class Geom {

    /** Half the size of a robot: its centre stays this far from the walls. */
    public static final double HALF_ROBOT = 18;

    private Geom() {
    }

    /** Direction from (fromX, fromY) to (toX, toY). */
    public static double bearing(double fromX, double fromY, double toX, double toY) {
        return Math.atan2(toX - fromX, toY - fromY);
    }

    public static double distance(double x1, double y1, double x2, double y2) {
        return Math.hypot(x2 - x1, y2 - y1);
    }

    public static double distanceSq(double x1, double y1, double x2, double y2) {
        double dx = x2 - x1, dy = y2 - y1;
        return dx * dx + dy * dy;
    }

    public static double clamp(double v, double lo, double hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    /** Angle in -pi..pi. */
    public static double normal(double angle) {
        return Utils.normalRelativeAngle(angle);
    }

    /** Robocode's bullet speed: 20 - 3 x power. */
    public static double bulletSpeed(double power) {
        return 20 - 3 * power;
    }

    /** The widest angle a robot at full speed (8) can move off the line of a bullet with this speed. */
    public static double maxEscapeAngle(double bulletSpeed) {
        return Math.asin(8 / bulletSpeed);
    }

    /** Robocode's bullet damage: 4 x power, plus 2 x (power - 1) above power 1. */
    public static double damage(double power) {
        return 4 * power + Math.max(0, 2 * (power - 1));
    }

    /**
     * Wall smoothing from ObiWanCleanobi: turns the angle by direction x 0.1 radians (at most 60 times) until the
     * point 140 pixels ahead is at least 40 pixels inside the battlefield.
     */
    public static double wallSmooth(double x, double y, double angle, int direction, double width, double height) {
        int tries = 0;
        while (!inside(x, y, angle, width, height) && tries < 60) {
            angle += direction * 0.1;
            tries++;
        }
        return angle;
    }

    static boolean inside(double x, double y, double angle, double width, double height) {
        double nx = x + Math.sin(angle) * 140;
        double ny = y + Math.cos(angle) * 140;
        return nx > 40 && ny > 40 && nx < width - 40 && ny < height - 40;
    }
}
