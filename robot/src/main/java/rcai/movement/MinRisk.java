package rcai.movement;

import rcai.Geom;
import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.Self;
import rcai.sensors.Sensors;

/**
 * ObiWanCleanobi's melee movement: keep a destination; each turn, try 30 random points 100 to 200 px away and move
 * to the one with the lowest risk. A point is risky near strong enemies, on the line between us and an enemy, and
 * very risky (x 4) where we would be an enemy's nearest robot; points near where we just were cost a little too.
 *
 * With an anchor (hold a corner), the random points lie within 120 px of the anchor instead.
 * The risk appetite scales the enemy terms: cautious 1.5 and x 6, normal 1 and x 4 (ObiWanCleanobi), aggressive
 * 0.6 and x 2.
 */
public final class MinRisk {

    static final int CANDIDATES = 30;
    static final double MARGIN = 60;
    static final double ANCHOR_RADIUS = 120;
    static final double[] ENEMY_WEIGHT = {1.5, 1, 0.6};
    static final double[] NEAREST_FACTOR = {6, 4, 2};

    private double goX, goY;  // destination; goX = 0: none

    public void reset() {
        goX = 0;
    }

    public double destinationX() {
        return goX;
    }

    public double destinationY() {
        return goY;
    }

    /** Direction to move in this turn. (lastX, lastY): where we were at the last scan of the target. */
    public double angle(Sensors s, double lastX, double lastY, int appetite, double anchorX, double anchorY) {
        Self me = s.self;
        boolean anchored = !Double.isNaN(anchorX);
        double best = Double.MAX_VALUE;
        if (goX > 0 && Geom.distance(goX, goY, me.x, me.y) > 20
                && (!anchored || Geom.distance(goX, goY, anchorX, anchorY) <= ANCHOR_RADIUS + MARGIN)) {
            best = risk(s, goX, goY, lastX, lastY, appetite);
        }
        for (int i = 0; i < CANDIDATES; i++) {
            double a = Math.random() * 2 * Math.PI;
            double cx = me.x, cy = me.y, d;
            if (anchored) {
                cx = anchorX;
                cy = anchorY;
                d = Math.random() * ANCHOR_RADIUS;
            } else {
                d = 100 + Math.random() * 100;
            }
            double x = Geom.clamp(cx + Math.sin(a) * d, MARGIN, me.width - MARGIN);
            double y = Geom.clamp(cy + Math.cos(a) * d, MARGIN, me.height - MARGIN);
            double r = risk(s, x, y, lastX, lastY, appetite);
            if (r < best) {
                best = r;
                goX = x;
                goY = y;
            }
        }
        return Geom.bearing(me.x, me.y, goX, goY);
    }

    public double risk(Sensors s, double x, double y, double lastX, double lastY, int appetite) {
        Self me = s.self;
        double r = 0.08 / (Geom.distanceSq(x, y, lastX, lastY) + 1);
        double myEnergy = Math.max(me.energy, 0.1);
        double toPoint = Geom.bearing(me.x, me.y, x, y);
        int a = appetite >= 0 && appetite < ENEMY_WEIGHT.length ? appetite : Action.NORMAL;
        for (Enemy e : s.enemies()) {
            double d = Geom.distanceSq(x, y, e.x, e.y) + 1;
            double line = Math.cos(toPoint - Geom.bearing(e.x, e.y, x, y));
            double threat = Math.min(e.energy / myEnergy, 2) * (1 + Math.abs(line)) / d * ENEMY_WEIGHT[a];
            if (d < e.nearestOtherSq) {
                threat *= NEAREST_FACTOR[a];
            }
            r += threat;
        }
        return r;
    }
}
