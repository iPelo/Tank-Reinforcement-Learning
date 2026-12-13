package rcai.movement;

import rcai.Geom;
import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.Self;
import rcai.sensors.Sensors;

/**
 * Carries out the brain's MOVE choice every turn and leaves the command in turn and ahead:
 * <ul>
 * <li>minimum risk (MinRisk), and hold a corner: minimum risk around the safest corner</li>
 * <li>orbit the target: move at right angles to it, a little away when too close, a little closer when too far</li>
 * <li>wave surf: orbit, choosing the direction with WaveSurfer at each enemy wave</li>
 * <li>approach: drive straight at the target (ramming)</li>
 * <li>retreat: anti-gravity away from every enemy (stronger and nearer ones push harder) and from the walls</li>
 * </ul>
 * Every mode but approach steers along the walls (Geom.wallSmooth). As in ObiWanCleanobi, the orbit direction
 * flips at random (4 % per turn) while 2 or more enemies are left, and when we ram a robot. Modes that need a
 * target fall back to minimum risk (or straight on in a duel) when there is none.
 */
public final class Movement {

    /** ObiWanCleanobi moves up to 100 px per command and renews the command every turn. */
    static final double STEP = 100;
    /** Preferred distance band when orbiting, per risk appetite (cautious, normal, aggressive). */
    static final double[] NEAR = {450, 350, 150};
    static final double[] FAR = {650, 550, 300};
    static final double CORNER_INSET = 60;

    private final MinRisk minRisk = new MinRisk();
    private final WaveSurfer surfer = new WaveSurfer();
    private int direction = 1;
    private double anchorX = Double.NaN, anchorY = Double.NaN;

    /** The command for this turn: turn right by this (radians), then move ahead this far (negative: back). */
    public double turn, ahead;

    public int direction() {
        return direction;
    }

    public void flip() {
        direction = -direction;
    }

    public WaveSurfer surfer() {
        return surfer;
    }

    public MinRisk minRisk() {
        return minRisk;
    }

    public void onHitRobot() {
        direction = -direction;
        minRisk.reset();
    }

    /** At each decision: hold-a-corner picks its corner then; other modes forget it. */
    public void onDecision(int mode, int appetite, Sensors s, Enemy target) {
        if (mode == Action.HOLD_CORNER) {
            chooseCorner(s, target, appetite);
        } else {
            anchorX = Double.NaN;
        }
    }

    public void tick(int mode, int appetite, Sensors s, Enemy target) {
        Self me = s.self;
        if (me.others > 1 && Math.random() < 0.04) {
            direction = -direction;
        }
        int a = appetite >= 0 && appetite < NEAR.length ? appetite : Action.NORMAL;
        if (target == null && (mode == Action.ORBIT || mode == Action.WAVE_SURF || mode == Action.APPROACH)) {
            mode = me.others > 1 ? Action.MIN_RISK : -1;
        }
        double lastX = target != null ? target.seenFromX : me.x;
        double lastY = target != null ? target.seenFromY : me.y;
        double distance = STEP;
        boolean smooth = true;
        double angle;
        switch (mode) {
            case Action.MIN_RISK:
                angle = minRisk.angle(s, lastX, lastY, a, Double.NaN, Double.NaN);
                break;
            case Action.HOLD_CORNER:
                if (Double.isNaN(anchorX)) {
                    chooseCorner(s, target, a);
                }
                angle = minRisk.angle(s, lastX, lastY, a, anchorX, anchorY);
                break;
            case Action.ORBIT:
                angle = orbit(me.x, me.y, target.x, target.y, direction, NEAR[a], FAR[a]);
                break;
            case Action.WAVE_SURF:
                direction = surfer.choose(s, direction, NEAR[a], FAR[a]);
                angle = orbit(me.x, me.y, target.x, target.y, direction, NEAR[a], FAR[a]);
                break;
            case Action.APPROACH:
                angle = Geom.bearing(me.x, me.y, target.x, target.y);
                distance = target.distance + 40;
                smooth = false;
                break;
            case Action.RETREAT:
                angle = retreat(s);
                break;
            default:
                angle = me.heading;
        }
        if (smooth) {
            angle = Geom.wallSmooth(me.x, me.y, angle, direction, me.width, me.height);
        }
        double t = Geom.normal(angle - me.heading);
        if (Math.abs(t) > Math.PI / 2) {
            turn = Geom.normal(t + Math.PI);
            ahead = -distance;
        } else {
            turn = t;
            ahead = distance;
        }
    }

    /**
     * Direction for orbiting (fromX, fromY) in direction dir: at right angles to it, turned 0.5 rad away when
     * nearer than near, 0.3 rad towards it when farther than far (ObiWanCleanobi: 350 and 550).
     */
    public static double orbit(double x, double y, double fromX, double fromY, int dir, double near, double far) {
        double distance = Geom.distance(x, y, fromX, fromY);
        double away = 0;
        if (distance < near) {
            away = 0.5;
        } else if (distance > far) {
            away = -0.3;
        }
        return Geom.bearing(x, y, fromX, fromY) + dir * (Math.PI / 2 + away);
    }

    /** Anti-gravity: away from enemies (weight (energy + 20) / distance squared) and from the walls. */
    static double retreat(Sensors s) {
        Self me = s.self;
        double fx = 0, fy = 0;
        for (Enemy e : s.enemies()) {
            double d2 = Math.max(Geom.distanceSq(me.x, me.y, e.x, e.y), 1);
            double d = Math.sqrt(d2);
            double w = (e.energy + 20) / d2;
            fx += (me.x - e.x) / d * w;
            fy += (me.y - e.y) / d * w;
        }
        double left = Math.max(me.x - Geom.HALF_ROBOT, 1), right = Math.max(me.width - Geom.HALF_ROBOT - me.x, 1);
        double bottom = Math.max(me.y - Geom.HALF_ROBOT, 1), top = Math.max(me.height - Geom.HALF_ROBOT - me.y, 1);
        fx += 5 / (left * left) - 5 / (right * right);
        fy += 5 / (bottom * bottom) - 5 / (top * top);
        return Math.atan2(fx, fy);
    }

    /** The corner (inset 60 px) with the lowest minimum-risk value. */
    private void chooseCorner(Sensors s, Enemy target, int appetite) {
        Self me = s.self;
        double lastX = target != null ? target.seenFromX : me.x;
        double lastY = target != null ? target.seenFromY : me.y;
        double best = Double.MAX_VALUE;
        for (int i = 0; i < 4; i++) {
            double x = (i & 1) == 0 ? CORNER_INSET : me.width - CORNER_INSET;
            double y = (i & 2) == 0 ? CORNER_INSET : me.height - CORNER_INSET;
            double r = minRisk.risk(s, x, y, lastX, lastY, appetite);
            if (r < best) {
                best = r;
                anchorX = x;
                anchorY = y;
            }
        }
    }
}
