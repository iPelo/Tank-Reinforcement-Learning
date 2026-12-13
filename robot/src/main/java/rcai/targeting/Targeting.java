package rcai.targeting;

import rcai.Geom;
import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.EnemyWave;
import rcai.sensors.Self;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The four guns: head-on, linear, circular and GuessFactor (circular and GuessFactor as in ObiWanCleanobi).
 *
 * GuessFactor learning: every turn the target is scanned (with 4 or fewer enemies left) a virtual wave leaves our
 * gun. When it reaches the enemy, the bin where the enemy was is counted, and each gun whose aim would have hit
 * gets a virtual hit. The brain uses the virtual hits to pick a gun.
 */
public final class Targeting {

    /** ObiWanCleanobi learns with up to this many enemies left. */
    public static final int LEARN_MAX_OTHERS = 4;
    /** How far ahead the linear and circular guns predict, in turns. */
    static final int HORIZON = 100;

    /** Per enemy name; static, so it carries over from round to round within a battle. */
    private static final Map<String, GunStats> STATS = new HashMap<>();

    final List<GunWave> waves = new ArrayList<>();

    public static GunStats stats(String name) {
        GunStats s = STATS.get(name);
        if (s == null) {
            s = new GunStats();
            STATS.put(name, s);
        }
        return s;
    }

    /** Absolute gun angle for this gun (an Action.GUN option), target and bullet power. */
    public double aim(int gun, Enemy e, double power, Self me) {
        switch (gun) {
            case Action.HEAD_ON:
                return headOn(e, me);
            case Action.LINEAR:
                return linear(e, power, me);
            case Action.GUESS_FACTOR:
                return guessFactor(e, power, me);
            default:
                return circular(e, power, me);
        }
    }

    /** Straight at where the enemy was last seen. */
    public static double headOn(Enemy e, Self me) {
        return Geom.bearing(me.x, me.y, e.x, e.y);
    }

    /** Where the enemy will be if it keeps its heading and speed. */
    public static double linear(Enemy e, double power, Self me) {
        return predict(e, power, me, 0);
    }

    /** Where the enemy will be if it keeps its speed and turn rate (ObiWanCleanobi's main gun). */
    public static double circular(Enemy e, double power, Self me) {
        return predict(e, power, me, e.turnRate);
    }

    /**
     * Moves the enemy forward from its last scan, one turn at a time, until a bullet fired now would have reached
     * it (at most HORIZON turns), keeping it inside the walls.
     */
    static double predict(Enemy e, double power, Self me, double turnRate) {
        double px = e.x, py = e.y, heading = e.heading;
        double speed = Geom.bulletSpeed(power);
        double lo = Geom.HALF_ROBOT, hiX = me.width - Geom.HALF_ROBOT, hiY = me.height - Geom.HALF_ROBOT;
        long time = e.lastSeen;
        while ((time - me.time) * speed < Geom.distance(me.x, me.y, px, py) && time - me.time < HORIZON) {
            px = Geom.clamp(px + Math.sin(heading) * e.velocity, lo, hiX);
            py = Geom.clamp(py + Math.cos(heading) * e.velocity, lo, hiY);
            heading += turnRate;
            time++;
        }
        return Geom.bearing(me.x, me.y, px, py);
    }

    /** The bin the enemy was found in most often, turned into an angle on its side of the line to it. */
    public static double guessFactor(Enemy e, double power, Self me) {
        double[] bins = stats(e.name).bins;
        int best = EnemyWave.MIDDLE;
        for (int i = 0; i < bins.length; i++) {
            if (bins[i] > bins[best]) {
                best = i;
            }
        }
        double escape = Geom.maxEscapeAngle(Geom.bulletSpeed(power));
        return Geom.bearing(me.x, me.y, e.x, e.y)
                + e.side * (best - EnemyWave.MIDDLE) / (double) EnemyWave.MIDDLE * escape;
    }

    /**
     * Run in turns where e was just scanned: counts the virtual waves that have reached it, then sends a new one
     * with every gun's aim for this power. Waves that crossed the whole field without meeting their enemy (it was
     * not scanned again, or is no longer the target) are dropped.
     */
    public void learn(Enemy e, double power, Self me) {
        GunStats st = stats(e.name);
        double across = me.diagonal() + Geom.HALF_ROBOT;
        for (int i = waves.size() - 1; i >= 0; i--) {
            GunWave w = waves.get(i);
            if (w.target != e) {
                if ((me.time - w.time) * w.speed > across) {
                    waves.remove(i);
                }
                continue;
            }
            double reach = Geom.distance(w.x, w.y, e.x, e.y);
            if ((me.time - w.time) * w.speed >= reach) {
                double real = Geom.bearing(w.x, w.y, e.x, e.y);
                double offset = Geom.normal(real - w.bearing);
                int bin = (int) Math.round(offset / Geom.maxEscapeAngle(w.speed) * w.side * EnemyWave.MIDDLE
                        + EnemyWave.MIDDLE);
                st.bins[Math.max(0, Math.min(EnemyWave.BINS - 1, bin))]++;
                double size = Math.atan(Geom.HALF_ROBOT / reach);
                for (int g = 0; g < w.aims.length; g++) {
                    if (Math.abs(Geom.normal(real - w.aims[g])) < size) {
                        st.virtualHits[g]++;
                    }
                }
                waves.remove(i);
            }
        }
        GunWave w = new GunWave(e, me.x, me.y, me.time, Geom.bulletSpeed(power), Geom.bearing(me.x, me.y, e.x, e.y),
                e.side);
        w.aims[Action.HEAD_ON] = headOn(e, me);
        w.aims[Action.LINEAR] = linear(e, power, me);
        w.aims[Action.CIRCULAR] = circular(e, power, me);
        w.aims[Action.GUESS_FACTOR] = guessFactor(e, power, me);
        waves.add(w);
    }

    public void onRobotDeath(Enemy e) {
        for (int i = waves.size() - 1; i >= 0; i--) {
            if (waves.get(i).target == e) {
                waves.remove(i);
            }
        }
    }

    static final class GunWave {
        final Enemy target;
        final double x, y, speed, bearing;
        final long time;
        final int side;
        final double[] aims = new double[Action.HEADS[Action.GUN]];

        GunWave(Enemy target, double x, double y, long time, double speed, double bearing, int side) {
            this.target = target;
            this.x = x;
            this.y = y;
            this.time = time;
            this.speed = speed;
            this.bearing = bearing;
            this.side = side;
        }
    }
}
