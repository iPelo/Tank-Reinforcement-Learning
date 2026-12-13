package rcai.movement;

import rcai.Geom;
import rcai.sensors.EnemyWave;
import rcai.sensors.Self;
import rcai.sensors.Sensors;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * ObiWanCleanobi's wave surfing: for the wave that reaches us first, simulate orbiting clockwise and counter-clockwise
 * until it passes, and go the way that ends in the GuessFactor bin where this enemy has hit us less. When a bullet
 * hits us, the bin it hit is counted for its owner, spread a little to the neighbouring bins.
 */
public final class WaveSurfer {

    static final int MAX_TURNS = 100;

    /** Per enemy name; static, so it carries over from round to round within a battle. */
    private static final Map<String, double[]> DANGER = new HashMap<>();

    public static double[] danger(String name) {
        double[] d = DANGER.get(name);
        if (d == null) {
            d = new double[EnemyWave.BINS];
            DANGER.put(name, d);
        }
        return d;
    }

    /** The orbit direction to take now (+1 or -1); the current one if there is no wave or both ways are equal. */
    public int choose(Sensors s, int direction, double near, double far) {
        EnemyWave w = s.nextWave();
        if (w == null) {
            return direction;
        }
        double left = predict(s.self, w, -1, near, far);
        double right = predict(s.self, w, 1, near, far);
        if (left < right) {
            return -1;
        }
        if (right < left) {
            return 1;
        }
        return direction;
    }

    /** Danger of the bin we would be in when w passes, orbiting its source in direction dir. */
    static double predict(Self me, EnemyWave w, int dir, double near, double far) {
        double x = me.x, y = me.y, heading = me.heading, v = me.velocity;
        long time = me.time;
        for (int i = 0; i < MAX_TURNS; i++) {
            double angle = Movement.orbit(x, y, w.x, w.y, dir, near, far);
            angle = Geom.wallSmooth(x, y, angle, dir, me.width, me.height);
            double turn = Geom.normal(angle - heading);
            boolean forward = true;
            if (Math.abs(turn) > Math.PI / 2) {
                turn = Geom.normal(turn + Math.PI);
                forward = false;
            }
            double maxTurn = Math.toRadians(10 - 0.75 * Math.abs(v));
            heading += Geom.clamp(turn, -maxTurn, maxTurn);
            if (forward) {
                v = v < 0 ? v + 2 : Math.min(8, v + 1);
            } else {
                v = v > 0 ? v - 2 : Math.max(-8, v - 1);
            }
            x += Math.sin(heading) * v;
            y += Math.cos(heading) * v;
            time++;
            if ((time - w.fireTime) * w.speed > Geom.distance(x, y, w.x, w.y)) {
                break;
            }
        }
        return danger(w.owner.name)[w.bin(x, y)];
    }

    /** A bullet of this speed from shooter hit us: count the bin of the wave it came with. */
    public void onHitByBullet(Sensors s, String shooter, double bulletSpeed) {
        Self me = s.self;
        List<EnemyWave> waves = s.waves();
        for (int i = 0; i < waves.size(); i++) {
            EnemyWave w = waves.get(i);
            if (w.owner.name.equals(shooter) && Math.abs(w.speed - bulletSpeed) < 0.01
                    && Math.abs(w.radius(me.time) - Geom.distance(me.x, me.y, w.x, w.y)) < 50) {
                double[] stats = danger(shooter);
                int hit = w.bin(me.x, me.y);
                for (int j = 0; j < stats.length; j++) {
                    stats[j] += 1.0 / ((j - hit) * (j - hit) + 1);
                }
                waves.remove(i);
                return;
            }
        }
    }
}
