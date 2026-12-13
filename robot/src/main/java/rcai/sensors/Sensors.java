package rcai.sensors;

import rcai.Geom;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Everything the robot knows, from the Robocode API only: its own state, every enemy it has scanned, the enemy
 * shots it detected from energy drops (waves), and a short history of hits and shots.
 *
 * The robot feeds it events (onScan, onBulletHit, ...) and calls update() once per turn after copying its own
 * state into self.
 */
public final class Sensors {

    /** Turns that count as "recent" for the history features. */
    public static final int RECENT = 50;
    /** A wave is dropped this many pixels after it passed us (ObiWanCleanobi). */
    static final double WAVE_PASSED = 50;

    public final Self self = new Self();
    private final Map<String, Enemy> enemies = new HashMap<>();
    private final List<EnemyWave> waves = new ArrayList<>();

    private final long[] shotTimes = new long[16];
    private int shotCount;
    private final long[] hitTimes = new long[32];
    private final double[] hitDamage = new double[32];
    private int hitCount;
    private final boolean[] resolved = new boolean[20];
    private int resolvedCount;

    public Collection<Enemy> enemies() {
        return enemies.values();
    }

    public Enemy enemy(String name) {
        return enemies.get(name);
    }

    public List<EnemyWave> waves() {
        return waves;
    }

    /**
     * A scan. Bearing is relative to our heading, as ScannedRobotEvent gives it. If the enemy's energy dropped by
     * 0.1 to 3 since the last scan, it probably fired: a wave is added from where it was, aimed at where we were
     * (enemy.dropTime is then this turn).
     */
    public Enemy onScan(String name, double bearing, double distance, double energy, double heading, double velocity) {
        Self s = self;
        long now = s.time;
        double angle = s.heading + bearing;
        double x = s.x + Math.sin(angle) * distance;
        double y = s.y + Math.cos(angle) * distance;
        Enemy e = enemies.get(name);
        if (e == null) {
            e = new Enemy(name);
            enemies.put(name, e);
            e.turnRate = 0;
            e.seenFromX = s.x;
            e.seenFromY = s.y;
        } else {
            double drop = e.energy - energy;
            if (drop >= 0.0999 && drop <= 3) {
                double aim = Geom.bearing(e.x, e.y, e.seenFromX, e.seenFromY);
                waves.add(new EnemyWave(e, e.x, e.y, now - 1, drop, aim, e.ourSide));
                e.lastDrop = drop;
                e.dropTime = now;
            }
            e.turnRate = Geom.normal(heading - e.heading) / Math.max(1, now - e.lastSeen);
        }
        e.x = x;
        e.y = y;
        e.energy = energy;
        e.heading = heading;
        e.velocity = velocity;
        e.lastSeen = now;
        e.distance = distance;
        e.bearing = angle;
        double lateral = velocity * Math.sin(heading - angle);
        if (lateral > 0) {
            e.side = 1;
        } else if (lateral < 0) {
            e.side = -1;
        }
        double ours = s.velocity * Math.sin(s.heading - angle);
        if (ours > 0) {
            e.ourSide = -1;
        } else if (ours < 0) {
            e.ourSide = 1;
        }
        e.seenFromX = s.x;
        e.seenFromY = s.y;
        return e;
    }

    /** Our bullet hit this enemy; its energy afterwards is known exactly, so the drop is not taken for a shot. */
    public void onBulletHit(String victim, double energyAfter) {
        Enemy e = enemies.get(victim);
        if (e != null) {
            e.energy = energyAfter;
        }
        resolve(true);
    }

    public void onBulletMissed() {
        resolve(false);
    }

    /** An enemy bullet hit us: the shooter gains 3 x power energy, which would otherwise hide its next shot. */
    public void onHitByBullet(String shooter, double power) {
        Enemy e = enemies.get(shooter);
        if (e != null) {
            e.energy += 3 * power;
        }
        hitTimes[hitCount % hitTimes.length] = self.time;
        hitDamage[hitCount % hitDamage.length] = Geom.damage(power);
        hitCount++;
    }

    public void onFired() {
        shotTimes[shotCount % shotTimes.length] = self.time;
        shotCount++;
    }

    public void onRobotDeath(String name) {
        Enemy e = enemies.remove(name);
        if (e != null) {
            e.alive = false;
        }
    }

    private void resolve(boolean hit) {
        resolved[resolvedCount % resolved.length] = hit;
        resolvedCount++;
    }

    /** Once per turn, after self was copied: distances, who is near whom, and waves that have passed. */
    public void update() {
        Self s = self;
        for (Enemy e : enemies.values()) {
            e.distance = Geom.distance(s.x, s.y, e.x, e.y);
            e.bearing = Geom.bearing(s.x, s.y, e.x, e.y);
            e.nearestOtherSq = Double.MAX_VALUE;
            for (Enemy o : enemies.values()) {
                if (o != e) {
                    e.nearestOtherSq = Math.min(e.nearestOtherSq, Geom.distanceSq(e.x, e.y, o.x, o.y));
                }
            }
        }
        for (int i = waves.size() - 1; i >= 0; i--) {
            if (waves.get(i).remaining(s.x, s.y, s.time) < -WAVE_PASSED) {
                waves.remove(i);
            }
        }
    }

    /** The wave that will reach us first among those that have not reached us yet, or null. */
    public EnemyWave nextWave() {
        EnemyWave next = null;
        double soonest = Double.MAX_VALUE;
        for (EnemyWave w : waves) {
            double left = w.remaining(self.x, self.y, self.time);
            if (left > 0 && left / w.speed < soonest) {
                soonest = left / w.speed;
                next = w;
            }
        }
        return next;
    }

    /** Waves that have not reached us yet. */
    public int incomingWaves() {
        int n = 0;
        for (EnemyWave w : waves) {
            if (w.remaining(self.x, self.y, self.time) > 0) {
                n++;
            }
        }
        return n;
    }

    /** True if we are closer to e than any other enemy is: then e probably targets us. */
    public boolean nearestTo(Enemy e) {
        return e.distance * e.distance < e.nearestOtherSq;
    }

    /** How dangerous e is to us: its energy over its distance, doubled if we are the robot nearest to it. */
    public double threat(Enemy e) {
        double t = (e.energy + 10) / Math.max(e.distance, 50);
        return nearestTo(e) ? 2 * t : t;
    }

    /** Hits among our last (up to 20) bullets that hit or missed; 0 before the first. */
    public double hitRate() {
        int n = Math.min(resolvedCount, resolved.length);
        if (n == 0) {
            return 0;
        }
        int hits = 0;
        for (int i = 0; i < n; i++) {
            if (resolved[i]) {
                hits++;
            }
        }
        return hits / (double) n;
    }

    public int shotsFired(int turns) {
        return countSince(shotTimes, shotCount, self.time - turns);
    }

    public int hitsTaken(int turns) {
        return countSince(hitTimes, hitCount, self.time - turns);
    }

    public double damageTaken(int turns) {
        double sum = 0;
        int n = Math.min(hitCount, hitTimes.length);
        for (int i = 0; i < n; i++) {
            if (hitTimes[i] > self.time - turns) {
                sum += hitDamage[i];
            }
        }
        return sum;
    }

    private static int countSince(long[] times, int count, long after) {
        int n = Math.min(count, times.length);
        int k = 0;
        for (int i = 0; i < n; i++) {
            if (times[i] > after) {
                k++;
            }
        }
        return k;
    }
}
