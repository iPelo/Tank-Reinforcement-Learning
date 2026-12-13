package rcai.brain;

import rcai.Geom;
import rcai.sensors.Enemy;
import rcai.sensors.EnemyWave;
import rcai.sensors.Self;
import rcai.sensors.Sensors;

import java.util.Arrays;

/**
 * The observation vector "aibot-v1": what the brain sees at each decision, 59 numbers built only from what the robot
 * itself knows. The names and their order are also in config/features/aibot-v1.json, which Python reads; a test
 * checks that both lists are the same. Most values are scaled to about -1..1; the scaling is part of the spec.
 *
 * <pre>
 * own (13)        x, y, heading (sin, cos), velocity, energy, gun heat, distance to each wall, to the nearest corner,
 *                 orbit direction
 * 3 enemies (10)  present, distance, bearing relative to our heading (sin, cos), lateral and advancing speed,
 *                 energy, energy drop (it probably fired), turns since the last scan, is our target;
 *                 the three most threatening enemies (Sensors.threat), empty slots all 0
 * crowd (8)       enemies left, distance to the nearest, enemies within 200 px, enemies per 90 degree sector around
 *                 our heading (front, right, back, left), distance to the centre
 * history (4)     our hit rate (last 20 bullets), bullets that hit us, damage taken and shots fired in 50 turns
 * battle (2)      round, turn in the round
 * danger (2)      enemy waves coming at us, turns until the nearest arrives
 * </pre>
 */
public final class Features {

    public static final String SPEC = "aibot-v1";
    public static final int ENEMY_SLOTS = 3;

    static final String[] OWN = {"x", "y", "heading_sin", "heading_cos", "velocity", "energy", "gun_heat",
            "wall_left", "wall_right", "wall_bottom", "wall_top", "corner", "move_dir"};
    static final String[] ENEMY = {"present", "distance", "bearing_sin", "bearing_cos", "lateral_speed",
            "advancing_speed", "energy", "energy_drop", "age", "is_target"};
    static final String[] REST = {"others", "nearest_distance", "within_200", "sector_front", "sector_right",
            "sector_back", "sector_left", "center_distance",
            "hit_rate", "hits_taken", "damage_taken", "shots_fired",
            "round", "time",
            "waves", "wave_eta"};

    public static final String[] NAMES = names();
    public static final int SIZE = NAMES.length;

    /** Scales: wall distances count up to WALL px, corners up to CORNER px; an energy drop stays visible this long. */
    static final double WALL = 200, CORNER = 300, MAX_GUN_HEAT = 1.6, AGE = 32, DROP_TURNS = 8, TIME = 2500, ETA = 50;

    private final Enemy[] slots = new Enemy[ENEMY_SLOTS];
    private final double[] slotThreat = new double[ENEMY_SLOTS];
    private final int[] sectors = new int[4];

    private static String[] names() {
        String[] out = new String[OWN.length + ENEMY_SLOTS * ENEMY.length + REST.length];
        int i = 0;
        for (String n : OWN) {
            out[i++] = n;
        }
        for (int k = 0; k < ENEMY_SLOTS; k++) {
            for (String n : ENEMY) {
                out[i++] = "enemy" + k + "_" + n;
            }
        }
        for (String n : REST) {
            out[i++] = n;
        }
        return out;
    }

    /** Fills obs (length SIZE) for this turn. moveDirection is the orbit direction, +1 or -1. */
    public void build(Sensors s, Enemy target, int moveDirection, float[] obs) {
        Self me = s.self;
        long now = me.time;
        double w = me.width, h = me.height, diag = me.diagonal();
        int i = 0;

        // own robot
        obs[i++] = (float) (me.x / w);
        obs[i++] = (float) (me.y / h);
        obs[i++] = (float) Math.sin(me.heading);
        obs[i++] = (float) Math.cos(me.heading);
        obs[i++] = (float) (me.velocity / 8);
        obs[i++] = (float) (me.energy / 100);
        obs[i++] = (float) Math.min(1, me.gunHeat / MAX_GUN_HEAT);
        obs[i++] = (float) (Geom.clamp(me.x - Geom.HALF_ROBOT, 0, WALL) / WALL);
        obs[i++] = (float) (Geom.clamp(w - Geom.HALF_ROBOT - me.x, 0, WALL) / WALL);
        obs[i++] = (float) (Geom.clamp(me.y - Geom.HALF_ROBOT, 0, WALL) / WALL);
        obs[i++] = (float) (Geom.clamp(h - Geom.HALF_ROBOT - me.y, 0, WALL) / WALL);
        double cx = Math.min(me.x, w - me.x), cy = Math.min(me.y, h - me.y);
        obs[i++] = (float) (Math.min(Math.hypot(cx, cy), CORNER) / CORNER);
        obs[i++] = moveDirection >= 0 ? 1 : -1;

        // the three most threatening enemies
        Arrays.fill(slots, null);
        for (Enemy e : s.enemies()) {
            double t = s.threat(e);
            for (int k = 0; k < ENEMY_SLOTS; k++) {
                if (slots[k] == null || t > slotThreat[k]) {
                    for (int j = ENEMY_SLOTS - 1; j > k; j--) {
                        slots[j] = slots[j - 1];
                        slotThreat[j] = slotThreat[j - 1];
                    }
                    slots[k] = e;
                    slotThreat[k] = t;
                    break;
                }
            }
        }
        for (int k = 0; k < ENEMY_SLOTS; k++) {
            Enemy e = slots[k];
            if (e == null) {
                for (int j = 0; j < ENEMY.length; j++) {
                    obs[i++] = 0;
                }
                continue;
            }
            double relative = e.bearing - me.heading;
            double course = e.heading - e.bearing;
            obs[i++] = 1;
            obs[i++] = (float) (e.distance / diag);
            obs[i++] = (float) Math.sin(relative);
            obs[i++] = (float) Math.cos(relative);
            obs[i++] = (float) (e.velocity * Math.sin(course) / 8);
            obs[i++] = (float) (-e.velocity * Math.cos(course) / 8);
            obs[i++] = (float) (e.energy / 100);
            obs[i++] = (float) (now - e.dropTime <= DROP_TURNS ? e.lastDrop / 3 : 0);
            obs[i++] = (float) Math.min(1, (now - e.lastSeen) / AGE);
            obs[i++] = e == target ? 1 : 0;
        }

        // crowd
        int within = 0;
        Arrays.fill(sectors, 0);
        double nearest = diag;
        for (Enemy e : s.enemies()) {
            nearest = Math.min(nearest, e.distance);
            if (e.distance < 200) {
                within++;
            }
            double rel = Geom.normal(e.bearing - me.heading) + Math.PI / 4;   // -pi/4 .. 7pi/4 from the front
            int sector = (int) Math.floor((rel < 0 ? rel + 2 * Math.PI : rel) / (Math.PI / 2)) & 3;
            sectors[sector]++;
        }
        obs[i++] = (float) (me.others / 10.0);
        obs[i++] = (float) (nearest / diag);
        obs[i++] = (float) (within / 10.0);
        for (int k = 0; k < 4; k++) {
            obs[i++] = (float) (sectors[k] / 10.0);
        }
        obs[i++] = (float) (Geom.distance(me.x, me.y, w / 2, h / 2) / (diag / 2));

        // history
        obs[i++] = (float) s.hitRate();
        obs[i++] = (float) (s.hitsTaken(Sensors.RECENT) / 5.0);
        obs[i++] = (float) (s.damageTaken(Sensors.RECENT) / 20.0);
        obs[i++] = (float) (s.shotsFired(Sensors.RECENT) / 5.0);

        // battle
        obs[i++] = (float) (me.round / (double) Math.max(1, me.numRounds - 1));
        obs[i++] = (float) Math.min(1, now / TIME);

        // danger
        obs[i++] = (float) (s.incomingWaves() / 5.0);
        double eta = ETA;
        for (EnemyWave wave : s.waves()) {
            double left = wave.remaining(me.x, me.y, now);
            if (left > 0) {
                eta = Math.min(eta, left / wave.speed);
            }
        }
        obs[i++] = (float) (eta / ETA);
        if (i != SIZE) {
            throw new IllegalStateException("aibot-v1 has " + SIZE + " features, built " + i);
        }
    }
}
