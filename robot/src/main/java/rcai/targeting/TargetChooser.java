package rcai.targeting;

import rcai.Geom;
import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.Self;
import rcai.sensors.Sensors;

/**
 * Which enemy to aim at, by the brain's TARGET choice:
 * <ul>
 * <li>keep: ObiWanCleanobi's rule, at every scan: switch to the scanned enemy if we have no target, the target was
 * not seen for 16 turns, or the scanned enemy is 100 px closer</li>
 * <li>nearest, weakest, most dangerous: every turn, the best enemy seen in the last 16 turns; the current target
 * gets a 10 % bonus so the choice does not flicker between two similar enemies</li>
 * </ul>
 */
public final class TargetChooser {

    static final int STALE = 16;
    static final double CLOSER = 100;
    static final double KEEP_BONUS = 1.1;

    private Enemy target;
    private int mode = Action.KEEP;

    public Enemy target() {
        return target;
    }

    public void setMode(int mode) {
        this.mode = mode;
    }

    public void onScan(Enemy e, Self me) {
        if (mode != Action.KEEP || e == target) {
            return;
        }
        if (target == null || !target.alive || me.time - target.lastSeen > STALE
                || Geom.distance(me.x, me.y, target.x, target.y) - e.distance > CLOSER) {
            target = e;
        }
    }

    public void tick(Sensors s) {
        if (target != null && !target.alive) {
            target = null;
        }
        if (mode == Action.KEEP) {
            return;
        }
        Enemy best = null;
        double bestScore = 0;
        for (Enemy e : s.enemies()) {
            if (s.self.time - e.lastSeen > STALE) {
                continue;
            }
            double score = score(e, s);
            if (e == target) {
                score *= KEEP_BONUS;
            }
            if (best == null || score > bestScore) {
                best = e;
                bestScore = score;
            }
        }
        if (best != null) {
            target = best;
        }
    }

    private double score(Enemy e, Sensors s) {
        switch (mode) {
            case Action.NEAREST:
                return 1 / Math.max(e.distance, 1);
            case Action.WEAKEST:
                return 1 / (e.energy + 1);
            default:
                return s.threat(e);
        }
    }
}
