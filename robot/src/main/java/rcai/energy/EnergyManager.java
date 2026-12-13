package rcai.energy;

import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.Self;

/**
 * Turns the brain's POWER choice into a shot, within Robocode's rules and ObiWanCleanobi's limits:
 * never more power than it takes to kill the target (its energy / 4 + 0.1), never less than 0.1, and fire only when
 * the gun is cool, aimed within 5 degrees, the target was seen in the last 10 turns and we keep power + 0.1 energy.
 */
public final class EnergyManager {

    static final double AIMED = Math.toRadians(5);
    static final int FRESH = 10;

    /** Bullet power for this POWER option and target, worked out every turn; 0 means hold fire. */
    public double power(int option, Enemy target, Self me) {
        if (option <= Action.HOLD || target == null) {
            return 0;
        }
        double p = option == Action.BY_DISTANCE ? byDistance(target, me) : Action.POWERS[option];
        p = Math.min(p, target.energy / 4 + 0.1);
        return Math.max(p, 0.1);
    }

    /**
     * ObiWanCleanobi's power: 450 / distance in a duel or small melee, 700 / distance with more than 3 enemies (so
     * harder at short range), at most 3, and at most 1 when we have less than 15 energy.
     */
    public static double byDistance(Enemy target, Self me) {
        double p = Math.min(3, (me.others > 3 ? 700 : 450) / Math.max(target.distance, 1));
        return me.energy < 15 ? Math.min(p, 1) : p;
    }

    /** True if a bullet of this power may be fired at the target in this turn. */
    public boolean ready(double power, Enemy target, Self me) {
        return power > 0 && target != null && me.time - target.lastSeen <= FRESH && me.gunHeat == 0
                && Math.abs(me.gunTurnRemaining) < AIMED && me.energy > power + 0.1;
    }

    /** True if the target was seen recently enough to aim at it. */
    public boolean canAim(Enemy target, Self me) {
        return target != null && me.time - target.lastSeen <= FRESH;
    }
}
