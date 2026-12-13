package rcai.radar;

import rcai.Geom;
import rcai.sensors.Self;

/**
 * ObiWanCleanobi's radar: spin while 2 or more enemies are left, so every enemy is seen about every 8 turns; in a
 * duel, lock on: at each scan turn the radar twice the angle to the enemy, so it sweeps over it again next turn.
 * Both methods return a radar turn in radians, or NaN to leave the radar as it is.
 */
public final class Radar {

    /** Every turn: spin in a melee, or when the duel lock was lost (the radar finished its turn without a scan). */
    public double tick(Self me) {
        return me.others > 1 || me.radarTurnRemaining == 0 ? Double.POSITIVE_INFINITY : Double.NaN;
    }

    /** At a scan of the enemy at this absolute bearing. */
    public double onScan(Self me, double bearing) {
        return me.others == 1 ? Geom.normal(bearing - me.radarHeading) * 2 : Double.NaN;
    }
}
