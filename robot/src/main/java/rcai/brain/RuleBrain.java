package rcai.brain;

import rcai.sensors.Enemy;
import rcai.sensors.Sensors;
import rcai.sensors.Self;
import rcai.targeting.GunStats;
import rcai.targeting.Targeting;

/**
 * The fixed rule that plays until the network exists. It makes the choices ObiWanCleanobi makes:
 * <ul>
 * <li>movement: minimum risk while there are 2 or more enemies, wave surfing (orbit plus dodging) in a duel</li>
 * <li>risk appetite: normal (ObiWanCleanobi's weights and distances)</li>
 * <li>target: keep the current one (switch when it is not seen for 16 turns or another is 100 px closer)</li>
 * <li>gun: circular; GuessFactor once its virtual bullets hit more often, with 4 or fewer enemies left</li>
 * <li>power: by distance (450 / distance, 700 / distance with more than 3 enemies), or 0.1 once we keep missing
 * this enemy (fewer than 15 % hits after 8 shots, with 4 or fewer enemies left)</li>
 * </ul>
 */
public final class RuleBrain implements Brain {

    @Override
    public void decide(float[] obs, Sensors sensors, Enemy target, int[] action) {
        Self me = sensors.self;
        action[Action.MOVE] = me.others > 1 ? Action.MIN_RISK : Action.WAVE_SURF;
        action[Action.RISK] = Action.NORMAL;
        action[Action.TARGET] = Action.KEEP;
        action[Action.GUN] = Action.CIRCULAR;
        action[Action.POWER] = Action.BY_DISTANCE;
        if (target == null) {
            return;
        }
        GunStats stats = Targeting.stats(target.name);
        if (me.others <= 4 && stats.virtualHits[Action.GUESS_FACTOR] > stats.virtualHits[Action.CIRCULAR]) {
            action[Action.GUN] = Action.GUESS_FACTOR;
        }
        if (me.others <= 4 && stats.shots > 8 && stats.hits / (double) stats.shots < 0.15) {
            action[Action.POWER] = Action.SAVER;
        }
    }

    @Override
    public float logp() {
        return Float.NaN;
    }

    @Override
    public float value() {
        return Float.NaN;
    }

    @Override
    public String name() {
        return "rule";
    }
}
