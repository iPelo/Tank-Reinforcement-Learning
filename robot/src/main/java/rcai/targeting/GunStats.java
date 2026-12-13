package rcai.targeting;

import rcai.brain.Action;
import rcai.sensors.EnemyWave;

/** What our gun learned about one enemy. Kept for the whole battle (Targeting holds it in a static map). */
public final class GunStats {
    /** Where the enemy was when our virtual bullets reached it, as GuessFactor bins. */
    public final double[] bins = new double[EnemyWave.BINS];
    /** Virtual bullets of each gun (Action.HEAD_ON ... GUESS_FACTOR) that would have hit. */
    public final double[] virtualHits = new double[Action.HEADS[Action.GUN]];
    /** Real bullets fired at it and hits, counted with 4 or fewer enemies left (as ObiWanCleanobi does). */
    public int shots, hits;
}
