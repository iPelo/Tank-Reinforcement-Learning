package rcai.brain;

/**
 * The five choices (action heads) the brain makes at every decision, and their options. The numbers are fixed:
 * the telemetry logs them and the Python side reads them from config/features/aibot-v1.json.
 */
public final class Action {

    public static final int MOVE = 0, RISK = 1, TARGET = 2, GUN = 3, POWER = 4;
    /** Number of options of each head. */
    public static final int[] HEADS = {6, 3, 4, 4, 6};

    // MOVE: how to move until the next decision
    public static final int MIN_RISK = 0, HOLD_CORNER = 1, ORBIT = 2, WAVE_SURF = 3, APPROACH = 4, RETREAT = 5;
    // RISK: risk appetite (weights inside minimum risk, preferred distance when orbiting)
    public static final int CAUTIOUS = 0, NORMAL = 1, AGGRESSIVE = 2;
    // TARGET: which enemy to aim at
    public static final int KEEP = 0, NEAREST = 1, WEAKEST = 2, MOST_DANGEROUS = 3;
    // GUN: how to aim
    public static final int HEAD_ON = 0, LINEAR = 1, CIRCULAR = 2, GUESS_FACTOR = 3;
    // POWER: bullet power, index 0 = hold fire
    public static final double[] POWERS = {0, 0.5, 1, 1.5, 2, 3};

    private Action() {
    }

    /** Index of the power option nearest to p (never 0, which means hold). */
    public static int powerLevel(double p) {
        int best = 1;
        for (int i = 2; i < POWERS.length; i++) {
            if (Math.abs(POWERS[i] - p) < Math.abs(POWERS[best] - p)) {
                best = i;
            }
        }
        return best;
    }
}
