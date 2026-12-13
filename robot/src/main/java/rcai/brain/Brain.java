package rcai.brain;

import rcai.sensors.Enemy;
import rcai.sensors.Sensors;

/**
 * Picks the strategy every few turns: one option per action head (see Action). The Java modules then carry it out
 * every turn until the next decision. Milestone 2 has only the fixed rule (RuleBrain); the neural network comes in
 * Milestone 3 and implements the same interface.
 */
public interface Brain {

    /** Fills action (one index per head) from the observation, or from the sensors for a hand-written rule. */
    void decide(float[] obs, Sensors sensors, Enemy target, int[] action);

    /** Log-probability of the last chosen actions, NaN if the brain is not a policy. */
    float logp();

    /** Value estimate at the last decision, NaN if none. */
    float value();

    /** Short name for the robot info line, e.g. "rule". */
    String name();
}
