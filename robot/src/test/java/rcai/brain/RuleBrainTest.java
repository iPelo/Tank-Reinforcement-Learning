package rcai.brain;

import org.junit.jupiter.api.Test;
import rcai.TestWorld;
import rcai.sensors.Enemy;
import rcai.sensors.Sensors;
import rcai.targeting.GunStats;
import rcai.targeting.Targeting;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class RuleBrainTest {

    private static int[] decide(Sensors s, Enemy target) {
        int[] a = new int[Action.HEADS.length];
        new RuleBrain().decide(new float[Features.SIZE], s, target, a);
        return a;
    }

    @Test
    void meleeMeansMinimumRiskAndPowerByDistance() {
        Sensors s = TestWorld.sensors(300, 300, 0, 5);
        Enemy e = TestWorld.scan(s, "rule-melee", 300, 500, 100, 0, 0);
        s.update();
        assertArrayEquals(new int[]{Action.MIN_RISK, Action.NORMAL, Action.KEEP, Action.CIRCULAR, Action.BY_DISTANCE},
                decide(s, e));
        assertArrayEquals(new int[]{Action.MIN_RISK, Action.NORMAL, Action.KEEP, Action.CIRCULAR, Action.BY_DISTANCE},
                decide(s, null));
    }

    @Test
    void duelMeansWaveSurfingTheBetterVirtualGunAndSavingEnergyWhenMissing() {
        Sensors s = TestWorld.sensors(300, 100, 0, 1);
        Enemy e = TestWorld.scan(s, "rule-duel", 300, 550, 100, 0, 0);
        s.update();
        int[] a = decide(s, e);
        assertEquals(Action.WAVE_SURF, a[Action.MOVE]);
        assertEquals(Action.CIRCULAR, a[Action.GUN]);
        assertEquals(Action.BY_DISTANCE, a[Action.POWER]);
        GunStats st = Targeting.stats("rule-duel");
        st.virtualHits[Action.GUESS_FACTOR] = 3;
        st.virtualHits[Action.CIRCULAR] = 2;
        assertEquals(Action.GUESS_FACTOR, decide(s, e)[Action.GUN]);
        st.shots = 20;
        st.hits = 2;
        assertEquals(Action.SAVER, decide(s, e)[Action.POWER]);
    }
}
