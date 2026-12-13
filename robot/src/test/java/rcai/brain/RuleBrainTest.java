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
        Enemy e = TestWorld.scan(s, "rule-melee", 300, 500, 100, 0, 0);   // 200 px: 700 / 200 = 3.5, at most 3
        s.update();
        assertArrayEquals(new int[]{Action.MIN_RISK, Action.NORMAL, Action.KEEP, Action.CIRCULAR, 5}, decide(s, e));
        s.self.energy = 10;                                                // low energy: at most 1
        assertEquals(2, decide(s, e)[Action.POWER]);
    }

    @Test
    void duelMeansWaveSurfingAndTheBetterVirtualGun() {
        Sensors s = TestWorld.sensors(300, 100, 0, 1);
        Enemy e = TestWorld.scan(s, "rule-duel", 300, 550, 100, 0, 0);    // 450 px: 450 / 450 = 1
        s.update();
        int[] a = decide(s, e);
        assertEquals(Action.WAVE_SURF, a[Action.MOVE]);
        assertEquals(Action.CIRCULAR, a[Action.GUN]);
        assertEquals(2, a[Action.POWER]);
        GunStats st = Targeting.stats("rule-duel");
        st.virtualHits[Action.GUESS_FACTOR] = 3;
        st.virtualHits[Action.CIRCULAR] = 2;
        assertEquals(Action.GUESS_FACTOR, decide(s, e)[Action.GUN]);
        st.shots = 20;
        st.hits = 2;                                                       // missing: the lowest power
        assertEquals(1, decide(s, e)[Action.POWER]);
    }

    @Test
    void powerLevelsRoundToTheNearestOption() {
        assertEquals(1, Action.powerLevel(0.1));
        assertEquals(2, Action.powerLevel(0.8));
        assertEquals(3, Action.powerLevel(1.3));
        assertEquals(4, Action.powerLevel(2.2));
        assertEquals(5, Action.powerLevel(2.6));
    }
}
