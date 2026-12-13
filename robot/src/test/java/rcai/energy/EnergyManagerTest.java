package rcai.energy;

import org.junit.jupiter.api.Test;
import rcai.TestWorld;
import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.Sensors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EnergyManagerTest {

    @Test
    void powerIsTheOptionCappedAtWhatKillsTheTarget() {
        Sensors s = TestWorld.sensors(300, 300, 0, 1);
        Enemy e = TestWorld.scan(s, "e", 300, 500, 100, 0, 0);
        EnergyManager m = new EnergyManager();
        int three = Action.POWERS.length - 1;
        assertEquals(0, m.power(Action.HOLD, e, s.self));
        assertEquals(3, m.power(three, e, s.self));
        assertEquals(0.1, m.power(Action.SAVER, e, s.self), 1e-12);
        assertEquals(0.5, m.power(3, e, s.self));
        e.energy = 2;
        assertEquals(0.6, m.power(three, e, s.self), 1e-9);   // 2 / 4 + 0.1
        e.energy = 0;
        assertEquals(0.1, m.power(three, e, s.self), 1e-9);   // never below 0.1
        assertEquals(0, m.power(three, null, s.self));
    }

    @Test
    void byDistanceIsObiWanCleanobisRule() {
        Sensors s = TestWorld.sensors(300, 100, 0, 1);
        Enemy e = TestWorld.scan(s, "e", 300, 550, 100, 0, 0);   // 450 px
        EnergyManager m = new EnergyManager();
        assertEquals(1, m.power(Action.BY_DISTANCE, e, s.self), 1e-9);
        s.self.others = 5;
        assertEquals(700.0 / 450, m.power(Action.BY_DISTANCE, e, s.self), 1e-9);
        e.distance = 100;
        assertEquals(3, m.power(Action.BY_DISTANCE, e, s.self), 1e-9);
        s.self.energy = 10;
        assertEquals(1, m.power(Action.BY_DISTANCE, e, s.self), 1e-9);
    }

    @Test
    void firesOnlyWhenCoolAimedFreshAndAffordable() {
        Sensors s = TestWorld.sensors(300, 300, 0, 1);
        Enemy e = TestWorld.scan(s, "e", 300, 500, 100, 0, 0);
        EnergyManager m = new EnergyManager();
        assertTrue(m.ready(2, e, s.self));
        s.self.gunHeat = 0.1;
        assertFalse(m.ready(2, e, s.self));
        s.self.gunHeat = 0;
        s.self.gunTurnRemaining = Math.toRadians(6);
        assertFalse(m.ready(2, e, s.self));
        s.self.gunTurnRemaining = 0;
        s.self.energy = 2.05;
        assertFalse(m.ready(2, e, s.self));
        s.self.energy = 50;
        s.self.time += 11;
        assertFalse(m.ready(2, e, s.self), "not seen for 11 turns");
        assertFalse(m.canAim(e, s.self));
        assertFalse(m.ready(Action.POWERS[0], e, s.self));
    }
}
