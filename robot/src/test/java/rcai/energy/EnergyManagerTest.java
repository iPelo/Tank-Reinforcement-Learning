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
        assertEquals(0, m.power(0, e), "hold");
        assertEquals(3, m.power(5, e));
        assertEquals(0.5, m.power(1, e));
        e.energy = 2;
        assertEquals(0.6, m.power(5, e), 1e-9);   // 2 / 4 + 0.1
        e.energy = 0;
        assertEquals(0.1, m.power(5, e), 1e-9);   // never below 0.1
        assertEquals(0, m.power(3, null));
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
