package rcai.movement;

import org.junit.jupiter.api.Test;
import rcai.Geom;
import rcai.TestWorld;
import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.EnemyWave;
import rcai.sensors.Sensors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MovementTest {

    @Test
    void orbitIsAtRightAnglesInTheBandAndBendsOutsideIt() {
        assertEquals(Math.PI / 2, Movement.orbit(300, 0, 300, 450, 1, 350, 550), 1e-9);   // it is north of us
        assertEquals(-Math.PI / 2, Movement.orbit(300, 0, 300, 450, -1, 350, 550), 1e-9);
        assertEquals(Math.PI / 2 + 0.5, Movement.orbit(300, 0, 300, 200, 1, 350, 550), 1e-9);   // too close: away
        assertEquals(Math.PI / 2 - 0.3, Movement.orbit(300, 0, 300, 600, 1, 350, 550), 1e-9);   // too far: closer
    }

    @Test
    void wallSmoothingKeepsThePointAheadInside() {
        double a = Geom.wallSmooth(560, 300, Math.PI / 2, 1, 600, 600);   // heading east into the wall
        double x = 560 + Math.sin(a) * 140, y = 300 + Math.cos(a) * 140;
        assertTrue(x < 560 && y > 40 && y < 560, "turned clockwise, away from the wall: " + a);
    }

    @Test
    void minimumRiskMovesAwayFromAStrongEnemy() {
        Sensors s = TestWorld.sensors(300, 300, 0, 2);
        TestWorld.scan(s, "strong", 300, 420, 100, 0, 0);
        TestWorld.scan(s, "other", 100, 100, 100, 0, 0);
        s.update();
        MinRisk m = new MinRisk();
        m.angle(s, 300, 300, Action.NORMAL, Double.NaN, Double.NaN);
        double d = Geom.distance(m.destinationX(), m.destinationY(), 300, 420);
        assertTrue(d > 150, "destination " + m.destinationX() + "," + m.destinationY());
        double near = m.risk(s, 300, 400, 300, 300, Action.NORMAL);
        assertTrue(near > m.risk(s, 300, 400, 300, 300, Action.AGGRESSIVE));
        assertTrue(near < m.risk(s, 300, 400, 300, 300, Action.CAUTIOUS));
    }

    @Test
    void everyModeGivesACommandAndApproachDrivesAtTheTarget() {
        Sensors s = TestWorld.sensors(300, 300, 0, 2);
        Enemy t = TestWorld.scan(s, "t", 300, 100, 100, 0, 0);   // straight behind us
        TestWorld.scan(s, "u", 500, 500, 100, 0, 0);
        s.update();
        Movement m = new Movement();
        for (int mode = 0; mode < Action.HEADS[Action.MOVE]; mode++) {
            m.onDecision(mode, Action.NORMAL, s, t);
            m.tick(mode, Action.NORMAL, s, t);
            assertTrue(Double.isFinite(m.turn) && Math.abs(m.turn) <= Math.PI / 2 + 1e-9, "mode " + mode);
            assertTrue(Math.abs(m.ahead) >= 100, "mode " + mode);
        }
        m.tick(Action.APPROACH, Action.NORMAL, s, t);
        assertEquals(0, m.turn, 1e-9);           // backs straight into it
        assertEquals(-(200 + 40), m.ahead, 1e-9);
        m.tick(Action.ORBIT, Action.NORMAL, s, null);   // no target: falls back to minimum risk
        assertTrue(Double.isFinite(m.turn));
    }

    @Test
    void surfingCountsHitsAndAvoidsTheDangerousSide() {
        Sensors s = TestWorld.sensors(300, 150, Math.PI / 2, 1);   // facing east, the enemy north
        s.self.velocity = 0;
        TestWorld.scan(s, "surfed", 300, 450, 100, 0, 0);
        s.self.time++;
        TestWorld.scan(s, "surfed", 300, 450, 98, 0, 0);          // a power 2 wave
        EnemyWave w = s.nextWave();
        WaveSurfer surfer = new WaveSurfer();
        int first = surfer.choose(s, 1, 350, 550);
        assertEquals(1, first, "no hits yet: keep the direction");
        // orbiting clockwise takes us east, where the wave's bins are below the middle: make those dangerous
        double[] danger = WaveSurfer.danger("surfed");
        for (int j = 0; j < EnemyWave.MIDDLE; j++) {
            danger[j] = 10;
        }
        assertEquals(-1, surfer.choose(s, 1, 350, 550));
        // a bullet of that wave hitting us is counted, and the wave removed
        s.self.time = w.fireTime + (long) Math.ceil(300 / w.speed);
        double before = danger[w.bin(s.self.x, s.self.y)];
        surfer.onHitByBullet(s, "surfed", w.speed);
        assertTrue(danger[w.bin(s.self.x, s.self.y)] > before);
        assertTrue(s.waves().isEmpty());
    }
}
