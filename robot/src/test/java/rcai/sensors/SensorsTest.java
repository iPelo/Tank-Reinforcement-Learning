package rcai.sensors;

import org.junit.jupiter.api.Test;
import rcai.Geom;
import rcai.TestWorld;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SensorsTest {

    @Test
    void aScanPlacesTheEnemyAndTracksItsTurnRate() {
        Sensors s = TestWorld.sensors(100, 100, Math.PI / 2, 1);
        Enemy e = TestWorld.scan(s, "e", 400, 100, 90, 0, 8);
        assertEquals(400, e.x, 1e-9);
        assertEquals(100, e.y, 1e-9);
        assertEquals(300, e.distance, 1e-9);
        s.self.time += 2;
        TestWorld.scan(s, "e", 400, 116, 90, 0.2, 8);
        assertEquals(0.1, e.turnRate, 1e-9);   // 0.2 rad in 2 turns
        assertTrue(s.waves().isEmpty());
    }

    @Test
    void anEnergyDropIsAWaveAimedAtWhereWeWere() {
        Sensors s = TestWorld.sensors(300, 100, 0, 1);
        TestWorld.scan(s, "gun", 300, 400, 100, 0, 0);
        s.self.time++;
        s.self.x = 308;   // we moved; the enemy aimed at where we were at its last scan
        Enemy e = TestWorld.scan(s, "gun", 300, 400, 98, 0, 0);
        assertEquals(1, s.waves().size());
        EnemyWave w = s.waves().get(0);
        assertSame(e, w.owner);
        assertEquals(2, w.power, 1e-9);
        assertEquals(14, w.speed, 1e-9);
        assertEquals(s.self.time - 1, w.fireTime);
        assertEquals(Geom.bearing(300, 400, 300, 100), w.aimBearing, 1e-9);
        assertEquals(s.self.time, e.dropTime);
        assertSame(w, s.nextWave());
    }

    @Test
    void ourHitsAndItsHitsOnUsAreNotTakenForShots() {
        Sensors s = TestWorld.sensors(300, 100, 0, 1);
        TestWorld.scan(s, "e", 300, 400, 50, 0, 0);
        s.onBulletHit("e", 46);          // our bullet took 4
        s.onHitByBullet("e", 1);         // its bullet hit us: it gains 3
        s.self.time++;
        TestWorld.scan(s, "e", 300, 400, 49, 0, 0);
        assertTrue(s.waves().isEmpty(), "49 = 46 + 3: no shot");
        assertEquals(1, s.hitsTaken(Sensors.RECENT));
        assertEquals(4, s.damageTaken(Sensors.RECENT), 1e-9);
        assertEquals(1, s.hitRate(), 1e-9);
        s.onBulletMissed();
        assertEquals(0.5, s.hitRate(), 1e-9);
    }

    @Test
    void wavesAreDroppedOncePastAndDeadEnemiesForgotten() {
        Sensors s = TestWorld.sensors(300, 100, 0, 2);
        TestWorld.scan(s, "e", 300, 400, 100, 0, 0);
        s.self.time++;
        TestWorld.scan(s, "e", 300, 400, 99, 0, 0);   // power 1 fired at time 100: speed 17, 300 px away
        s.self.time += 16;   // 17 x 17 = 289 px: 11 px to go
        s.update();
        assertEquals(1, s.incomingWaves());
        s.self.time += 2;   // 19 x 17 = 323 px: passed, but not yet by 50 px
        s.update();
        assertEquals(0, s.incomingWaves());
        assertNull(s.nextWave());
        assertEquals(1, s.waves().size());
        s.self.time += 3;
        s.update();
        assertTrue(s.waves().isEmpty());
        s.onRobotDeath("e");
        assertNull(s.enemy("e"));
    }

    @Test
    void threatDoublesWhenWeAreTheEnemysNearestRobot() {
        Sensors s = TestWorld.sensors(300, 300, 0, 2);
        Enemy a = TestWorld.scan(s, "a", 300, 400, 90, 0, 0);
        TestWorld.scan(s, "b", 300, 450, 90, 0, 0);
        s.update();
        assertTrue(!s.nearestTo(a), "b is nearer to a than we are");
        assertEquals(100 / 100.0, s.threat(a), 1e-9);
    }
}
