package rcai.targeting;

import org.junit.jupiter.api.Test;
import rcai.Geom;
import rcai.TestWorld;
import rcai.brain.Action;
import rcai.sensors.Enemy;
import rcai.sensors.Sensors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TargetingTest {

    @Test
    void everyGunAimsStraightAtAStandingEnemy() {
        Sensors s = TestWorld.sensors(100, 100, 0, 1);
        Enemy e = TestWorld.scan(s, "standing", 400, 400, 100, 1, 0);
        double straight = Geom.bearing(100, 100, 400, 400);
        Targeting t = new Targeting();
        for (int gun = 0; gun < Action.HEADS[Action.GUN]; gun++) {
            assertEquals(straight, t.aim(gun, e, 2, s.self), 1e-9, "gun " + gun);
        }
    }

    @Test
    void linearLeadsAMovingEnemyWhereTheBulletMeetsIt() {
        Sensors s = TestWorld.sensors(100, 100, 0, 1);
        Enemy e = TestWorld.scan(s, "crossing", 100, 400, 100, Math.PI / 2, 8);   // 300 px north, going east
        double aim = Targeting.linear(e, 3, s.self);                              // bullet speed 11
        // the first turn n with n x 11 >= distance to (100 + 8n, 400): n = 40, far from the east wall
        int n = 1;
        while (n * 11 < Math.hypot(8 * n, 300)) {
            n++;
        }
        assertEquals(40, n);
        assertEquals(Geom.bearing(100, 100, 100 + 8 * n, 400), aim, 1e-9);
        assertEquals(aim, Targeting.circular(e, 3, s.self), 1e-12, "no turning: circular = linear");
    }

    @Test
    void guessFactorLearnsWhereTheEnemyGoes() {
        Sensors s = TestWorld.sensors(300, 100, 0, 1);
        Enemy e = TestWorld.scan(s, "learner", 300, 400, 100, Math.PI / 2, 8);
        Targeting t = new Targeting();
        GunStats st = Targeting.stats("learner");
        // the enemy runs east at full speed; a wave sent now finds it at the edge of its escape angle
        t.learn(e, 3, s.self);
        for (int turn = 1; turn <= 40; turn++) {
            s.self.time++;
            TestWorld.scan(s, "learner", Math.min(300 + 8 * turn, 580), 400, 100, Math.PI / 2, 8);
            t.learn(e, 3, s.self);
        }
        int best = 0;
        for (int i = 0; i < st.bins.length; i++) {
            if (st.bins[i] > st.bins[best]) {
                best = i;
            }
        }
        assertTrue(best > 15, "bins " + java.util.Arrays.toString(st.bins));
        assertTrue(st.virtualHits[Action.LINEAR] > st.virtualHits[Action.HEAD_ON]);
        double gf = Targeting.guessFactor(e, 3, s.self);
        assertTrue(Geom.normal(gf - Targeting.headOn(e, s.self)) > 0, "aims ahead, to the east");
    }

    @Test
    void wavesForAnotherEnemyAreDroppedOnceTheyCrossedTheField() {
        Sensors s = TestWorld.sensors(300, 100, 0, 2);
        Targeting t = new Targeting();
        Enemy a = TestWorld.scan(s, "drop-a", 300, 400, 100, 0, 0);
        t.learn(a, 3, s.self);
        Enemy b = TestWorld.scan(s, "drop-b", 100, 400, 100, 0, 0);
        s.self.time += 70;                       // 70 x 11 = 770 px: still inside the 849 px diagonal
        t.learn(b, 3, s.self);
        assertEquals(2, t.waves.size());
        s.self.time += 10;                       // 880 px: a's wave has crossed the field
        t.learn(b, 3, s.self);
        assertTrue(t.waves.stream().noneMatch(w -> w.target == a));
    }

    @Test
    void keepSwitchesOnlyForAStaleTargetOrOneMuchCloser() {
        Sensors s = TestWorld.sensors(300, 300, 0, 3);
        TargetChooser c = new TargetChooser();
        Enemy a = TestWorld.scan(s, "a", 300, 600 - 50, 100, 0, 0);    // 250 px
        c.onScan(a, s.self);
        assertSame(a, c.target());
        Enemy b = TestWorld.scan(s, "b", 300 - 200, 300, 100, 0, 0);   // 200 px: only 50 closer
        c.onScan(b, s.self);
        assertSame(a, c.target());
        Enemy d = TestWorld.scan(s, "d", 300 + 100, 300, 100, 0, 0);   // 100 px: 150 closer
        c.onScan(d, s.self);
        assertSame(d, c.target());
        s.self.time += 17;                                            // d not seen for 17 turns
        c.onScan(TestWorld.scan(s, "a", 300, 550, 100, 0, 0), s.self);
        assertSame(a, c.target());
        s.onRobotDeath("a");
        c.tick(s);
        assertNull(c.target());
    }

    @Test
    void otherModesPickTheBestRecentEnemyEveryTurn() {
        Sensors s = TestWorld.sensors(300, 300, 0, 2);
        Enemy far = TestWorld.scan(s, "far", 300, 550, 10, 0, 0);
        Enemy close = TestWorld.scan(s, "close", 300, 200, 90, 0, 0);
        s.update();
        TargetChooser c = new TargetChooser();
        c.setMode(Action.NEAREST);
        c.tick(s);
        assertSame(close, c.target());
        c.setMode(Action.WEAKEST);
        c.tick(s);
        assertSame(far, c.target());
        c.setMode(Action.MOST_DANGEROUS);
        c.tick(s);
        assertSame(close, c.target());
    }
}
