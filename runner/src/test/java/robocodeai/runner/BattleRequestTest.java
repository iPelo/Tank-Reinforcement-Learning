package robocodeai.runner;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BattleRequestTest {

    private static BattleRequest parse(String json) {
        return BattleRequest.from(Json.parseObject(json));
    }

    @Test
    void defaultsAreTheCourseSettings() {
        BattleRequest r = parse("{\"cmd\":\"battle\",\"robots\":[\"a.A\",\"b.B\"]}");
        assertEquals("battle", r.id);
        assertEquals(6, r.rounds);
        assertEquals(600, r.width);
        assertEquals(600, r.height);
        assertEquals(0.1, r.gunCooling);
        assertEquals(450, r.inactivity);
        assertEquals(100, r.sentryBorder);
        assertFalse(r.hideNames);
        assertNull(r.seed);
        assertEquals("RCAI", r.telemetryPrefix);
        assertFalse(r.scores);
        assertEquals(0, r.snapshotEvery);
        assertFalse(r.freshData);
    }

    @Test
    void readsAllOptions() {
        BattleRequest r = parse("{\"cmd\":\"battle\",\"id\":\"b7\",\"robots\":[\"a.A\",\"b.B\",\"a.A\"],\"rounds\":10,"
                + "\"field\":[800,600],\"seed\":-5,\"gun_cooling\":0.2,\"inactivity\":0,\"sentry_border\":50,"
                + "\"hide_names\":true,\"telemetry_prefix\":null,\"scores\":true,\"snapshot_every\":5,"
                + "\"robot_output\":3,\"turn_delay_ms\":20,\"fresh_data\":true,"
                + "\"files\":[{\"path\":\"rcai/Probe.data/w.bin\",\"base64\":\"aGk=\"}]}");
        assertEquals("b7", r.id);
        assertEquals(3, r.robots.size());
        assertEquals(10, r.rounds);
        assertEquals(800, r.width);
        assertEquals(-5L, r.seed);
        assertEquals(0.2, r.gunCooling);
        assertEquals(0, r.inactivity);
        assertTrue(r.hideNames);
        assertNull(r.telemetryPrefix);
        assertTrue(r.scores);
        assertEquals(5, r.snapshotEvery);
        assertEquals(3, r.robotOutput);
        assertEquals(20, r.turnDelayMs);
        assertTrue(r.freshData);
        assertEquals("rcai/Probe.data/w.bin", r.files.get(0).path);
        assertEquals("hi", new String(r.files.get(0).bytes, StandardCharsets.UTF_8));
    }

    @Test
    void rejectsMistakes() {
        assertThrows(IllegalArgumentException.class, () -> parse("{\"robots\":[\"a.A\"]}"));
        assertThrows(IllegalArgumentException.class, () -> parse("{\"robots\":[\"a.A\",\"\"]}"));
        assertThrows(IllegalArgumentException.class, () -> parse("{\"robots\":[\"a.A\",\"b.B\"],\"round\":3}"));
        assertThrows(IllegalArgumentException.class, () -> parse("{\"robots\":[\"a.A\",\"b.B\"],\"rounds\":0}"));
        assertThrows(IllegalArgumentException.class, () -> parse("{\"robots\":[\"a.A\",\"b.B\"],\"rounds\":1.5}"));
        assertThrows(IllegalArgumentException.class, () -> parse("{\"robots\":[\"a.A\",\"b.B\"],\"field\":[100,600]}"));
        assertThrows(IllegalArgumentException.class, () -> parse("{\"robots\":[\"a.A\",\"b.B\"],\"scores\":1}"));
        assertThrows(IllegalArgumentException.class,
                () -> parse("{\"robots\":[\"a.A\",\"b.B\"],\"files\":[{\"path\":\"x\",\"base64\":\"%%%\"}]}"));
    }
}
