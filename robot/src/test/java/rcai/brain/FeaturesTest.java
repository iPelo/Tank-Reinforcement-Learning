package rcai.brain;

import org.junit.jupiter.api.Test;
import rcai.AIBot;
import rcai.TestWorld;
import rcai.sensors.Enemy;
import rcai.sensors.Sensors;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FeaturesTest {

    private static String spec() throws IOException {
        return Files.readString(Path.of(System.getProperty("rcai.featureSpec")));
    }

    private static List<String> all(String regex, String text) {
        Matcher m = Pattern.compile(regex).matcher(text);
        List<String> out = new ArrayList<>();
        while (m.find()) {
            out.add(m.group(1));
        }
        return out;
    }

    private static int at(String name) {
        int i = Arrays.asList(Features.NAMES).indexOf(name);
        assertTrue(i >= 0, name);
        return i;
    }

    @Test
    void namesActionsAndIntervalMatchTheSpecPythonReads() throws IOException {
        String json = spec();
        assertEquals(List.of(Features.SPEC), all("\"spec\"\\s*:\\s*\"([^\"]+)\"", json));
        assertEquals(Arrays.asList(Features.NAMES), all("\"name\"\\s*:\\s*\"([^\"]+)\"", json));
        List<String> options = all("\"options\"\\s*:\\s*\\[([^\\]]*)]", json);
        assertEquals(Action.HEADS.length, options.size());
        for (int h = 0; h < Action.HEADS.length; h++) {
            assertEquals(Action.HEADS[h], options.get(h).split(",").length, "head " + h);
        }
        assertEquals(List.of(String.valueOf(AIBot.INTERVAL)), all("\"decision_interval\"\\s*:\\s*(\\d+)", json));
        assertEquals(59, Features.SIZE);
        assertEquals(Features.SIZE, Arrays.stream(Features.NAMES).distinct().count());
    }

    @Test
    void enemySlotsHoldTheMostThreateningFirst() {
        Sensors s = TestWorld.sensors(300, 300, 0, 3);
        Enemy near = TestWorld.scan(s, "near", 300, 490, 80, Math.PI / 2, 8);   // 190 px ahead, going clockwise
        TestWorld.scan(s, "weak", 110, 300, 20, 0, 0);                       // 190 px to our left
        s.update();
        float[] obs = new float[Features.SIZE];
        new Features().build(s, near, -1, obs);

        double diag = Math.hypot(600, 600);
        assertEquals(1, obs[at("enemy0_present")]);
        assertEquals(190 / diag, obs[at("enemy0_distance")], 1e-6);
        assertEquals(0, obs[at("enemy0_bearing_sin")], 1e-6);
        assertEquals(1, obs[at("enemy0_bearing_cos")], 1e-6);
        assertEquals(1, obs[at("enemy0_lateral_speed")], 1e-6);
        assertEquals(0, obs[at("enemy0_advancing_speed")], 1e-6);
        assertEquals(0.8, obs[at("enemy0_energy")], 1e-6);
        assertEquals(1, obs[at("enemy0_is_target")]);
        assertEquals(1, obs[at("enemy1_present")]);
        assertEquals(-1, obs[at("enemy1_bearing_sin")], 1e-6);
        assertEquals(0, obs[at("enemy1_is_target")]);
        for (int j = at("enemy2_present"); j <= at("enemy2_is_target"); j++) {
            assertEquals(0, obs[j], Features.NAMES[j]);
        }
        assertEquals(0.1, obs[at("sector_front")], 1e-6);
        assertEquals(0.1, obs[at("sector_left")], 1e-6);
        assertEquals(0, obs[at("sector_right")]);
        assertEquals(0.2, obs[at("within_200")], 1e-6);
        assertEquals(-1, obs[at("move_dir")]);
        assertEquals(1, obs[at("wave_eta")]);   // no waves
        for (float v : obs) {
            assertTrue(Float.isFinite(v) && Math.abs(v) <= 1.0001, Arrays.toString(obs));
        }
    }

    @Test
    void anEnergyDropShowsAsAShotAndAWave() {
        Sensors s = TestWorld.sensors(300, 300, 0, 1);
        TestWorld.scan(s, "shooter", 300, 500, 100, 0, 0);
        s.self.time++;
        TestWorld.scan(s, "shooter", 300, 500, 97, 0, 0);   // fired power 3
        s.update();
        float[] obs = new float[Features.SIZE];
        new Features().build(s, null, 1, obs);
        assertEquals(1, obs[at("enemy0_energy_drop")], 1e-6);
        assertEquals(0.2, obs[at("waves")], 1e-6);
        // fired at time 100 with speed 11: 11 px out at time 101, 189 px still to go
        assertEquals(189.0 / 11 / 50, obs[at("wave_eta")], 1e-5);
    }
}
