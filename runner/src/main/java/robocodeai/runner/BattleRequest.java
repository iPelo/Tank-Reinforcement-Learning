package robocodeai.runner;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** A "battle" command, checked and with defaults filled in. The defaults are the course settings. */
final class BattleRequest {

    static final Set<String> KEYS = new HashSet<>(Arrays.asList(
            "cmd", "id", "robots", "rounds", "field", "seed", "gun_cooling", "inactivity", "sentry_border",
            "hide_names", "telemetry_prefix", "scores", "snapshot_every", "robot_output", "turn_delay_ms", "files",
            "fresh_data"));

    /** A file to write under the robots folder before the battle, e.g. fresh network weights. */
    static final class FileWrite {
        final String path;
        final byte[] bytes;

        FileWrite(String path, byte[] bytes) {
            this.path = path;
            this.bytes = bytes;
        }
    }

    String id = "battle";
    List<String> robots = new ArrayList<>();
    int rounds = 6;
    int width = 600;
    int height = 600;
    Long seed;                      // null: Robocode's normal randomness
    double gunCooling = 0.1;
    long inactivity = 450;
    int sentryBorder = 100;
    boolean hideNames;
    String telemetryPrefix = "RCAI"; // robot output lines starting with this are forwarded; null: none
    boolean scores;                 // add every robot's current round score to each turn line
    int snapshotEvery;              // every n turns, add the state of every robot; 0: never
    int robotOutput;                // forward at most this many other robot output lines per battle
    int turnDelayMs;                // slow the battle down for watching; 0: full speed
    List<FileWrite> files = new ArrayList<>();
    boolean freshData;              // delete the robots' data folders first, as on a fresh install

    static BattleRequest from(Map<String, Object> m) {
        for (String k : m.keySet()) {
            if (!KEYS.contains(k)) {
                throw new IllegalArgumentException("unknown battle option '" + k + "'");
            }
        }
        BattleRequest r = new BattleRequest();
        Object id = m.get("id");
        if (id != null) {
            r.id = String.valueOf(id);
        }
        Object robots = m.get("robots");
        if (!(robots instanceof List) || ((List<?>) robots).size() < 2) {
            throw new IllegalArgumentException("'robots' must be a list of at least 2 robot names");
        }
        for (Object o : (List<?>) robots) {
            if (!(o instanceof String) || ((String) o).trim().isEmpty()) {
                throw new IllegalArgumentException("robot names must be non-empty strings");
            }
            r.robots.add(((String) o).trim());
        }
        r.rounds = (int) integer(m, "rounds", r.rounds, 1, 1_000_000);
        Object field = m.get("field");
        if (field != null) {
            if (!(field instanceof List) || ((List<?>) field).size() != 2) {
                throw new IllegalArgumentException("'field' must be [width, height]");
            }
            List<?> f = (List<?>) field;
            r.width = (int) toLong(f.get(0), "field width", 400, 5000);
            r.height = (int) toLong(f.get(1), "field height", 400, 5000);
        }
        Object seed = m.get("seed");
        if (seed != null) {
            r.seed = toLong(seed, "seed", Long.MIN_VALUE, Long.MAX_VALUE);
        }
        r.gunCooling = decimal(m, "gun_cooling", r.gunCooling, 0.01, 1.0);
        r.inactivity = integer(m, "inactivity", r.inactivity, 0, Long.MAX_VALUE);
        r.sentryBorder = (int) integer(m, "sentry_border", r.sentryBorder, 0, 5000);
        r.hideNames = bool(m, "hide_names", r.hideNames);
        if (m.containsKey("telemetry_prefix")) {
            Object p = m.get("telemetry_prefix");
            if (p != null && !(p instanceof String)) {
                throw new IllegalArgumentException("'telemetry_prefix' must be a string or null");
            }
            r.telemetryPrefix = p == null || ((String) p).isEmpty() ? null : (String) p;
        }
        r.scores = bool(m, "scores", r.scores);
        r.snapshotEvery = (int) integer(m, "snapshot_every", 0, 0, 1_000_000);
        r.robotOutput = (int) integer(m, "robot_output", 0, 0, 1_000_000);
        r.turnDelayMs = (int) integer(m, "turn_delay_ms", 0, 0, 10_000);
        r.freshData = bool(m, "fresh_data", r.freshData);
        Object files = m.get("files");
        if (files != null) {
            if (!(files instanceof List)) {
                throw new IllegalArgumentException("'files' must be a list");
            }
            for (Object o : (List<?>) files) {
                if (!(o instanceof Map)) {
                    throw new IllegalArgumentException("each file must be {\"path\": ..., \"base64\": ...}");
                }
                Map<?, ?> f = (Map<?, ?>) o;
                Object path = f.get("path");
                Object b64 = f.get("base64");
                if (!(path instanceof String) || !(b64 instanceof String)) {
                    throw new IllegalArgumentException("each file needs a 'path' and 'base64' string");
                }
                byte[] bytes;
                try {
                    bytes = Base64.getDecoder().decode((String) b64);
                } catch (IllegalArgumentException ex) {
                    throw new IllegalArgumentException("file '" + path + "': bad base64");
                }
                r.files.add(new FileWrite((String) path, bytes));
            }
        }
        return r;
    }

    private static long integer(Map<String, Object> m, String key, long def, long min, long max) {
        Object v = m.get(key);
        return v == null ? def : toLong(v, key, min, max);
    }

    private static long toLong(Object v, String what, long min, long max) {
        long x;
        if (v instanceof Long) {
            x = (Long) v;
        } else if (v instanceof Double && ((Double) v) == Math.rint((Double) v)) {
            x = (long) (double) (Double) v;
        } else {
            throw new IllegalArgumentException("'" + what + "' must be a whole number");
        }
        if (x < min || x > max) {
            throw new IllegalArgumentException("'" + what + "' must be between " + min + " and " + max);
        }
        return x;
    }

    private static double decimal(Map<String, Object> m, String key, double def, double min, double max) {
        Object v = m.get(key);
        if (v == null) {
            return def;
        }
        if (!(v instanceof Number)) {
            throw new IllegalArgumentException("'" + key + "' must be a number");
        }
        double x = ((Number) v).doubleValue();
        if (!(x >= min && x <= max)) {
            throw new IllegalArgumentException("'" + key + "' must be between " + min + " and " + max);
        }
        return x;
    }

    private static boolean bool(Map<String, Object> m, String key, boolean def) {
        Object v = m.get(key);
        if (v == null) {
            return def;
        }
        if (!(v instanceof Boolean)) {
            throw new IllegalArgumentException("'" + key + "' must be true or false");
        }
        return (Boolean) v;
    }
}
