package robocodeai.runner;

import robocode.control.RobotSpecification;

import java.io.File;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * The robots Robocode found in its robots folder, and the rules for finding one by name.
 *
 * Accepted names, tried in this order:
 * 1. the exact name Robocode shows, e.g. {@code sample.Walls}, {@code hansolo.ObiWanCleanobi*} (a robot without a
 *    .properties file) or {@code spike.Probe 1.0} (a robot in a jar);
 * 2. the class name without the "*" or version, e.g. {@code hansolo.ObiWanCleanobi}, if only one robot has it.
 * Names are compared in Unicode NFC form, because macOS may store "ü" as two characters in file names.
 */
final class RobotCatalog {

    static final class Entry {
        final String nameAndVersion;
        final String className;
        final String version;
        final String jar;
        final boolean team;
        final RobotSpecification spec; // null in unit tests

        Entry(String nameAndVersion, String className, String version, String jar, boolean team,
              RobotSpecification spec) {
            this.nameAndVersion = nameAndVersion;
            this.className = className;
            this.version = version;
            this.jar = jar;
            this.team = team;
            this.spec = spec;
        }
    }

    final List<Entry> entries;

    RobotCatalog(List<Entry> entries) {
        this.entries = entries;
    }

    /**
     * @param robotsDir the robots folder, to tell teams (a .team file) from robots; getTeamId() is not
     *                  usable for that, it returns the robot's own name for every robot.
     */
    static RobotCatalog of(RobotSpecification[] specs, File robotsDir) {
        List<Entry> list = new ArrayList<>();
        for (RobotSpecification s : specs) {
            String version = s.getVersion();
            if (version != null && version.isEmpty()) {
                version = null;
            }
            // getJarFile() is the class path root: the robots folder for loose class files, else the jar.
            File root = s.getJarFile();
            String jar = root != null && root.getName().endsWith(".jar") ? root.getName() : null;
            boolean team = s.getClassName() != null
                    && new File(robotsDir, s.getClassName().replace('.', '/') + ".team").isFile();
            list.add(new Entry(s.getNameAndVersion(), s.getClassName(), version, jar, team, s));
        }
        return new RobotCatalog(list);
    }

    Entry resolve(String requested) {
        String want = nfc(requested.trim());
        for (Entry e : entries) {
            if (nfc(e.nameAndVersion).equals(want)) {
                return e;
            }
        }
        String base = want.endsWith("*") ? want.substring(0, want.length() - 1).trim() : want;
        List<Entry> matches = new ArrayList<>();
        for (Entry e : entries) {
            if (e.className != null && nfc(e.className).equals(base)) {
                matches.add(e);
            }
        }
        if (matches.size() == 1) {
            return matches.get(0);
        }
        if (matches.size() > 1) {
            StringBuilder b = new StringBuilder();
            for (Entry e : matches) {
                b.append(b.length() == 0 ? "" : ", ").append(e.nameAndVersion);
            }
            throw new IllegalArgumentException("'" + requested + "' matches several robots, use one of: " + b);
        }
        StringBuilder close = new StringBuilder();
        String lower = base.toLowerCase(Locale.ROOT);
        String simple = lower.contains(".") ? lower.substring(lower.lastIndexOf('.') + 1) : lower;
        for (Entry e : entries) {
            String n = nfc(e.nameAndVersion).toLowerCase(Locale.ROOT);
            if (!simple.isEmpty() && n.contains(simple)) {
                close.append(close.length() == 0 ? "" : ", ").append(e.nameAndVersion);
            }
        }
        throw new IllegalArgumentException("no robot named '" + requested + "'"
                + (close.length() > 0 ? " (did you mean: " + close + "?)" : ""));
    }

    static String nfc(String s) {
        return Normalizer.normalize(s, Normalizer.Form.NFC);
    }
}
