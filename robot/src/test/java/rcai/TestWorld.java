package rcai;

import rcai.sensors.Enemy;
import rcai.sensors.Sensors;

/** Builds sensor states for tests: our robot somewhere on a 600 x 600 field, and enemies scanned at given points. */
public final class TestWorld {

    private TestWorld() {
    }

    public static Sensors sensors(double x, double y, double heading, int others) {
        Sensors s = new Sensors();
        s.self.x = x;
        s.self.y = y;
        s.self.heading = heading;
        s.self.energy = 100;
        s.self.others = others;
        s.self.numRounds = 6;
        s.self.time = 100;
        return s;
    }

    /** A scan of an enemy standing at (x, y), as ScannedRobotEvent would report it. */
    public static Enemy scan(Sensors s, String name, double x, double y, double energy, double heading,
                             double velocity) {
        double bearing = Geom.normal(Geom.bearing(s.self.x, s.self.y, x, y) - s.self.heading);
        return s.onScan(name, bearing, Geom.distance(s.self.x, s.self.y, x, y), energy, heading, velocity);
    }
}
