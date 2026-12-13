package rcai.sensors;

/** What we know about one enemy: its state at the last scan, and a few things worked out from the scans. */
public final class Enemy {
    public final String name;
    public boolean alive = true;

    // state at the last scan (absolute position, radians)
    public double x, y, energy, heading, velocity;
    public long lastSeen = Long.MIN_VALUE / 2;
    /** Heading change per turn between the last two scans (for circular targeting). */
    public double turnRate;

    /** Where we were when we last scanned it: the aim reference for a shot it fires next (ObiWanCleanobi's lastX/Y). */
    public double seenFromX, seenFromY;
    /** Our lateral direction around it at the last scan, +1 or -1 (ObiWanCleanobi's lastSide). */
    public int ourSide = 1;
    /** Its last non-zero lateral direction around us, +1 clockwise or -1 (for GuessFactor targeting). */
    public int side = 1;

    /** The energy drop at the last scan that looked like a shot (0.1 to 3), and when it was seen. */
    public double lastDrop;
    public long dropTime = Long.MIN_VALUE / 2;

    // worked out by Sensors.update() every turn
    public double distance, bearing;
    /** Squared distance to the enemy nearest to it (for minimum risk: are we its nearest robot?). */
    public double nearestOtherSq = Double.MAX_VALUE;

    public Enemy(String name) {
        this.name = name;
    }

    public long age(long now) {
        return now - lastSeen;
    }
}
