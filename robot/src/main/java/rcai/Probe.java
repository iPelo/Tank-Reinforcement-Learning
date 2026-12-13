package rcai;

import rcai.telemetry.Telemetry;
import robocode.AdvancedRobot;
import robocode.DeathEvent;
import robocode.RobotDeathEvent;
import robocode.RoundEndedEvent;
import robocode.ScannedRobotEvent;
import robocode.SkippedTurnEvent;
import robocode.WinEvent;
import robocode.util.Utils;

import java.util.HashMap;
import java.util.Map;

/**
 * Test robot for the telemetry channel (Milestone 1). It plays a simple melee strategy with fixed rules
 * (minimum-risk movement, nearest target, linear aim) and prints one RCAI1 decision line every turn with the
 * observation vector "probe-v1": 8 values about itself and 8 for each of the 3 nearest enemies.
 * There is no neural network yet, so logp and value are empty.
 *
 * The package is "rcai", not "robocodeai": Robocode loads every class whose name starts with "robocode" from
 * its own libraries, so a robot in such a package is never found.
 */
public class Probe extends AdvancedRobot {

    static final String SPEC = "probe-v1";
    static final int OBS = 32;
    static final double[] POWERS = {0, 0.5, 1, 1.5, 2, 3};

    static final class Enemy {
        double x, y, energy, heading, velocity;
        long seen;
    }

    private final Map<String, Enemy> enemies = new HashMap<>();
    private final Telemetry telemetry = new Telemetry();
    private final float[] obs = new float[OBS];
    private final int[] actions = new int[3];
    private final Enemy[] near = new Enemy[3];
    private double destX, destY;
    private long nextDestination;
    private int seq, skipped;
    private long maxNanos, sumNanos;
    private boolean summaryPrinted;

    @Override
    public void run() {
        setAdjustGunForRobotTurn(true);
        setAdjustRadarForGunTurn(true);
        setTurnRadarRightRadians(Double.POSITIVE_INFINITY);
        destX = getX();
        destY = getY();
        out.println(telemetry.info(getRoundNum(), getTime(),
                "robot=Probe;spec=" + SPEC + ";obs=" + OBS + ";others=" + getOthers()));
        while (true) {
            long t0 = System.nanoTime();
            decide();
            long dt = System.nanoTime() - t0;
            sumNanos += dt;
            if (dt > maxNanos) {
                maxNanos = dt;
            }
            execute();
        }
    }

    private void decide() {
        long now = getTime();
        if (now >= nextDestination || Math.hypot(destX - getX(), destY - getY()) < 25) {
            chooseDestination(now);
        }
        goTo(destX, destY);

        nearest(now);
        Enemy target = near[0];
        int power = 0;
        if (target != null) {
            double dist = Math.hypot(target.x - getX(), target.y - getY());
            power = dist < 150 ? 5 : dist < 300 ? 4 : dist < 450 ? 2 : 1;
            while (power > 1 && POWERS[power] > getEnergy() / 6) {
                power--;
            }
            aim(target, POWERS[power], now);
            if (getGunHeat() == 0 && Math.abs(getGunTurnRemaining()) < 8 && getEnergy() > 1) {
                setFire(POWERS[power]);
            } else {
                power = 0;
            }
        }
        actions[0] = 0;                        // movement mode: minimum risk
        actions[1] = target == null ? 3 : 0;   // target slot: the nearest enemy, 3 = none
        actions[2] = power;                    // bullet power index into POWERS, 0 = hold
        features(now);
        out.println(telemetry.decision(getRoundNum(), now, seq++, skipped, SPEC, obs, OBS, actions,
                Float.NaN, Float.NaN, ""));
    }

    /** Picks the least dangerous of 24 random points 80 to 200 pixels away: far from strong enemies. */
    private void chooseDestination(long now) {
        double w = getBattleFieldWidth(), h = getBattleFieldHeight();
        double best = Double.POSITIVE_INFINITY;
        for (int i = 0; i < 24; i++) {
            double angle = Math.random() * 2 * Math.PI;
            double d = 80 + Math.random() * 120;
            double x = Math.max(40, Math.min(w - 40, getX() + Math.sin(angle) * d));
            double y = Math.max(40, Math.min(h - 40, getY() + Math.cos(angle) * d));
            double risk = 0;
            for (Enemy e : enemies.values()) {
                if (now - e.seen < 40) {
                    double dx = x - e.x, dy = y - e.y;
                    risk += Math.max(e.energy, 10) / Math.max(dx * dx + dy * dy, 400);
                }
            }
            risk += 2.0 / Math.max((x - getX()) * (x - getX()) + (y - getY()) * (y - getY()), 400);
            if (risk < best) {
                best = risk;
                destX = x;
                destY = y;
            }
        }
        nextDestination = now + 12 + (long) (Math.random() * 12);
    }

    private void goTo(double x, double y) {
        double angle = Utils.normalRelativeAngle(Math.atan2(x - getX(), y - getY()) - getHeadingRadians());
        double dist = Math.hypot(x - getX(), y - getY());
        if (Math.abs(angle) > Math.PI / 2) {
            angle = Utils.normalRelativeAngle(angle + Math.PI);
            dist = -dist;
        }
        setTurnRightRadians(angle);
        setAhead(dist);
    }

    /** Linear targeting: where will the enemy be when the bullet arrives, if it keeps heading and speed. */
    private void aim(Enemy e, double power, long now) {
        double speed = 20 - 3 * Math.max(power, 0.1);
        double w = getBattleFieldWidth(), h = getBattleFieldHeight();
        double px = e.x, py = e.y;
        long dt = now - e.seen;
        for (int i = 0; i < 10; i++) {
            double t = Math.hypot(px - getX(), py - getY()) / speed + dt;
            px = Math.max(18, Math.min(w - 18, e.x + Math.sin(e.heading) * e.velocity * t));
            py = Math.max(18, Math.min(h - 18, e.y + Math.cos(e.heading) * e.velocity * t));
        }
        double bearing = Math.atan2(px - getX(), py - getY());
        setTurnGunRightRadians(Utils.normalRelativeAngle(bearing - getGunHeadingRadians()));
    }

    /** Fills near[] with the 3 nearest enemies seen in the last 32 turns, nearest first. */
    private void nearest(long now) {
        near[0] = near[1] = near[2] = null;
        double[] d = {Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE};
        for (Enemy e : enemies.values()) {
            if (now - e.seen > 32) {
                continue;
            }
            double dist = Math.hypot(e.x - getX(), e.y - getY());
            for (int k = 0; k < 3; k++) {
                if (dist < d[k]) {
                    for (int j = 2; j > k; j--) {
                        d[j] = d[j - 1];
                        near[j] = near[j - 1];
                    }
                    d[k] = dist;
                    near[k] = e;
                    break;
                }
            }
        }
    }

    private void features(long now) {
        double w = getBattleFieldWidth(), h = getBattleFieldHeight(), heading = getHeadingRadians();
        double diagonal = Math.hypot(w, h);
        int i = 0;
        obs[i++] = (float) (getX() / w);
        obs[i++] = (float) (getY() / h);
        obs[i++] = (float) Math.sin(heading);
        obs[i++] = (float) Math.cos(heading);
        obs[i++] = (float) (getVelocity() / 8);
        obs[i++] = (float) (getEnergy() / 100);
        obs[i++] = (float) Math.min(1, getGunHeat() / 1.6);
        obs[i++] = (float) (getOthers() / 10.0);
        for (int k = 0; k < 3; k++) {
            Enemy e = near[k];
            if (e == null) {
                for (int j = 0; j < 8; j++) {
                    obs[i++] = 0;
                }
                continue;
            }
            double bearing = Math.atan2(e.x - getX(), e.y - getY());
            double rel = e.heading - bearing;
            obs[i++] = 1;
            obs[i++] = (float) Math.sin(bearing);
            obs[i++] = (float) Math.cos(bearing);
            obs[i++] = (float) (Math.hypot(e.x - getX(), e.y - getY()) / diagonal);
            obs[i++] = (float) (e.energy / 100);
            obs[i++] = (float) (e.velocity * Math.sin(rel) / 8);   // lateral speed
            obs[i++] = (float) (-e.velocity * Math.cos(rel) / 8);  // approaching speed
            obs[i++] = (float) Math.min(1, (now - e.seen) / 32.0);
        }
    }

    @Override
    public void onScannedRobot(ScannedRobotEvent e) {
        Enemy en = enemies.get(e.getName());
        if (en == null) {
            en = new Enemy();
            enemies.put(e.getName(), en);
        }
        double bearing = getHeadingRadians() + e.getBearingRadians();
        en.x = getX() + Math.sin(bearing) * e.getDistance();
        en.y = getY() + Math.cos(bearing) * e.getDistance();
        en.energy = e.getEnergy();
        en.heading = e.getHeadingRadians();
        en.velocity = e.getVelocity();
        en.seen = getTime();
    }

    @Override
    public void onRobotDeath(RobotDeathEvent e) {
        enemies.remove(e.getName());
    }

    @Override
    public void onSkippedTurn(SkippedTurnEvent e) {
        skipped++;
    }

    @Override
    public void onDeath(DeathEvent e) {
        summary("death");
    }

    @Override
    public void onWin(WinEvent e) {
        summary("win");
    }

    @Override
    public void onRoundEnded(RoundEndedEvent e) {
        summary("round_end");
    }

    /**
     * Prints the S line once, from whichever event comes first. event names that event, not the outcome: in the turn
     * a round is decided Robocode sends RoundEndedEvent before WinEvent and DeathEvent, so a winner (and a robot whose
     * death decided the round) reports round_end. The runner's round_ended event has the real placings.
     */
    private void summary(String event) {
        if (summaryPrinted) {
            return;
        }
        summaryPrinted = true;
        out.println(telemetry.summary(getRoundNum(), getTime(), "event=" + event + ";decisions=" + seq + ";skipped="
                + skipped + ";max_us=" + maxNanos / 1000 + ";mean_us=" + (seq > 0 ? sumNanos / seq / 1000 : 0)));
    }
}
