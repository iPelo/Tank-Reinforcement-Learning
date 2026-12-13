package rcai;

import rcai.brain.Action;
import rcai.brain.Brain;
import rcai.brain.Features;
import rcai.brain.RuleBrain;
import rcai.energy.EnergyManager;
import rcai.movement.Movement;
import rcai.radar.Radar;
import rcai.sensors.Enemy;
import rcai.sensors.Self;
import rcai.sensors.Sensors;
import rcai.targeting.TargetChooser;
import rcai.targeting.Targeting;
import rcai.telemetry.Telemetry;
import robocode.AdvancedRobot;
import robocode.BulletHitBulletEvent;
import robocode.BulletHitEvent;
import robocode.BulletMissedEvent;
import robocode.DeathEvent;
import robocode.HitByBulletEvent;
import robocode.HitRobotEvent;
import robocode.RobotDeathEvent;
import robocode.RobotStatus;
import robocode.RoundEndedEvent;
import robocode.ScannedRobotEvent;
import robocode.SkippedTurnEvent;
import robocode.StatusEvent;
import robocode.WinEvent;

import java.awt.Color;

/**
 * The AI robot (Milestone 2: the skeleton, with a fixed rule instead of the network).
 *
 * Every turn: copy our state into the sensors, then let the modules act on the current strategy: radar, movement,
 * target choice, gun and energy. Every INTERVAL turns the brain picks a new strategy (one option per action head,
 * see Action) from the observation vector (Features, spec aibot-v1), and the robot prints one telemetry line with
 * the observation and the choice (format RCAI1, see docs/protocol-v1.md).
 *
 * The modules come from ObiWanCleanobi, and with the rule brain the robot plays like it: minimum risk in a melee,
 * wave surfing in a duel, circular and GuessFactor guns with virtual-gun choice.
 */
public class AIBot extends AdvancedRobot {

    /** Turns between two decisions of the brain (k in the design). */
    public static final int INTERVAL = 4;
    /** Bullet power the gun aims for while the brain holds fire, so it is ready when it fires again. */
    static final double AIM_POWER_HOLDING = 1.5;

    private final Sensors sensors = new Sensors();
    private final Self me = sensors.self;
    private final Features features = new Features();
    private final Brain brain = new RuleBrain();
    private final TargetChooser targets = new TargetChooser();
    private final Movement movement = new Movement();
    private final Targeting guns = new Targeting();
    private final Radar radar = new Radar();
    private final EnergyManager energy = new EnergyManager();
    private final Telemetry telemetry = new Telemetry();
    private final float[] obs = new float[Features.SIZE];
    private final int[] action = {Action.MIN_RISK, Action.NORMAL, Action.KEEP, Action.CIRCULAR, Action.BY_DISTANCE};

    private long nextDecision;
    private int seq, skipped, turns;
    private long turnStart, maxNanos, sumNanos;
    /** Time we spent per turn, in 50 microsecond buckets (the last one: 4.95 ms or more). */
    private final int[] histogram = new int[100];
    private boolean summaryPrinted;

    @Override
    public void run() {
        setColors(new Color(40, 44, 52), new Color(255, 140, 0), new Color(255, 215, 0));
        setAdjustGunForRobotTurn(true);
        setAdjustRadarForGunTurn(true);
        setAdjustRadarForRobotTurn(true);
        readSelf();
        setTurnRadarRightRadians(Double.POSITIVE_INFINITY);
        out.println(telemetry.info(me.round, me.time, "robot=AIBot;spec=" + Features.SPEC + ";obs=" + Features.SIZE
                + ";heads=" + heads() + ";interval=" + INTERVAL + ";brain=" + brain.name() + ";others=" + me.others));
        while (true) {
            if (turnStart == 0) {
                turnStart = System.nanoTime();
            }
            turn();
            record(System.nanoTime() - turnStart);
            turnStart = 0;
            execute();
        }
    }

    private void turn() {
        readSelf();
        sensors.update();
        targets.tick(sensors);
        if (me.time >= nextDecision) {
            decide();
            nextDecision = me.time + INTERVAL;
        }
        Enemy target = targets.target();

        double radarTurn = radar.tick(me);
        if (!Double.isNaN(radarTurn)) {
            setTurnRadarRightRadians(radarTurn);
        }

        movement.tick(action[Action.MOVE], action[Action.RISK], sensors, target);
        setTurnRightRadians(movement.turn);
        setAhead(movement.ahead);

        if (energy.canAim(target, me)) {
            double power = energy.power(action[Action.POWER], target, me);
            if (energy.ready(power, target, me)) {
                setFire(power);
                sensors.onFired();
                if (me.others <= Targeting.LEARN_MAX_OTHERS) {
                    Targeting.stats(target.name).shots++;
                }
            }
            double aimPower = power > 0 ? power : AIM_POWER_HOLDING;
            if (target.lastSeen == me.time && me.others <= Targeting.LEARN_MAX_OTHERS) {
                guns.learn(target, aimPower, me);
            }
            double aim = guns.aim(action[Action.GUN], target, aimPower, me);
            setTurnGunRightRadians(Geom.normal(aim - me.gunHeading));
        }
    }

    private void decide() {
        features.build(sensors, targets.target(), movement.direction(), obs);
        brain.decide(obs, sensors, targets.target(), action);
        targets.setMode(action[Action.TARGET]);
        targets.tick(sensors);
        movement.onDecision(action[Action.MOVE], action[Action.RISK], sensors, targets.target());
        out.println(telemetry.decision(me.round, me.time, seq++, skipped, Features.SPEC, obs, Features.SIZE, action,
                brain.logp(), brain.value(), ""));
    }

    private void readSelf() {
        me.time = getTime();
        me.round = getRoundNum();
        me.numRounds = getNumRounds();
        me.others = getOthers();
        me.x = getX();
        me.y = getY();
        me.heading = getHeadingRadians();
        me.velocity = getVelocity();
        me.energy = getEnergy();
        me.gunHeat = getGunHeat();
        me.gunHeading = getGunHeadingRadians();
        me.gunTurnRemaining = getGunTurnRemainingRadians();
        me.radarHeading = getRadarHeadingRadians();
        me.radarTurnRemaining = getRadarTurnRemainingRadians();
        me.width = getBattleFieldWidth();
        me.height = getBattleFieldHeight();
    }

    // ---- events: Robocode calls these at the start of a turn, StatusEvent first ----------------------------

    @Override
    public void onStatus(StatusEvent e) {
        turnStart = System.nanoTime();
        RobotStatus s = e.getStatus();
        me.time = s.getTime();
        me.round = s.getRoundNum();
        me.numRounds = s.getNumRounds();
        me.others = s.getOthers();
        me.x = s.getX();
        me.y = s.getY();
        me.heading = s.getHeadingRadians();
        me.velocity = s.getVelocity();
        me.energy = s.getEnergy();
        me.gunHeat = s.getGunHeat();
        me.gunHeading = s.getGunHeadingRadians();
        me.gunTurnRemaining = s.getGunTurnRemainingRadians();
        me.radarHeading = s.getRadarHeadingRadians();
        me.radarTurnRemaining = s.getRadarTurnRemainingRadians();
    }

    @Override
    public void onScannedRobot(ScannedRobotEvent e) {
        Enemy en = sensors.onScan(e.getName(), e.getBearingRadians(), e.getDistance(), e.getEnergy(),
                e.getHeadingRadians(), e.getVelocity());
        targets.onScan(en, me);
        double radarTurn = radar.onScan(me, en.bearing);
        if (!Double.isNaN(radarTurn)) {
            setTurnRadarRightRadians(radarTurn);
        }
        if (en.dropTime == me.time && me.others == 1) {
            movement.flip();  // ObiWanCleanobi turns around at each shot it sees in a duel
        }
    }

    @Override
    public void onBulletHit(BulletHitEvent e) {
        sensors.onBulletHit(e.getName(), e.getEnergy());
        Enemy target = targets.target();
        if (me.others <= Targeting.LEARN_MAX_OTHERS && target != null && target.name.equals(e.getName())) {
            Targeting.stats(target.name).hits++;
        }
    }

    @Override
    public void onBulletMissed(BulletMissedEvent e) {
        sensors.onBulletMissed();
    }

    @Override
    public void onBulletHitBullet(BulletHitBulletEvent e) {
        sensors.onBulletMissed();
    }

    @Override
    public void onHitByBullet(HitByBulletEvent e) {
        sensors.onHitByBullet(e.getName(), e.getPower());
        movement.surfer().onHitByBullet(sensors, e.getName(), e.getVelocity());
    }

    @Override
    public void onHitRobot(HitRobotEvent e) {
        movement.onHitRobot();
    }

    @Override
    public void onRobotDeath(RobotDeathEvent e) {
        Enemy en = sensors.enemy(e.getName());
        sensors.onRobotDeath(e.getName());
        if (en != null) {
            guns.onRobotDeath(en);
        }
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

    // ---- timing and the summary line -----------------------------------------------------------------------

    private void record(long nanos) {
        turns++;
        sumNanos += nanos;
        if (nanos > maxNanos) {
            maxNanos = nanos;
        }
        histogram[(int) Math.min(histogram.length - 1, nanos / 50_000)]++;
    }

    /** The turn time below which 99 % of turns stay, in microseconds (upper edge of a 50 µs bucket). */
    private long p99Micros() {
        long need = (long) Math.ceil(turns * 0.99), seen = 0;
        for (int i = 0; i < histogram.length; i++) {
            seen += histogram[i];
            if (seen >= need) {
                return (i + 1) * 50L;
            }
        }
        return histogram.length * 50L;
    }

    /**
     * Prints the S line once per round. Times are per turn (all our work in a turn, events included), so they can
     * be held against Robocode's CPU limit per turn.
     */
    private void summary(String event) {
        if (summaryPrinted) {
            return;
        }
        summaryPrinted = true;
        out.println(telemetry.summary(me.round, getTime(), "event=" + event + ";decisions=" + seq + ";turns=" + turns
                + ";skipped=" + skipped + ";max_us=" + maxNanos / 1000 + ";mean_us="
                + (turns > 0 ? sumNanos / turns / 1000.0 : 0) + ";p99_us=" + p99Micros()));
    }

    private static String heads() {
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < Action.HEADS.length; i++) {
            if (i > 0) {
                b.append(',');
            }
            b.append(Action.HEADS[i]);
        }
        return b.toString();
    }
}
