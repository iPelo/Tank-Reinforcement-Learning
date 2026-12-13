package robocodeai.runner;

import robocode.BattleResults;
import robocode.control.events.BattleAdaptor;
import robocode.control.events.BattleCompletedEvent;
import robocode.control.events.BattleErrorEvent;
import robocode.control.events.BattleMessageEvent;
import robocode.control.events.RoundEndedEvent;
import robocode.control.events.RoundStartedEvent;
import robocode.control.events.TurnEndedEvent;
import robocode.control.snapshot.IRobotSnapshot;
import robocode.control.snapshot.IScoreSnapshot;
import robocode.control.snapshot.ITurnSnapshot;
import robocode.control.snapshot.RobotState;

import java.util.Arrays;

/**
 * Listens to one battle and writes its events as JSON lines: round_started, turn (robot telemetry, scores,
 * robot states), death, round_ended, plus battle_finished when {@link #finish} is called.
 * The turn snapshot contains privileged information (every robot's state); the trainer may use it for rewards
 * and the GUI, never as robot input.
 */
final class BattleSession extends BattleAdaptor {

    static final String BOT_FIELDS =
            "[\"x\",\"y\",\"energy\",\"body_heading\",\"gun_heading\",\"radar_heading\",\"velocity\",\"gun_heat\",\"state\"]";

    private final Out out;
    private final BattleRequest req;
    private final String idJson;

    // whole battle
    private long turns;
    private int roundsDone;
    private long digest = 0xcbf29ce484222325L; // FNV-1a style hash over every robot state of every turn
    private BattleResults[] results;
    private String error;
    private int messagesLeft = 50;
    private int systemLinesLeft = 200;
    private int robotOutputLeft;

    // current round, indexed by robot index
    private int n;
    private int[] deathTurn;
    private int[] skipped;
    private int[] telemetryLines;
    private ITurnSnapshot last;
    private long roundStartNs;

    BattleSession(Out out, BattleRequest req) {
        this.out = out;
        this.req = req;
        this.idJson = Json.quote(req.id);
        this.robotOutputLeft = req.robotOutput;
    }

    private StringBuilder start(String type) {
        StringBuilder b = new StringBuilder(256);
        b.append("{\"type\":\"").append(type).append("\",\"id\":").append(idJson);
        return b;
    }

    @Override
    public void onRoundStarted(RoundStartedEvent e) {
        IRobotSnapshot[] bots = e.getStartSnapshot().getRobots();
        n = bots.length;
        deathTurn = new int[n];
        Arrays.fill(deathTurn, -1);
        skipped = new int[n];
        telemetryLines = new int[n];
        last = e.getStartSnapshot();
        roundStartNs = System.nanoTime();
        StringBuilder b = start("round_started").append(",\"round\":").append(e.getRound()).append(",\"robots\":[");
        for (int k = 0; k < bots.length; k++) {
            IRobotSnapshot r = bots[k];
            if (k > 0) {
                b.append(',');
            }
            b.append("{\"index\":").append(r.getRobotIndex()).append(",\"name\":");
            Json.quote(b, r.getName()).append(",\"short_name\":");
            Json.quote(b, r.getShortName()).append('}');
        }
        out.event(b.append("]}"));
    }

    @Override
    public void onTurnEnded(TurnEndedEvent e) {
        ITurnSnapshot ts = e.getTurnSnapshot();
        int round = ts.getRound();
        int turn = ts.getTurn();
        IRobotSnapshot[] bots = ts.getRobots();
        StringBuilder tel = null;
        digest = mix(mix(digest, round), turn);
        for (IRobotSnapshot r : bots) {
            int i = r.getRobotIndex();
            digest = mix(digest, Double.doubleToLongBits(r.getX()));
            digest = mix(digest, Double.doubleToLongBits(r.getY()));
            digest = mix(digest, Double.doubleToLongBits(r.getEnergy()));
            digest = mix(digest, Double.doubleToLongBits(r.getBodyHeading()));
            digest = mix(digest, Double.doubleToLongBits(r.getGunHeading()));
            if (i < n && deathTurn[i] < 0 && r.getState() == RobotState.DEAD) {
                deathTurn[i] = turn;
                out.line(start("death").append(",\"round\":").append(round).append(",\"turn\":").append(turn)
                        .append(",\"robot\":").append(i).append('}'));
            }
            String o = r.getOutputStreamSnapshot();
            if (o != null && !o.isEmpty()) {
                tel = output(i, round, turn, o, tel);
            }
        }
        boolean snap = req.snapshotEvery > 0 && turn % req.snapshotEvery == 0;
        if (tel != null || snap) {
            StringBuilder b = start("turn").append(",\"round\":").append(round).append(",\"turn\":").append(turn);
            if (tel != null) {
                b.append(",\"tel\":").append(tel).append(']');
            }
            if (req.scores) {
                b.append(",\"scores\":[");
                for (int k = 0; k < bots.length; k++) {
                    if (k > 0) {
                        b.append(',');
                    }
                    Json.fixed(b, bots[k].getScoreSnapshot().getCurrentScore(), 3);
                }
                b.append(']');
            }
            if (snap) {
                b.append(",\"bots\":[");
                for (int k = 0; k < bots.length; k++) {
                    IRobotSnapshot r = bots[k];
                    b.append(k > 0 ? ",[" : "[");
                    Json.fixed(b, r.getX(), 2).append(',');
                    Json.fixed(b, r.getY(), 2).append(',');
                    Json.fixed(b, r.getEnergy(), 2).append(',');
                    Json.fixed(b, r.getBodyHeading(), 5).append(',');
                    Json.fixed(b, r.getGunHeading(), 5).append(',');
                    Json.fixed(b, r.getRadarHeading(), 5).append(',');
                    Json.fixed(b, r.getVelocity(), 2).append(',');
                    Json.fixed(b, r.getGunHeat(), 2).append(",\"").append(r.getState().name()).append("\"]");
                }
                b.append(']');
            }
            out.line(b.append('}'));
        }
        last = ts;
        turns++;
        if (req.turnDelayMs > 0) {
            try {
                Thread.sleep(req.turnDelayMs);
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
            }
        }
    }

    /** Sorts one robot's console output of this turn into telemetry, system messages and other lines. */
    private StringBuilder output(int i, int round, int turn, String o, StringBuilder tel) {
        int pos = 0;
        int len = o.length();
        while (pos < len) {
            int nl = o.indexOf('\n', pos);
            int end = nl < 0 ? len : nl;
            int stop = end > pos && o.charAt(end - 1) == '\r' ? end - 1 : end;
            if (stop > pos) {
                String line = o.substring(pos, stop);
                if (req.telemetryPrefix != null && line.startsWith(req.telemetryPrefix)) {
                    tel = tel == null ? new StringBuilder(512).append('[') : tel.append(',');
                    tel.append('[').append(i).append(',');
                    Json.quote(tel, line).append(']');
                    if (i < n) {
                        telemetryLines[i]++;
                    }
                } else if (line.startsWith("SYSTEM:")) {
                    if (line.contains(" skipped turn ")) {
                        if (i < n) {
                            skipped[i]++;
                        }
                    } else if (systemLinesLeft > 0) {
                        systemLinesLeft--;
                        out.line(lineEvent("system", round, turn, i, line));
                    }
                } else if (robotOutputLeft > 0) {
                    robotOutputLeft--;
                    out.line(lineEvent("robot_output", round, turn, i, line));
                }
            }
            pos = end + 1;
        }
        return tel;
    }

    private CharSequence lineEvent(String type, int round, int turn, int robot, String text) {
        StringBuilder b = start(type).append(",\"round\":").append(round).append(",\"turn\":").append(turn)
                .append(",\"robot\":").append(robot).append(",\"text\":");
        return Json.quote(b, text.length() > 2000 ? text.substring(0, 2000) + "..." : text).append('}');
    }

    @Override
    public void onRoundEnded(RoundEndedEvent e) {
        roundsDone++;
        double ms = (System.nanoTime() - roundStartNs) / 1e6;
        StringBuilder b = start("round_ended").append(",\"round\":").append(e.getRound())
                .append(",\"turns\":").append(e.getTurns()).append(",\"ms\":");
        Json.fixed(b, ms, 1).append(",\"robots\":[");
        IRobotSnapshot[] bots = last == null ? new IRobotSnapshot[0] : last.getRobots();
        for (int k = 0; k < bots.length; k++) {
            IRobotSnapshot r = bots[k];
            int i = r.getRobotIndex();
            IScoreSnapshot s = r.getScoreSnapshot();
            if (k > 0) {
                b.append(',');
            }
            b.append("{\"index\":").append(i).append(",\"name\":");
            Json.quote(b, r.getName());
            b.append(",\"place\":").append(place(i)).append(",\"death_turn\":");
            if (i < n && deathTurn[i] >= 0) {
                b.append(deathTurn[i]);
            } else {
                b.append("null");
            }
            b.append(",\"energy\":");
            Json.fixed(b, r.getEnergy(), 2);
            b.append(",\"score\":");
            Json.fixed(b, s.getCurrentScore(), 3);
            b.append(",\"survival\":");
            Json.fixed(b, s.getCurrentSurvivalScore(), 3);
            b.append(",\"last_survivor_bonus\":");
            Json.fixed(b, s.getCurrentSurvivalBonus(), 3);
            b.append(",\"bullet_damage\":");
            Json.fixed(b, s.getCurrentBulletDamageScore(), 3);
            b.append(",\"bullet_kill_bonus\":");
            Json.fixed(b, s.getCurrentBulletKillBonus(), 3);
            b.append(",\"ram_damage\":");
            Json.fixed(b, s.getCurrentRammingDamageScore(), 3);
            b.append(",\"ram_kill_bonus\":");
            Json.fixed(b, s.getCurrentRammingKillBonus(), 3);
            b.append(",\"skipped_turns\":").append(i < n ? skipped[i] : 0);
            b.append(",\"telemetry_lines\":").append(i < n ? telemetryLines[i] : 0).append('}');
        }
        out.event(b.append("]}"));
    }

    /** 1 + the number of robots that outlived this one; robots alive at the end share first place. */
    private int place(int i) {
        if (i >= n || deathTurn[i] < 0) {
            return 1;
        }
        int better = 0;
        for (int j = 0; j < n; j++) {
            if (j != i && (deathTurn[j] < 0 || deathTurn[j] > deathTurn[i])) {
                better++;
            }
        }
        return 1 + better;
    }

    @Override
    public void onBattleCompleted(BattleCompletedEvent e) {
        results = e.getSortedResults();
    }

    @Override
    public void onBattleError(BattleErrorEvent e) {
        if (messagesLeft-- > 0) {
            out.event(Json.quote(start("battle_error").append(",\"text\":"), e.getError()).append('}'));
        }
    }

    @Override
    public void onBattleMessage(BattleMessageEvent e) {
        if (messagesLeft-- > 0) {
            out.line(Json.quote(start("battle_message").append(",\"text\":"), e.getMessage()).append('}'));
        }
    }

    void fail(String message) {
        error = message;
    }

    /** Writes the battle_finished line: totals, timing, the state digest and Robocode's results. */
    void finish(long nanos) {
        double sec = nanos / 1e9;
        StringBuilder b = start("battle_finished").append(",\"aborted\":").append(results == null)
                .append(",\"rounds\":").append(roundsDone).append(",\"turns\":").append(turns).append(",\"ms\":");
        Json.fixed(b, nanos / 1e6, 1).append(",\"rounds_per_s\":");
        Json.fixed(b, sec > 0 ? roundsDone / sec : 0, 3).append(",\"turns_per_s\":");
        Json.fixed(b, sec > 0 ? turns / sec : 0, 1).append(",\"digest\":\"").append(Long.toHexString(digest))
                .append("\",\"error\":");
        Json.quote(b, error).append(",\"results\":[");
        if (results != null) {
            for (int k = 0; k < results.length; k++) {
                BattleResults r = results[k];
                if (k > 0) {
                    b.append(',');
                }
                b.append("{\"rank\":").append(r.getRank()).append(",\"name\":");
                Json.quote(b, r.getTeamLeaderName());
                b.append(",\"score\":").append(r.getScore())
                        .append(",\"survival\":").append(r.getSurvival())
                        .append(",\"last_survivor_bonus\":").append(r.getLastSurvivorBonus())
                        .append(",\"bullet_damage\":").append(r.getBulletDamage())
                        .append(",\"bullet_kill_bonus\":").append(r.getBulletDamageBonus())
                        .append(",\"ram_damage\":").append(r.getRamDamage())
                        .append(",\"ram_kill_bonus\":").append(r.getRamDamageBonus())
                        .append(",\"firsts\":").append(r.getFirsts())
                        .append(",\"seconds\":").append(r.getSeconds())
                        .append(",\"thirds\":").append(r.getThirds()).append('}');
            }
        }
        out.event(b.append("]}"));
    }

    static long mix(long h, long v) {
        h ^= v;
        h *= 0x100000001b3L;
        return h ^ (h >>> 29);
    }
}
