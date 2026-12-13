package rcai.telemetry;

import java.util.Base64;

/**
 * Builds the telemetry lines a robot prints to its console, one per decision (format RCAI1).
 * The battle runner forwards every console line that starts with "RCAI" to Python; see docs/protocol-v1.md.
 *
 * <pre>
 * RCAI1|D|round|time|seq|skipped|spec|obs|actions|logp|value|info   one decision
 * RCAI1|I|round|time|info                                           robot info, at the start of a round
 * RCAI1|S|round|time|info                                           round summary, once, when the robot dies or the round is decided
 * </pre>
 *
 * obs is the observation vector as little-endian float32, base64 encoded, so Python gets exactly the numbers the
 * network saw. actions are comma separated indices, logp and value are floats, "-" where there is nothing.
 * info is key=value pairs separated by ';'. No field may contain '|' or a line break.
 */
public final class Telemetry {

    public static final String PREFIX = "RCAI1";

    private final StringBuilder sb = new StringBuilder(1024);
    private byte[] bytes = new byte[256];

    public String decision(int round, long time, int seq, int skipped, String spec, float[] obs, int n,
                           int[] actions, float logp, float value, String info) {
        sb.setLength(0);
        sb.append(PREFIX).append("|D|").append(round).append('|').append(time).append('|').append(seq)
                .append('|').append(skipped).append('|').append(spec).append('|');
        floats(obs, n);
        sb.append('|');
        if (actions == null || actions.length == 0) {
            sb.append('-');
        } else {
            for (int i = 0; i < actions.length; i++) {
                if (i > 0) {
                    sb.append(',');
                }
                sb.append(actions[i]);
            }
        }
        sb.append('|');
        number(logp);
        sb.append('|');
        number(value);
        sb.append('|');
        if (info != null) {
            sb.append(info);
        }
        return sb.toString();
    }

    public String info(int round, long time, String info) {
        return PREFIX + "|I|" + round + '|' + time + '|' + info;
    }

    public String summary(int round, long time, String info) {
        return PREFIX + "|S|" + round + '|' + time + '|' + info;
    }

    private void number(float v) {
        if (Float.isNaN(v)) {
            sb.append('-');
        } else {
            sb.append(v);
        }
    }

    private void floats(float[] v, int n) {
        int len = n * 4;
        if (bytes.length != len) {
            bytes = new byte[len];
        }
        for (int i = 0; i < n; i++) {
            int bits = Float.floatToIntBits(v[i]);
            bytes[4 * i] = (byte) bits;
            bytes[4 * i + 1] = (byte) (bits >>> 8);
            bytes[4 * i + 2] = (byte) (bits >>> 16);
            bytes[4 * i + 3] = (byte) (bits >>> 24);
        }
        sb.append(Base64.getEncoder().encodeToString(bytes));
    }
}
