package rcai.telemetry;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Base64;

import static org.junit.jupiter.api.Assertions.assertEquals;

class TelemetryTest {

    @Test
    void decisionLineHasTwelveFieldsAndExactFloats() {
        float[] obs = {0.5f, -1f / 3, 7f};
        String line = new Telemetry().decision(2, 40, 10, 1, "aibot-v1", obs, 3, new int[]{0, 1, 2, 3, 4},
                Float.NaN, Float.NaN, "");
        String[] f = line.split("\\|", -1);
        assertEquals(12, f.length);
        assertEquals("RCAI1|D|2|40|10|1|aibot-v1", String.join("|", java.util.Arrays.copyOf(f, 7)));
        ByteBuffer b = ByteBuffer.wrap(Base64.getDecoder().decode(f[7])).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : obs) {
            assertEquals(Float.floatToIntBits(v), Float.floatToIntBits(b.getFloat()));
        }
        assertEquals("0,1,2,3,4", f[8]);
        assertEquals("-", f[9]);
        assertEquals("-", f[10]);
        assertEquals("", f[11]);
    }
}
