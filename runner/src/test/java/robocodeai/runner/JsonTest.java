package robocodeai.runner;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class JsonTest {

    @Test
    void parsesNestedValues() {
        Map<String, Object> m = Json.parseObject(
                "{\"a\": 1, \"b\": -2.5e1, \"c\": [true, false, null], \"d\": {\"e\": \"x\\\"y\\u00fc\\n\"}}");
        assertEquals(1L, m.get("a"));
        assertEquals(-25.0, m.get("b"));
        assertEquals(Arrays.asList(true, false, null), m.get("c"));
        @SuppressWarnings("unchecked")
        Map<String, Object> d = (Map<String, Object>) m.get("d");
        assertEquals("x\"yü\n", d.get("e"));
    }

    @Test
    void keepsKeyOrderAndEmptyContainers() {
        Map<String, Object> m = Json.parseObject("{\"z\":{},\"a\":[]}");
        assertEquals(Arrays.asList("z", "a"), List.copyOf(m.keySet()));
        assertTrue(((Map<?, ?>) m.get("z")).isEmpty());
        assertTrue(((List<?>) m.get("a")).isEmpty());
    }

    @Test
    void largeIntegersBecomeDoubles() {
        assertEquals(9223372036854775807L, Json.parse("9223372036854775807"));
        assertEquals(1e20, Json.parse("100000000000000000000"));
    }

    @Test
    void rejectsBadInput() {
        assertThrows(IllegalArgumentException.class, () -> Json.parse("{\"a\":1} x"));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("{\"a\":"));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("\"open"));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("{a:1}"));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("01x"));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("-"));
        assertThrows(IllegalArgumentException.class, () -> Json.parseObject("[1]"));
    }

    @Test
    void quotesStrings() {
        assertEquals("\"a\\\"b\\\\c\\nd\\u0001\"", Json.quote("a\"b\\c\nd\u0001"));
        assertEquals("null", Json.quote((String) null));
        assertEquals("\"Glühwein\"", Json.quote("Glühwein"));
    }

    @Test
    void formatsFixedDecimals() {
        assertEquals("1.50", Json.fixed(new StringBuilder(), 1.4999, 2).toString());
        assertEquals("-0.13", Json.fixed(new StringBuilder(), -0.125, 2).toString());
        assertEquals("0.00", Json.fixed(new StringBuilder(), -0.001, 2).toString());
        assertEquals("600", Json.fixed(new StringBuilder(), 600, 0).toString());
        assertEquals("null", Json.fixed(new StringBuilder(), Double.NaN, 2).toString());
        assertEquals("null", Json.fixed(new StringBuilder(), Double.POSITIVE_INFINITY, 2).toString());
    }

    @Test
    void objectBuilderWritesValidJson() {
        String s = new Json.Obj().put("type", "x").put("n", 3).put("ok", true).put("f", 2.0, 1)
                .raw("list", "[1,2]").put("nothing", (String) null).done();
        assertEquals("{\"type\":\"x\",\"n\":3,\"ok\":true,\"f\":2.0,\"list\":[1,2],\"nothing\":null}", s);
        Map<String, Object> back = Json.parseObject(s);
        assertNull(back.get("nothing"));
        assertEquals(3L, back.get("n"));
    }
}
