package robocodeai.runner;

import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RobotCatalogTest {

    private static RobotCatalog.Entry entry(String nameAndVersion, String className, String version) {
        return new RobotCatalog.Entry(nameAndVersion, className, version, null, false, null);
    }

    private final RobotCatalog catalog = new RobotCatalog(Arrays.asList(
            entry("sample.Walls", "sample.Walls", null),
            entry("hansolo.ObiWanCleanobi*", "hansolo.ObiWanCleanobi", null),
            entry("Siggi.Glühwein*", "Siggi.Glühwein", null), // decomposed, as macOS may store it
            entry("rcai.Gen 1.0", "rcai.Gen", "1.0"),
            entry("rcai.Gen 1.1", "rcai.Gen", "1.1")));

    @Test
    void findsExactNames() {
        assertEquals("sample.Walls", catalog.resolve("sample.Walls").nameAndVersion);
        assertEquals("hansolo.ObiWanCleanobi*", catalog.resolve("hansolo.ObiWanCleanobi*").nameAndVersion);
        assertEquals("rcai.Gen 1.1", catalog.resolve("rcai.Gen 1.1").nameAndVersion);
    }

    @Test
    void findsClassNamesWithoutStarOrVersion() {
        assertEquals("hansolo.ObiWanCleanobi*", catalog.resolve("hansolo.ObiWanCleanobi").nameAndVersion);
        assertEquals("hansolo.ObiWanCleanobi*", catalog.resolve(" hansolo.ObiWanCleanobi ").nameAndVersion);
    }

    @Test
    void comparesUnicodeNamesInNfc() {
        assertEquals("Siggi.Glühwein*", catalog.resolve("Siggi.Glühwein").nameAndVersion);
    }

    @Test
    void refusesAmbiguousOrUnknownNames() {
        IllegalArgumentException several = assertThrows(IllegalArgumentException.class, () -> catalog.resolve("rcai.Gen"));
        assertTrue(several.getMessage().contains("rcai.Gen 1.0"));
        IllegalArgumentException unknown = assertThrows(IllegalArgumentException.class, () -> catalog.resolve("x.Walls"));
        assertTrue(unknown.getMessage().contains("did you mean: sample.Walls"));
    }
}
