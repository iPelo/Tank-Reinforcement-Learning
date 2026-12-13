package robocodeai.runner;

import robocode.control.BattleSpecification;
import robocode.control.BattlefieldSpecification;
import robocode.control.RobocodeEngine;
import robocode.control.RobotSpecification;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileDescriptor;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;

/**
 * Battle runner for RobocodeAI: hosts battles on the Robocode Control API, one at a time, for a controlling
 * process (the Python trainer). Protocol v1, one JSON object per line: commands on stdin, events on stdout.
 * Everything else (Robocode's own logging) goes to stderr. See docs/protocol-v1.md.
 *
 * Usage: java -cp "robocode/libs/*:runner.jar" robocodeai.runner.Main --home robocode [--verbose]
 */
public final class Main {

    static final int PROTOCOL = 1;
    static final String VERSION = "1.0.0";
    private static final Object EOF = new Object();

    private final File home;
    private final Out out;
    private final boolean verbose;
    private RobocodeEngine engine;
    private RobotCatalog catalog;

    private Main(File home, Out out, boolean verbose) {
        this.home = home;
        this.out = out;
        this.verbose = verbose;
    }

    public static void main(String[] args) throws Exception {
        File home = null;
        boolean verbose = false;
        for (int i = 0; i < args.length; i++) {
            if (args[i].equals("--home") && i + 1 < args.length) {
                home = new File(args[++i]).getAbsoluteFile();
            } else if (args[i].equals("--verbose")) {
                verbose = true;
            } else {
                System.err.println("unknown argument: " + args[i]);
                home = null;
                break;
            }
        }
        if (home == null) {
            System.err.println("usage: robocodeai.runner.Main --home <Robocode folder> [--verbose]");
            System.exit(64);
        }
        // Keep stdout for the protocol: anything printed with System.out goes to stderr from now on.
        Out out = new Out(new FileOutputStream(FileDescriptor.out));
        System.setOut(System.err);
        new Main(home, out, verbose).run();
    }

    private void run() throws Exception {
        RobocodeEngine.setLogMessagesEnabled(verbose); // Robocode's log goes to stderr
        RobocodeEngine.setLogErrorsEnabled(true);
        long t0 = System.nanoTime();
        try {
            engine = new RobocodeEngine(home);
            engine.setVisible(false);
            catalog = loadCatalog();
        } catch (Throwable t) {
            out.event(new Json.Obj().put("type", "fatal").put("text", "Robocode did not start: " + t).done());
            System.exit(2);
        }
        long t1 = System.nanoTime();
        out.event(new Json.Obj()
                .put("type", "ready")
                .put("protocol", PROTOCOL)
                .put("runner", VERSION)
                .put("robocode", engine.getVersion())
                .put("java", System.getProperty("java.version"))
                .put("java_vendor", System.getProperty("java.vendor"))
                .put("java_home", System.getProperty("java.home"))
                .put("os", System.getProperty("os.name") + " " + System.getProperty("os.version"))
                .put("arch", System.getProperty("os.arch"))
                .put("cpus", Runtime.getRuntime().availableProcessors())
                .put("pid", ProcessHandle.current().pid())
                .put("home", home.getPath())
                .put("security_manager", securityManagerActive())
                .raw("cpu_constant_ns", cpuConstant())
                .put("robots", catalog.entries.size())
                .put("engine_ms", (t1 - t0) / 1e6, 1)
                .done());

        BlockingQueue<Object> queue = new LinkedBlockingQueue<>();
        Thread reader = new Thread(() -> readCommands(queue), "runner-stdin");
        reader.setDaemon(true);
        reader.start();

        while (true) {
            Object item = queue.take();
            if (item == EOF) {
                break;
            }
            @SuppressWarnings("unchecked")
            Map<String, Object> cmd = (Map<String, Object>) item;
            String name = String.valueOf(cmd.get("cmd"));
            try {
                if (name.equals("ping")) {
                    out.event("{\"type\":\"pong\"}");
                } else if (name.equals("list")) {
                    catalog = loadCatalog();
                    listRobots();
                } else if (name.equals("battle")) {
                    battle(cmd);
                } else if (name.equals("quit")) {
                    out.event("{\"type\":\"bye\"}");
                    break;
                } else {
                    out.event(new Json.Obj().put("type", "error").put("text", "unknown command '" + name + "'").done());
                }
            } catch (Throwable t) {
                out.event(new Json.Obj().put("type", "error").put("text", name + " failed: " + t).done());
            }
        }
        out.flush();
        System.exit(0);
    }

    private void readCommands(BlockingQueue<Object> queue) {
        try (BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = in.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }
                Map<String, Object> cmd;
                try {
                    cmd = Json.parseObject(line);
                } catch (IllegalArgumentException ex) {
                    out.event(new Json.Obj().put("type", "error").put("text", ex.getMessage()).done());
                    continue;
                }
                if ("abort".equals(cmd.get("cmd"))) {
                    // Handled here, because the main thread is busy running the battle.
                    engine.abortCurrentBattle();
                    out.event("{\"type\":\"abort_requested\"}");
                    continue;
                }
                queue.put(cmd);
            }
        } catch (Exception ex) {
            System.err.println("runner: reading commands failed: " + ex);
        }
        queue.add(EOF); // stdin closed: the controlling process is gone or done
    }

    private void listRobots() {
        StringBuilder b = new StringBuilder(4096).append("{\"type\":\"robots\",\"robots\":[");
        boolean first = true;
        for (RobotCatalog.Entry e : catalog.entries) {
            if (!first) {
                b.append(',');
            }
            first = false;
            b.append(new Json.Obj()
                    .put("name", e.nameAndVersion)
                    .put("class", e.className)
                    .put("version", e.version)
                    .put("jar", e.jar)
                    .put("team", e.team)
                    .done());
        }
        out.event(b.append("]}"));
    }

    private void battle(Map<String, Object> cmd) {
        String id = cmd.get("id") == null ? "battle" : String.valueOf(cmd.get("id"));
        BattleRequest req;
        RobotSpecification[] robots;
        try {
            req = BattleRequest.from(cmd);
            robots = resolve(req.robots);
            if (req.freshData) {
                deleteDataFolders(robots);
            }
            writeFiles(req.files);
        } catch (Exception ex) {
            out.event(new Json.Obj().put("type", "battle_finished").put("id", id).put("aborted", true)
                    .put("rounds", 0).put("turns", 0).put("error", ex.getMessage()).raw("results", "[]").done());
            return;
        }
        if (req.seed != null) {
            System.setProperty("RANDOMSEED", Long.toString(req.seed)); // read by Robocode at every battle start
        } else {
            System.clearProperty("RANDOMSEED");
        }
        BattleSpecification spec = new BattleSpecification(new BattlefieldSpecification(req.width, req.height),
                req.rounds, req.inactivity, req.gunCooling, req.sentryBorder, req.hideNames, robots);

        StringBuilder names = new StringBuilder("[");
        for (int i = 0; i < robots.length; i++) {
            Json.quote(names.append(i > 0 ? "," : ""), robots[i].getNameAndVersion());
        }
        out.event(new Json.Obj().put("type", "battle_started").put("id", req.id)
                .raw("seed", req.seed == null ? "null" : req.seed.toString())
                .put("rounds", req.rounds)
                .raw("field", "[" + req.width + "," + req.height + "]")
                .raw("robots", names.append(']'))
                .raw("bot_fields", BattleSession.BOT_FIELDS)
                .done());

        BattleSession session = new BattleSession(out, req);
        engine.addBattleListener(session);
        long b0 = System.nanoTime();
        try {
            engine.runBattle(spec, true);
        } catch (Throwable t) {
            session.fail(t.toString());
        } finally {
            engine.removeBattleListener(session);
        }
        session.finish(System.nanoTime() - b0);
    }

    private RobotCatalog loadCatalog() {
        return RobotCatalog.of(engine.getLocalRepository(), new File(home, "robots"));
    }

    private RobotSpecification[] resolve(List<String> names) {
        RobotSpecification[] specs = new RobotSpecification[names.size()];
        for (int i = 0; i < specs.length; i++) {
            RobotCatalog.Entry e;
            try {
                e = catalog.resolve(names.get(i));
            } catch (IllegalArgumentException notFound) {
                catalog = loadCatalog(); // the robots folder may have changed
                e = catalog.resolve(names.get(i));
            }
            specs[i] = e.spec;
        }
        return specs;
    }

    /**
     * Deletes the data folders of these robots, so robots that save what they learn between battles (RoboDuel
     * keeps movestats.txt, for example) start as they would on a fresh install. Robocode keeps a robot's files in
     * robots/&lt;package&gt;/&lt;Name&gt;.data, or in robots/.data/&lt;package&gt;/&lt;Name&gt;.data for robots in jars
     * (it copies a jar's own data files there again when the robot starts).
     */
    private void deleteDataFolders(RobotSpecification[] robots) throws IOException {
        Path robotsDir = new File(home, "robots").getCanonicalFile().toPath();
        for (RobotSpecification r : robots) {
            String rel = r.getClassName().replace('.', File.separatorChar) + ".data";
            for (Path dir : new Path[] {robotsDir.resolve(rel), robotsDir.resolve(".data").resolve(rel)}) {
                Path d = dir.normalize();
                if (d.startsWith(robotsDir) && !d.equals(robotsDir) && Files.isDirectory(d, LinkOption.NOFOLLOW_LINKS)) {
                    deleteTree(d);
                }
            }
        }
    }

    private static void deleteTree(Path dir) throws IOException {
        Files.walkFileTree(dir, new SimpleFileVisitor<Path>() {
            @Override
            public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) throws IOException {
                Files.delete(file);
                return FileVisitResult.CONTINUE;
            }

            @Override
            public FileVisitResult postVisitDirectory(Path d, IOException ex) throws IOException {
                if (ex != null) {
                    throw ex;
                }
                Files.delete(d);
                return FileVisitResult.CONTINUE;
            }
        });
    }

    private void writeFiles(List<BattleRequest.FileWrite> files) throws Exception {
        if (files.isEmpty()) {
            return;
        }
        Path robotsDir = new File(home, "robots").getCanonicalFile().toPath();
        for (BattleRequest.FileWrite f : files) {
            Path dst = robotsDir.resolve(f.path).normalize();
            if (!dst.startsWith(robotsDir) || dst.equals(robotsDir)) {
                throw new IllegalArgumentException("file path must stay inside the robots folder: " + f.path);
            }
            Files.createDirectories(dst.getParent());
            Path tmp = dst.resolveSibling(dst.getFileName() + ".tmp");
            Files.write(tmp, f.bytes);
            Files.move(tmp, dst, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        }
    }

    private String cpuConstant() {
        File f = new File(home, "config/robocode.properties");
        Properties p = new Properties();
        try (FileInputStream in = new FileInputStream(f)) {
            p.load(in);
            String v = p.getProperty("robocode.cpu.constant");
            return v == null ? "null" : Long.toString(Long.parseLong(v.trim()));
        } catch (Exception ex) {
            return "null";
        }
    }

    /** Whether a Java security manager is active; the API is gone or inert on newer Java versions. */
    private static boolean securityManagerActive() {
        try {
            return System.class.getMethod("getSecurityManager").invoke(null) != null;
        } catch (Throwable t) {
            return false;
        }
    }
}
