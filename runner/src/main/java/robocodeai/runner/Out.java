package robocodeai.runner;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;

/**
 * Writes protocol lines (one JSON object per line) to the real stdout. Thread-safe.
 * Turn lines are buffered and flushed at least every 50 ms; status lines are flushed at once.
 */
final class Out {
    private final Writer w;
    private boolean dirty;

    Out(OutputStream os) {
        this.w = new BufferedWriter(new OutputStreamWriter(os, StandardCharsets.UTF_8), 1 << 16);
        Thread t = new Thread(this::flushLoop, "runner-flush");
        t.setDaemon(true);
        t.start();
    }

    /** A line that may wait in the buffer for up to 50 ms. */
    synchronized void line(CharSequence s) {
        try {
            w.append(s).append('\n');
            dirty = true;
        } catch (IOException e) {
            gone(e);
        }
    }

    /** A line that must reach the reader now. */
    synchronized void event(CharSequence s) {
        line(s);
        flush();
    }

    synchronized void flush() {
        if (!dirty) {
            return;
        }
        try {
            w.flush();
            dirty = false;
        } catch (IOException e) {
            gone(e);
        }
    }

    private void flushLoop() {
        while (true) {
            try {
                Thread.sleep(50);
            } catch (InterruptedException e) {
                return;
            }
            flush();
        }
    }

    private static void gone(IOException e) {
        // Nobody reads our output any more (the Python side ended), so there is nothing left to do.
        System.err.println("runner: stdout closed (" + e + "), exiting");
        Runtime.getRuntime().halt(3);
    }
}
