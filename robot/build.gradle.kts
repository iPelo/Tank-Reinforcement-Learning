plugins {
    java
}

repositories {
    mavenCentral()
}

dependencies {
    compileOnly("net.sf.robocode:robocode.api:1.13.0")
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    // Java 11 bytecode, like ObiWanCleanobi: loads on every JDK the course uses (11 and newer).
    options.release = 11
}
