plugins {
    java
}

repositories {
    mavenCentral()
}

dependencies {
    compileOnly("net.sf.robocode:robocode.api:1.13.0")

    testImplementation("net.sf.robocode:robocode.api:1.13.0")
    testImplementation(platform("org.junit:junit-bom:6.1.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    // Java 11 bytecode, like ObiWanCleanobi: loads on every JDK the course uses (11 and newer).
    options.release = 11
}

// The tests are not part of the robot; JUnit 6 needs Java 17.
tasks.named<JavaCompile>("compileTestJava") {
    options.release = 17
}

tasks.test {
    useJUnitPlatform()
    // the feature spec shared with Python
    systemProperty("rcai.featureSpec", rootProject.file("config/features/aibot-v1.json").absolutePath)
}
