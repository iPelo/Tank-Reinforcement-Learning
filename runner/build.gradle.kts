plugins {
    java
}

repositories {
    mavenCentral()
}

val robocodeVersion = "1.13.0"

dependencies {
    // Provided at run time by the Robocode install (libs/*), so it is not packed into runner.jar.
    compileOnly("net.sf.robocode:robocode.api:$robocodeVersion")

    testImplementation("net.sf.robocode:robocode.api:$robocodeVersion")
    testImplementation(platform("org.junit:junit-bom:6.1.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    options.release = 17
}

tasks.jar {
    archiveFileName = "runner.jar"
    manifest {
        attributes("Main-Class" to "robocodeai.runner.Main")
    }
}

tasks.test {
    useJUnitPlatform()
}
