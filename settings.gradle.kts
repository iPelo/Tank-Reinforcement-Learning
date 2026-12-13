// Java parts of RobocodeAI. Python lives in robocode_ai/ next to them.
rootProject.name = "RobocodeAI"

include("runner") // battle runner on the Robocode Control API; runs on the training JDK (27)
include("robot")  // the robots we train; Java 11 bytecode like the course robots
