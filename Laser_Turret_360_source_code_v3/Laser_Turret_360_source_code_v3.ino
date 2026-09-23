#include <Servo.h>

Servo servoX; // Continuous rotation servo (X-axis - MG995)
Servo servoY; // Continuous rotation servo (Y-axis - MG90S 360-degree variant)

// ===== Pin Assignments =====
#if defined(ARDUINO_ARCH_STM32)
  const int servoXPin = PA8;   // Pan Servo PWM on PA8
  const int servoYPin = PA9;   // Tilt Servo PWM on PA9
  const int laserPin = D13;    // Laser on D13 (onboard LED)
  const int resetButton = D2;
  const int masterSwitch = D4;
  const int joystickX = A0;
  const int joystickY = A1;
#else
  const int servoXPin = 9;
  const int servoYPin = 10;
  const int laserPin = 13;
  const int resetButton = 2;
  const int masterSwitch = 4;
  const int joystickX = A0;
  const int joystickY = A1;
#endif

// ===== Options =====
#define USE_JOYSTICK 0       // Set to 1 if you have a physical joystick connected
#define USE_SAFETY_SWITCH 0  // Set to 1 if you have a physical safety toggle on Pin 4
#define USE_RESET_BUTTON 0   // Set to 1 if you have a physical reset push button on Pin 2

// ===== Neutral Calibration Values =====
// For continuous rotation servos, these represent "stop" (typically around 90).
int neutralPWM_X = 90;
int neutralPWM_Y = 90;

// ===== Calibration Parameters (adjustable at runtime via CONFIG command) =====
float speedGainX = 80.0;   // How aggressively X servo chases the target (higher = faster)
float speedGainY = 80.0;   // How aggressively Y servo chases the target
float deadzone   = 0.03;   // Offset magnitude below which servo stops (prevents jitter)
int   invertX    = 1;      // 1 = normal, -1 = inverted direction
int   invertY    = 1;      // 1 = normal, -1 = inverted direction
int   minPWM     = 0;      // Minimum PWM value (full speed one direction)
int   maxPWM     = 180;    // Maximum PWM value (full speed other direction)

// ===== Settings =====
const int readSamples = 10;
const int deadzoneWidth = 40;

// ===== Serial Control Variables =====
enum ControlMode { MODE_JOYSTICK, MODE_SERIAL };
ControlMode currentMode = USE_JOYSTICK ? MODE_JOYSTICK : MODE_SERIAL;

unsigned long lastSerialTime = 0;
const unsigned long serialTimeout = 2000;

char inputBuffer[64];
int inputBufferIndex = 0;

float serialXOffset = 0.0;
float serialYOffset = 0.0;
bool serialLaserState = false;

void setup() {
  Serial.begin(115200);
  Serial.println("STATUS:ARDUINO_BOOTING");

  servoX.attach(servoXPin);
  servoY.attach(servoYPin);

  pinMode(laserPin, OUTPUT);
#if USE_RESET_BUTTON
  pinMode(resetButton, INPUT_PULLUP);
#endif
#if USE_SAFETY_SWITCH
  pinMode(masterSwitch, INPUT_PULLUP);
#endif

  digitalWrite(laserPin, HIGH);

#if USE_JOYSTICK
  neutralPWM_X = calibrateNeutral(joystickX);
  neutralPWM_Y = calibrateNeutral(joystickY);
#else
  neutralPWM_X = 90;
  neutralPWM_Y = 90;
#endif

  servoX.write(neutralPWM_X);
  servoY.write(neutralPWM_Y);
  
  Serial.println("STATUS:ARDUINO_READY");
  printConfig();
}

void printConfig() {
  Serial.print("CONFIG:gainX=");
  Serial.print(speedGainX, 1);
  Serial.print(",gainY=");
  Serial.print(speedGainY, 1);
  Serial.print(",deadzone=");
  Serial.print(deadzone, 3);
  Serial.print(",invertX=");
  Serial.print(invertX);
  Serial.print(",invertY=");
  Serial.print(invertY);
  Serial.print(",neutralX=");
  Serial.print(neutralPWM_X);
  Serial.print(",neutralY=");
  Serial.print(neutralPWM_Y);
  Serial.print(",minPWM=");
  Serial.print(minPWM);
  Serial.print(",maxPWM=");
  Serial.println(maxPWM);
}

void loop() {
  // 1. Process Serial incoming data (non-blocking)
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (inputBufferIndex > 0) {
        inputBuffer[inputBufferIndex] = '\0';
        parseSerialCommand(inputBuffer);
        inputBufferIndex = 0;
      }
    } else if (inputBufferIndex < sizeof(inputBuffer) - 1) {
      inputBuffer[inputBufferIndex++] = c;
    }
  }

  // 2. Safety switches
#if USE_SAFETY_SWITCH
  if (digitalRead(masterSwitch) == HIGH) {
    servoX.write(neutralPWM_X);
    servoY.write(neutralPWM_Y);
    digitalWrite(laserPin, LOW);
    return;
  }
#endif

#if USE_RESET_BUTTON
  if (digitalRead(resetButton) == LOW) {
    servoX.write(neutralPWM_X);
    servoY.write(neutralPWM_Y);
    digitalWrite(laserPin, HIGH);
    delay(300);
    return;
  }
#endif

  // 3. Fallback check for serial timeout
  if (currentMode == MODE_SERIAL && (millis() - lastSerialTime > serialTimeout)) {
    Serial.println("STATUS:SERIAL_TIMEOUT");
#if USE_JOYSTICK
    currentMode = MODE_JOYSTICK;
#else
    serialXOffset = 0.0;
    serialYOffset = 0.0;
#endif
  }

  // 4. Drive Servos based on Mode
  if (currentMode == MODE_SERIAL) {
    // === Serial Control Mode ===
    digitalWrite(laserPin, serialLaserState ? HIGH : LOW);

    int writeX = neutralPWM_X;
    int writeY = neutralPWM_Y;

    // X-Axis: map offset to speed, applying gain, inversion, and deadzone
    float effX = serialXOffset * invertX;
    if (abs(effX) > deadzone) {
      writeX = neutralPWM_X + (int)(effX * speedGainX);
      writeX = constrain(writeX, minPWM, maxPWM);
    }

    // Y-Axis: map offset to speed, applying gain, inversion, and deadzone
    float effY = serialYOffset * invertY;
    if (abs(effY) > deadzone) {
      writeY = neutralPWM_Y + (int)(effY * speedGainY);
      writeY = constrain(writeY, minPWM, maxPWM);
    }

    servoX.write(writeX);
    servoY.write(writeY);

    // Debug: print when servo values change
    static int lastWriteX = -1;
    static int lastWriteY = -1;
    if (writeX != lastWriteX || writeY != lastWriteY) {
      Serial.print("STATUS:SERVO_WRITE:");
      Serial.print(writeX);
      Serial.print(",");
      Serial.println(writeY);
      lastWriteX = writeX;
      lastWriteY = writeY;
    }
  } 
#if USE_JOYSTICK
  else {
    // === Joystick Control Mode ===
    digitalWrite(laserPin, HIGH);

    int joyX = smoothAnalogRead(joystickX);
    int joyY = smoothAnalogRead(joystickY);

    if (abs(joyX - 512) <= (deadzoneWidth / 2)) {
      servoX.write(neutralPWM_X);
    } else if (joyX < (512 - deadzoneWidth / 2)) {
      int speedX = map(joyX, 0, (512 - deadzoneWidth / 2), neutralPWM_X - 30, neutralPWM_X - 1);
      speedX = constrain(speedX, 60, neutralPWM_X - 1);
      servoX.write(speedX);
    } else if (joyX > (512 + deadzoneWidth / 2)) {
      int speedX = map(joyX, (512 + deadzoneWidth / 2), 1023, neutralPWM_X + 1, 120);
      speedX = constrain(speedX, neutralPWM_X + 1, 120);
      servoX.write(speedX);
    }

    if (abs(joyY - 512) <= (deadzoneWidth / 2)) {
      servoY.write(neutralPWM_Y);
    } else if (joyY < (512 - deadzoneWidth / 2)) {
      int speedY = map(joyY, 0, (512 - deadzoneWidth / 2), neutralPWM_Y - 30, neutralPWM_Y - 1);
      speedY = constrain(speedY, 60, neutralPWM_Y - 1);
      servoY.write(speedY);
    } else if (joyY > (512 + deadzoneWidth / 2)) {
      int speedY = map(joyY, (512 + deadzoneWidth / 2), 1023, neutralPWM_Y + 1, 120);
      speedY = constrain(speedY, neutralPWM_Y + 1, 120);
      servoY.write(speedY);
    }
  }
#else
  else {
    // Standby Mode (No Serial & No Joystick)
    digitalWrite(laserPin, LOW);
    servoX.write(neutralPWM_X);
    servoY.write(neutralPWM_Y);
  }
#endif

  delay(10);
}

// === Functions ===

int smoothAnalogRead(int pin) {
  long total = 0;
  for (int i = 0; i < readSamples; i++) {
    total += analogRead(pin);
    delayMicroseconds(400);
  }
  return total / readSamples;
}

int calibrateNeutral(int pin) {
  int samples = 20;
  long total = 0;
  for (int i = 0; i < samples; i++) {
    total += analogRead(pin);
    delay(5);
  }
  int avgCenter = total / samples;
  int calibratedNeutral = map(avgCenter, 0, 1023, 0, 180);
  if (calibratedNeutral < 85) calibratedNeutral = 85;
  if (calibratedNeutral > 95) calibratedNeutral = 95;
  return calibratedNeutral;
}

// Parse incoming serial command
void parseSerialCommand(char* cmd) {
  Serial.print("CMD_ACK:");
  Serial.println(cmd);
  
  if (strncmp(cmd, "TRACK,", 6) == 0) {
    char* token1 = cmd + 6;
    char* comma = strchr(token1, ',');
    if (comma != NULL) {
      *comma = '\0';
      char* token2 = comma + 1;
      serialXOffset = atof(token1);
      serialYOffset = atof(token2);
      currentMode = MODE_SERIAL;
      lastSerialTime = millis();
    }

  } else if (strncmp(cmd, "LASER,", 6) == 0) {
    serialLaserState = (atoi(cmd + 6) != 0);
    currentMode = MODE_SERIAL;
    lastSerialTime = millis();

  } else if (strcmp(cmd, "CENTER") == 0) {
    serialXOffset = 0.0;
    serialYOffset = 0.0;
    servoX.write(neutralPWM_X);
    servoY.write(neutralPWM_Y);
    currentMode = MODE_SERIAL;
    lastSerialTime = millis();

  } else if (strcmp(cmd, "STOP") == 0) {
    serialXOffset = 0.0;
    serialYOffset = 0.0;
    servoX.write(neutralPWM_X);
    servoY.write(neutralPWM_Y);
    currentMode = MODE_SERIAL;
    lastSerialTime = millis();

  } else if (strncmp(cmd, "CONFIG,", 7) == 0) {
    // CONFIG,<gainX>,<gainY>,<deadzone>,<invertX>,<invertY>,<neutralX>,<neutralY>
    // Example: CONFIG,80.0,80.0,0.03,1,-1,90,90
    char* p = cmd + 7;
    char* tok;
    
    tok = strtok(p, ",");
    if (tok) speedGainX = atof(tok);
    tok = strtok(NULL, ",");
    if (tok) speedGainY = atof(tok);
    tok = strtok(NULL, ",");
    if (tok) deadzone = atof(tok);
    tok = strtok(NULL, ",");
    if (tok) invertX = atoi(tok);
    tok = strtok(NULL, ",");
    if (tok) invertY = atoi(tok);
    tok = strtok(NULL, ",");
    if (tok) neutralPWM_X = atoi(tok);
    tok = strtok(NULL, ",");
    if (tok) neutralPWM_Y = atoi(tok);
    
    printConfig();
    lastSerialTime = millis();

  } else if (strcmp(cmd, "GETCONFIG") == 0) {
    printConfig();
    lastSerialTime = millis();
  }
}
