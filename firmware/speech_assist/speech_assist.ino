// Speech Assist AI - feedback firmware (Arduino Uno/Nano/ESP32)
// Serial commands (1 byte): G=green  Y=yellow  R=red+buzzer  O=off
// Wiring: GREEN->D5, YELLOW->D6, RED->D7 (each via 220 ohm to LED to GND), BUZZER->D8 to GND
const int GREEN = 5, YELLOW = 6, RED = 7, BUZZER = 8;

unsigned long buzzUntil = 0;

void setAll(bool g, bool y, bool r) {
  digitalWrite(GREEN, g); digitalWrite(YELLOW, y); digitalWrite(RED, r);
}

void setup() {
  pinMode(GREEN, OUTPUT); pinMode(YELLOW, OUTPUT);
  pinMode(RED, OUTPUT);   pinMode(BUZZER, OUTPUT);
  Serial.begin(9600);
  setAll(false, false, false);
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    switch (c) {
      case 'G': setAll(true, false, false); break;
      case 'Y': setAll(false, true, false); tone(BUZZER, 1000, 120); break;
      case 'R': setAll(false, false, true); buzzUntil = millis() + 3000; break;
      case 'O': setAll(false, false, false); noTone(BUZZER); buzzUntil = 0; break;
    }
  }
  // emergency: pulsing alarm for 3 s
  if (buzzUntil && millis() < buzzUntil) {
    if ((millis() / 250) % 2) tone(BUZZER, 2500); else noTone(BUZZER);
  } else if (buzzUntil) {
    noTone(BUZZER);
    buzzUntil = 0;
  }
}
