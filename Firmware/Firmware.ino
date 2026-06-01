// ========================================
// AD8232 ECG -> Edge Impulse Forwarder
// Arduino UNO R4 WiFi
// ========================================

// ECG Pins
#define ECG_PIN   A0
#define LO_PLUS   10
#define LO_MINUS  11

// Sampling settings
const int SAMPLE_RATE_HZ = 100;
const int INTERVAL_MS = 1000 / SAMPLE_RATE_HZ;

unsigned long lastInterval = 0;

void setup() {

    // Start serial communication
    Serial.begin(115200);

    // Lead-off detection pins
    pinMode(LO_PLUS, INPUT);
    pinMode(LO_MINUS, INPUT);

    delay(1000);
}

void loop() {

    // Maintain fixed sampling rate
    if (millis() - lastInterval >= INTERVAL_MS) {

        lastInterval = millis();

        // Check if electrodes are connected
        if ((digitalRead(LO_PLUS) != 1) &&
            (digitalRead(LO_MINUS) != 1)) {

            // Read ECG value
            int ecgValue = analogRead(ECG_PIN);

            // IMPORTANT:
            // Edge Impulse requires ONLY raw values
            Serial.println(ecgValue);
        }
        delay(10);
    }
}