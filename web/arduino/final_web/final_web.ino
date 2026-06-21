/*
 * ECG Stress Detection – Web-compatible output
 * Arduino UNO R4 WiFi + AD8232 + Edge Impulse model
 *
 * Serial protocol (115200 baud):
 *   ECG:<float>     – one raw ADC sample per inference interval
 *   RESULT:<label>:<pct>,...  – classification after each window
 *   LEAD_OFF        – electrode disconnected
 */

#include <stress_AI_detection_inferencing.h>

#define ECG_PIN   A0
#define LO_PLUS   10
#define LO_MINUS  11

float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];
int feature_ix = 0;
unsigned long lastInterval = 0;

void setup() {
    Serial.begin(115200);
    while (!Serial);
    pinMode(LO_PLUS, INPUT);
    pinMode(LO_MINUS, INPUT);
    lastInterval = millis();
}

void loop() {
    if (millis() - lastInterval < EI_CLASSIFIER_INTERVAL_MS) return;
    lastInterval += EI_CLASSIFIER_INTERVAL_MS;

    // Lead-off detection
    if (digitalRead(LO_PLUS) == 1 || digitalRead(LO_MINUS) == 1) {
        Serial.println("LEAD_OFF");
        feature_ix = 0;
        return;
    }

    float ecgValue = analogRead(ECG_PIN);

    // Stream raw ECG for the live chart
    Serial.print("ECG:");
    Serial.println(ecgValue);

    features[feature_ix++] = ecgValue;

    if (feature_ix >= EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
        signal_t signal;
        int err = numpy::signal_from_buffer(features, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
        if (err != 0) { feature_ix = 0; return; }

        ei_impulse_result_t result = { 0 };
        EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);
        if (res != EI_IMPULSE_OK) { feature_ix = 0; return; }

        // Structured result line: RESULT:relax:85.50,stress:14.50
        Serial.print("RESULT:");
        for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
            if (i > 0) Serial.print(",");
            Serial.print(result.classification[i].label);
            Serial.print(":");
            Serial.print(result.classification[i].value * 100, 2);
        }
        Serial.println();

        feature_ix = 0;
    }
}
