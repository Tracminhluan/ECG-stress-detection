/* Edge Impulse ingestion SDK
 * Copyright (c) 2022 EdgeImpulse Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */

/* Includes ---------------------------------------------------------------- */
#include <meditation_AI_detection_inferencing.h>

using namespace std;

// ========================================
// AD8232 ECG -> AI Real-time Inference
// Arduino UNO R4 WiFi
// ========================================

// Hardware pin configurations
#define ECG_PIN   A0
#define LO_PLUS   10
#define LO_MINUS  11

// Array to store data for AI inference
float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];
int feature_ix = 0; 

unsigned long lastInterval = 0;

void print_inference_result(ei_impulse_result_t result);

/**
 * @brief      Arduino setup function
 */
void setup()
{
    Serial.begin(115200);
    while (!Serial);

    pinMode(LO_PLUS, INPUT);
    pinMode(LO_MINUS, INPUT);

    Serial.println("=========================================");
    Serial.println("ECG WAVE MEDITATION DETECTION SYSTEM");
    Serial.print("- Window size: ");
    Serial.println(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
    Serial.print("- Sampling rate: ");
    Serial.print(EI_CLASSIFIER_INTERVAL_MS);
    Serial.println(" ms");
    Serial.println("=========================================");
    Serial.println("Waiting for heart data...");
    
    delay(1000);
    lastInterval = millis(); // Initialize the time marker
}

/**
 * @brief      Arduino main function
 */
void loop()
{
    // Ensure precise sampling frequency
    if (millis() - lastInterval >= EI_CLASSIFIER_INTERVAL_MS) {
        lastInterval += EI_CLASSIFIER_INTERVAL_MS; // Prevent time drift

        // 1. Check for lead-off (disconnected electrodes)
        if ((digitalRead(LO_PLUS) == 1) || (digitalRead(LO_MINUS) == 1)) {
            Serial.println("WARNING: Leads off!");
            feature_ix = 0; 
            delay(100); 
            return;
        }

        // 2. Read the analog value
        float ecgValue = analogRead(ECG_PIN);

        // Uncomment this if the model was trained with data divided by 10:
        // ecgValue = ecgValue / 10.0;

        // Uncomment the line below and open "Serial Plotter" to check for noise
        // Serial.println(ecgValue); 

        // 3. Load data into the array
        features[feature_ix++] = ecgValue;

        // 4. Run AI when the array is full
        if (feature_ix >= EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            
            signal_t signal;
            int err = numpy::signal_from_buffer(features, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
            if (err != 0) {
                Serial.print("Error creating signal: ");
                Serial.println(err);
                feature_ix = 0;
                return;
            }

            ei_impulse_result_t result = { 0 };
            EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

            if (res != EI_IMPULSE_OK) {
                Serial.print("Error running model (");
                Serial.print(res);
                Serial.println(")");
                feature_ix = 0;
                return;
            }

            // Print the inference results
            Serial.println("\n--------- RESULTS ---------");
            print_inference_result(result);
            Serial.println("---------------------------");

            // 5. Reset the array index
            feature_ix = 0;
        }
    }
}

void print_inference_result(ei_impulse_result_t result) {

    // Print how long it took to perform inference
    ei_printf("Timing: DSP %d ms, inference %d ms, anomaly %d ms\r\n",
            result.timing.dsp,
            result.timing.classification,
            result.timing.anomaly);

    // Print the prediction results (object detection)
#if EI_CLASSIFIER_OBJECT_DETECTION == 1
    ei_printf("Object detection bounding boxes:\r\n");
    for (uint32_t i = 0; i < result.bounding_boxes_count; i++) {
        ei_impulse_result_bounding_box_t bb = result.bounding_boxes[i];
        if (bb.value == 0) {
            continue;
        }
        ei_printf("  %s (%f) [ x: %u, y: %u, width: %u, height: %u ]\r\n",
                bb.label,
                bb.value,
                bb.x,
                bb.y,
                bb.width,
                bb.height);
    }

    // Print the prediction results (classification)
#else
    ei_printf("Predictions:\r\n");
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        ei_printf("  > %s: ", ei_classifier_inferencing_categories[i]);
        ei_printf("%.2f %%\r\n", result.classification[i].value * 100);
    }
#endif

    // Print anomaly result (if it exists)
#if EI_CLASSIFIER_HAS_ANOMALY
    ei_printf("Anomaly prediction: %.3f\r\n", result.anomaly);
#endif

    // Print visual anomaly result (if it exists)
#if EI_CLASSIFIER_HAS_VISUAL_ANOMALY
    ei_printf("Visual anomalies:\r\n");
    for (uint32_t i = 0; i < result.visual_ad_count; i++) {
        ei_impulse_result_bounding_box_t bb = result.visual_ad_grid_cells[i];
        if (bb.value == 0) {
            continue;
        }
        ei_printf("  %s (%f) [ x: %u, y: %u, width: %u, height: %u ]\r\n",
                bb.label,
                bb.value,
                bb.x,
                bb.y,
                bb.width,
                bb.height);
    }
#endif

}