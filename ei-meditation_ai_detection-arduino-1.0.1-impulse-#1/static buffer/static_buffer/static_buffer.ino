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

// Remove the 'const' keyword so we can write new data to this array
// Pre-allocate the array size to exactly match EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE
float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];

// Variable to track how many numbers have been entered
int feature_ix = 0;

/**
 * @brief      Copy raw feature data in out_ptr
 * Function called by inference library
 *
 * @param[in]  offset   The offset
 * @param[in]  length   The length
 * @param      out_ptr  The out pointer
 *
 * @return     0
 */
int raw_feature_get_data(size_t offset, size_t length, float *out_ptr) {
    memcpy(out_ptr, features + offset, length * sizeof(float));
    return 0;
}

void print_inference_result(ei_impulse_result_t result);

/**
 * @brief      Arduino setup function
 */
void setup()
{
    // Put your setup code here, to run once:
    Serial.begin(115200);
    // Comment out the below line to cancel the wait for USB connection (needed for native USB)
    while (!Serial);
    
    Serial.println("=========================================");
    Serial.println("Edge Impulse Inferencing Demo (Serial Input)");
    Serial.print("Please enter ");
    Serial.print(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
    Serial.println(" floating-point numbers, separated by commas or spaces.");
    Serial.println("=========================================");
}

/**
 * @brief      Arduino main function
 */
void loop()
{
    // 1. Listen for data from the Serial Monitor
    while (Serial.available() > 0) {
        // The parseFloat function automatically separates numbers by commas or spaces
        float incoming_value = Serial.parseFloat();
        
        // Peek at the next character to discard trailing commas, spaces, or newlines
        char peek_char = Serial.peek();
        if (peek_char == ',' || peek_char == ' ' || peek_char == '\n' || peek_char == '\r') {
            Serial.read(); 
        }

        // Load the number into the features array
        if (feature_ix < EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            features[feature_ix] = incoming_value;
            feature_ix++;
        }

        // 2. When the required number of features is received -> Run AI inference
        if (feature_ix == EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            Serial.println("\n[Data fully received. Analyzing...]");

            ei_impulse_result_t result = { 0 };

            signal_t features_signal;
            features_signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
            features_signal.get_data = &raw_feature_get_data;

            // Invoke the impulse
            EI_IMPULSE_ERROR res = run_classifier(&features_signal, &result, false /* debug */);
            if (res != EI_IMPULSE_OK) {
                ei_printf("ERR: Failed to run classifier (%d)\n", res);
                feature_ix = 0; // Reset on error
                return;
            }

            // Print the inference results
            print_inference_result(result);

            // 3. Reset the counter to be ready for a new array input
            feature_ix = 0;
            Serial.println("\n[Ready. Please enter a new array...]");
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
        ei_printf("  %s: ", ei_classifier_inferencing_categories[i]);
        ei_printf("%.5f\r\n", result.classification[i].value);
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