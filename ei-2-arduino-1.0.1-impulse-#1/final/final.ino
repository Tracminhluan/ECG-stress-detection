// =========================================================================
// 1. CỜ ÉP CẤP PHÁT TĨNH CHỐNG TRÀN RAM (PHẢI NẰM TRÊN CÙNG)
// =========================================================================
#define EI_CLASSIFIER_ALLOCATION_STATIC 1

/* Includes ---------------------------------------------------------------- */
#include <a2_inferencing.h>
#include <WiFiS3.h> // THÊM THƯ VIỆN NÀY ĐỂ GỌI CHỨC NĂNG TẮT WIFI

using namespace std;

// ========================================
// AD8232 ECG -> AI Real-time Inference
// ========================================

// Hardware pin configurations
#define ECG_PIN   A0
#define LO_PLUS   10
#define LO_MINUS  11

// Array to store data for AI inference
float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];
int feature_ix = 0; 

unsigned long lastInterval = 0;

/**
 * @brief      Copy raw feature data in out_ptr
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
    // ==========================================================
    // 2. ÉP TẮT MODULE WIFI NGAY LẬP TỨC ĐỂ ĐÒI LẠI RAM CHO AI
    // ==========================================================
    WiFi.disconnect();
    WiFi.end();

    Serial.begin(115200);
    // Comment out the below line to cancel the wait for USB connection
    while (!Serial);

    // Configure Lead-Off detection pins
    pinMode(LO_PLUS, INPUT);
    pinMode(LO_MINUS, INPUT);

    // DÙNG HÀM F() ĐỂ LƯU CHUỖI VÀO FLASH, TIẾT KIỆM RAM
    Serial.println(F("========================================="));
    Serial.println(F("Edge Impulse Real-Time ECG Inference"));
    Serial.println(F("[WIFI DISABLED TO SAVE RAM]"));
    Serial.print(F("- Window size: "));
    Serial.println(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
    Serial.print(F("- Sampling rate: "));
    Serial.print(EI_CLASSIFIER_INTERVAL_MS);
    Serial.println(F(" ms"));
    Serial.println(F("========================================="));
    Serial.println(F("Waiting for heart data..."));
    
    delay(1000);
    lastInterval = millis(); // Initialize the time marker
}

/**
 * @brief      Arduino main function
 */
void loop()
{
    // Ensure precise sampling frequency dictated by your Edge Impulse model
    if (millis() - lastInterval >= EI_CLASSIFIER_INTERVAL_MS) {
        lastInterval += EI_CLASSIFIER_INTERVAL_MS; // Prevent time drift

        // 1. Check for lead-off (disconnected electrodes)
        if ((digitalRead(LO_PLUS) == 1) || (digitalRead(LO_MINUS) == 1)) {
            Serial.println(F("WARNING: Leads off! Please check electrodes."));
            feature_ix = 0; // Reset the buffer since data is corrupted
            delay(100); 
            return;
        }

        // 2. Read the analog value from the AD8232 sensor
        float ecgValue = analogRead(ECG_PIN);

        // NOTE: If you scaled your data during the training phase (e.g., divided by 10), 
        // you MUST uncomment the line below to apply the exact same scaling here.
        // ecgValue = ecgValue / 10.0;

        // Uncomment the line below and open "Serial Plotter" to visualize the raw ECG wave
        // Serial.println(ecgValue); 

        // 3. Load the data into the sliding window array
        features[feature_ix++] = ecgValue;

        // 4. Run AI when the array is full (e.g., 109 samples reached)
        if (feature_ix >= EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            
            ei_impulse_result_t result = { 0 };

            signal_t features_signal;
            features_signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
            features_signal.get_data = &raw_feature_get_data;

            // Invoke the impulse (false = tắt cờ debug để đỡ tốn thêm RAM)
            EI_IMPULSE_ERROR res = run_classifier(&features_signal, &result, false);
            
            if (res != EI_IMPULSE_OK) {
                ei_printf("ERR: Failed to run classifier (%d)\n", res);
                feature_ix = 0;
                return;
            }

            // Print the inference results
            Serial.println(F("\n--------- RESULTS ---------"));
            print_inference_result(result);
            Serial.println(F("---------------------------"));

            // 5. Reset the array index to start collecting the next heartbeat window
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

#if EI_CLASSIFIER_OBJECT_DETECTION == 1
    ei_printf("Object detection bounding boxes:\r\n");
    for (uint32_t i = 0; i < result.bounding_boxes_count; i++) {
        ei_impulse_result_bounding_box_t bb = result.bounding_boxes[i];
        if (bb.value == 0) continue;
        ei_printf("  %s (%f) [ x: %u, y: %u, width: %u, height: %u ]\r\n",
                bb.label, bb.value, bb.x, bb.y, bb.width, bb.height);
    }
#else
    ei_printf("Predictions:\r\n");
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        ei_printf("  > %s: ", ei_classifier_inferencing_categories[i]);
        // Multiply by 100 to show as a cleaner percentage
        ei_printf("%.2f %%\r\n", result.classification[i].value * 100);
    }
#endif

#if EI_CLASSIFIER_HAS_ANOMALY
    ei_printf("Anomaly prediction: %.3f\r\n", result.anomaly);
#endif
}