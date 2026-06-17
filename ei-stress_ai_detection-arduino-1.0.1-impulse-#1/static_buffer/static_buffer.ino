/* Edge Impulse ingestion SDK
 * Copyright (c) 2022 EdgeImpulse Inc.
 * ... (Giữ nguyên phần license của Edge Impulse) ...
 */

#include <stress_AI_detection_inferencing.h>

// Bỏ từ khóa 'const' đi để chúng ta có thể ghi dữ liệu mới vào mảng này
// Cấp phát sẵn kích thước mảng đúng bằng EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE
float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];

// Biến đếm xem đã nhập được bao nhiêu số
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
    // put your setup code here, to run once:
    Serial.begin(115200);
    // comment out the below line to cancel the wait for USB connection (needed for native USB)
    while (!Serial);
    
    Serial.println("=========================================");
    Serial.println("Edge Impulse Inferencing Demo (Serial Input)");
    Serial.print("Vui lòng nhập ");
    Serial.print(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
    Serial.println(" số thực, cách nhau bằng dấu phẩy hoặc khoảng trắng.");
    Serial.println("=========================================");
}

/**
 * @brief      Arduino main function
 */
void loop()
{
    // 1. Lắng nghe dữ liệu từ Serial Monitor
    while (Serial.available() > 0) {
        // Hàm parseFloat sẽ tự động tách các số khi có dấu phẩy hoặc khoảng trắng
        float incoming_value = Serial.parseFloat();
        
        // Cú pháp kiểm tra ký tự tiếp theo (để vứt bỏ dấu phẩy/xuống dòng thừa)
        char peek_char = Serial.peek();
        if (peek_char == ',' || peek_char == ' ' || peek_char == '\n' || peek_char == '\r') {
            Serial.read(); 
        }

        // Nạp số vào mảng
        if (feature_ix < EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            features[feature_ix] = incoming_value;
            feature_ix++;
            
            // Tùy chọn: In ra quá trình nhận (bạn có thể comment dòng này nếu thấy vướng)
            // Serial.print("Đã nhận: "); Serial.print(feature_ix); Serial.println(f"/{EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE}");
        }

        // 2. Khi đã nhận ĐỦ 109 số -> Tiến hành chạy AI
        if (feature_ix == EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            Serial.println("\n[Đã nhận đủ dữ liệu. Đang phân tích...]");

            ei_impulse_result_t result = { 0 };

            signal_t features_signal;
            features_signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
            features_signal.get_data = &raw_feature_get_data;

            // invoke the impulse
            EI_IMPULSE_ERROR res = run_classifier(&features_signal, &result, false /* debug */);
            if (res != EI_IMPULSE_OK) {
                ei_printf("ERR: Failed to run classifier (%d)\n", res);
                feature_ix = 0; // Reset lại nếu lỗi
                return;
            }

            // In kết quả
            print_inference_result(result);

            // 3. Reset bộ đếm để sẵn sàng nhận mảng mới
            feature_ix = 0;
            Serial.println("\n[Sẵn sàng. Vui lòng nhập mảng mới...]");
        }
    }
}

void print_inference_result(ei_impulse_result_t result) {
    // Print how long it took to perform inference
    ei_printf("Timing: DSP %d ms, inference %d ms, anomaly %d ms\r\n",
            result.timing.dsp,
            result.timing.classification,
            result.timing.anomaly);

    ei_printf("Predictions:\r\n");
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        ei_printf("  %s: ", ei_classifier_inferencing_categories[i]);
        ei_printf("%.5f\r\n", result.classification[i].value);
    }

#if EI_CLASSIFIER_HAS_ANOMALY
    ei_printf("Anomaly prediction: %.3f\r\n", result.anomaly);
#endif
}