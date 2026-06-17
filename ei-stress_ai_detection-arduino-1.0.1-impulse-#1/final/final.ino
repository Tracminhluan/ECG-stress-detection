#include <stress_AI_detection_inferencing.h>

// ========================================
// AD8232 ECG -> AI Real-time Inference
// Arduino UNO R4 WiFi
// ========================================

// Cấu hình chân cắm
#define ECG_PIN   A0
#define LO_PLUS   10
#define LO_MINUS  11

// Mảng lưu trữ dữ liệu để đưa vào AI
float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];
int feature_ix = 0; 

unsigned long lastInterval = 0;

void setup() {
    Serial.begin(115200);
    while (!Serial);

    pinMode(LO_PLUS, INPUT);
    pinMode(LO_MINUS, INPUT);

    Serial.println("=========================================");
    Serial.println("HỆ THỐNG NHẬN DIỆN STRESS QUA SÓNG ECG");
    Serial.print("- Window size: ");
    Serial.println(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
    Serial.print("- Tốc độ lấy mẫu: ");
    Serial.print(EI_CLASSIFIER_INTERVAL_MS);
    Serial.println(" ms");
    Serial.println("=========================================");
    Serial.println("Đang chờ dữ liệu tim...");
    
    delay(1000);
    lastInterval = millis(); // Khởi tạo mốc thời gian ban đầu
}

void loop() {
    // ĐẢM BẢO TẦN SỐ LẤY MẪU CHUẨN XÁC TUYỆT ĐỐI
    if (millis() - lastInterval >= EI_CLASSIFIER_INTERVAL_MS) {
        lastInterval += EI_CLASSIFIER_INTERVAL_MS; // Đã sửa lỗi trôi thời gian

        // 1. Kiểm tra tuột điện cực
        if ((digitalRead(LO_PLUS) == 1) || (digitalRead(LO_MINUS) == 1)) {
            Serial.println("CẢNH BÁO: Tuột điện cực!");
            feature_ix = 0; 
            delay(100); 
            return;
        }

        // 2. Đọc giá trị
        float ecgValue = analogRead(ECG_PIN);

        // NẾU TRAIN MÔ HÌNH BẰNG DỮ LIỆU ĐÃ CHIA 10, PHẢI MỞ DÒNG NÀY:
        // ecgValue = ecgValue / 10.0;

        // Bật dòng dưới đây và mở "Serial Plotter" để xem sóng có bị nhiễu không
        // Serial.println(ecgValue); 

        // 3. Nạp dữ liệu
        features[feature_ix++] = ecgValue;

        // 4. Chạy AI khi mảng đầy
        if (feature_ix >= EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            
            // Tạm thời bỏ qua các nhịp tim rác trong lúc chạy AI
            signal_t signal;
            int err = numpy::signal_from_buffer(features, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
            if (err != 0) {
                Serial.print("Lỗi tạo signal: ");
                Serial.println(err);
                feature_ix = 0;
                return;
            }

            ei_impulse_result_t result = { 0 };
            EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

            if (res != EI_IMPULSE_OK) {
                Serial.print("Lỗi chạy mô hình (");
                Serial.print(res);
                Serial.println(")");
                feature_ix = 0;
                return;
            }

            // In kết quả
            Serial.println("--------- KẾT QUẢ ---------");
            for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
                Serial.print(" > ");
                Serial.print(result.classification[i].label);
                Serial.print(": ");
                Serial.print(result.classification[i].value * 100, 2); 
                Serial.println(" %");
            }
            Serial.println("---------------------------");

            // 5. Reset mảng
            feature_ix = 0;
        }
    }
}