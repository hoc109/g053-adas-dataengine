# G053 · ADAS-DataEngine
Bản triển khai cho Demo Day của Novation Assist. Mã nguồn nghiên cứu dựa trên nhánh `p1/round2-test-normal-demo`, mốc `c680154`. Repo này dùng riêng cho chạy thử. Giữ kho và các trọng số ở chế độ riêng tư.

Chạy bằng Python 3.12 với `pip install -r requirements.txt`, sau đó `streamlit run streamlit_app.py`.
Trên Streamlit Community Cloud dùng nhánh main và điểm vào streamlit_app.py. Ứng dụng dùng CPU, không cần GPU hoặc dịch vụ suy luận tính phí.

Mô hình M0 và R3 được xuất sang ONNX, opset 17. Các tensor tích chập lớn lưu bằng FP16 và chuyển về FP32 khi chạy. Suy luận ảnh dùng cạnh dài 960 px, lọc NMS theo lớp ở IoU 0,5. Tám ảnh ví dụ có sẵn dự đoán từ hai mô hình này. Nút chạy lại sẽ tính lại dự đoán. Video mới được lấy mẫu tối đa tám khung với cạnh dài 640 px. Xuất CVAT chứa các dự đoán tự động để rà soát. Các chỉ số đánh giá gốc trên 9.972 ảnh lấy từ dữ liệu thực nghiệm của nhóm.

Nguồn hình và nhãn nghiên cứu từ [BDD100K](https://www.bdd100k.com/). Mô hình dựa trên [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Đây là công cụ nghiên cứu, không dùng để điều khiển phương tiện.
