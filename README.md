# G053 · ADAS-DataEngine

Bản trình diễn nghiên cứu của nhóm Novation Assist, chuyển từ dashboard trên nhánh `p1/round2-test-normal-demo` tại `c680154`. Giữ kho GitHub và trọng số riêng tư. Đường dẫn cho người xem là [g053-adas-dataengine.streamlit.app](https://g053-adas-dataengine.streamlit.app/).

Chạy bằng Python 3.12 trong thư mục này.

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Streamlit Community Cloud dùng nhánh `main` và điểm vào `streamlit_app.py`. Trọng số ONNX chạy trên máy chủ CPU. Chỉ hai mô hình gần nhất được giữ trong bộ nhớ.

## Giao diện và số liệu

- Năm tab giữ trình tự trong bản nghiên cứu, gồm tổng quan, phân tích lỗi, kết quả, phòng Lab ảnh và video.
- Thí nghiệm trên 9.972 ảnh kiểm thử dùng số liệu gốc của nhóm. Tập Test_hard có 7.108 ảnh và Test_normal có 2.864 ảnh. R3 có mAP@50 cao nhất ở mức 73,66%. R2 có điểm cao nhất trong số các mô hình đạt cả ba điều kiện phát hành.
- Phòng Lab có 335 ảnh duy nhất, gồm các lựa chọn xuất hiện trong danh sách gốc theo lát cắt và ca cứu lỗi cùng 8 ảnh minh họa. Nhóm đã rà soát thủ công 100 ảnh có điểm khó cao nhất ở vòng 1. Trong mẫu này, 43 ảnh có vấn đề về nhãn và 57 ảnh có lỗi thật của mô hình. Tỉ lệ nhiễu nhãn trên Top-25, Top-50 và Top-100 lần lượt là 44%, 46% và 43%.
- 9 mô hình M0, E0–E5, R2 và R3 được xuất từ các checkpoint thực nghiệm sang ONNX opset 17. Các tensor tích chập lớn lưu ở FP16, được chuyển về FP32 khi chạy. Ảnh và khung hình dùng cạnh dài 960 px, giữ tỉ lệ, lọc NMS theo lớp ở IoU 0,50. Kết quả có thể chênh lệch nhỏ so với PyTorch.
- Ảnh tải lên tối đa 10 MB, 16 megapixel. Tệp CVAT 1.1 XML chứa nhãn thật nếu có và dự đoán của mô hình B.
- Clip mẫu dùng 30 ảnh đầu trong danh sách ca cứu lỗi, tốc độ 2 ảnh/giây. Tùy chọn mặc định dùng dự đoán đã tính trước bằng 9 mô hình ONNX của bản này. Bỏ chọn để chạy lại trực tiếp. Video người dùng luôn chạy trực tiếp, tối đa 20 MB và 180 khung hình đầu, xử lý tuần tự. Tải được MP4 H.264 không âm thanh và bảng CSV. Các tệp tạm được dọn khi xử lý xong.
- Bảng benchmark là kết quả nhóm đo trong môi trường thí nghiệm. Thời gian xử lý trực tiếp tùy tải CPU của máy chủ.

Nguồn hình và nhãn nghiên cứu từ [BDD100K](https://www.bdd100k.com/). Mô hình dựa trên [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Chỉ sử dụng để nghiên cứu và kiểm thử, không dùng để điều khiển phương tiện.
