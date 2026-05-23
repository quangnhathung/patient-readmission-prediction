# Dự án Dự đoán Tái Nhập Viện (Patient Readmission Prediction)

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Mô tả ngắn: Pipeline Python hướng sản xuất để huấn luyện một ensemble đã được calibration (XGBoost + LightGBM) nhằm dự đoán khả năng tái nhập viện trong vòng 30 ngày cho bệnh nhân đái tháo đường. Kho chứa bao gồm feature engineering theo domain, tối ưu siêu tham số bằng Optuna, hiệu chỉnh xác suất bằng isotonic regression, blending ensemble, các biểu đồ đánh giá và các artefact xuất ra (mô hình, schema, metadata).

## Tổng quan

- Mục tiêu: Huấn luyện và xuất một bộ phân loại nhị phân ước lượng xác suất bệnh nhân đái tháo đường sẽ tái nhập viện trong 30 ngày. Pipeline ưu tiên xác suất đã được calibration và chọn ngưỡng dựa trên validation tối ưu theo F-beta (beta=2).
- Bài toán: Học có giám sát — phân lớp nhị phân (cột mục tiêu `readmitted`: `1` = tái nhập sớm, `0` = không).
- Giá trị kinh doanh / nghiên cứu: Cung cấp điểm rủi ro đã hiệu chỉnh dùng cho phân tầng rủi ro, quy tắc quyết định theo ngưỡng, và phân tích offline.
- Kiến trúc tổng quát (đã triển khai): Pipeline chạy trên một máy đơn — CSV -> feature engineering -> tối ưu tham số với Optuna -> huấn luyện mô hình cơ sở -> hiệu chỉnh isotonic -> blending theo validation -> chọn ngưỡng -> xuất artefact (joblib, JSON, PNG).

## Tính năng chính (mô tả thực tế)

- Huấn luyện
  - Tìm kiếm siêu tham số bằng Optuna cho XGBoost và LightGBM (triển khai trong `src/train_xgboost.py`).
  - Sử dụng StratifiedKFold CV và MedianPruner trong Optuna.
  - Early stopping và refit cuối cùng cho XGBoost để xuất JSON thuần (`models/base_xgb_fallback.json`).
  - Hiệu chỉnh xác suất bằng isotonic regression (`CalibratedClassifierCV`).
- Inference
  - Artefact xuất ra: mô hình đã calibration lưu bằng joblib (`models/*.joblib`) và JSON fallback của XGBoost.
  - Ví dụ artefact schema và model nằm trong `api_assets/` (tệp tĩnh, không phải server).
- Đánh giá
  - Metric được tính/hiển thị trong mã: ROC-AUC, precision/recall, average precision, Brier score, F1 và F-beta (beta=2.0), confusion matrix, classification report.
  - Chọn ngưỡng: tối đa hóa F-beta trên validation; đồng thời tính Youden's J threshold.
- Trực quan hóa
  - Hình tổng hợp đánh giá lưu tại `visualizations/model_evaluation_report.png` (so sánh ROC, ma trận nhầm lẫn, calibration curve).
- Theo dõi thí nghiệm & tối ưu
  - Optuna được sử dụng ở chế độ in-memory (không có backend lưu trữ ngoại vi cấu hình sẵn).
- Feature engineering
  - Tập trung trong `core/feature.py`: gom nhóm ICD-9, mã hóa tuổi, mã hóa loại nhập/loại xuất, các biến dẫn xuất từ thuốc, chỉ số rủi ro tổng hợp và các tương tác.

## Kiến trúc dự án (chi tiết hiện có)

- Luồng dữ liệu (theo mã nguồn hiện có):
  1. Đọc CSV từ `data/raw/diabetic_data.csv` bằng pandas và làm sạch sơ bộ (thay '?' thành NaN).
  2. Áp dụng feature engineering theo domain trong `core/feature.py`.
  3. Chia tập Train / Valid / Test trong `src/train_xgboost.py` (mặc định: Train 65% / Valid 15% / Test 20%).
  4. Tối ưu siêu tham số bằng Optuna trên tập train+valid cho XGBoost và LightGBM.
  5. Huấn luyện các classifier đã calibration bằng `CalibratedClassifierCV` (isotonic) trên train+valid.
  6. Tìm trọng số blend tốt nhất trên xác suất validation bằng tìm kiếm lưới đơn giản.
  7. Chọn ngưỡng tối ưu (F2) và đánh giá trên test; lưu biểu đồ và artefact.

- Điểm vào (Entrypoints)
  - Programmatic: `src/train_xgboost.run_training_pipeline(cfg: dict)` — hàm pipeline chính.
  - CLI: `python main.py` — tập cấu hình mặc định trong `main.py` và gọi `run_training_pipeline`.

## Ngăn xếp kỹ thuật (theo mã)

- Ngôn ngữ: Python 3.x.  
- Thư viện chính: pandas, numpy, scikit-learn.  
- Framework gradient boosting: XGBoost, LightGBM.  
- Tối ưu siêu tham số: Optuna (in-memory).  
- Lưu mô hình: joblib và XGBoost JSON.  
- Trực quan: matplotlib, seaborn.  
- Thư viện khác: json, os, warnings.

Lưu ý: Phiên bản chính xác của các package không được ghim trong repository. Not explicitly defined in the current project.

## Cấu trúc dự án (thư mục trên đĩa)

```bash
patient-readmission-prediction/
├── LICENSE
├── README.md                # (tệp này)
├── main.py                  # runner tiện lợi — gọi run_training_pipeline
├── core/
│   └── feature.py           # feature engineering (ICD-9 grouping, encoders, derived features)
├── src/
│   └── train_xgboost.py     # pipeline huấn luyện + Optuna objectives + vẽ + xuất
├── api_assets/
│   ├── model_schema.json    # schema ví dụ cho input API (tệp tĩnh)
│   └── xgboost_model.json   # ví dụ XGBoost JSON artifact (tĩnh)
├── models/
│   ├── calibrated_lgb_v3.joblib
│   ├── calibrated_xgb_v3.joblib
│   ├── base_xgb_fallback.json
│   ├── model_schema_v3.json
│   └── ensemble_meta_v3.json
├── visualizations/
│   ├── model_evaluation_report.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── data/
│   ├── Handled_data.csv
│   ├── setup-enviroment.txt
│   └── raw/
│       └── diabetic_data.csv
└── .vscode/
```

## Khởi động nhanh (các bước thực tế từ repository)

1) Tạo môi trường Python. There is no pinned `requirements.txt` or `pyproject.toml` in the repository. Not explicitly defined in the current project.

   Ví dụ (không ghim phiên bản):

```bash
python -m venv .venv
.venv\Scripts\activate    # Windows
pip install pandas numpy scikit-learn xgboost lightgbm optuna matplotlib seaborn joblib
```

2) Chạy pipeline huấn luyện (sử dụng cấu hình mặc định trong `main.py`):

```bash
python main.py
```

Ghi chú: Mã có cờ `use_gpu` trong CONFIG (ở `main.py` và `src/train_xgboost.py`). Việc sử dụng GPU phụ thuộc vào việc cài đặt các gói XGBoost/LightGBM phiên bản hỗ trợ GPU và driver hệ thống. Repository không kèm sẵn hay ghim các wheel GPU.

## Artefact do pipeline tạo ra (đã có trong repository)

- models/calibrated_xgb_v3.joblib — classifier XGBoost đã calibration (file joblib nhị phân nằm trong repo).
- models/calibrated_lgb_v3.joblib — classifier LightGBM đã calibration (file joblib nhị phân nằm trong repo).
- models/base_xgb_fallback.json — mô hình XGBoost lưu dưới dạng JSON (native XGBoost export).
- models/model_schema_v3.json — schema ánh xạ tên feature -> dtype (JSON do pipeline xuất).
- models/ensemble_meta_v3.json — metadata về ensemble (trọng số, ngưỡng tối ưu, AUC trên test, Brier score).
- visualizations/model_evaluation_report.png — hình tổng hợp đánh giá do pipeline tạo.

## Phân tích chi tiết — Checklist 30 mục (tuyên bố thực tế)

1. Cấu trúc thư mục: Có và đã mô tả ở trên.
2. requirements.txt / pyproject.toml / package.json: Not explicitly defined in the current project.
3. Dockerfile / docker-compose: Not explicitly defined in the current project.
4. Training scripts: Đã triển khai — `src/train_xgboost.py` chứa `run_training_pipeline(cfg: dict)`; `main.py` là runner.
5. Inference scripts: Not explicitly defined. Repository chỉ chứa artefact và tệp ví dụ (`api_assets/`), không có script hay server inference.
6. Config files: Cấu hình runtime được triển khai dưới dạng Python dict trong `main.py` và `src/train_xgboost.py`. Không có YAML/JSON cấu hình runtime riêng.
7. Dataset pipeline: Đọc CSV bằng pandas và xử lý trong `core/feature.py`.
8. Model architecture: Ensemble của hai cây tăng cường gradient (XGBoost và LightGBM) với isotonic calibration và blending tuyến tính theo trọng số.
9. Feature engineering: Được thực hiện trong `core/feature.py` (encoding tuổi, gom nhóm ICD-9, mã hóa admission/discharge, biến thuốc, composite risk, v.v.).
10. Evaluation metrics: ROC-AUC, precision/recall, average precision, Brier score, F1/F2, confusion matrix, classification report đều được tính hoặc hiển thị.
11. Logging system: Rất tối giản — dùng `print`; không có hệ thống logging có cấu trúc hoặc file log.
12. Experiment tracking: Optuna dùng in-memory (không có backend lưu trữ lâu dài hoặc tích hợp MLflow/W&B).
13. Visualization modules: Implemented trong `src/train_xgboost.py` (matplotlib + seaborn), xuất ảnh vào `visualizations/`.
14. API/backend services: Not explicitly defined. `api_assets/` chỉ chứa tệp mẫu.
15. Notebook experiments: Không có (.ipynb không tìm thấy).
16. Environment variables: Không sử dụng biến môi trường cho cấu hình chính; không có `.env`.
17. GPU/CUDA usage: Có cờ `use_gpu`; XGBoost/LightGBM set device tuỳ cờ nhưng phụ thuộc vào package/driver hệ thống.
18. Distributed training: Không — pipeline đơn node.
19. CI/CD workflows: Not explicitly defined in the current project.
20. Testing structure: Không có unit test hoặc framework test.
21. Deployment pipeline: Không có.
22. Saved models/checkpoints: Artefact cuối cùng có trong `models/` (joblib + JSON); không có checkpoint trung gian cho chạy dài.
23. Data preprocessing pipeline: Thực hiện trong `core/feature.py` và áp dụng trước khi chia tập.
24. Hyperparameter tuning logic: Triển khai bằng Optuna (`xgb_objective`, `lgb_objective`) với MedianPruner.
25. Ensemble methods: Triển khai — blending tuyến tính với tìm kiếm trọng số trên validation.
26. Explainability / XAI modules: Không có (không thấy SHAP/LIME hoặc mã giải thích tính năng).
27. Monitoring / observability: Không có (không thấy exporter metric, dashboard hoặc tích hợp giám sát).
28. Security / authentication: Không có (không có server hay thành phần auth).
29. Performance optimization: Một vài tối ưu cơ bản (XGBoost `tree_method='hist'`, early stopping, cờ GPU tùy chọn). Không có kỹ thuật tối ưu hiệu năng nâng cao.
30. Scalability architecture: Thiết kế cho máy đơn; không hướng tới phân tán.

## License

Repository này được cấp phép theo Apache License 2.0 — xem `LICENSE`.

---
