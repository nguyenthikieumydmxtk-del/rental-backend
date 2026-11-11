# Rental Price Prediction API — Đà Nẵng

Backend dự đoán giá thuê **phòng trọ** và **căn hộ/chung cư** tại Đà Nẵng. API dùng FastAPI, nạp hai model đã huấn luyện từ file artifact và trả về dự đoán cùng phần giải thích SHAP.

> **Phạm vi Render:** Blueprint hiện tại chỉ triển khai FastAPI (`main.py`). Script huấn luyện chạy ngoại tuyến, không chạy trong quá trình build hay khởi động service. `app.py` là giao diện Streamlit riêng, hiện gọi API tại `http://localhost:8000`; nó không được triển khai bởi `render.yaml`.

## Mục lục

- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Huấn luyện và kết quả](#huấn-luyện-và-kết-quả)
- [Chạy local](#chạy-local)
- [API](#api)
- [Triển khai backend lên Render](#triển-khai-backend-lên-render)
- [Huấn luyện lại model](#huấn-luyện-lại-model)
- [Lưu ý vận hành](#lưu-ý-vận-hành)

## Cấu trúc dự án

```text
.
├── main.py                           # FastAPI backend cho cả hai loại hình
├── app.py                            # Giao diện Streamlit
├── train_tro.py                      # Huấn luyện model phòng trọ
├── train_canho.py                   # Huấn luyện model căn hộ/chung cư
├── rental_price_model_tro.pkl        # Pipeline phòng trọ đã fit
├── model_metadata.json               # Metadata và metric phòng trọ
├── rental_price_model_canho_hgb.pkl  # Pipeline căn hộ/chung cư đã fit
├── model_metadata_canho_hgb.json     # Metadata và metric căn hộ/chung cư
├── rental_room_rows1.csv             # Dataset dùng huấn luyện và làm nền SHAP
├── requirements-render.txt           # Dependencies của backend trên Render
├── render.yaml                       # Render Blueprint
├── pyproject.toml                     # Dependencies project và Python tối thiểu
├── uv.lock                            # Lockfile uv
└── README.md
```

Backend mặc định tìm model, metadata và CSV trong thư mục gốc của service. Giữ nguyên tên/vị trí các file này khi deploy, hoặc cấu hình đường dẫn bằng biến môi trường ở phần [Render](#triển-khai-backend-lên-render).

## Huấn luyện và kết quả

Cả hai script đọc `rental_room_rows1.csv`, lọc đúng loại hình và tin đăng năm **2026**, loại bản ghi trùng và lọc ngoại lệ theo IQR trên log giá và diện tích. Các model được tối ưu trên log giá, đánh giá trên tập holdout 20% (random state 42), sau đó pipeline cuối cùng được fit lại trên toàn bộ dữ liệu đã lọc và lưu thành `.pkl`.

### Phòng trọ

`train_tro.py` so sánh Linear Regression, Ridge, Lasso và ElasticNet bằng GridSearchCV với RepeatedKFold 5 fold × 3 lần lặp; đồng thời chạy nested CV 5 fold. Pipeline biến đổi log/chuẩn hóa diện tích và biến số, mã hóa nội thất theo thứ tự, one-hot các biến phân loại và gộp nhóm hiếm. Model đã lưu là **ElasticNet**.

| Thông tin / metric | Kết quả |
|---|---:|
| Số mẫu sau lọc | 848 |
| Tham số tốt nhất | `alpha=0.018738`, `l1_ratio=0.1` |
| CV R² trên log giá | 0.5111 |
| Nested CV R² trên log giá | 0.4960 |
| Holdout R² trên log giá | 0.4975 |
| Holdout MAE | 748,669 VND |
| Holdout Median APE | 18.35% |
| Holdout MAPE | 24.47% |
| Dự đoán sai không quá 20% | 54.71% |

### Căn hộ/chung cư

`train_canho.py` dùng HistGradientBoostingRegressor với biến phân loại được mã hóa ordinal và khai báo cho estimator. Script tìm kiếm ngẫu nhiên 80 tổ hợp siêu tham số bằng RepeatedKFold 5 fold × 2 lần lặp, chạy nested CV 5 fold và tính permutation importance trên holdout.

| Thông tin / metric | Kết quả |
|---|---:|
| Số mẫu sau lọc | 1,649 |
| Model | HistGradientBoostingRegressor |
| CV R² trên log giá | 0.6444 |
| Nested CV R² trên log giá | 0.6355 |
| Holdout R² trên log giá | 0.6665 |
| Holdout MAE | 2,253,173 VND |
| Holdout Median APE | 16.99% |
| Holdout MAPE | 20.40% |
| Dự đoán sai không quá 20% | 57.88% |

Các số liệu trên lấy từ `model_metadata.json` và `model_metadata_canho_hgb.json` đang có trong repository. **MAE** là sai số tuyệt đối trung bình theo VND; **Median APE** là trung vị sai số phần trăm tuyệt đối. Đây là kết quả trên tập holdout của lần huấn luyện tương ứng, không phải cam kết cho dữ liệu mới. API dùng Median APE của holdout để tạo `range_estimate`; đó là khoảng tham khảo thô, không phải khoảng tin cậy thống kê.

Backend nạp hai model `.pkl` và metadata khi khởi động. CSV được dùng làm tập nền khi khởi tạo phần giải thích SHAP; nếu thiếu CSV, backend có thể chạy với nền thay thế nhưng phần giải thích sẽ không dùng phân bố nền từ dữ liệu. Các artifact hiện được tạo với `scikit-learn 1.9.1`, `pandas 3.1.0`, `numpy 2.5.4` và `joblib 1.6.0`; các phiên bản này được ghim trong `requirements-render.txt` để tương thích với model đã lưu.

## Chạy local

Yêu cầu Python **3.14 trở lên**. Dùng `uv` để đồng bộ dependencies theo lockfile:

```powershell
python -m pip install uv
uv sync --frozen
```

Chạy backend:

```powershell
uv run uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Mở Swagger UI tại <http://localhost:8000/docs>, ReDoc tại <http://localhost:8000/redoc> hoặc health check tại <http://localhost:8000/health>.

`app.py` có thể chạy riêng sau khi backend local đã hoạt động:

```powershell
uv run streamlit run app.py
```

Giao diện hiện gọi `http://localhost:8000`. Muốn dùng giao diện với backend ở domain khác thì cần cấu hình URL backend cho giao diện; thao tác đó nằm ngoài Blueprint API hiện tại.

## API

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/health` | Trạng thái service và trạng thái nạp từng model |
| `GET` | `/meta?property_type=room` | Metadata phòng trọ; mặc định là `room` |
| `GET` | `/meta?property_type=apartment` | Metadata căn hộ/chung cư |
| `POST` | `/predict` | Dự đoán giá và giải thích SHAP |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc |

`POST /predict` nhận trường `property_type` là `room` hoặc `apartment`. Nếu bỏ trường này, backend xem payload có `rooms` là căn hộ; nếu không có `rooms` thì là phòng trọ. Danh sách giá trị hợp lệ cho `ward_name`, `furnishing_status`, `nearest_beach_code` và `nearest_uni_code` lấy từ `/meta`.

Ví dụ phòng trọ:

```json
{
  "property_type": "room",
  "size_m2": 25,
  "dist_to_cbd": 4.0,
  "dist_to_beach": 2.0,
  "dist_to_nearest_uni": 1.5,
  "has_balcony": 1,
  "has_elevator": 0,
  "has_window": 0,
  "furnishing_status": "Đầy đủ nội thất",
  "ward_name": "Hòa Khánh",
  "nearest_beach_code": "XuanThieu",
  "nearest_uni_code": "DUT"
}
```

Ví dụ căn hộ/chung cư:

```json
{
  "property_type": "apartment",
  "size_m2": 60,
  "rooms": 2,
  "dist_to_cbd": 2.5,
  "dist_to_beach": 1.0,
  "dist_to_nearest_uni": 1.5,
  "has_balcony": 1,
  "has_elevator": 1,
  "has_window": 1,
  "furnishing_status": "Đầy đủ nội thất",
  "ward_name": "Sơn Trà",
  "nearest_beach_code": "MyKhe",
  "nearest_uni_code": "DUE"
}
```

Response thành công gồm `input`, `prediction` (trong đó có `price_vnd`, `price_million_vnd` và `range_estimate`), `explanation` và thông tin `model`.

## Triển khai backend lên Render

`render.yaml` đã khai báo Web Service Python, gói **Free**, lệnh cài dependencies, lệnh chạy Uvicorn, health check `/health` và Python **3.14.2**. Render tự cấp biến `$PORT`; không cần đặt cổng cố định.

### Trước khi deploy

Đảm bảo repository GitHub có các file runtime sau và commit phiên bản model/metadata bạn muốn triển khai:

- `main.py`, `requirements-render.txt`, `render.yaml`
- `rental_price_model_tro.pkl`, `model_metadata.json`
- `rental_price_model_canho_hgb.pkl`, `model_metadata_canho_hgb.json`
- `rental_room_rows1.csv` (khuyến nghị để dùng dataset làm nền SHAP)

Kiểm tra thay đổi trước khi đẩy lên GitHub để chắc chắn model và metadata thuộc cùng một lần huấn luyện. Không cần đưa script huấn luyện hoặc toàn bộ dependencies phát triển vào lệnh build của backend.

### Deploy bằng Blueprint

1. Đẩy repository lên GitHub.
2. Trong Render chọn **New + → Blueprint**, kết nối repository và xác nhận `render.yaml`.
3. Tạo service, theo dõi log build và chờ service chuyển sang trạng thái **Live**.
4. Thay `<service-url>` bằng URL Render cấp và kiểm tra:
   - `https://<service-url>/health`: `model_loaded` cần là `true`, `models_loaded.room` và `models_loaded.apartment` đều là `true`.
   - `https://<service-url>/docs`: thử request `POST /predict`.
   - `https://<service-url>/meta?property_type=room` và `...?property_type=apartment`: xác nhận metadata/category.

### Deploy thủ công

Nếu tạo Web Service thay vì Blueprint, chọn runtime Python và đặt:

| Thiết lập | Giá trị |
|---|---|
| Build command | `pip install -r requirements-render.txt` |
| Start command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |
| Python version | `3.14.2` |

### Biến môi trường tùy chọn

| Biến | Giá trị mặc định | Mục đích |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Danh sách origin CORS, phân cách bằng dấu phẩy |
| `ROOM_MODEL_PATH` | `rental_price_model_tro.pkl` | Đường dẫn model phòng trọ |
| `ROOM_META_PATH` | `model_metadata.json` | Đường dẫn metadata phòng trọ |
| `ROOM_CSV_PATH` | `rental_room_rows1.csv` | CSV nền SHAP phòng trọ |
| `APARTMENT_MODEL_PATH` | `rental_price_model_canho_hgb.pkl` | Đường dẫn model căn hộ |
| `APARTMENT_META_PATH` | `model_metadata_canho_hgb.json` | Đường dẫn metadata căn hộ |
| `APARTMENT_CSV_PATH` | `rental_room_rows1.csv` | CSV nền SHAP căn hộ |

`MODEL_PATH`, `META_PATH` và `CSV_PATH` cũng được backend hỗ trợ làm alias tương thích. Khi triển khai, mặc định nên giữ artifacts ở thư mục gốc và chỉ đặt biến đường dẫn nếu chúng được lưu nơi khác. Với frontend chạy ở domain riêng, đặt `ALLOWED_ORIGINS` thành các origin được phép, ví dụ `https://example.com,https://www.example.com`.

## Huấn luyện lại model

Chạy từ thư mục gốc sau khi cài dependencies project (`uv sync --frozen`):

```powershell
# Model phòng trọ
uv run python train_tro.py rental_room_rows1.csv

# Model căn hộ/chung cư
uv run python train_canho.py rental_room_rows1.csv
```

`train_tro.py` tạo/cập nhật `rental_price_model_tro.pkl`, `model_metadata.json`, `cv_results_tro.csv` và `lr_tro_final_results.png`. `train_canho.py` tạo/cập nhật `rental_price_model_canho_hgb.pkl` và `model_metadata_canho_hgb.json`. Quá trình tìm kiếm tham số và nested CV có thể tốn thời gian; không chạy các script này trong build hoặc start command của Render.

Sau khi huấn luyện:

1. Xem metric và `versions` trong metadata được tạo.
2. Kiểm tra các phiên bản dependency runtime khớp với phiên bản đã dùng để tạo `.pkl`, đặc biệt là scikit-learn.
3. Chạy API local và kiểm tra `/health`, `/meta` và `/predict`.
4. Commit model cùng metadata tương ứng; sau đó push để Render deploy phiên bản mới.

## Lưu ý vận hành

- `/health` cần báo đã nạp đủ cả hai model; nếu không, xem log khởi động để tìm lỗi đường dẫn hoặc lỗi khi nạp artifact.
- CSV nền dùng cho giải thích SHAP, không phải để huấn luyện khi service khởi động. Nếu CSV không tồn tại, API dùng nền thay thế và phần giải thích có thể khác.
- Không đổi tên hoặc di chuyển artifacts mà không cập nhật biến môi trường tương ứng.
- Chỉ deploy file pickle và dữ liệu mà bạn tin cậy và có quyền sử dụng/phân phối.
- Không đưa token, secrets hoặc file môi trường chứa secrets lên GitHub.
