# Hướng dẫn chạy hệ thống đánh giá CV – JD

Làm lần lượt từ Bước 1 đến Bước 4. Windows và Mac gõ **cùng một lệnh**.

## Bước 1. Chuẩn bị (chỉ làm 1 lần)

**a) Cài VS Code:** https://code.visualstudio.com → Download → cài như phần mềm bình thường.

**b) Cài Docker Desktop:**
- **Windows:** tải tại https://docs.docker.com/desktop/setup/install/windows-install/ (bản *x86_64*). Khi cài **giữ dấu tick "Use WSL 2"**, cài xong **khởi động lại máy**.
- **Mac:** bấm quả táo → *About This Mac*. Thấy *Chip Apple M…* thì tải bản **Apple Silicon**, thấy *Intel* thì tải bản **Intel**, tại https://docs.docker.com/desktop/setup/install/mac-install/. Mở file `.dmg`, kéo Docker vào *Applications*.

Mở **Docker Desktop** → Accept → Skip (không cần đăng nhập) → chờ góc dưới hiện **Engine running** màu xanh.

> ⚠️ Mỗi lần chạy hệ thống đều phải **mở Docker Desktop trước**.

**c) Tải code:** vào https://github.com/nhien36hk/ai-resume-screener → nút xanh **Code** → **Download ZIP** → giải nén (ví dụ ra Desktop).

**d) Chép 2 thư mục `data` và `artifacts` được gửi kèm** vào thư mục code vừa giải nén, nằm cạnh file `docker-compose.yml`:

```
ai-resume-screener-main/
├── artifacts/      ← mở ra phải thấy ngay "models" và "results"
├── data/
├── docker-compose.yml
└── ...
```

## Bước 2. Mở dự án trong VS Code

VS Code → **File → Open Folder** → chọn thư mục `ai-resume-screener-main`
→ menu **Terminal → New Terminal** (terminal mở ra ở cạnh dưới, đã đứng đúng thư mục).

Kiểm tra Docker, gõ:
```
docker compose version
```
Hiện `Docker Compose version ...` là được. Báo lỗi thì xem lại Bước 1b.

### Thêm khóa NVIDIA API (để trích xuất JD/CV bằng mô hình Nemotron)

1. Ở cột bên trái VS Code, bấm chuột phải vào **chỗ trống bên dưới danh sách file** → **New File** → gõ đúng tên **`.env`** (có dấu chấm ở đầu, không có đuôi gì khác) → Enter.
2. Dán **đúng 1 dòng** sau vào file, thay phần `nvapi-...` bằng khóa được gửi:
   ```
   NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
   ```
   Không thêm dấu cách, không thêm dấu ngoặc kép.
3. Lưu file: **Ctrl+S** (Mac: **Cmd+S**).

File `.env` phải nằm cạnh `docker-compose.yml`. Đừng tạo bằng Notepad, vì Notepad sẽ lưu thành `.env.txt` và hệ thống không đọc được.
Nếu không có khóa thì bỏ qua bước này: hệ thống vẫn chạy, chỉ dùng bộ luật cục bộ thay cho Nemotron.

## Bước 3. Build và chạy

```
docker compose up -d --build
```

- **Lần đầu mất khoảng 10–20 phút** để tải và cài thư viện, mô hình. Cần có mạng. Chữ chạy liên tục là bình thường, đừng đóng VS Code.
- Xong khi thấy `Container ai-resume-screener  Started`. Các lần sau chỉ mất vài giây.

## Bước 4. Mở web

Chờ khoảng 1 phút cho mô hình nạp xong, rồi mở trình duyệt: **http://localhost:8000**
(chưa vào được thì chờ thêm 30 giây rồi tải lại trang). File CV/JD mẫu để thử nằm trong `web/samples`.

**Kiểm tra khóa NVIDIA đã hoạt động** (nên làm trước buổi thuyết trình):
1. Trên web, tạo một JD mới (ví dụ upload `web/samples/jd_backend_java.pdf`).
2. Mở trình duyệt vào **http://localhost:8000/api/jobs**, xem số `id` lớn nhất, giả sử là `1`.
3. Mở **http://localhost:8000/api/jobs/1** → bấm **Ctrl+F** (Mac: Cmd+F) → tìm chữ **`_source`**:
   - `nvidia_api` → ✅ đang dùng Nemotron.
   - `local_fallback` → ❌ khóa chưa nhận. Xem dòng *"Đã tạo .env nhưng…"* trong bảng lỗi.

   (JD đã từng tạo rồi thì sẽ hiện `cache`. Đó là kết quả lấy lại, hãy thử với một JD khác.)

## Lệnh dùng khi thuyết trình (gõ trong terminal VS Code)

| Việc | Lệnh |
|---|---|
| Xem trạng thái (`healthy` là tốt) | `docker compose ps` |
| Xem log hệ thống chạy trực tiếp (Ctrl+C để thoát, web vẫn chạy) | `docker compose logs -f` |
| Vào terminal **bên trong** container (gõ `ls` để xem file, `exit` để ra) | `docker compose exec web bash` |
| Tắt / bật lại | `docker compose down` / `docker compose up -d` |

JD và CV đã nhập vẫn được giữ lại sau khi tắt rồi bật lại.

## Khi gặp lỗi

| Thấy gì | Cách xử lý |
|---|---|
| `Cannot connect to the Docker daemon`, `error during connect` | Chưa mở Docker Desktop. Mở lên, chờ *Engine running*, gõ lại lệnh. |
| `no configuration file provided` | VS Code mở sai thư mục. Làm lại Bước 2. |
| `port is already allocated` | Cổng 8000 đang bị chiếm. Khởi động lại máy rồi chạy lại. |
| Web không lên, log có dòng `LOI: Chua co thu muc artifacts` | Chép sai `data`/`artifacts` (hay bị thừa một lớp `artifacts/artifacts`). Sửa lại rồi `docker compose up -d`. |
| Lỗi mạng lúc build (`timeout`, `connection reset`) | Gõ lại lệnh Bước 3, phần đã tải không phải tải lại. |
| Đã tạo `.env` nhưng vẫn ra `local_fallback` | Kiểm tra 3 điều: tên file đúng là `.env`; nội dung đúng 1 dòng `NVIDIA_API_KEY=nvapi-...`; đã lưu file. Sau đó gõ `docker compose up -d --force-recreate` (tạo .env sau khi đã chạy thì bắt buộc gõ lệnh này). Vẫn lỗi thì có thể khóa hết hạn hoặc mạng chặn, hãy báo người gửi. |
| Lỗi có chữ `env_file` | Docker Desktop quá cũ. Cập nhật Docker Desktop (*Check for updates*). |
| Windows báo lỗi WSL | Chuột phải nút Start → *Terminal (Admin)* → gõ `wsl --update` → khởi động lại máy. |
| Chấm điểm rất chậm hoặc web tự tắt | Docker Desktop → Settings → Resources → Memory **≥ 4 GB**. |

## Dự phòng: không có mạng

Nếu có file `ai-resume-screener-amd64.tar` (Windows, Mac Intel) hoặc `-arm64.tar` (Mac chip Apple), đặt nó vào thư mục code, rồi thay Bước 3 bằng:
```
docker load -i ai-resume-screener-amd64.tar
docker compose up -d
```
(Không thêm `--build`, vì không có mạng thì không build được.)

---

**Ghi chú cho người gửi:** chỉ cần gửi khoảng 470 MB:
`artifacts/models/e5_finetuned/jd/seed4/` (bỏ thư mục con `checkpoint-1468`), `artifacts/results/jd/seed4/e5.json`, `data/processed/jd_cache.json`, `data/processed/cv_cache.json`.
Khóa NVIDIA: gửi riêng **dòng chữ khóa** (`nvapi-...`) để người nhận dán vào `.env` theo Bước 2. Không gửi nguyên file `.env`, vì Mac và các ứng dụng chat hay ẩn hoặc đổi tên file bắt đầu bằng dấu chấm.
