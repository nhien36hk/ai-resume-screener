# Hướng dẫn chạy hệ thống đánh giá CV – JD

Làm lần lượt từ Bước 1 đến Bước 4. Windows và Mac gõ **cùng một lệnh**.

## Bước 1. Chuẩn bị (chỉ làm 1 lần)

**a) Cài VS Code:** https://code.visualstudio.com → Download → cài như phần mềm bình thường.

**b) Cài Docker Desktop:**
- **Windows:** tải tại https://docs.docker.com/desktop/setup/install/windows-install/ (bản *x86_64*). Khi cài **giữ dấu tick "Use WSL 2"**, cài xong **khởi động lại máy**.
- **Mac:** bấm quả táo → *About This Mac*. Thấy *Chip Apple M…* thì tải bản **Apple Silicon**, thấy *Intel* thì tải bản **Intel**, tại https://docs.docker.com/desktop/setup/install/mac-install/. Mở file `.dmg`, kéo Docker vào *Applications*.

Mở **Docker Desktop** → Accept → Skip (không cần đăng nhập) → chờ góc dưới hiện **Engine running** màu xanh.

**Cho Docker tự bật cùng máy** (đỡ phải mở mỗi lần): Docker Desktop → biểu tượng bánh răng **Settings** → **General** → tick **Start Docker Desktop when you sign in to your computer** → **Apply**.
Sau khi đã chạy xong Bước 3 một lần, những lần mở máy sau **web tự chạy lại**, chờ khoảng 1–2 phút rồi vào thẳng http://localhost:8000, không cần gõ lệnh.

**c) Tải code:** vào https://github.com/nhien36hk/ai-resume-screener → nút xanh **Code** → **Download ZIP** → giải nén (ví dụ ra Desktop).

**d) Chép file dữ liệu `data-full.zip` được gửi kèm** vào thư mục code vừa giải nén, nằm cạnh file `docker-compose.yml`. **Chưa giải nén vội**, Bước 2 sẽ giải nén bằng lệnh.

## Bước 2. Mở dự án trong VS Code

VS Code → **File → Open Folder** → chọn thư mục `ai-resume-screener-main`
→ menu **Terminal → New Terminal** (terminal mở ra ở cạnh dưới, đã đứng đúng thư mục).

Kiểm tra Docker, gõ:
```
docker compose version
```
Hiện `Docker Compose version ...` là được. Báo lỗi thì xem lại Bước 1b.

### Giải nén dữ liệu (mô hình AI)

Gõ trong terminal VS Code (Windows và Mac giống nhau):
```
tar -xf data-full.zip
```
Lệnh không in gì là đã xong. Cột bên trái VS Code sẽ hiện thêm 2 thư mục `artifacts` và `data`, cây thư mục phải trông **đúng như sau**:

```
ai-resume-screener-main/
├── artifacts/
│   ├── models/          ← mô hình M5
│   └── results/
├── data/
│   └── processed/
├── data-full.zip        ← giải nén xong có thể xóa
├── docker-compose.yml
├── Dockerfile
├── README.md
├── src/
└── web/
```

⚠️ Đừng giải nén bằng cách bấm đúp hoặc *Extract All*, vì máy sẽ tạo thêm một lớp thư mục `data-full/` bọc ngoài, làm hệ thống không tìm thấy mô hình. Nếu lỡ bị như vậy, kéo 2 thư mục `artifacts` và `data` ra ngoài, đặt cạnh `docker-compose.yml`.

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

Tiếp theo gõ lệnh sau để **xem nhật ký hệ thống** (để terminal này mở suốt buổi thuyết trình):
```
docker compose logs -f
```
Khoảng 1 phút sau, khi mô hình nạp xong, sẽ hiện 1 trong 2 dòng:
- 🟩 chữ xanh `✔ Đã có NVIDIA_API_KEY ...` → đã nhận khóa, JD/CV mới sẽ được trích xuất bằng Nemotron.
- 🟥 **nền đỏ** `⚠ THIẾU NVIDIA_API_KEY ...` → chưa có khóa. Hệ thống **vẫn chạy bình thường**, chỉ trích xuất bằng bộ luật cục bộ. Muốn dùng Nemotron thì làm lại phần *Thêm khóa NVIDIA API* ở Bước 2, rồi gõ `docker compose up -d --force-recreate`.

(Bấm Ctrl+C chỉ thoát chế độ xem nhật ký, web vẫn chạy.)

## Bước 4. Mở web

Mở trình duyệt: **http://localhost:8000** (chưa vào được thì chờ thêm 30 giây rồi tải lại trang). File CV/JD mẫu để thử nằm trong `web/samples`.

Mỗi lần tạo JD hoặc upload CV, terminal nhật ký sẽ in:
- 🟩 `✔ JD: trích xuất bằng Nemotron (2.1s)` → ✅ đang dùng Nemotron.
- 🟥 `⚠ JD: dùng bộ luật cục bộ thay cho Nemotron. Lý do: ...` → API lỗi hoặc thiếu khóa. **Web vẫn chạy tiếp, không bị ngắt**, kết quả lấy từ bộ luật cục bộ. Sau khi API lỗi, hệ thống tự dùng bộ luật cục bộ trong 5 phút để các CV sau không phải chờ.
- Không in gì → JD/CV này đã có sẵn kết quả trong dữ liệu (cache), nên không cần trích xuất lại.

**Nên thử 1 JD trước buổi thuyết trình** để chắc thấy dòng xanh.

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
| Web không lên, log có dòng `LOI: Chua co thu muc artifacts` | Giải nén `data-full.zip` sai chỗ (hay bị thừa lớp `data-full/`). Làm lại phần *Giải nén dữ liệu* ở Bước 2 rồi gõ `docker compose up -d`. |
| Lỗi mạng lúc build (`timeout`, `connection reset`) | Gõ lại lệnh Bước 3, phần đã tải không phải tải lại. |
| Đã tạo `.env` nhưng nhật ký vẫn báo đỏ `THIẾU NVIDIA_API_KEY` | Kiểm tra 3 điều: tên file đúng là `.env`; nội dung đúng 1 dòng `NVIDIA_API_KEY=nvapi-...`; đã lưu file. Sau đó gõ `docker compose up -d --force-recreate` (tạo .env sau khi đã chạy thì bắt buộc gõ lệnh này). Nếu dòng đỏ ghi `HTTP 401` hoặc `HTTP 403` thì khóa sai hoặc đã hết hạn, hãy báo người gửi. |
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

**Ghi chú cho người gửi:** `data-full.zip` (khoảng 420 MB) chứa đúng phần web cần: `artifacts/models/e5_finetuned/jd/seed4/` (không có `checkpoint-1468`), `artifacts/results/jd/seed4/e5.json`, `data/processed/jd_cache.json`, `data/processed/cv_cache.json`. Trong file zip, `artifacts/` và `data/` phải nằm ngay ở lớp ngoài cùng.
Khóa NVIDIA: gửi riêng **dòng chữ khóa** (`nvapi-...`) để người nhận dán vào `.env` theo Bước 2. Không gửi nguyên file `.env`, vì Mac và các ứng dụng chat hay ẩn hoặc đổi tên file bắt đầu bằng dấu chấm.
