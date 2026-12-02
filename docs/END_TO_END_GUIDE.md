# Tài liệu phân tích End-to-End: Local RAG Chatbot

Tài liệu hướng dẫn nắm bắt toàn bộ kiến trúc, luồng dữ liệu, mã nguồn và cách vận hành của **Local RAG Chatbot** — ứng dụng hỏi đáp tài liệu chạy hoàn toàn trên máy cá nhân.

- **Đầu vào:** tài liệu cá nhân (PDF, Word, Excel, PowerPoint, ảnh, văn bản) và câu hỏi tiếng Việt/Anh của người dùng.
- **Đầu ra:** câu trả lời được truyền từng đoạn (*stream*) qua giao diện web, kèm trích dẫn tên file và số trang (`p. 1`, `pp. 2-3`).
- **Nguyên tắc thiết kế:**
  - Toàn bộ dữ liệu và mô hình nằm tại máy — không dùng cloud, không cần vector database hay message broker rời.
  - Ứng dụng Python chỉ gọi mô hình qua HTTP (`llama.cpp`), không nạp model vào process FastAPI.
  - Tài liệu dùng chung giữa mọi cuộc trò chuyện; các tác vụ nặng (OCR, tóm tắt, tạo vector) chạy nền để không làm đơ giao diện chat.

![Tổng quan kiến trúc hệ thống](images/01-tong-quan-kien-truc.svg)

*Hình 1. Tổng quan kiến trúc hệ thống. Vùng ①: luồng chat và truy vấn RAG. Vùng ②: luồng tiếp nhận, parse và công bố tài liệu. ([Mở file nguồn draw.io](diagrams/01-tong-quan-kien-truc.drawio))*

---

## 1. Bài toán, yêu cầu và giới hạn thực tế

### 1.1 Hệ thống giải quyết việc gì

Khi cần tra cứu nhanh trên nhiều tài liệu cá nhân (luật, báo cáo, sổ tay, ghi chú), việc dán toàn bộ văn bản vào chatbot gặp ba vấn đề: vượt giới hạn ngữ cảnh, lộ dữ liệu lên cloud, và mỗi lần mở cuộc trò chuyện mới phải gửi lại tài liệu.

Local RAG Chatbot giải quyết bằng cách tách kho tài liệu dùng chung khỏi từng cuộc trò chuyện: upload một lần, hệ thống tự tách đoạn, lập chỉ mục cục bộ trong SQLite + RAM, và để LLM tự gọi công cụ tra cứu đúng đoạn cần thiết khi trả lời.

### 1.2 Bốn yêu cầu cốt lõi

| Yêu cầu | Cách hệ thống đáp ứng |
|---|---|
| **Chạy tại máy, ít phụ thuộc** | Chỉ gồm 1 ứng dụng FastAPI, 1 tệp `data/app.sqlite3` và 3 container `llama.cpp` (LLM, Embedding, Reranker). |
| **Nhiều cuộc trò chuyện độc lập** | Mỗi session có lịch sử riêng và khóa chạy riêng; bấm *Stop* ở một session không ảnh hưởng session khác. |
| **Tài liệu dùng chung, nhất quán** | Mọi session đọc chung một *snapshot* tài liệu bất biến trong RAM; file đang upload/xóa không làm nhiễu câu trả lời đang chạy. |
| **Tác vụ dài không chặn giao diện** | Upload và xóa trả `202 Accepted` ngay lập tức; việc parse/OCR/embed chạy nền trong một worker duy nhất. |

### 1.3 Phạm vi định dạng và giới hạn thực tế

Hệ thống hỗ trợ các định dạng LiteParse đọc được (cấu hình tại `src/config.py`):

| Nhóm | Phần mở rộng hỗ trợ | Công cụ phụ trợ hệ thống |
|---|---|---|
| PDF | `.pdf` | LiteParse (tự trích text hoặc tự OCR nếu là PDF scan) |
| Văn bản thuần | `.txt`, `.md`, `.markdown`, `.log` | Đọc trực tiếp UTF-8, không qua LiteParse |
| Word | `.doc`, `.docx`, `.odt`, `.rtf`, `.pages`, ... | LibreOffice |
| Trình chiếu | `.ppt`, `.pptx`, `.odp`, `.key`, ... | LibreOffice |
| Bảng tính | `.xls`, `.xlsx`, `.ods`, `.csv`, `.tsv`, ... | LibreOffice |
| Ảnh | `.jpg`, `.jpeg`, `.png`, `.webp`, `.tif`, `.svg`, ... | ImageMagick + OCR |

**Giới hạn cứng mặc định (`src/config.py`):**

| Giới hạn | Giá trị | Ý nghĩa vận hành |
|---|---|---|
| Kích thước upload | `25 MiB` / file | Tránh tràn ổ đĩa tạm và tràn RAM khi parse |
| Số trang tối đa | `200` trang / file | Chặn file quá dày làm treo worker |
| Thời gian parse | `300` giây / file | Quá hạn sẽ hủy toàn bộ process group của parser |
| Kích thước mỗi đoạn (*chunk*) | tối đa `1.024` token | Tính theo tokenizer `BAAI/bge-m3` |
| Độ dài tin nhắn chat | `12.000` ký tự | Trả lỗi `413` nếu vượt quá |

**Lưu ý về chất lượng đọc tài liệu:**
- Hoạt động tốt nhất với **văn bản thuần, PDF có lớp chữ sẵn, file Word/bảng đơn giản** và PDF scan rõ nét 1 cột.
- Ảnh/biểu đồ trong tài liệu được đánh dấu dạng `image_mode="placeholder"` (`src/parse_worker.py`) — hệ thống không có mô hình thị giác (VLM) để diễn giải biểu đồ hay sơ đồ; bảng biểu gộp ô phức tạp hoặc bản scan mờ dễ bị lệch hàng/sai dấu tiếng Việt.

---

## 2. Kiến trúc hệ thống

### 2.1 Thuật ngữ

| Thuật ngữ | Nghĩa trong dự án này |
|---|---|
| **LLM** | Mô hình ngôn ngữ chạy trên `llama.cpp` cổng `:8080`. Đọc câu hỏi, quyết định có gọi công cụ tra cứu không, rồi viết câu trả lời. |
| **Embedding** | Mô hình biến một đoạn văn bản thành vector số (`bge-m3`, cổng `:8081`) để tìm kiếm theo ngữ nghĩa. |
| **Reranker** | Mô hình chấm điểm lại mức độ liên quan trực tiếp giữa câu hỏi và từng đoạn văn bản ứng viên (`bge-reranker-v2-m3`, cổng `:8082`). |
| **Agent** | Vòng lặp điều phối do OpenAI Agents SDK quản lý: gửi hội thoại tới LLM, chạy công cụ khi LLM yêu cầu, lặp tối đa 4 lượt đến khi ra câu trả lời cuối. |
| **Chunk** | Một đoạn văn bản đã được cắt nhỏ (≤ 1.024 token) kèm số trang gốc (`refs`, ví dụ `["pp. 1-2"]`). |
| **Snapshot** | Ảnh chụp bất biến trong RAM chứa toàn bộ tài liệu `ready`, chunks, ma trận vector và chỉ mục BM25 tại một thời điểm. |
| **SSE** (*Server-Sent Events*) | Kết nối HTTP một chiều để máy chủ đẩy dần trạng thái và từng mảnh chữ (`delta`) về trình duyệt. |
| **SQLite WAL** | Chế độ *Write-Ahead Logging* của SQLite cho phép nhiều thao tác đọc diễn ra song song trong khi ghi tuần tự an toàn. |

### 2.2 Thành phần: Làm gì và Không làm gì

| Thành phần (File chính) | Làm gì | Không làm gì |
|---|---|---|
| **Web UI** (`src/templates/index.html`, `src/static/script.js`) | Hiển thị 3 vùng (Session · Chat · Tài liệu), gọi API, nhận SSE stream, poll tiến độ `%` của tài liệu đang xử lý. | Không chứa logic RAG, không gọi thẳng `llama.cpp`. |
| **FastAPI App** (`src/main.py`) | Điểm vào HTTP/SSE, khởi tạo và kết nối mọi service trong `lifespan`, định tuyến API. | Không chứa vòng lặp xử lý nền hay logic nghiệp vụ phức tạp. |
| **AgentService** (`src/agent.py`) | Quản lý khóa chạy theo từng session, cấp 2 tool chỉ-đọc cho SDK, chuyển sự kiện SDK sang SSE, xử lý hủy (*Stop*) an toàn. | Không sửa đổi tài liệu hay bảng `documents`. |
| **SessionService** (`src/sessions.py`) | Quản lý metadata của session, bọc `SQLiteSession` của SDK bằng `TransactionalSession`, cắt ngữ cảnh gửi lên LLM. | Không xóa lịch sử cũ trong DB khi cắt ngữ cảnh gửi model. |
| **DocumentService** (`src/documents.py`) | Validate file upload, ghi tạm vào `staging`, chuyển nguyên tử vào `uploads`, tạo bản ghi `processing` + job `queued`. | Không tự parse hay gọi model trong request HTTP. |
| **DocumentWorker** (`src/jobs.py`) | Nhận từng job trong `document_jobs` (1 job/lần), điều phối parse → overview → embed → dựng snapshot → công bố `ready`, cập nhật tiến độ `%`. | Không chạy nhiều job song song làm quá tải máy cá nhân. |
| **ParserService & Worker** (`src/parser.py`, `src/parse_worker.py`) | Khởi chạy subprocess LiteParse dùng một lần cho mỗi file, OCR/xuất Markdown, cắt chunk ≤ 1.024 token, hủy trọn process group khi timeout. | Không giữ tiến trình thường trực tốn RAM sau khi parse xong. |
| **RagService & SnapshotStore** (`src/rag.py`) | Dựng `IndexSnapshot` trên CPU pool, thực hiện tìm kiếm lai (BM25 + Vector + RRF + Rerank) trên đúng snapshot của lượt hỏi. | Không truy vấn SQLite trong lúc đang tìm kiếm. |
| **LocalModelClients** (`src/model_clients.py`) | Gọi HTTP tới `:8080`, `:8081`, `:8082`, kiểm tra chặt định dạng JSON trả về, áp dụng timeout và semaphore. | Không nạp trọng số mô hình vào Python. |

### 2.3 Tại sao chạy đúng 1 ASGI worker

Ứng dụng bắt buộc chạy với `--workers 1` (`uvicorn src.main:app --workers 1`). Đây là chủ đích thiết kế:
- `DocumentWorker` là tác vụ nền duy nhất sống trong process FastAPI.
- `SnapshotStore` nằm trực tiếp trong RAM của process đó.
- Nếu chạy nhiều worker, mỗi worker sẽ có một bản `SnapshotStore` và một `DocumentWorker` riêng dẫn đến lệch dữ liệu. Thay vào đó, tính đồng thời được xử lý bằng `asyncio` kết hợp `ThreadPoolExecutor` (`rag_cpu_workers = 2`) và các khóa giới hạn riêng cho từng tài nguyên.

---

## 3. Luồng xử lý một lượt chat (End-to-End)

![Luồng xử lý một lượt chat và RAG](images/02-luong-chat-rag.svg)

*Hình 2. Trình tự 12 bước của một lượt chat từ trình duyệt tới mô hình và ngược lại. ([Mở file nguồn draw.io](diagrams/02-luong-chat-rag.drawio))*

### 3.1 Trình tự 12 bước

Ví dụ người dùng mở một session và hỏi: **"Thời hiệu xử lý kỷ luật cán bộ, công chức là bao lâu?"**

| Bước | Từ → tới | Nội dung diễn ra trong code |
|---:|---|---|
| 1 | Trình duyệt → FastAPI | Gửi `POST /api/sessions/{id}/chat` với `{"message": "..."}`. `main.py` kiểm tra session tồn tại và độ dài ≤ 12.000 ký tự. |
| 2 | FastAPI → SQLite & Snapshot | `AgentService.stream` đặt khóa `_active[session_id]` (chặn 2 lượt chạy song song trong cùng 1 session), gọi `snapshots.capture()` lấy snapshot hiện tại, mở `TransactionalSession` bọc `SQLiteSession`. |
| 3 | FastAPI → Agent | Chạy `Runner.run_streamed(...)` với `dynamic_instructions` (chứa danh sách `{file_id, file_name}` của mọi tài liệu `ready` trong snapshot vừa capture) và `bounded_session_input` (lấy tối đa 12 tin nhắn / 12.000 ký tự gần nhất). |
| 4 | Agent → LLM `:8080` | Gửi prompt + lịch sử + định nghĩa 2 tool qua OpenAI Responses API (`/v1/responses`). |
| 5 | LLM → Agent | LLM nhận thấy cần dữ kiện cụ thể trong luật, trả về yêu cầu gọi tool `search_documents(queries=["thời hiệu xử lý kỷ luật cán bộ công chức"], file_ids=["..."], limit=5)`. |
| 6 | FastAPI → Trình duyệt | `AgentService._translate` bắt sự kiện `tool_called` và đẩy sự kiện SSE `{"type":"status","text":"Đang tra cứu tài liệu."}`. |
| 7 | Agent → Snapshot | `RagService.search` lọc đúng các chunk thuộc `file_ids` đã chọn trên snapshot cố định, chạy BM25 trên CPU pool. |
| 8 | Agent → Embed `:8081` & Rerank `:8082` | Gọi `:8081/embedding` cho câu truy vấn → tính Cosine Similarity → gộp RRF → gọi `:8082/reranking` → lấy tối đa 5 đoạn điểm cao nhất. |
| 9 | Agent → LLM `:8080` | Trả kết quả tool dạng JSON gọn (kèm `file_name`, `refs`, `text`) cho LLM để tổng hợp câu trả lời. |
| 10 | LLM → Trình duyệt | LLM sinh câu trả lời kèm trích dẫn nguồn; mỗi mảnh chữ được đẩy ngay về trình duyệt qua SSE `{"type":"delta","text":"..."}`. |
| 11 | Agent → SQLite | Chỉ khi có câu trả lời cuối hợp lệ và không bị hủy, `TransactionalSession.commit()` mới ghi trọn lượt hội thoại vào bảng SDK trong `data/app.sqlite3`. |
| 12 | FastAPI → Trình duyệt | Đẩy sự kiện SSE `{"type":"done"}`, giải phóng khóa session. Nếu trình duyệt ngắt kết nối hoặc bấm *Stop*, gửi `cancelled` và hủy bản nháp chưa commit. |

### 3.2 Hai công cụ chỉ-đọc của Agent và hình dạng dữ liệu

Agent chỉ có đúng 2 công cụ (khai báo trong `src/agent.py`), đều bị ràng buộc `parallel_tool_calls=False` và giới hạn tổng kích thước JSON trả về ≤ `48.000` ký tự:

| Công cụ | Khi nào LLM gọi | Tham số đầu vào | Dữ liệu JSON trả về cho LLM |
|---|---|---|---|
| `get_document_overviews` | Tóm tắt, lập dàn ý, so sánh khái quát tài liệu | `file_ids` (1–8 ID) | `{"documents":[{"file_id","file_name","overview"}]}` |
| `search_documents` | Câu hỏi chi tiết, cần trích dẫn số trang | `queries` (1–3 câu), `file_ids` (1–8 ID), `limit` (1–6) | `{"results":[{"file_id","file_name","refs":["p. 8"],"text":"..."}]}` |

**Các sự kiện SSE mà trình duyệt nhận được (`POST /api/sessions/{id}/chat`):**

```text
data: {"type":"start"}
data: {"type":"status","text":"Đang tra cứu tài liệu."}
data: {"type":"delta","text":"Theo Luật sửa đổi 2019 (p. 8), thời hiệu..."}
data: {"type":"done"}
```

Ngoài ra, nếu LLM suy luận lâu hơn 10 giây mà chưa có token mới, FastAPI tự gửi dòng `: heartbeat\n\n` để giữ kết nối HTTP không bị trình duyệt/proxy đóng.

### 3.3 Giới hạn đồng thời và cơ chế bấm Stop an toàn

| Tài nguyên | Giới hạn (`src/config.py`) | Ý nghĩa |
|---|---:|---|
| Số lượt Agent/LLM song song giữa các session | `4` | Dùng `asyncio.Semaphore(llm_concurrency)` |
| Số lượt chạy trong cùng 1 session | `1` | Trả HTTP `409 Conflict` nếu gửi chồng |
| Số lượt gọi LLM tối đa trong 1 câu hỏi | `4` (`agent_max_turns`) | Tránh Agent gọi tool lặp vô hạn |
| Lịch sử gửi vào LLM | `48` raw items / `12` tin nhắn / `12.000` ký tự | Lịch sử cũ hơn vẫn giữ trong SQLite cho UI xem lại |

**Tại sao bấm *Stop* không bao giờ làm hỏng lịch sử?**  
Mọi ghi nhận của SDK trong lúc đang stream chỉ nằm trong bộ đệm tạm của `TransactionalSession` (`src/sessions.py`). Khi người dùng bấm *Stop* (`POST /api/sessions/{id}/stop`) hoặc đóng tab, `AgentService` hủy stream và gọi `transaction.discard()` — SQLite không bị ghi nửa chừng.

---

## 4. Pipeline tìm kiếm Hybrid RAG

![Pipeline Hybrid RAG](images/04-pipeline-hybrid-rag.svg)

*Hình 3. Pipeline tìm kiếm lai 4 bước trong `RagService.search` (`src/rag.py`). ([Mở file nguồn draw.io](diagrams/04-pipeline-hybrid-rag.drawio))*

Khi tool `search_documents` chạy, hệ thống kết hợp tìm theo **từ khóa chính xác** (bắt tốt số hiệu điều khoản, tên riêng, mã văn bản) và tìm theo **ngữ nghĩa** (bắt tốt cách diễn đạt đồng nghĩa):

| Bước | Thành phần xử lý | Tham số mặc định (`src/config.py`) | Đầu ra |
|---:|---|---|---|
| 1. Tìm từ khóa | `bm25s` trên `snapshot.lexical` (chạy trên CPU pool) | `lexical_candidate_limit = 24` | Tối đa 24 đoạn khớp từ khóa có điểm > 0 |
| 2. Tìm ngữ nghĩa | Gọi `:8081/embedding` cho truy vấn, nhân ma trận Cosine với `snapshot.vectors` đã chuẩn hóa | `semantic_candidate_limit = 24` | Tối đa 24 đoạn gần nghĩa nhất |
| 3. Gộp hạng (RRF) | Cộng điểm theo thứ hạng `1 / (60 + rank)` từ hai danh sách trên | `fused_candidate_limit = 16` | Tối đa 16 đoạn ứng viên tốt nhất |
| 4. Xếp hạng lại | Gọi `:8082/reranking` chấm điểm trực tiếp cặp `(query, chunk.text)` | `final_chunk_limit = 5` (trần cứng `6`) | Tối đa 5 đoạn cuối cùng kèm tên file và `refs` |

Nếu LLM gửi nhiều truy vấn cùng lúc (tối đa 3 `queries`), hệ thống lấy điểm rerank cao nhất (`max`) cho mỗi đoạn qua các truy vấn rồi chọn top cuối cùng.

---

## 5. Luồng upload, parse tài liệu và xóa an toàn

![Luồng upload, parse tài liệu và công bố nguyên tử](images/03-luong-upload-parse.svg)

*Hình 4. Tách biệt pha tiếp nhận tức thì (`202 Accepted`) và pha xử lý nền trong `DocumentWorker`. ([Mở file nguồn draw.io](diagrams/03-luong-upload-parse.drawio))*

### 5.1 Pha 1: Tiếp nhận tức thì (`DocumentService.create_upload`)

1. Kiểm tra tên file hợp lệ (≤ 180 ký tự, không ký tự đường dẫn), phần mở rộng thuộc allowlist và MIME type khớp phần mở rộng.
2. Stream dữ liệu vào tệp tạm trong `data/staging/` từng khối 1 MiB, kiểm tra không rỗng và không vượt `25 MiB`.
3. Chuyển nguyên tử (`os.replace`) sang `data/uploads/<document_id>`.
4. Ghi 1 transaction SQLite: thêm bản ghi vào `documents` (`status = 'processing'`) và thêm job vào `document_jobs` (`operation = 'ingest'`, `state = 'queued'`).
5. Đánh thức `DocumentWorker` và trả ngay `202 Accepted` cho trình duyệt.

### 5.2 Pha 2: Xử lý nền và theo dõi tiến độ (`DocumentWorker._ingest`)

`DocumentWorker` chỉ xử lý **1 job tại một thời điểm** để giữ tải CPU/RAM ổn định. Trong lúc chạy, worker cập nhật tiến độ trong bộ nhớ để giao diện hiển thị thanh `%` qua polling `GET /api/documents` (mỗi 1,5 giây):

| Mốc tiến độ | Trạng thái hiển thị | Việc đang thực hiện |
|---:|---|---|
| `0%` | `Đang chờ xử lý...` | Job đang nằm trong hàng đợi `queued`. |
| `10%` | `Đang đọc & OCR tài liệu...` | Chạy subprocess `python -m src.parse_worker` (LiteParse + OCR `vie+eng` 150 DPI + cắt chunk ≤ 1.024 token). |
| `40%` | `Đang tóm tắt (N đoạn)...` | Gọi LLM `:8080/v1/chat/completions` tạo bản tóm tắt tiếng Việt ≤ 300 từ (dùng tối đa `max_context_chars` ký tự đầu). |
| `70% → 90%` | `Đang tạo vector (x/N đoạn)...` | Gọi Embed `:8081/embedding` theo từng batch (`embedding_batch_size = 32`), chuẩn hóa vector `float32`. |
| `95%` | `Đang lưu & lập chỉ mục...` | Lưu chunks + vectors vào SQLite và dựng sẵn `IndexSnapshot` ứng viên mới trên CPU pool. |
| `100%` | `ready` | Dưới `publication_lock`: cập nhật DB thành `ready`, đánh dấu job `succeeded` và tráo sang snapshot mới trong RAM. |

Vì bước công bố diễn ra nguyên tử dưới `publication_lock`, **không bao giờ có trạng thái file đã `ready` trên giao diện nhưng chưa tìm thấy khi chat**.

### 5.3 Phục hồi sau crash, retry và xóa tài liệu

- **Khởi động lại giữa chừng (`recover` & `reconcile_files`):** khi ứng dụng bật lại, mọi job đang dở ở trạng thái `running` được đưa về `queued` để chạy lại; tệp rác trong `data/staging/` và tệp mồ côi trong `data/uploads/` được dọn tự động.
- **Retry tự động:** lỗi tạm thời (timeout, mất kết nối, HTTP `408`/`429`/`5xx`) được retry tối đa `3` lần với thời gian chờ tăng dần (`1s`, `2s`, ...). Nếu vẫn lỗi, tài liệu chuyển sang `failed` kèm thông báo lỗi để người dùng bấm *Thử lại* (`POST /api/documents/{id}/retry`).
- **Xóa tài liệu (`schedule_delete`):** API đánh dấu `status = 'deleting'`, hủy các job `ingest`/`reindex` chưa chạy và trả `202`. Worker dựng snapshot mới không chứa tài liệu đó, xóa dòng trong SQLite (`ON DELETE CASCADE` tự xóa sạch `chunks`), tráo snapshot, rồi mới xóa file vật lý trong `data/uploads/`.

---

## 6. Mô hình dữ liệu và lưu trữ

![Mô hình dữ liệu SQLite, Disk và RAM](images/05-mo-hinh-du-lieu.svg)

*Hình 5. Quan hệ giữa cơ sở dữ liệu SQLite WAL, thư mục tệp trên đĩa và Snapshot bất biến trong RAM. ([Mở file nguồn draw.io](diagrams/05-mo-hinh-du-lieu.drawio))*

### 6.1 Các bảng trong `data/app.sqlite3`

SQLite chạy với `PRAGMA journal_mode = WAL`, `PRAGMA foreign_keys = ON`, `busy_timeout = 5000 ms`; mọi thao tác ghi đi qua một `asyncio.Lock` tuần tự ngoài event loop (`src/database.py`):

| Bảng | Vai trò | Ghi chú vận hành |
|---|---|---|
| `schema_meta` | Lưu `schema_version` (`2`) và `embedding_signature`. | Tự kiểm tra migration khi khởi động. |
| `sessions` | Lưu `id`, `title`, `created_at`, `updated_at`. | Tiêu đề tự lấy 80 ký tự đầu của tin nhắn đầu tiên. |
| *SDK Session Tables* | Bảng nội bộ của `openai-agents` (`SQLiteSession`). | Lưu toàn bộ tin nhắn user/assistant và tool call. |
| `documents` | Lưu metadata tài liệu, `status`, `overview`, `chunk_count`, `error`. | `status` chỉ nhận `processing`, `ready`, `failed`, `deleting`. |
| `chunks` | Lưu `text`, `refs_json`, `embedding` (BLOB `float32`), `embedding_dim`. | Khóa ngoại `ON DELETE CASCADE` tới `documents`. |
| `document_jobs` | Hàng đợi bền vững cho `ingest`, `reindex`, `delete`. | Có unique partial index tránh trùng job `reindex`. |

### 6.2 Snapshot trong RAM và cơ chế Reindex

- Vì vector embedding đã lưu sẵn dưới dạng nhị phân (`BLOB`) trong bảng `chunks`, khi khởi động lại ứng dụng chỉ cần đọc SQLite để dựng lại `IndexSnapshot` (BM25 + ma trận numpy read-only) trong vài mili-giây mà **không gọi lại model Embedding**.
- Nếu đổi model embedding và thay biến môi trường `EMBEDDING_SIGNATURE`, hệ thống tự phát hiện lệch chữ ký và xếp hàng job `reindex` cho các tài liệu cũ.
- `src/migration.py` hỗ trợ import một lần (không ghi đè) dữ liệu JSON cũ (`data/corpus/corpus.json`, `data/history/chat_history.json`) nếu tồn tại.

---

## 7. Bản đồ mã nguồn và API

### 7.1 Cần sửa gì thì mở file nào

| Mục đích | File cần xem |
|---|---|
| Thêm/sửa route HTTP, luồng SSE, khởi tạo service | `src/main.py` |
| Chỉnh URL model, giới hạn upload, timeout, tham số RAG | `src/config.py` |
| Sửa prompt hệ thống của Agent hoặc 2 tool RAG | `src/agent.py` |
| Sửa cách gọi HTTP tới LLM / Embedding / Reranker | `src/model_clients.py` |
| Sửa cách tìm kiếm BM25 / Cosine / RRF / Rerank | `src/rag.py` |
| Sửa quy trình chạy nền, retry, tiến độ `%`, publication | `src/jobs.py` |
| Sửa validate upload, danh sách MIME type, xóa file | `src/documents.py` |
| Sửa OCR, DPI, ngôn ngữ LiteParse, cỡ chunk | `src/parse_worker.py`, `src/parser.py` |
| Sửa schema SQLite hoặc transaction | `src/database.py` |
| Sửa lịch sử hội thoại, cắt ngữ cảnh, `TransactionalSession` | `src/sessions.py` |
| Sửa giao diện web, thanh tiến trình, hiển thị Markdown | `src/templates/index.html`, `src/static/script.js`, `src/static/style.css` |

### 7.2 Danh sách API

| Method & Endpoint | Mã trả về | Chức năng |
|---|---:|---|
| `GET /` | `200` | Trả trang giao diện web chính. |
| `POST /api/sessions` | `201` | Tạo cuộc trò chuyện mới. |
| `GET /api/sessions` | `200` | Liệt kê danh sách cuộc trò chuyện (mới nhất trước). |
| `PATCH /api/sessions/{id}` | `200` | Đổi tên cuộc trò chuyện. |
| `GET /api/sessions/{id}/messages` | `200` | Lấy lịch sử tin nhắn hiển thị (chỉ các cặp user–assistant hoàn chỉnh). |
| `DELETE /api/sessions/{id}` | `204` | Dừng run đang chạy (nếu có) rồi xóa session và lịch sử. |
| `POST /api/sessions/{id}/chat` | `200` (SSE) | Chạy Agent và stream sự kiện `start`, `status`, `delta`, `done`/`cancelled`/`error`. |
| `POST /api/sessions/{id}/stop` | `200` | Hủy lượt đang sinh chữ của session được chọn. |
| `POST /api/documents` | `202` | Upload tài liệu, lưu bền vững và đưa vào hàng đợi `ingest`. |
| `GET /api/documents` | `200` | Liệt kê tài liệu kèm `progress` và `stage` cho file đang `processing`. |
| `GET /api/documents/{id}/download` | `200` | Tải lại file gốc từ `data/uploads/`. |
| `POST /api/documents/{id}/retry` | `202` | Đưa tài liệu `failed` vào hàng đợi xử lý lại. |
| `DELETE /api/documents/{id}` | `202` | Lên lịch xóa tài liệu an toàn. |

---

## 8. Hướng dẫn vận hành (GPU mặc định và CPU-only)

### 8.1 Chuẩn bị chung (dùng cho cả GPU lẫn CPU)

1. Cài công cụ hệ thống (Fedora/RHEL — với Ubuntu thay `dnf` bằng `apt`):

```bash
sudo dnf install -y libreoffice ImageMagick tesseract tesseract-langpack-eng tesseract-langpack-vie
```

2. Tạo môi trường ảo `.venv` (Python 3.12) bằng `uv` và tải sẵn tokenizer `BAAI/bge-m3` *(bắt buộc vì `parse_worker.py` chạy với `HF_HUB_OFFLINE=1`)*:

```bash
uv sync --group dev
.venv/bin/python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('BAAI/bge-m3')"
```

### 8.2 Chế độ mặc định — Có GPU NVIDIA (≥ 6 GB VRAM)

Sử dụng file gốc `docker-compose.yaml` (image `ghcr.io/ggml-org/llama.cpp:server-cuda13`, yêu cầu NVIDIA Driver + NVIDIA Container Toolkit):

- Đặt 4 file model vào `models/`: `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`, `mtp-gemma-4-E4B-it.gguf`, `bge-m3-Q8_0.gguf`, `bge-reranker-v2-m3-Q8_0.gguf`.
- Khởi động model services và ứng dụng:

```bash
docker compose up -d
.venv/bin/uvicorn src.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### 8.3 Chế độ CPU-only — Máy không có GPU NVIDIA

Dành cho laptop/PC chỉ có CPU (có AVX2) và RAM ≥ 16 GB. Cấu hình nằm tại `docker-compose.cpu.yaml` (dùng image CPU `ghcr.io/ggml-org/llama.cpp:server`, bỏ cấu hình NVIDIA, giữ `--threads 4`, `--parallel 1`, `--ctx-size 20480`, KV cache `q8_0`, `--ubatch-size 2048`).

**Bộ 3 model nhẹ trong `models/` (~2,8 GB ổ đĩa, chiếm ~2,2 GiB RAM khi chạy):**

| Vai trò | File `.gguf` | Dung lượng | RAM đo thực tế |
|---|---|---:|---:|
| LLM (`:8080`) | `qwen2.5-3b-instruct-q4_k_m.gguf` | 2,0 GB | ~1,67 GiB |
| Embedding (`:8081`) | `bge-m3-Q4_K_M.gguf` | 418 MB | ~275 MiB |
| Reranker (`:8082`) | `bge-reranker-v2-m3-Q4_K_M.gguf` | 419 MB | ~278 MiB |

**Lưu ý cấu hình `src/config.py` cho CPU:**
- `http_read_timeout = 240.0`: tránh bị ngắt kết nối khi CPU đọc prompt dài.
- `max_context_chars = 6_000`: giới hạn độ dài văn bản gửi cho bước tạo *overview* để chạy trong ~1–1,5 phút (không ảnh hưởng đến toàn bộ chunks được embed cho RAG).

**Lệnh bật, kiểm tra sức khỏe và tắt:**

```bash
# 1. Bật 3 model CPU
docker compose -f docker-compose.cpu.yaml up -d

# 2. Kiểm tra 3 cổng trả về {"status":"ok"}
curl -fsS http://127.0.0.1:8080/health && echo ""
curl -fsS http://127.0.0.1:8081/health && echo ""
curl -fsS http://127.0.0.1:8082/health && echo ""

# 3. Chạy Web UI tại http://127.0.0.1:8000
.venv/bin/uvicorn src.main:app --host 127.0.0.1 --port 8000 --workers 1

# 4. Tắt 3 container khi không dùng
docker compose -f docker-compose.cpu.yaml down
```

### 8.4 Kiểm thử

```bash
# Bộ test đơn vị (không cần Docker hay model)
.venv/bin/pytest -q

# Bỏ qua test JS nếu máy chưa cài Node.js
.venv/bin/pytest -q --ignore=tests/test_ui_assets.py

# Test tích hợp với model đang chạy (opt-in)
RUN_LIVE_MODEL_TESTS=1 .venv/bin/pytest -m live_model -q

# Test tích hợp LiteParse/OCR (opt-in)
RUN_PARSE_INTEGRATION=1 .venv/bin/pytest -m parse_integration -q
```

---

## 9. Sổ tay Debug — Các lỗi thực tế thường gặp

| Triệu chứng | Nguyên nhân phổ biến | Cách kiểm tra & khắc phục |
|---|---|---|
| `docker compose up` báo lỗi driver `nvidia` | Máy không có GPU NVIDIA nhưng chạy nhầm `docker-compose.yaml` mặc định. | Dùng `docker compose -f docker-compose.cpu.yaml up -d`. |
| Tài liệu báo `failed: model service returned HTTP 500` ở bước tạo vector | `--ubatch-size` của `embed` nhỏ hơn cỡ chunk (1.024 token + special token = 1.025 token). | Kiểm tra `docker logs --tail 30 embed`; đảm bảo `--ubatch-size 2048` cho cả `embed` và `rerank`. |
| Nhắn tin chat rất lâu không thấy phản hồi | Job nền tạo overview cho file dài đang chiếm slot duy nhất (`--parallel 1`) của `llm`, hoặc bị timeout rồi retry liên tục. | Kiểm tra `docker logs --tail 30 llm` và `GET /api/documents`; giảm `max_context_chars` và tăng `http_read_timeout` trong `src/config.py`. |
| `parse_worker` lỗi không tải được tokenizer | Chưa tải cache `BAAI/bge-m3` trước khi chạy (worker bật `HF_HUB_OFFLINE=1`). | Chạy lại `.venv/bin/python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('BAAI/bge-m3')"`. |
| CPU chạm 100% và máy nóng/lag khi chạy CPU-only | Container đặt quá nhiều luồng (`--threads-batch 8` trên máy 8 luồng). | Giữ `--threads 4` (không dùng `--threads-batch 8`) trong `docker-compose.cpu.yaml` để CPU ổn định quanh ~50–60%. |
| Tóm tắt tài liệu thiếu ý các trang sau | `get_document_overviews` chỉ đọc bản tóm tắt sinh từ `max_context_chars` ký tự đầu. | Với câu hỏi cụ thể, hỏi trực tiếp chi tiết để Agent gọi `search_documents` (tìm trên 100% chunks của tài liệu). |
| `pytest` lỗi 6 bài ở `tests/test_ui_assets.py` | Máy chưa cài `node` (chỉ ảnh hưởng test JS, không ảnh hưởng chạy app). | Cài Node.js hoặc chạy `.venv/bin/pytest -q --ignore=tests/test_ui_assets.py`. |
