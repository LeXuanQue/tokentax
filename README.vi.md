# tokentax — Hướng dẫn tiếng Việt

**Đo lường và giảm "thuế token" cho tiếng Việt khi dùng ChatGPT (GPT), Gemini và Claude.**

---

## 1. Cài đặt nhanh (1 lệnh)

```bash
# Bản gọn (0 thư viện ngoài: dùng ngay demo, optimize, rag, cache-check, price, route, đếm token Gemini/Claude)
pip install "git+https://github.com/LeXuanQue/tokentax.git"

# Bản đầy đủ (thêm tiktoken cho GPT offline, Hugging Face, OpenAI SDK & Anthropic SDK)
pip install "tokentax[all] @ git+https://github.com/LeXuanQue/tokentax.git"
```

*(Nếu dùng Windows với venv riêng: `python -m venv F:\venvs\tokentax` rồi `F:\venvs\tokentax\Scripts\Activate.ps1` trước khi chạy `pip install`.)*

---

## 2. Chạy thử ngay không cần API key

```bash
tokentax demo
```

Lệnh này chạy hoàn toàn offline trên dữ liệu tiếng Việt mẫu để hiển thị mức tiết kiệm của:
1. Tối ưu đầu vào (`optimize`)
2. Cắt tỉa ngữ cảnh RAG (`rag`)
3. Kiểm tra lỗi vỡ prompt cache (`cache-check`)
4. Xếp hạng model rẻ nhất tính theo 1 triệu từ tiếng Việt (`route`)

---

## 3. Các lệnh dùng hằng ngày

```bash
# 1. Làm sạch & nén prompt tiếng Việt (hỗ trợ trực tiếp --text hoặc file hoặc stdin)
tokentax optimize --text "QUYẾT ĐỊNH VỀ VIỆC  BAN HÀNH…" --normalize-caps --stats
tokentax optimize prompt.txt --normalize-caps --compact-json -o prompt.clean.txt

# 2. Lọc tài liệu RAG tiếng Việt cho gọn trong ngân sách token
tokentax rag docs/*.txt --query "chính sách bảo hành hoàn tiền" --max-tokens 600 --stats
tokentax rag docs/*.txt --query "chính sách bảo hành hoàn tiền" --max-tokens 600 -o context.txt

# 3. Kiểm tra system prompt có dữ liệu động làm vỡ KV cache (mất giảm giá tới 95%) không
tokentax cache-check system_prompt.txt
tokentax cache-check --text "request_id=99 Bạn là trợ lý CSKH."

# 4. Xem giá thực tế theo 1M từ tiếng Việt & chọn model rẻ nhất (theo USD hoặc VNĐ)
tokentax price --lang vie_Latn --providers openai google anthropic deepseek
tokentax route --lang vie_Latn --cache-hit 0.5 --input-ratio 3 --output-ratio 1 --currency VND --fx-rate 25000 --top 3

# 5. Đếm token & tính chi phí một request (vd. DeepSeek), tách cache-hit / cache-miss / output
tokentax cost prompt.txt --model deepseek-flash --output-tokens 300 --cache-hit 0.5
tokentax cost --text "Xin chào" --model deepseek-flash --off-peak   # giờ thấp điểm = 50% giá
```

> DeepSeek không có API đếm token, nên số token trước khi gọi là **ước lượng** bằng tokenizer cục bộ.
> Sau khi gọi thật, số chính xác nằm ở `Completion.input_tokens`, `output_tokens` và
> `cached_input_tokens`; đưa vào `tokentax.pricing.compute_cost` để ra chi phí. Giá DeepSeek đi kèm
> là giá **giờ cao điểm** (USD) lấy từ trang giá của DeepSeek; giá có thể đổi, hãy đối chiếu và
> ghi đè bằng `--prices my_prices.json` khi cần.

---

## 4. Hỏi-đáp tiếng Việt tối ưu cho Claude Opus 5.5, Gemini 4 Neon & GPT

Các model suy luận mới (`claude-opus-5-5`, `claude-sonnet-5-5`, `gemini-4-neon`) bật thinking mặc định và tính token thinking theo giá output. Kết hợp `--effort low` + `--style concise` + `--max-context-tokens` giúp giảm mạnh cả input lẫn output mà vẫn giữ **100% tiếng Việt**:

```bash
# Xem trước prompt đã tối ưu (không tốn tiền API)
tokentax ask "Thời hạn bảo hành là bao lâu?" --context policy.txt --max-context-tokens 600 --dry-run

# Hỏi Gemini 4 Neon
export GEMINI_API_KEY="your-key"
tokentax ask "Thời hạn bảo hành là bao lâu?" --context policy.txt --max-context-tokens 600 \
  --provider gemini --model gemini-4-neon --effort low --stats

# Hỏi Claude Opus 5.5
export ANTHROPIC_API_KEY="your-key"
tokentax ask "Thời hạn bảo hành là bao lâu?" --context policy.txt --max-context-tokens 600 \
  --provider anthropic --model claude-opus-5-5 --effort low --stats
```

---

## 5. Nhúng vào Python chỉ trong 3 dòng

Xem script mẫu chạy được ngay không cần API key tại [`examples/vietnamese_quickstart.py`](examples/vietnamese_quickstart.py).

```python
from tokentax import connect

client = connect("gemini-4-neon", provider="gemini", effort="low", output_style="concise")
reply = client.ask("Thời hạn bảo hành?", context=chunks, max_context_tokens=600)
print(reply.text, client.stats)
```

---

## 6. Tự động tối ưu cho app có sẵn (chỉ thêm 1 dòng)

**Vấn đề.** App của bạn đã gọi OpenAI hoặc Claude bằng tiếng Việt, và một phần dữ liệu gửi đi bị
lãng phí: dấu tiếng Việt lưu rời (NFD), ký tự vô hình, nhiều khoảng trắng liên tiếp, dấu câu
"kiểu Word". Nhìn trên màn hình thì giống hệt nhưng tốn thêm token (xem bảng NFD trong
[README tiếng Anh](README.md#results-the-hidden-cost-of-nfd-text): tiếng Việt NFD tốn thêm
92% đến 170% token ở GPT-4, GPT-4o và Llama-3.1; riêng Qwen3 tự chuẩn hoá nên không bị). Sửa tay ở từng chỗ gọi API vừa mệt vừa dễ quên.

**Cách xử lý.**

```python
import tokentax.auto

tokentax.auto.enable()  # gọi 1 lần khi app khởi động
```

Từ lúc đó, mọi request chat tới OpenAI và Anthropic được làm sạch ngay trước khi rời khỏi tiến
trình của bạn. Code, client và prompt hiện có giữ nguyên; client tạo trước hay sau lệnh trên đều
được áp dụng.

Chạy thử không cần API key (dùng server giả trong bộ nhớ, chỉ in ra thứ sẽ được gửi):

```bash
pip install "tokentax[llm]"
python examples/auto_quickstart.py
# UTF-8 bytes sent without tokentax.auto: 49
# UTF-8 bytes sent with    tokentax.auto: 38
# Same visible text: True
```

### Nó thay đổi gì

| Việc làm sạch | Mặc định | Ví dụ |
|---|---|---|
| Dấu rời thành dấu liền (NFC) | bật | `e` + `◌̂` + `◌̣` thành `ệ` |
| Bỏ ký tự vô hình (zero-width space, BOM, soft hyphen) | bật | `bảo​hành` thành `bảohành` |
| Gộp khoảng trắng thừa, dòng trống lặp | bật | `a    b` thành `a b` |
| Dấu câu kiểu Word thành ASCII (`“ ” ‘ ’ – — …`) | bật | `…` thành `...` |
| Dòng IN HOA TOÀN BỘ thành chữ thường đầu câu | **tắt** (`normalize_caps=True`) | `ĐIỀU KHOẢN CHUNG` thành `Điều khoản chung` |
| Mảng JSON phẳng thành TSV nếu ngắn hơn | **tắt** (`compact_json=True`) | |
| Thêm câu "trả lời ngắn gọn bằng tiếng Việt" vào system prompt | **tắt** (`output_style=...`) | |

Không dịch, không viết lại từ ngữ của bạn; khối code trong ``` được giữ nguyên.

Chỉ đụng vào nội dung `system`, `developer` và `user`. Tin nhắn assistant/tool, ảnh, định nghĩa
tool và mọi tham số khác giữ nguyên, và dữ liệu của bạn không bị sửa tại chỗ.

### Tùy chọn

```python
tokentax.auto.enable(
    output_style="concise",  # "concise" | "bullets" | "json" | "direct"
    normalize_punctuation=True,  # đặt False với văn bản pháp lý cần giữ nguyên "—" và "…"
    normalize_caps=False,
    compact_json=False,
    counter=tokentax.load_counter("tiktoken:o200k_base"),  # để stats() đếm token thật
)
print(tokentax.auto.stats())  # số lần gọi, token trước/sau, số lần gặp chữ NFD
tokentax.auto.disable()  # trả SDK về nguyên trạng
```

### Nên biết

- **Mức tiết kiệm phụ thuộc dữ liệu.** Hiệu quả lớn nhất với chữ NFD và input phình to. Văn bản
  đã chuẩn NFC và gọn thì gần như không tiết kiệm được gì, và cũng không mất gì.
- **Nó không tự làm câu trả lời ngắn lại.** Chỉ `output_style` làm việc đó, và nó thêm một câu
  vào input, nên khi bật `output_style` thì `stats()` có thể cho thấy token input *tăng*; phần
  tiết kiệm nằm ở output và `stats()` không đo phần này.
- **Phải tự bật, an toàn khi để nguyên.** Không có gì bị patch lúc cài đặt hay import. Nếu việc
  tối ưu lỗi, request gốc vẫn được gửi đi và có cảnh báo ghi vào logger `tokentax.auto`. Lỗi từ
  chính SDK không bị che.
- **Công tắc tắt khẩn cấp.** Đặt `TOKENTAX_DISABLE=1` để tắt mà không cần sửa code, kể cả khi
  `enable()` đã được gọi.
- **Phạm vi.** `openai` `chat.completions.create` và `anthropic` `messages.create`, đồng bộ lẫn
  bất đồng bộ. Các nhà cung cấp tương thích OpenAI dùng qua OpenAI SDK (Gemini, DeepSeek,
  OpenRouter, Ollama) cũng được áp dụng. Responses API, helper streaming và namespace `beta`
  thì chưa.
- **Nhiều worker** (gunicorn, uvicorn) thì mỗi tiến trình cần gọi `enable()`: đặt nó trong module
  mà mọi worker đều import.
- **Hãy kiểm tra chất lượng trên dữ liệu của bạn.** Đổi dấu câu hoặc chữ IN HOA có thể làm thay
  đổi câu chữ chính xác. Dùng `tokentax strategies` để đo độ chính xác trước và sau.
