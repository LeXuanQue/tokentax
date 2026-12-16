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
```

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
