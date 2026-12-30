# 📘 Nhánh 1: Natural Language Processing (NLP) & Large Language Models (LLMs)

**Vị trí trên cây:** Nhánh 1 (`Level 2 → Level 4`).  
**Điều kiện tiên quyết:** Đã hoàn thành [00-foundations](../00-foundations/README.md) (`Level 0` và `Level 1`).

---

## 🧭 Toàn Cảnh Chu Trình Một Mô Hình Ngôn Ngữ (6 Giai Đoạn)

Để bạn luôn biết mỗi kỹ thuật trong bài đang nằm ở đâu và giải quyết khâu nào, hãy giữ sơ đồ 6 giai đoạn này làm bản đồ dẫn đường xuyên suốt cả học phần:

```text
[1. Tiền xử lý]   ──▶  [2. Xử lý chuỗi]      ──▶  [3. Loss & Học]       ──▶  [4. Backward]
(BPE, Embedding)       (RNN/LSTM, Attention)      (Softmax, Calibration)     (TBPTT, Backprop)
                                                                                    │
[6. Chạy thật (Inference)]  ◀──────────────────────  [5. Tinh chỉnh & VRAM]  ◀──────┘
(KV Cache, Sampling, Quantization)                   (Adam, LoRA)
```

---

## 🌲 Cấu Trúc Cây Của Nhánh 1

```text
01-nlp-and-llm
├── LEVEL 2: Biểu Diễn Văn Bản & Mô Hình Chuỗi (Giai đoạn 1, 2 & 4)
│   ├── L2.1: Tokenization (Byte-level BPE) & Embeddings
│   ├── L2.2: RNN & LSTM — Giải cứu trí nhớ chuỗi dài                  [🔓 Câu 6]
│   └── L2.3: BPTT & Truncated BPTT (TBPTT) — Kiểm soát VRAM chuỗi dài [🔓 Câu 2]
│
├── LEVEL 3: Kiến Trúc Transformer (Giai đoạn 2 — Cốt lõi mọi LLM)
│   ├── L3.1: Scaled Dot-Product Attention (1/√d)                      [🔓 Câu 5]
│   ├── L3.2: Multi-Head Attention, Positional Encoding & Causal Mask
│   └── L3.3: Một Transformer Block hoàn chỉnh
│
└── LEVEL 4: Huấn Luyện, Fine-Tuning & Triển Khai (Giai đoạn 3, 5 & 6)
    ├── L4.1: Next-Token Prediction, Label Smoothing & Calibration      [🔓 Câu 1]
    ├── L4.2: Fine-tuning & LoRA — Giải phẫu bộ nhớ VRAM               [🔓 Câu 4]
    └── L4.3: LLM Inference & Serving (KV Cache, Sampling, Quantization)
```

---

## 🌿 LEVEL 2: Biểu Diễn Văn Bản & Mô Hình Chuỗi

### L2.1: Tokenization (Byte-level BPE) & Embeddings

**Vị trí trong chu trình:** Giai đoạn 1 (Tiền xử lý đầu vào), đồng thời quyết định kích thước bảng dự đoán ở Giai đoạn 3 (đầu ra Softmax).

**Vấn đề thực tế nếu chưa có BPE:** Mạng Neural chỉ nhận số thực, không hiểu chữ viết. Nếu bạn cắt câu theo từng từ nguyên vẹn, bộ từ điển tiếng Anh cộng tiếng Việt và mã nguồn sẽ phình lên hàng triệu từ; chỉ cần người dùng gõ một từ mới như `"ChatGPT-5"` hay `"unbelievably"` là mô hình bó tay báo ký tự lạ (`<UNK>`) và mất sạch thông tin. Ngược lại, nếu cắt vụn theo từng chữ cái, một đoạn văn 50 từ sẽ dài thành 250 bước, khiến mạng xử lý rất chậm và khó ghép nghĩa.

**Giải pháp (Byte-level BPE) hoạt động thế nào:** Mọi văn bản UTF-8 trên máy tính đều được lưu bằng chuỗi các byte, và 1 byte (8 bit) chỉ có đúng $2^8 = 256$ giá trị từ 0 đến 255. Vì vậy các LLM hiện đại (GPT, Llama, Qwen) luôn nạp sẵn trọn bộ **256 byte gốc** làm 256 mục nền đầu tiên của từ điển. Nhờ 256 mục nền này, Tokenizer không bao giờ gặp lỗi ký tự lạ.

Sau đó, thuật toán BPE quét kho văn bản huấn luyện và gộp dần các cặp hay đi cạnh nhau thành mảnh từ phổ biến (subword). Giả sử trên một kho văn bản tí hon chỉ có 4 từ `"low low lower lowest"` (7 chữ cái `l, o, w, e, r, s, t` đã nằm sẵn trong 256 byte nền):

1. Tách các từ thành từng ký tự: `l o w`, `l o w`, `l o w e r`, `l o w e s t`.
2. Vòng 1: cặp `(l, o)` xuất hiện trong cả 4 từ (4 lần, nhiều nhất), nên được gộp thành mảnh `lo` và thêm vào mục thứ 257 của từ điển.
3. Vòng 2: cặp `(lo, w)` cũng xuất hiện 4 lần, được gộp thành `low` (mục thứ 258).
4. Quá trình lặp lại cho tới khi tổng số mục trong từ điển (`vocab_size = V`) chạm đúng mốc lập trình viên đặt sẵn: đời cũ (GPT-2, GPT-3) chọn `V = 50,000`, đời mới đa ngôn ngữ (GPT-4o, Llama-3, Qwen) chọn `V = 128,000`.

Ngoài đời thực trên hàng trăm tỷ từ Internet, mảnh `lo` được đếm trên tất cả mọi từ chứa nó và **dùng chung** để lắp ráp hàng loạt từ khác nhau: `"lobby"` tách thành `["lo", "bby"]`, `"slope"` thành `["s", "lo", "pe"]`. Sau bước này, câu `"Mèo ăn cá"` biến thành dãy số nguyên `token_ids = [12, 85, 304]` có `shape = (3,)`.

**Vai trò của Embedding Layer ở ngay bước kế tiếp:** Các số `12`, `85`, `304` mới chỉ là số thứ tự vô nghĩa (ID `304` không hề "lớn hơn" ID `12`). Do đó ta cho chúng đi qua bảng tra cứu **Embedding** `E` có kích thước `(V, d)` để biến mỗi ID thành một vector ngữ nghĩa dài `d` số (thường `d = 768` hoặc `4096`):

```text
ID 12 ("Mèo")  ──▶  [ 0.8,  0.9, -0.1,  0.2]
ID 85 ("ăn")   ──▶  [-0.3,  0.1,  0.7,  0.5]
ID 304 ("cá")  ──▶  [ 0.7,  0.8,  0.2, -0.4]
```

Đầu ra của Giai đoạn 1 là ma trận `X` có `shape = (3, 4)` sẵn sàng đưa vào mạng ở Giai đoạn 2. Chính bảng `E` cũng được cập nhật bằng Backpropagation trong lúc học, nên vector của `"Mèo"` và `"Chó"` tự động dịch chuyển lại gần nhau. Đồng thời, `vocab_size = V` cũng chính là số lớp đầu ra ở Giai đoạn 3: LLM thực chất là một bài phân loại đa lớp khổng lồ với `V = 50,000` (hoặc `128,000`) lớp ở mỗi vị trí từ.

---

### L2.2: RNN & LSTM — Giải Cứu Trí Nhớ Chuỗi Dài

**Vị trí trong chu trình:** Giai đoạn 2 (Xử lý chuỗi ở pha Forward) và Giai đoạn 4 (Truyền đạo hàm ngược ở pha Backward).

#### 1. Vấn đề của RNN trong một câu văn thật

RNN đọc câu từ trái sang phải giống hàm `Array.reduce()`, vừa đọc vừa cập nhật biến bộ nhớ chung $h_t$:

$$h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$$

> Chú thích ký hiệu
> - **$t$**: vị trí từ hiện tại đang đọc trong câu ($t = 1$ là từ đầu tiên).
> - **$h_t$**: trạng thái ẩn (bộ nhớ mới) sau khi đọc xong từ thứ $t$.
> - **$h_{t-1}$**: trạng thái ẩn (bộ nhớ cũ) mang từ bước trước sang ($h_0$ ban đầu toàn số 0).
> - **$x_t$**: vector Embedding của từ thứ $t$ từ mục `L2.1`.
> - **$W_h$**: ma trận trọng số nhân với bộ nhớ cũ $h_{t-1}$.
> - **$W_x$**: ma trận trọng số nhân với từ mới $x_t$.
> - **$b$**: độ lệch (bias); **$\tanh$**: hàm kích hoạt ép giá trị về $(-1, +1)$.

Ví dụ thế số lần đầu cho một bước đơn giản với $\textcolor{#059669}{W_h = 0.5}$, $\textcolor{#2563eb}{h_{t-1} = 0.8}$, $\textcolor{#059669}{W_x = 1.0}$, $\textcolor{#c26d0a}{x_t = 0.6}$ và $b = 0$:

$$h_t = \tanh(\textcolor{#059669}{0.5} \cdot \textcolor{#2563eb}{0.8} + \textcolor{#059669}{1.0} \cdot \textcolor{#c26d0a}{0.6} + 0) = \tanh(1.0) \approx 0.76$$

Bây giờ hãy xem RNN bị gãy ở đâu trên một câu tiếng Việt có mệnh đề phụ dài 20 từ: *"Con mèo [mà hôm qua tôi mới mua ở ngoài chợ gần công viên...] đang ..."*. Để đoán đúng từ tiếp theo là `"ngủ"` (chứ không phải `"lái xe"`), mạng phải nối được thông tin từ chữ `"Con mèo"` ở bước 1 tới bước 21. Nhưng ở **Giai đoạn 4 (Backward)**, muốn truyền lỗi từ bước 21 ngược về bước 1, Chain Rule phải nhân lặp lại 20 lần ma trận $W_h$ và đạo hàm $\tanh' \le 1$. Nếu mỗi bước có hệ số nhân trung bình 0.5, gradient về tới `"Con mèo"` chỉ còn $0.5^{20} \approx 0.00000095 \approx 0$ (**Vanishing Gradient**). RNN gần như mù tịt với đầu câu dài.

#### 2. Giải pháp LSTM chạy trên đúng câu văn đó (Before → After)

LSTM tách riêng một băng chuyền trí nhớ dài hạn gọi là **Cell State ($c_t$)** chạy song song với $h_t$, và điều khiển nó bằng ba cổng (Gates) nhận giá trị từ 0 đến 1 qua hàm Sigmoid: **Forget Gate ($f_t$)** quyết định giữ bao nhiêu ký ức cũ, **Input Gate ($i_t$)** quyết định nạp thêm bao nhiêu thông tin mới, và **Output Gate ($o_t$)** lọc phần cần xuất ra thành $h_t = o_t \odot \tanh(c_t)$.

Cốt lõi chống Vanishing Gradient nằm ở phép **cập nhật cộng** trên Cell State:

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

> Chú thích ký hiệu
> - **$c_t$**: bộ nhớ dài hạn mới tại bước $t$.
> - **$c_{t-1}$**: bộ nhớ dài hạn cũ từ bước $t - 1$.
> - **$f_t$**: cổng Quên (Forget Gate), giá trị trong $(0, 1)$.
> - **$i_t$**: cổng Ghi (Input Gate), giá trị trong $(0, 1)$.
> - **$\tilde{c}_t$**: ứng viên thông tin mới vừa tạo từ $x_t$ và $h_{t-1}$.
> - **$\odot$**: phép nhân từng phần tử cùng vị trí (element-wise).

Áp dụng ngay vào đúng câu *"Con mèo [mà hôm qua tôi mua...] đang ngủ"*: khi đọc qua 20 từ mệnh đề phụ ở giữa, LSTM học đặt $\textcolor{#059669}{f_t = 0.99}$ (giữ nguyên ký ức cũ $\textcolor{#2563eb}{c_{t-1} = 2.0}$) và $\textcolor{#c26d0a}{i_t = 0.01}$ (ít nạp nhiễu mới $\textcolor{#be123c}{\tilde{c}_t = 0.5}$):

$$c_t = \textcolor{#059669}{0.99} \cdot \textcolor{#2563eb}{2.0} + \textcolor{#c26d0a}{0.01} \cdot \textcolor{#be123c}{0.5} = 1.98 + 0.005 = 1.985$$

So sánh trực tiếp kết quả ở Giai đoạn 4 (Backward) sau 20 bước: ở RNN thuần, gradient tụt về $0.5^{20} \approx 0$; còn ở LSTM, đạo hàm trực tiếp $\frac{\partial c_t}{\partial c_{t-1}} \approx f_t = 0.99$, nên sau 20 bước gradient vẫn còn $0.99^{20} \approx \mathbf{0.82}$ — tín hiệu học chảy thông suốt về tận chữ `"Con mèo"`. Đây là nền tảng cho các hệ thống nhận dạng giọng nói, dịch máy và dự báo chuỗi thời gian trước kỷ nguyên Transformer.

🔓 **Checkpoint — Câu 6 (NLP - Difficult):**
> *In an LSTM-based language model, which architectural feature is crucial to prevent gradient vanishing across long time spans?*  
> **Đáp án B:** **The additive cell-state update, regulated by forget and input gates.**

---

### L2.3: BPTT & Truncated BPTT (TBPTT)

**Vị trí trong chu trình:** Giai đoạn 4 (Backward pass khi huấn luyện trên văn bản rất dài).

**Vấn đề thực tế:** Giả sử bạn huấn luyện mô hình chuỗi trên một cuốn tiểu thuyết dài 50,000 token. Nhớ lại `L1.3`, để chạy `loss.backward()`, GPU bắt buộc phải lưu toàn bộ trạng thái trung gian (activations) của pha Forward. Nếu chạy xuôi hết 50,000 bước rồi mới Backward (Full BPTT), GPU sẽ lập tức báo lỗi tràn bộ nhớ (Out-Of-Memory) ngay ở bước đầu tiên, và phải đợi rất lâu mới cập nhật trọng số được một lần.

**Giải pháp (TBPTT) trong vòng lặp thực tế:** Ta cắt cuốn sách 50,000 token thành các khúc ngắn (chunk) dài `64` token. Khi chuyển từ khúc 1 sang khúc 2, ta vẫn mang giá trị của `(h, c)` sang để giữ ngữ cảnh câu chuyện ở pha Forward, nhưng gọi `.detach()` để chặt đứt lịch sử tính toán ở ranh giới khúc:

```python
h, c = model.init_hidden(batch_size)

for chunk_x, chunk_y in split_into_chunks(long_text, chunk_len=64):
    # Giữ nguyên con số trong (h, c) để không mất ngữ cảnh đọc truyện,
    # nhưng .detach() buộc backward() dừng lại ngay tại ranh giới khúc này.
    h, c = h.detach(), c.detach()

    logits, (h, c) = model(chunk_x, (h, c))
    loss = criterion(logits, chunk_y)
    optimizer.zero_grad()
    loss.backward()   # Chỉ tốn VRAM cho 64 bước thay vì 50,000 bước
    optimizer.step()
```

**Đánh đổi (Before → After):** VRAM giảm gần 800 lần và trọng số được cập nhật sau mỗi 64 từ thay vì đợi hết sách. Tuy nhiên, hạn chế cốt lõi là **gradient bị chặn đứng tại ranh giới cắt**, nên mô hình không thể trực tiếp sửa trọng số để học các phụ thuộc dài hơn 64 bước thông qua đạo hàm, ngay cả khi hidden state vẫn được truyền tiếp.

🔓 **Checkpoint — Câu 2 (NLP - Standard):**
> *What is the main limitation introduced by truncated backpropagation through time (TBPTT)?*  
> **Đáp án C:** **Gradients are prevented from flowing across truncation boundaries, even if hidden states are carried forward.**

---

## 🌳 LEVEL 3: Kiến Trúc Transformer

RNN và LSTM bị một điểm nghẽn chí mạng ở Giai đoạn 2: phải đọc từng từ tuần tự từ trái sang phải (từ thứ 2 phải đợi từ thứ 1 tính xong), nên GPU không thể xử lý song song cả đoạn văn cùng lúc. Kiến trúc **Transformer** xóa bỏ hoàn toàn vòng lặp tuần tự bằng cơ chế **Self-Attention**, cho mọi từ nhìn trực tiếp vào nhau trong một bước nhân ma trận duy nhất.

### L3.1: Scaled Dot-Product Attention ($1/\sqrt{d_k}$)

**Vị trí trong chu trình:** Trung tâm của Giai đoạn 2 (Forward) và Giai đoạn 4 (Backward) trong mọi lớp Transformer.

Xét câu 4 từ `["Con", "mèo", "rất", "mập"]` ($T = 4$, mỗi từ dài $d_k = 64$ chiều). Từ đầu vào `X` (`shape = (4, 64)`), mỗi từ tạo ra ba vai trò: **Query ($Q$)** là câu hỏi đi tìm thông tin (từ `"mập"` tự hỏi ai đang mập), **Key ($K$)** là nhãn giới thiệu bản thân (từ `"mèo"` giơ biển danh từ động vật), và **Value ($V$)** là nội dung thực sự của từ đó.

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

> Chú thích ký hiệu
> - **$Q$** (Query): ma trận các vector "từ khóa đi tìm", kích thước $(T, d_k)$.
> - **$K$** (Key): ma trận các vector "nhãn giới thiệu", kích thước $(T, d_k)$; $K^T$ là chuyển vị có kích thước $(d_k, T)$.
> - **$V$** (Value): ma trận các vector "nội dung thực sự", kích thước $(T, d_k)$.
> - **$T$**: số lượng token trong câu (ở ví dụ là 4).
> - **$d_k$**: số chiều của mỗi vector Query và Key (ở ví dụ là 64).

**Kịch bản lỗi thực tế nếu KHÔNG chia cho $\sqrt{d_k}$ (Before):** Ở Giai đoạn 2, phép nhân `Q @ K.T` tính Dot Product giữa mọi cặp từ trên 64 chiều. Như đã biết ở `L0.4`, cộng 64 số ngẫu nhiên làm điểm số phình to cỡ $\sqrt{64} = 8$ lần; hàng điểm chú ý của từ `"mập"` dễ vọt lên `[0, 24, 8, -4]`. Khi đưa thẳng hàng điểm quá lớn này vào Softmax ở giữa mạng (không có Cross-Entropy ngay sau để triệt tiêu như ở `L1.4`), ta nhận được xác suất cực đoan `[0%, 99.99999%, 0.00001%, 0%]`. Ở Giai đoạn 4 (Backward), đạo hàm Softmax $p(1 - p) \approx 0.0000001 \approx 0$ khiến gradient chết ngắc và tầng Attention ngừng học.

**Khi lắp phép chia $\sqrt{d_k} = \sqrt{64} = 8$ vào (After):** Toàn bộ hàng điểm `[0, 24, 8, -4]` chia cho 8 thu gọn ngay về `[0.0, 3.0, 1.0, -0.5]`. Qua Softmax, từ `"mập"` chia sự chú ý mượt mà thành `[4%, 82%, 11%, 3%]` (dồn 82% vào `"mèo"` nhưng vẫn giữ gradient khỏe để tiếp tục học). Cuối cùng nhân với `V` để trộn 82% nội dung của `"mèo"` vào từ `"mập"`, tạo ra biểu diễn mới giàu ngữ cảnh.

```python
import math, torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)   # (B, T, T)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)                   # (B, T, T)
    return weights @ V                                    # (B, T, d_k)
```

🔓 **Checkpoint — Câu 5 (NLP - Standard):**
> *Why is the dot-product attention score scaled by $1/\sqrt{d}$?*  
> **Đáp án B:** **To prevent large dot products from pushing the softmax into very small gradients.**

---

### L3.2: Multi-Head Attention, Positional Encoding & Causal Mask

Ba mảnh ghép này vá nốt ba lỗ hổng còn lại của một lớp Self-Attention đơn lẻ ở Giai đoạn 2.

**Lỗ hổng 1 (Chỉ nhìn một góc độ) → Multi-Head Attention:** Nếu chỉ có 1 đầu Attention 512 chiều, một từ chỉ dồn sự chú ý vào một mối quan hệ chính. Bằng cách chẻ thành 8 đầu song song (mỗi đầu 64 chiều), cùng một lúc đầu 1 nối đại từ với chủ ngữ, đầu 2 nối động từ với tân ngữ, đầu 3 khớp cặp ngoặc `(` và `)` trong mã nguồn, rồi ghép tất cả lại thành 512 chiều.

**Lỗ hổng 2 (Mù thứ tự từ) → Positional Encoding:** Vì Self-Attention so sánh mọi cặp từ cùng lúc không theo trình tự, câu `"Chó cắn người"` và `"Người cắn chó"` có tập điểm giống hệt nhau. Ta khắc phục bằng cách cộng vector vị trí hoặc xoay vector $Q, K$ theo vị trí bằng **RoPE** (dùng trong Llama, Qwen, DeepSeek) để mô hình phân biệt rõ từ nào đứng trước, từ nào đứng sau.

**Lỗ hổng 3 (Nhìn trộm đáp án khi train) → Causal Mask:** Trong Giai đoạn 3 (Training) của mô hình sinh văn bản như GPT, ta đưa cả câu `"Con mèo rất mập"` vào GPU một lượt để tính song song. Nếu không che lại, khi đoán từ đứng sau `"mèo"`, mô hình sẽ nhìn trộm thẳng thấy chữ `"rất"` ở ngay cột bên cạnh → đạt 100% lúc học nhưng ra đời thực (khi chưa có từ tương lai) thì bó tay. Giải pháp là gán toàn bộ các ô tương lai (tam giác trên của ma trận `T × T`) bằng $-\infty$ trước Softmax; vì $e^{-\infty} = 0$, xác suất nhìn trộm tương lai bằng đúng 0%.

---

### L3.3: Một Transformer Block Hoàn Chỉnh

Một LLM thực tế như GPT hay Llama đơn giản là xếp chồng 32 đến 96 khối giống hệt nhau theo thứ tự Pre-Norm:

```text
x ──┬──▶ LayerNorm/RMSNorm ──▶ Multi-Head Self-Attention ──▶ (+) ──▶ h
    └──────────────────── (Đường tắt cộng Residual) ──────────┘

h ──┬──▶ LayerNorm/RMSNorm ──▶ MLP / FFN (mở rộng 4x rồi nén lại) ──▶ (+) ──▶ Output
    └──────────────────── (Đường tắt cộng Residual) ───────────────────────┘
```

Trong dòng chảy dữ liệu, Self-Attention làm nhiệm vụ **trao đổi thông tin giữa các từ**, MLP/FFN làm nhiệm vụ **xử lý phi tuyến sâu và lưu trữ tri thức trên từng từ**, LayerNorm/RMSNorm giữ biên độ số ổn định, còn đường tắt cộng Residual tạo đường cao tốc cho gradient ở Giai đoạn 4 giúp huấn luyện trơn tru mạng sâu hàng trăm tầng.

---

## 🚀 LEVEL 4: Huấn Luyện, Fine-Tuning & Triển Khai LLM

### L4.1: Next-Token Prediction, Label Smoothing & Calibration

**Vị trí trong chu trình:** Giai đoạn 3 (Tính Loss và cập nhật trong pha Pre-training hoặc Fine-tuning phân loại/dịch máy).

Ở đầu ra của tầng Transformer cuối cùng, mỗi vị trí từ đi qua một lớp Linear (LM Head) chiếu lên toàn bộ `V` từ trong từ điển để tính Cross-Entropy Loss với từ thật kế tiếp.

Khi tập dữ liệu hẹp và lặp qua nhiều Epoch (như dịch máy hay phân loại văn bản), nhãn cứng One-hot đẩy mô hình vào bệnh quá tự tin (Overconfidence) đã phân tích ở `L1.4`. Áp dụng **Label Smoothing** làm dịu phân phối nhãn mục tiêu giúp ngăn phân phối quá cực đoan và cải thiện độ hiệu chuẩn (Calibration), dù giá trị log-likelihood trên nhãn cứng có thể giảm nhẹ.

🔓 **Checkpoint — Câu 1 (NLP - Standard):**
> *Which statement about label smoothing is most accurate?*  
> **Đáp án B:** **It discourages overconfident distributions, which can improve calibration even when likelihood is affected.**

---

### L4.2: Fine-Tuning & LoRA (Low-Rank Adaptation)

**Vị trí trong chu trình:** Giai đoạn 5 (Tinh chỉnh mô hình đã pre-train cho bài toán riêng của doanh nghiệp, tối ưu bộ nhớ Optimizer States).

**Vấn đề thực tế:** Bạn tải về một mô hình mã nguồn mở 7 tỷ tham số (7B, nặng 14 GB ở FP16) và muốn tinh chỉnh nó viết code cho công ty trên một chiếc GPU 24 GB (như RTX 4090). Nếu chạy Full Fine-Tuning bằng Adam, nhớ lại bảng giải phẫu VRAM ở `L1.5`: trọng số FP16 tốn 14 GB, gradients tốn 14 GB, và riêng **Adam Optimizer States (`master + m + v` ở FP32) ngốn tới 84 GB**, tổng cộng hơn 112 GB chưa tính activations → lập tức tràn VRAM không thể chạy được.

**Giải pháp (LoRA) lắp vào mô hình:** Thay vì sửa toàn bộ ma trận trọng số gốc $W_0$, LoRA khóa cứng $W_0$ thành chỉ đọc (như Docker Base Image) và gắn song song một nhánh patch siêu mỏng là tích hai ma trận hạng thấp $B \cdot A$:

$$h = \underbrace{W_0 x}_{\text{frozen (read-only)}} + \underbrace{\frac{\alpha}{r} B (A x)}_{\text{only these 2 thin matrices are trained}}$$

> Chú thích ký hiệu
> - **$x$**: vector đầu vào của lớp Linear.
> - **$h$**: vector đầu ra của lớp Linear.
> - **$W_0$**: ma trận trọng số gốc đã pre-train, bị đóng băng hoàn toàn.
> - **$A, B$**: hai ma trận hạng thấp siêu mỏng mới gắn thêm; chỉ hai ma trận này được huấn luyện.
> - **$r$**: hạng (rank), tức độ mỏng của $A$ và $B$ (ví dụ $r = 8$).
> - **$\alpha$** (*alpha*): hệ số khuếch đại giữ biên độ cập nhật ổn định khi đổi $r$.

**Hiệu quả trực tiếp trên đúng chiếc GPU 24 GB đó (Before → After):** Với một lớp $W_0$ kích thước `4096 × 4096` (16.7 triệu tham số) và rank `r = 8`, hai ma trận $A$ `(8, 4096)` và $B$ `(4096, 8)` chỉ có `65,536` tham số (nhỏ hơn 256 lần). Khởi tạo $B = 0$ để bước đầu tiên $BA = 0$, mô hình xuất phát y hệt bản gốc.

Cần nắm thật chắc lý do LoRA giảm mạnh VRAM: ở Giai đoạn 4, mạng **vẫn chạy đủ Backpropagation**, **vẫn lưu hidden states/activations** để truyền đạo hàm xuyên qua $W_0$ xuống các lớp dưới, và **vẫn tính Softmax bình thường**. Nguồn tiết kiệm chính là vì 99.5% trọng số gốc bị đóng băng, **Adam không còn phải lưu Optimizer States (84 GB) cho chúng nữa** — phần bộ nhớ Adam tụt từ 84 GB xuống chỉ còn ~0.4 GB, giúp cả quá trình fine-tune vừa vặn trên 1 GPU 24 GB. Khi đưa lên Production ở Giai đoạn 6, ta cộng thẳng $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$, nên tốc độ chạy thật nhanh y hệt mô hình gốc với `0 ms` độ trễ thêm.

🔓 **Checkpoint — Câu 4 (NLP - Standard):**
> *LoRA reduces the amount of required training memory by:*  
> **Đáp án C:** **Avoiding most of the optimization states for the model weights.**

---

### L4.3: LLM Inference & Serving (Giai Đoạn 6: Chạy Thật Cho Người Dùng)

Khi đưa mô hình ra phục vụ người dùng thực tế, hai nút cổ chai lớn nhất là **tốc độ sinh chữ** và **dung lượng VRAM**, được giải quyết bởi ba kỹ thuật cốt lõi:

**Vấn đề 1 (Sinh chữ càng dài càng chậm theo $O(N^2)$) → KV Cache:** LLM sinh từng token một (Autoregressive). Để viết một câu trả lời 1,000 token, nếu không có bộ nhớ đệm, mỗi lần sinh thêm 1 từ ta phải đưa lại toàn bộ câu từ đầu qua mạng — tổng cộng $1 + 2 + \dots + 1000 = 500,500$ lượt tính token. Với **KV Cache**, vì Causal Mask đảm bảo các vector Key ($K$) và Value ($V$) của những từ đã viết không bao giờ thay đổi, ta lưu chúng trong VRAM; ở mỗi từ mới chỉ cần chạy đúng 1 token mới nhất rồi nối vào cache, giảm còn đúng `1,000` lượt tính (nhanh hơn hàng trăm lần).

**Vấn đề 2 (Kiểm soát tính chính xác vs sáng tạo) → Sampling:** Trước khi chọn từ tiếp theo sau Softmax, ta chia logits cho **Temperature** (thấp như `0.1` cho bài toán viết code/toán cần chính xác cao; cao như `0.8–1.0` cho viết văn sáng tạo) và dùng **Top-p** (chỉ giữ nhóm từ nhỏ nhất có tổng xác suất tích lũy $\ge p$, ví dụ `0.9`, để cắt bỏ các từ vô nghĩa ở đuôi phân phối).

**Vấn đề 3 (Mô hình không vừa VRAM máy cá nhân) → Quantization:** Một mô hình 7B ở chuẩn FP16 (2 bytes/tham số) chiếm 14 GB VRAM, không chạy nổi trên laptop có GPU 8 GB. **Quantization (INT8 / INT4)** nén mỗi trọng số xuống 0.5 bytes (INT4), kéo dung lượng từ 14 GB xuống còn ~3.8 GB và tăng tốc độ sinh chữ do giảm dữ liệu phải đọc từ VRAM ở mỗi bước Decode.

---

## 🧪 Mini-Lab Tổng Kết Nhánh 1

1. Chạy một mạng LSTM nhỏ với `chunk_len = 32`, thử bật và tắt `.detach()` để quan sát sự khác biệt VRAM của TBPTT.
2. Theo dõi và tự gõ lại [nanoGPT của Andrej Karpathy](https://github.com/karpathy/ng-video-lecture) (~200 dòng PyTorch).
3. Tự viết lớp `LoRALinear` (15 dòng PyTorch) gắn vào `nn.Linear(4096, 4096)` và in ra dung lượng `optimizer.state_dict()` trước và sau khi đóng băng $W_0$.

👉 **Bước tiếp theo:** Sang [Nhánh 2: Reinforcement Learning & LLM Alignment](../02-rl-and-alignment/README.md).
