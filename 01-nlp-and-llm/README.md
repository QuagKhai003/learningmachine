# 📘 Nhánh 1: Natural Language Processing (NLP) & Large Language Models (LLMs)

**Vị trí trên cây:** Nhánh 1 (`Level 2 → Level 4`).  
**Điều kiện tiên quyết:** Đã hoàn thành [00-foundations](../00-foundations/README.md) (`Level 0` và `Level 1`).

---

## 🌲 Cấu Trúc Cây Của Nhánh 1

```text
01-nlp-and-llm
├── LEVEL 2: Biểu Diễn Văn Bản & Mô Hình Chuỗi (Sequence Modeling)
│   ├── L2.1: Tokenization (BPE từng bước) & Embeddings (Chữ → Mảng số)
│   ├── L2.2: RNN & LSTM — Giải phẫu 3 cổng & Đường cao tốc Gradient   [🔓 Câu 6]
│   └── L2.3: BPTT & Truncated BPTT (TBPTT) — Cơ chế detach()          [🔓 Câu 2]
│
├── LEVEL 3: Kiến Trúc Transformer (Cốt Lõi Mọi LLM)
│   ├── L3.1: Scaled Dot-Product Attention (1/√d & Ý nghĩa từng ô)     [🔓 Câu 5]
│   ├── L3.2: Multi-Head Attention, Positional Encoding & Causal Mask
│   └── L3.3: Transformer Block hoàn chỉnh (Pre-Norm, Residual, FFN)
│
└── LEVEL 4: Huấn Luyện, Fine-Tuning & Triển Khai LLM
    ├── L4.1: Next-Token Prediction, Label Smoothing & Calibration      [🔓 Câu 1]
    ├── L4.2: Fine-tuning & LoRA — Giải phẫu Backprop & VRAM            [🔓 Câu 4]
    └── L4.3: LLM Inference (Sampling, KV Cache & Quantization)
```

---

## 🌿 LEVEL 2: Biểu Diễn Văn Bản & Mô Hình Chuỗi

### L2.1: Tokenization (BPE) & Embeddings

Mạng Neural chỉ nhân ma trận trên số thực và không hiểu chữ viết. Để đưa văn bản vào mạng, ta đi qua hai bước: cắt chữ thành dãy số nguyên ID (Tokenization), rồi tra bảng đổi từng ID thành một vector số thực (Embedding).

#### 1. Tokenizer và thuật toán BPE (Byte-Pair Encoding)

Nếu cắt văn bản theo từng chữ cái thì câu sẽ quá dài; còn nếu cắt theo từng từ nguyên vẹn thì từ điển sẽ khổng lồ và gặp từ mới như `"ChatGPT-5"` sẽ báo lỗi. Các LLM hiện đại (GPT, Llama, Qwen) dùng BPE để cắt theo mảnh từ phổ biến (subword).

Cách BPE xây dựng từ điển từ một kho văn bản ví dụ tí hon gồm 4 từ `"low low lower lowest"`:

1. Khởi đầu với đúng 256 byte cơ bản của chuẩn UTF-8 (tương ứng các ký tự `a, b, c...` và mọi byte dữ liệu, giúp mô hình không bao giờ bị lỗi gặp ký tự lạ dù kho huấn luyện nhỏ hay lớn), và tách mọi từ ra từng ký tự: `l o w`, `l o w`, `l o w e r`, `l o w e s t`.
2. Vòng 1: tìm cặp ký tự đứng cạnh nhau nhiều nhất trong kho văn bản là `(l, o)` (xuất hiện 4 lần trong 4 từ trên; trên kho văn bản thực tế hàng triệu từ thì số lần xuất hiện có thể lên tới hàng triệu), gộp thành mảnh mới `lo` và thêm vào từ điển (tổng thành 257 mục).
3. Vòng 2: tìm cặp tiếp theo là `(lo, w)`, gộp thành `low` và thêm vào từ điển (258 mục).
4. Lặp lại cho đến khi tổng số mục trong từ điển (`vocab_size = V`, tức số dòng trong danh sách token mà mô hình biết) đạt mốc lập trình viên đặt sẵn. Ở ví dụ tí hon trên, `vocab_size` chỉ tăng từ 256 lên khoảng 259–260 là hết cặp để gộp, và mô hình vẫn có thể ghép các ký tự lẻ để biểu diễn từ khác ngoài 4 từ này nhờ 256 byte gốc. Trong thực tế với hàng trăm tỷ từ, các mô hình đời cũ (GPT-2, GPT-3) thường chọn dừng ở `V = 50,000`; các mô hình đa ngôn ngữ mới (GPT-4o, Llama-3, Qwen) chọn `V = 128,000` để chứa đủ mảnh từ cho tiếng Việt, tiếng Nhật và mã nguồn.

Sau khi có từ điển, câu `"Mèo ăn cá"` được đổi thành mảng số nguyên `token_ids = [12, 85, 304]` có `shape = (3,)`.

#### 2. Embedding Layer

Embedding chỉ là một bảng tra cứu (Lookup Table) dạng ma trận `E` có kích thước `(V, d)`, trong đó `V` là số từ trong từ điển và `d` là số chiều biểu diễn mỗi từ (ví dụ 768 hoặc 4096):

```text
ID 12 ("Mèo")  ──▶  [ 0.8,  0.9, -0.1,  0.2]
ID 85 ("ăn")   ──▶  [-0.3,  0.1,  0.7,  0.5]
ID 304 ("cá")  ──▶  [ 0.7,  0.8,  0.2, -0.4]
```

Đưa `token_ids` có `shape = (3,)` qua bảng tra cứu này ta nhận về ma trận `X` có `shape = (3, 4)`. Trong quá trình huấn luyện, chính bảng `E` cũng được cập nhật bằng Backpropagation, nên các từ hay xuất hiện trong ngữ cảnh giống nhau (như `"Mèo"` và `"Chó"`) sẽ tự dịch chuyển lại gần nhau trong không gian vector.

---

### L2.2: RNN & LSTM — Giải Phẫu 3 Cổng & Đường Cao Tốc Gradient

#### 1. RNN (Recurrent Neural Network) và căn bệnh quên đầu câu

RNN hoạt động giống hàm `Array.reduce()` trong lập trình: đọc từng từ từ trái sang phải, vừa đọc vừa cập nhật một biến ghi chú chung gọi là trạng thái ẩn ($h_t$):

$$h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$$

> Chú thích ký hiệu
> - **$t$**: vị trí từ hiện tại đang đọc trong câu ($t = 1$ là từ đầu tiên, $t = 2$ là từ thứ hai).
> - **$h_t$**: trạng thái ẩn (bộ nhớ mới) sau khi đọc xong từ thứ $t$.
> - **$h_{t-1}$**: trạng thái ẩn (bộ nhớ cũ) mang từ bước trước sang (ở từ đầu tiên $t = 1$ thì $h_0$ là mảng toàn số 0).
> - **$x_t$**: vector Embedding của từ thứ $t$ (từ mục `L2.1`).
> - **$W_h$**: ma trận trọng số nhân với bộ nhớ cũ $h_{t-1}$, quyết định giữ và biến đổi ký ức cũ thế nào.
> - **$W_x$**: ma trận trọng số nhân với từ mới $x_t$, quyết định nạp thông tin từ hiện tại thế nào.
> - **$b$**: độ lệch (bias).
> - **$\tanh$**: hàm kích hoạt ép mọi số về khoảng $(-1, +1)$.

Ví dụ thế số lần đầu cho một bước đơn giản (mỗi biến là 1 con số) với $\textcolor{#059669}{W_h = 0.5}$, $\textcolor{#2563eb}{h_{t-1} = 0.8}$, $\textcolor{#059669}{W_x = 1.0}$, $\textcolor{#c26d0a}{x_t = 0.6}$ và $b = 0$:

$$h_t = \tanh(\textcolor{#059669}{0.5} \cdot \textcolor{#2563eb}{0.8} + \textcolor{#059669}{1.0} \cdot \textcolor{#c26d0a}{0.6} + 0) = \tanh(1.0) \approx 0.76$$

Điểm yếu chí mạng của RNN là hiện tượng quên đầu câu dài. Muốn biết từ thứ 1 ảnh hưởng thế nào đến lỗi ở từ thứ 100, Backpropagation phải nhân lặp đi lặp lại 99 lần ma trận $W_h$ cùng đạo hàm $\tanh' \le 1$. Giống 99 bánh răng nhân với 0.5 ($0.5^{99} \approx 0$), đạo hàm bị triệt tiêu sạch (**Vanishing Gradient**).

#### 2. LSTM (Long Short-Term Memory): tách riêng băng chuyền trí nhớ

LSTM bổ sung một luồng bộ nhớ thứ hai gọi là Cell State ($c_t$, bộ nhớ dài hạn) chạy song song với $h_t$ (bộ nhớ ngắn hạn phát ra ngoài), và dùng ba công tắc (Gates) có giá trị từ 0 đến 1 nhờ hàm Sigmoid $\sigma$:

- Forget Gate ($f_t$): quyết định giữ lại bao nhiêu phần trăm ký ức cũ $c_{t-1}$ (1 là giữ nguyên, 0 là xóa sạch).
- Input Gate ($i_t$): quyết định nạp thêm bao nhiêu phần trăm thông tin mới $\tilde{c}_t$.
- Output Gate ($o_t$): lọc từ $c_t$ phần cần thiết để xuất ra ngoài thành $h_t = o_t \odot \tanh(c_t)$.

Bí quyết sống còn của LSTM nằm ở công thức cập nhật Cell State bằng phép cộng:

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

> Chú thích ký hiệu
> - **$c_t$**: bộ nhớ dài hạn (Cell State) mới tại bước $t$.
> - **$c_{t-1}$**: bộ nhớ dài hạn cũ từ bước $t - 1$.
> - **$f_t$**: cổng Quên (Forget Gate), giá trị trong khoảng $(0, 1)$.
> - **$i_t$**: cổng Ghi (Input Gate), giá trị trong khoảng $(0, 1)$.
> - **$\tilde{c}_t$**: ứng viên thông tin mới vừa tạo từ $x_t$ và $h_{t-1}$.
> - **$\odot$**: phép nhân từng phần tử cùng vị trí (element-wise).

Ví dụ thế số lần đầu khi đang đọc mệnh đề phụ giữa câu `"Con mèo [mà hôm qua tôi mua...] đang ngủ"`: mạng đặt $\textcolor{#059669}{f_t = 0.99}$ (giữ gần hết ký ức cũ $\textcolor{#2563eb}{c_{t-1} = 2.0}$) và $\textcolor{#c26d0a}{i_t = 0.01}$ (ít nạp nhiễu mới $\textcolor{#be123c}{\tilde{c}_t = 0.5}$):

$$c_t = \textcolor{#059669}{0.99} \cdot \textcolor{#2563eb}{2.0} + \textcolor{#c26d0a}{0.01} \cdot \textcolor{#be123c}{0.5} = 1.98 + 0.005 = 1.985$$

Ký ức `"Con mèo"` được bảo toàn gần như nguyên vẹn xuyên suốt câu. Nhờ phép cập nhật cộng này, đạo hàm trực tiếp $\frac{\partial c_t}{\partial c_{t-1}} \approx f_t$; khi mạng học đặt $f_t \approx 1$, gradient chảy ngược qua 100 bước gần như không suy giảm ($1^{100} = 1$).

🔓 **Checkpoint — Câu 6 (NLP - Difficult):**
> *In an LSTM-based language model, which architectural feature is crucial to prevent gradient vanishing across long time spans?*  
> **Đáp án B:** **The additive cell-state update, regulated by forget and input gates.**

---

### L2.3: BPTT & Truncated BPTT (TBPTT)

Khi huấn luyện trên một văn bản dài 50,000 từ, chạy Forward hết toàn bộ rồi mới gọi `loss.backward()` (Full BPTT) sẽ tràn VRAM vì phải lưu activations của cả 50,000 bước.

Giải pháp **Truncated BPTT (TBPTT)** cắt văn bản thành từng khúc ngắn (chunk), ví dụ mỗi khúc 64 từ:

```python
h, c = model.init_hidden(batch_size)

for chunk_x, chunk_y in split_into_chunks(long_text, chunk_len=64):
    # .detach() giữ nguyên giá trị số trong (h, c) để mang ngữ cảnh sang khúc mới,
    # nhưng cắt đứt đồ thị tính toán để backward() dừng lại ở ranh giới này.
    h, c = h.detach(), c.detach()

    logits, (h, c) = model(chunk_x, (h, c))
    loss = criterion(logits, chunk_y)
    optimizer.zero_grad()
    loss.backward()   # Gradient chỉ chảy ngược tối đa 64 bước trong khúc hiện tại
    optimizer.step()
```

Cần phân biệt rõ hai điểm khi áp dụng TBPTT trong pha huấn luyện trên văn bản dài. Thứ nhất, hidden state `h` **không** bị xóa về 0 mà vẫn được truyền tiếp sang khúc sau để giữ ngữ cảnh khi chạy xuôi (Forward). Ví dụ, tên nhân vật `"Minh"` xuất hiện ở từ thứ 10 (khúc 1) vẫn có thể nằm trong `h` khi mô hình đọc tới từ thứ 80 (khúc 2). Thứ hai, hạn chế thực sự của TBPTT nằm ở chiều ngược (Backprop): **gradient bị chặn đứng tại ranh giới cắt** (từ thứ 64), nên lỗi dự đoán ở từ thứ 80 không thể truyền ngược về từ thứ 10 để dạy mạng cách ghi nhớ tên `"Minh"` tốt hơn.

🔓 **Checkpoint — Câu 2 (NLP - Standard):**
> *What is the main limitation introduced by truncated backpropagation through time (TBPTT)?*  
> **Đáp án C:** **Gradients are prevented from flowing across truncation boundaries, even if hidden states are carried forward.**

---

## 🌳 LEVEL 3: Kiến Trúc Transformer

RNN và LSTM phải đọc từng từ tuần tự từ trái sang phải nên không tận dụng được khả năng tính song song của GPU. Kiến trúc **Transformer** bỏ hoàn toàn vòng lặp tuần tự, cho phép mọi từ trong câu nhìn trực tiếp vào nhau cùng một lúc bằng phép nhân ma trận.

### L3.1: Scaled Dot-Product Attention

Hãy hình dung Attention giống một phép tìm kiếm mờ trong cơ sở dữ liệu. Xét câu 4 từ `["Con", "mèo", "rất", "mập"]` ($T = 4$, mỗi từ là vector 64 chiều nên `X` có `shape = (4, 64)`). Từ đầu vào `X`, mỗi từ tạo ra ba vai trò bằng ba phép nhân tuyến tính: **Query ($Q$)** là từ khóa đi tìm (từ `"mập"` tự hỏi ai đang mập), **Key ($K$)** là nhãn giới thiệu bản thân (từ `"mèo"` báo mình là danh từ động vật), và **Value ($V$)** là nội dung thực sự của từ đó.

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

> Chú thích ký hiệu
> - **$Q$** (Query): ma trận các vector "từ khóa đi tìm", kích thước $(T, d_k)$.
> - **$K$** (Key): ma trận các vector "nhãn giới thiệu", kích thước $(T, d_k)$; $K^T$ là chuyển vị của $K$ có kích thước $(d_k, T)$.
> - **$V$** (Value): ma trận các vector "nội dung thực sự", kích thước $(T, d_k)$.
> - **$T$**: số lượng token trong câu (ở ví dụ là 4).
> - **$d_k$**: số chiều của mỗi vector Query và Key (ở ví dụ là 64).

Quy trình chạy qua bốn bước rõ ràng. Bước 1, nhân `Q @ K.T` (`(4, 64) @ (64, 4) → (4, 4)`) để tính điểm tương đồng giữa mọi cặp từ; ô ở hàng 4 (`"mập"`), cột 2 (`"mèo"`) chính là Dot Product $q_4 \cdot k_2$.

Bước 2, chia toàn bộ ma trận điểm số đó cho $\sqrt{d_k}$ (với $d_k = 64$ thì chia cho 8). Như đã học ở `L0.4` và `L1.4`, Dot Product của hai vector dài $d_k$ có phương sai bằng $d_k$; khi $d_k$ lớn, các điểm số dễ phình lên rất lớn và đẩy Softmax vào vùng bão hòa nơi đạo hàm $p(1 - p) \approx 0$. Chẳng hạn, với một hàng điểm thô `[24, 8, 0]`, nếu chạy thẳng qua Softmax sẽ ra `[0.9999999, 0.0000001, 0]` làm gradient gần như bằng 0; sau khi chia cho $\sqrt{64} = 8$, hàng điểm dịu xuống còn `[3, 1, 0]` và Softmax trả về `[0.84, 0.11, 0.04]`, giữ cho gradient chảy mượt khi huấn luyện.

Bước 3, chạy Softmax theo từng hàng để biến điểm số thành tỷ lệ phần trăm cộng lại bằng 100% (ví dụ từ `"mập"` dồn 80% sự chú ý vào `"mèo"`). Bước 4, nhân ma trận trọng số `(4, 4)` với `V` `(4, 64)` để trộn nội dung các từ lại thành vector mới giàu ngữ cảnh có `shape = (4, 64)`.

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

Thay vì chạy một đầu Attention lớn 512 chiều, **Multi-Head Attention** chẻ thành 8 đầu song song, mỗi đầu 64 chiều. Mỗi đầu học một kiểu quan hệ riêng (ngữ pháp, đại từ, thời gian), rồi ghép lại thành 512 chiều.

Vì Self-Attention xử lý mọi từ cùng lúc như một tập hợp không thứ tự (`"Chó cắn người"` và `"Người cắn chó"` có tập từ giống nhau), ta cần **Positional Encoding** (cộng vector vị trí hoặc xoay vector bằng RoPE) để đánh dấu thứ tự `0, 1, 2...` của từng từ.

Với mô hình sinh văn bản như GPT, khi huấn luyện dự đoán từ tiếp theo trên câu `"Con mèo rất mập"`, ở vị trí đang đọc `"rất"` mô hình phải tự đoán ra `"mập"` chứ không được nhìn trộm đáp án nằm ngay bên phải. Ta áp dụng **Causal Mask** bằng cách gán các ô tương lai (tam giác trên của ma trận `T × T`) bằng $-\infty$ trước khi qua Softmax; vì $e^{-\infty} = 0$, xác suất chú ý vào tương lai đúng bằng 0%.

---

### L3.3: Một Transformer Block Hoàn Chỉnh

Một LLM như GPT hay Llama đơn giản là xếp chồng 32 đến 96 khối giống hệt nhau:

```text
x ──┬──▶ LayerNorm/RMSNorm ──▶ Multi-Head Self-Attention ──▶ (+) ──▶ h
    └──────────────────── (Đường tắt cộng Residual) ──────────┘

h ──┬──▶ LayerNorm/RMSNorm ──▶ MLP / FFN (mở rộng 4x rồi nén lại) ──▶ (+) ──▶ Output
    └──────────────────── (Đường tắt cộng Residual) ───────────────────────┘
```

Trong mỗi khối, Self-Attention giúp các từ trao đổi thông tin với nhau, MLP xử lý sâu trên từng từ riêng lẻ (nơi lưu trữ tri thức), còn đường tắt cộng Residual tạo đường cao tốc cho gradient để xếp chồng hàng chục tầng mà không bị Vanishing Gradient.

---

## 🚀 LEVEL 4: Huấn Luyện, Fine-Tuning & Triển Khai LLM

### L4.1: Next-Token Prediction, Label Smoothing & Calibration

Trong pha Pre-training, ta đưa câu `"Hôm nay trời rất"` vào Transformer; ở mỗi vị trí, lớp Linear cuối chiếu ra điểm số cho toàn bộ từ điển (ví dụ 50,000 lớp) và tính Cross-Entropy Loss với từ thật kế tiếp.

Khi áp dụng **Label Smoothing** trong NLP (đã phân tích chi tiết ở `L1.4`), nhãn mục tiêu được làm dịu từ 100% xuống ví dụ 90% để ngăn mô hình tạo ra phân phối quá tự tin (overconfident). Điều này giúp cải thiện độ hiệu chuẩn (Calibration) ngay cả khi giá trị log-likelihood trên nhãn cứng bị ảnh hưởng nhẹ.

🔓 **Checkpoint — Câu 1 (NLP - Standard):**
> *Which statement about label smoothing is most accurate?*  
> **Đáp án B:** **It discourages overconfident distributions, which can improve calibration even when likelihood is affected.**

---

### L4.2: Fine-Tuning & LoRA (Low-Rank Adaptation)

Hãy coi một LLM 7B đã pre-train giống như một Docker Base Image chỉ đọc nặng 14 GB. Thay vì sửa toàn bộ 14 GB đó (đòi hỏi 112 GB VRAM cho Adam như bảng ở `L1.5`), **LoRA** đóng băng toàn bộ trọng số gốc $W_0$ và chỉ gắn thêm một lớp patch siêu mỏng là tích của hai ma trận hạng thấp $B \cdot A$:

$$h = \underbrace{W_0 x}_{\text{frozen (read-only)}} + \underbrace{\frac{\alpha}{r} B (A x)}_{\text{only these 2 thin matrices are trained}}$$

> Chú thích ký hiệu
> - **$x$**: vector đầu vào của lớp Linear.
> - **$h$**: vector đầu ra của lớp Linear.
> - **$W_0$**: ma trận trọng số gốc đã pre-train, được đóng băng hoàn toàn.
> - **$A, B$**: hai ma trận hạng thấp siêu mỏng mới gắn thêm; chỉ hai ma trận này được huấn luyện.
> - **$r$**: hạng (rank), tức độ mỏng của $A$ và $B$ (ví dụ $r = 8$).
> - **$\alpha$** (*alpha*): hệ số khuếch đại giúp giữ biên độ cập nhật ổn định khi thay đổi $r$.

Với $W_0$ kích thước `4096 × 4096` (16.7 triệu tham số) và rank `r = 8`, tổng tham số của $A$ `(8, 4096)` và $B$ `(4096, 8)` chỉ là `65,536` (nhỏ hơn 256 lần). Ma trận $B$ được khởi tạo bằng 0 để ở bước đầu tiên $B A = 0$, đảm bảo mô hình xuất phát y hệt mô hình gốc. Trong thực tế, khi một nhóm muốn fine-tune LLM 7B cho bài toán hỏi-đáp y tế trên 1 GPU 24 GB thay vì thuê cụm 112 GB, họ gắn LoRA vào các lớp Linear rồi train; sau khi train xong, ta cộng gộp hẳn $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ thành một ma trận duy nhất nên lúc triển khai (Inference) không phát sinh thêm độ trễ nào.

Điều rất dễ hiểu nhầm là lý do LoRA giảm mạnh bộ nhớ huấn luyện. LoRA **không** bỏ lưu hidden states/activations, **không** bỏ tính softmax và **không** bỏ qua backpropagation qua mạng (vì gradient vẫn phải chảy xuyên qua $W_0$ để cập nhật $A, B$ ở các lớp dưới). Nguồn tiết kiệm chính đến từ việc đóng băng 99.5% trọng số gốc: **Adam không cần lưu Optimizer States (`master + m + v`, vốn chiếm 84 GB = 75% VRAM) cho phần trọng số bị đóng băng**, làm bộ nhớ Adam tụt từ 84 GB xuống dưới 0.5 GB.

🔓 **Checkpoint — Câu 4 (NLP - Standard):**
> *LoRA reduces the amount of required training memory by:*  
> **Đáp án C:** **Avoiding most of the optimization states for the model weights.**

---

### L4.3: LLM Inference & Serving

Khi sinh câu trả lời từng từ một ở pha chạy thật (Inference), có ba kỹ thuật cốt lõi thường dùng song song:

- **KV Cache:** Nếu không lưu cache, để sinh một câu trả lời dài 1,000 token, ở bước thứ $t$ mô hình phải tính lại vector Key ($K$) và Value ($V$) cho toàn bộ $t$ token trước đó, tổng cộng tốn $1 + 2 + \dots + 1000 = 500,500$ lượt tính. Với KV Cache, các vector $K, V$ của những từ cũ được giữ sẵn trong VRAM; mỗi từ mới chỉ cần tính đúng 1 cặp $K, V$ mới rồi nối vào đuôi cache, giảm xuống còn đúng 1,000 lượt tính.
- **Sampling:** Chỉnh `Temperature` (thấp như `0.1` cho câu trả lời chính xác; cao như `1.0` cho sáng tạo) và `Top-p` (chỉ chọn trong nhóm từ có tổng xác suất tích lũy $\ge p$, ví dụ `0.9`).
- **Quantization (INT8 / INT4):** Nén mỗi trọng số từ 2 bytes (FP16) xuống 0.5 bytes (INT4), giảm gần 4 lần VRAM để chạy LLM ngay trên laptop cá nhân.

---

## 🧪 Mini-Lab Tổng Kết Nhánh 1

1. Chạy một mạng LSTM nhỏ với `chunk_len = 32`, thử bật và tắt `.detach()` để quan sát sự khác biệt VRAM của TBPTT.
2. Theo dõi và tự gõ lại [nanoGPT của Andrej Karpathy](https://github.com/karpathy/ng-video-lecture) (~200 dòng PyTorch).
3. Tự viết lớp `LoRALinear` (15 dòng PyTorch) gắn vào `nn.Linear(4096, 4096)` và in ra dung lượng `optimizer.state_dict()` trước và sau khi đóng băng $W_0$.

👉 **Bước tiếp theo:** Sang [Nhánh 2: Reinforcement Learning & LLM Alignment](../02-rl-and-alignment/README.md).
