# 📘 Nhánh 1: Natural Language Processing (NLP) & Large Language Models (LLMs)

> **Vị trí trên cây:** Nhánh 1 (`Level 2 → Level 4`).  
> **Điều kiện tiên quyết:** Đã hoàn thành [00-foundations](../00-foundations/README.md) (`Level 0` và `Level 1`).  
> **Cam kết sư phạm:** Mọi ký hiệu lạ (`h_t`, `c_t`, `⊙`, `[h, x]`, `Q/K/V`, `.detach()`, `-\infty`) đều được giải thích thẳng bằng mảng/code trước khi đi vào công thức.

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

## 🌿 LEVEL 2: Biểu Diễn Văn Bản & Mô Hình Chuỗi (Tuần 1)

### L2.1: Tokenization (BPE) & Embeddings (Biến Chữ Thành Tensor)
- **Điều kiện tiên quyết:** `L0.1` (`shape`), `L0.2`.
- **Vấn đề:** Mạng Neural chỉ biết nhân ma trận trên số thực; nó không hiểu chữ `"Mèo"` là gì! Ta cần 2 bước chuyển đổi:

#### Bước 1: Tokenizer (Cắt chữ thành mảng số nguyên ID)
Thay vì cắt từng chữ cái (câu sẽ quá dài) hay từng từ nguyên vẹn (gặp từ mới như `"ChatGPT-5"` sẽ báo lỗi không có trong từ điển), các LLM (GPT, Llama, Qwen) dùng thuật toán **BPE (Byte-Pair Encoding)** để cắt theo **mảnh từ (subword)**:
- **Cách BPE tạo từ điển (chạy tay trên 4 từ):** `"low low lower lowest"`
  1. **Khởi đầu:** Bộ từ điển ban đầu chỉ có `256` ký tự/byte cơ bản (`a, b, c, ...`). Tách các từ ra từng ký tự: `l o w`, `l o w`, `l o w e r`, `l o w e s t`.
  2. **Vòng lặp 1:** Tìm cặp ký tự đứng cạnh nhau nhiều nhất → `(l, o)` xuất hiện 4 lần → gộp thành mảnh mới **`lo`** và **thêm vào từ điển** (từ điển tăng lên `257` mục).
  3. **Vòng lặp 2:** Tiếp tục tìm cặp nhiều nhất → `(lo, w)` xuất hiện 4 lần → gộp thành **`low`** và thêm vào từ điển (`258` mục).
  4. **Điều kiện dừng:** Cứ lặp lại bước gộp như vậy cho tới khi tổng số mục trong từ điển (`vocab_size = V`) đạt đúng mốc do lập trình viên đặt sẵn:
     - Các mô hình đời cũ (GPT-2, GPT-3) thường chọn dừng ở **`V = 50,000`** mảnh (tức lặp gộp khoảng ~`50,000` lần).
     - Các mô hình đa ngôn ngữ mới (GPT-4o, Llama-3, Qwen) chọn dừng ở **`V = 128,000`** mảnh để chứa đủ mảnh từ phổ biến cho tiếng Việt, tiếng Nhật, code... *(Đây là 2 lựa chọn kích thước từ điển khác nhau, không phải 50,000 nằm trong 128,000!).*
- **Kết quả:** Câu `"Mèo ăn cá"` → Tokenizer tra bảng đổi thành mảng 1 chiều `token_ids = [12, 85, 304]` (`shape = (3,)`).

#### Bước 2: Embedding Layer (Tra bảng đổi ID thành Vector ngữ nghĩa)
- **Ẩn dụ Web Dev:** Embedding chỉ là một **bảng tra cứu (Lookup Table)** dạng ma trận `E` có `shape = (V, d)` (ví dụ `V = 50,000` từ, mỗi từ được biểu diễn bằng `d = 4` số — ngoài đời thực là `768` hoặc `4096` số):
  ```text
  ID 12 ("Mèo")  ──▶  [ 0.8,  0.9, -0.1,  0.2]
  ID 85 ("ăn")   ──▶  [-0.3,  0.1,  0.7,  0.5]
  ID 304 ("cá")  ──▶  [ 0.7,  0.8,  0.2, -0.4]
  ```
- Đưa `token_ids` có `shape = (3,)` qua Embedding → ta thu được 1 ma trận `X` có **`shape = (3, 4)`** (3 từ, mỗi từ 4 số)!
- Trong lúc train, chính bảng `E` cũng được cập nhật bằng Backprop → các từ gần nghĩa (`"Mèo"` và `"Chó"`) tự động có vector gần giống nhau (Dot Product lớn).

---

### L2.2: RNN & LSTM — Giải Phẫu 3 Cổng & Đường Cao Tốc Gradient
- **Điều kiện tiên quyết:** `L0.3` (Chain Rule & Vanishing Gradient), `L1.2` (Sigmoid/Tanh), `L2.1`.
- **Giải mã ký hiệu lạ trước khi đọc:**
  - Ký hiệu chỉ số dưới $t$ (như $x_t, h_t$): là dữ liệu tại **từ thứ $t$** trong câu (ví dụ $t=1$ là `"Mèo"`, $t=2$ là `"ăn"`).
  - Ký hiệu $[h_{t-1}, x_t]$: chỉ đơn giản là **nối 2 mảng lại thành 1 mảng dài hơn** (`concat`). Ví dụ `[1, 2]` nối với `[3, 4]` thành `[1, 2, 3, 4]`.
  - Ký hiệu $\odot$: là **nhân từng phần tử cùng vị trí** (`a * b` trong NumPy/PyTorch), ví dụ `[2, 3] ⊙ [4, 5] = [8, 15]`.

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

Ký ức `"Con mèo"` được bảo toàn gần như nguyên vẹn xuyên suốt câu. Nhờ phép cộng này, đạo hàm trực tiếp $\frac{\partial c_t}{\partial c_{t-1}} \approx f_t$; khi $f_t \approx 1$, gradient chảy ngược qua 100 bước gần như không suy giảm ($1^{100} = 1$).

- **🔓 Checkpoint — Câu 6 (NLP - Difficult):**
  > *In an LSTM-based language model, which architectural feature is crucial to prevent gradient vanishing across long time spans?*  
  > **Đáp án B:** **The additive cell-state update, regulated by forget and input gates.**

---

### L2.3: BPTT & Truncated BPTT (TBPTT) — Cơ Chế `.detach()`
- **Điều kiện tiên quyết:** `L1.3` (Lưu Activations khi Forward), `L2.2`.
- **Vấn đề:** Cuốn sách dài `50,000` từ. Nếu chạy Forward hết `50,000` từ rồi mới gọi `loss.backward()` (Full BPTT), GPU phải lưu activations của cả `50,000` bước → **tràn VRAM ngay lập tức!**
- **Giải pháp — Truncated BPTT (TBPTT):** Cắt văn bản thành từng khúc ngắn (chunk), ví dụ mỗi khúc `64` từ:

```python
h, c = model.init_hidden(batch_size)

for chunk_x, chunk_y in split_into_chunks(long_text, chunk_len=64):
    # ⚠️ DÒNG QUAN TRỌNG NHẤT:
    # .detach() GIỮ NGUYÊN con số trong (h, c) để mang ngữ cảnh sang khúc mới,
    # NHƯNG xóa sạch lịch sử tính toán cũ -> backward() sẽ DỪNG LẠI ở ranh giới này!
    h, c = h.detach(), c.detach()

    logits, (h, c) = model(chunk_x, (h, c))
    loss = criterion(logits, chunk_y)
    optimizer.zero_grad()
    loss.backward()   # Gradient CHỈ chảy ngược tối đa 64 bước trong khúc hiện tại!
    optimizer.step()
```

- **Hiểu thật rõ 2 ý để không bị lừa trong câu trắc nghiệm:**
  1. **Hidden state `h` CÓ bị xóa về `0` không?** **KHÔNG!** Giá trị số của `h` vẫn được truyền tiếp sang khúc sau (carried forward).
  2. **Vậy hạn chế chính là gì?** **Gradient bị chặn đứng, không thể chảy ngược vượt qua ranh giới cắt (truncation boundaries)** — dù hidden state vẫn được truyền tiếp!

- **🔓 Checkpoint — Câu 2 (NLP - Standard):**
  > *What is the main limitation introduced by truncated backpropagation through time (TBPTT)?*  
  > **Đáp án C:** **Gradients are prevented from flowing across truncation boundaries, even if hidden states are carried forward.**

---

## 🌳 LEVEL 3: Kiến Trúc Transformer (Tuần 2)

> **Tại sao Transformer khai tử RNN/LSTM?** RNN phải đọc từng từ tuần tự `t=1 → t=2 → t=3` (không tận dụng được GPU tính song song). **Transformer** cho **mọi từ trong câu nhìn trực tiếp vào nhau cùng một lúc** chỉ bằng phép nhân ma trận!

### L3.1: Scaled Dot-Product Attention (Ý Nghĩa Từng Ô & Chứng Minh $1/\sqrt{d}$)
- **Điều kiện tiên quyết:** `L0.2` (Dot Product & MatMul), `L0.4` ($\text{Var}(q\cdot k) = d$), `L1.4` (Softmax Saturation).

#### Ẩn dụ Web Dev: Soft Hash-Map / Tìm kiếm mờ
Xét câu 4 từ: `["Con", "mèo", "rất", "mập"]` ($T = 4$ từ, mỗi từ là vector `64` số $\implies X$ có `shape = (4, 64)`).
Mỗi từ tạo ra **3 vai trò** bằng cách nhân $X$ với 3 ma trận trọng số $W_Q, W_K, W_V$:
- **Query ($Q$ — Từ khóa đi tìm):** Ví dụ từ `"mập"` tự hỏi: *"Ai đang mập vậy?"*
- **Key ($K$ — Nhãn giới thiệu bản thân):** Từ `"mèo"` giơ biển: *"Tôi là danh từ động vật!"*
- **Value ($V$ — Nội dung thực sự):** Toàn bộ ý nghĩa của từ `"mèo"`.

#### Đi từng bước qua công thức Scaled Dot-Product Attention

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

> Chú thích ký hiệu
> - **$Q$** (Query): ma trận các vector "từ khóa đi tìm", kích thước $(T, d_k)$.
> - **$K$** (Key): ma trận các vector "nhãn giới thiệu", kích thước $(T, d_k)$; $K^T$ là chuyển vị của $K$ có kích thước $(d_k, T)$.
> - **$V$** (Value): ma trận các vector "nội dung thực sự", kích thước $(T, d_k)$.
> - **$T$**: số lượng token trong câu (ở ví dụ là 4).
> - **$d_k$**: số chiều của mỗi vector Query và Key (ở ví dụ là 64).

1. **Tính điểm khớp giữa mọi cặp từ (`Q @ K.T`):**
   - `Q` có shape `(4, 64)`, `K.T` (lật ngang thành dọc) có shape `(64, 4)`.
   - Nhân lại ra ma trận điểm số `S` có **`shape = (4, 4)`**!
   - **Ý nghĩa từng ô:** Ô ở hàng `4` (`"mập"` là từ thứ 4), cột `2` (`"mèo"` là từ thứ 2) chính là **Dot Product** $q_{4} \cdot k_{2}$ — số càng lớn nghĩa là từ `"mập"` càng cần chú ý vào từ `"mèo"`!
2. **Chia toàn bộ ma trận `S` cho $\sqrt{d_k}$ (với $d_k = 64 \implies$ chia cho `8`):**
   - **Tại sao BẮT BUỘC chia cho $\sqrt{d_k}$?** (Ghép thẳng `L0.4` + `L1.4`!)
     - Theo `L0.4`: Dot Product của 2 vector dài $d_k$ có phương sai bằng **`d_k`** (độ lệch chuẩn $\sqrt{d_k}$). Khi $d_k$ lớn (như `64` hay `512`), các con số trong `Q @ K.T` dễ phình to lên `+25`, `-30`.
     - Theo `L1.4`: Đưa số lớn `[25, 2, -5]` vào **Softmax** sẽ làm Softmax bị **bão hòa** thành `[0.9999999, 0.0000001, 0]` → đạo hàm $p(1-p) \approx 0$ → **Gradient cực nhỏ, mạng ngừng học!**
     - Chia cho $\sqrt{d_k}$ kéo phương sai về đúng **`1.0`**, cứu Softmax khỏi vùng chết!
3. **Chạy Softmax trên từng hàng (`dim=-1`):**
   - Biến mỗi hàng 4 số thành 4 tỷ lệ % cộng lại bằng `100%` (ví dụ hàng `"mập"` chú ý: `5%` vào `"Con"`, `80%` vào `"mèo"`, `10%` vào `"rất"`, `5%` vào chính nó).
4. **Nhân với `V` (`(4, 4) @ (4, 64) -> (4, 64)`):**
   - Từ `"mập"` trộn `80%` nội dung của `"mèo"` + `10%` của `"rất"`... → tạo ra vector mới giàu ngữ cảnh!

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

- **🔓 Checkpoint — Câu 5 (NLP - Standard):**
  > *Why is the dot-product attention score scaled by $1/\sqrt{d}$?*  
  > **Đáp án B:** **To prevent large dot products from pushing the softmax into very small gradients.**

---

### L3.2: Multi-Head Attention, Positional Encoding & Causal Mask
- **Điều kiện tiên quyết:** `L3.1`.
1. **Multi-Head Attention:** Thay vì chạy 1 đầu Attention lớn `512` chiều, ta chẻ thành **8 đầu song song**, mỗi đầu `64` chiều (`8 × 64 = 512`). Đầu 1 lo ngữ pháp, đầu 2 lo đại từ, đầu 3 lo thời gian... Cuối cùng ghép 8 mảng `64` chiều lại thành `512` chiều!
2. **Positional Encoding (Đánh số thứ tự từ):** Vì Attention cho mọi từ nhìn nhau cùng lúc, `"Chó cắn người"` và `"Người cắn chó"` có tập từ giống hệt nhau! Do đó ta phải cộng thêm (hoặc xoay vector bằng **RoPE**) một tín hiệu chỉ rõ **vị trí `0, 1, 2, ...`** của từng từ.
3. **Causal Mask (Che tương lai cho GPT):** Khi đang học đoán từ tiếp theo cho câu `"Con mèo rất mập"`, ở vị trí `"mèo"`, mô hình **chỉ được nhìn `"Con"` và `"mèo"`, cấm nhìn trộm `"rất"` và `"mập"`**.
   - Cách làm: Trước khi qua Softmax, gán các ô nằm ở tương lai (tam giác trên của ma trận `4 × 4`) bằng **`-∞`** (`float("-inf")`). Vì $e^{-\infty} = \mathbf{0}$, xác suất chú ý vào các từ tương lai sẽ đúng bằng `0%`!

---

### L3.3: Một Transformer Block Hoàn Chỉnh
- **Điều kiện tiên quyết:** `L3.2`.
Một mô hình như GPT-3 / Llama chỉ đơn giản là **xếp chồng 32 đến 96 khối giống hệt nhau** như dưới đây:
```text
x ──┬──▶ LayerNorm/RMSNorm ──▶ Multi-Head Self-Attention ──▶ (+) ──▶ h
    └──────────────────── (Đường tắt cộng Residual) ──────────┘

h ──┬──▶ LayerNorm/RMSNorm ──▶ MLP / FFN (mở rộng 4x rồi nén lại) ──▶ (+) ──▶ Output
    └──────────────────── (Đường tắt cộng Residual) ───────────────────────┘
```
- **Self-Attention:** Giúp các từ **trao đổi thông tin với nhau**.
- **MLP / FFN:** Xử lý sâu trên từng từ riêng lẻ (nơi lưu trữ tri thức/facts).
- **Đường tắt cộng (`x + ...`):** Tạo đường cao tốc cho gradient (`L0.3`) để xếp chồng hàng chục lớp mà không bị Vanishing Gradient!

---

## 🚀 LEVEL 4: Huấn Luyện, Fine-Tuning & Triển Khai LLM (Tuần 3 – 4)

### L4.1: Next-Token Prediction, Label Smoothing & Calibration
- **Điều kiện tiên quyết:** `L1.4` (Softmax, Cross-Entropy, Label Smoothing), `L3.3`.
- **Pre-training:** Đưa câu `"Hôm nay trời rất"` vào Transformer → ở mỗi vị trí, đầu ra qua 1 lớp Linear chiếu ra `50,000` điểm số (Logits cho toàn bộ từ điển) → tính **Cross-Entropy Loss** với từ thật kế tiếp.
- **Label Smoothing trong NLP:** Như đã giải thích ở `L1.4`, thay vì ép mô hình đặt `100%` xác suất vào 1 từ duy nhất (dễ gây Overconfidence — quá tự tin kể cả khi đoán sai), Label Smoothing làm dịu nhãn mục tiêu xuống `90%` (chia đều `10%` cho các từ còn lại). Kết quả: **ngăn phân phối quá tự tin, cải thiện Calibration**, dù giá trị likelihood trên nhãn cứng có thể giảm nhẹ.

- **🔓 Checkpoint — Câu 1 (NLP - Standard):**
  > *Which statement about label smoothing is most accurate?*  
  > **Đáp án B:** **It discourages overconfident distributions, which can improve calibration even when likelihood is affected.**

---

### L4.2: Fine-Tuning & LoRA (Low-Rank Adaptation) — Giải Phẫu VRAM
- **Điều kiện tiên quyết:** `L0.2` (Low-Rank Matrix $B \cdot A$), `L1.5` (Bảng giải phẫu VRAM Adam), `L3.3`.
- **Ẩn dụ Web Dev:** Base LLM 7B giống như một **Docker Base Image Read-Only** nặng 14 GB. Thay vì sửa toàn bộ 14 GB (đòi hỏi 112 GB VRAM cho Adam ở `L1.5`), **LoRA** đóng băng toàn bộ trọng số gốc $W_0$ và chỉ gắn thêm một **lớp Patch siêu mỏng** bằng tích 2 ma trận hạng thấp $B \cdot A$:
$$h = \underbrace{W_0 x}_{\text{frozen (read-only)}} + \underbrace{\frac{\alpha}{r} B (A x)}_{\text{only these 2 thin matrices are trained}}$$

> Chú thích ký hiệu
> - **$x$**: vector đầu vào của lớp Linear.
> - **$h$**: vector đầu ra của lớp Linear.
> - **$W_0$**: ma trận trọng số gốc đã pre-train, được đóng băng hoàn toàn.
> - **$A, B$**: hai ma trận hạng thấp siêu mỏng mới gắn thêm; chỉ hai ma trận này được huấn luyện.
> - **$r$**: hạng (rank), tức độ mỏng của $A$ và $B$ (ví dụ $r = 8$).
> - **$\alpha$** (*alpha*): hệ số khuếch đại giúp giữ biên độ cập nhật ổn định khi thay đổi $r$.
  - Với $W_0$ kích thước `4096 × 4096` (`16.7 triệu` tham số) và rank `r = 8`:
    - $A$ có shape `(8, 4096)`, $B$ có shape `(4096, 8)` → tổng chỉ có **`65,536` tham số** (nhỏ hơn **256 lần**!).
    - Khởi tạo $B = 0$ để bước đầu tiên $BA = 0 \implies$ mô hình xuất phát y hệt mô hình gốc!

#### Tại sao LoRA giảm mạnh bộ nhớ training? (Đừng mắc 3 bẫy kinh điển!)
Đối chiếu lại bảng VRAM ở `L1.5` cho mô hình **7B tham số**:
- ❌ *Bẫy 1:* "LoRA không lưu hidden states/activations." → **SAI!** Để tính đạo hàm cho $A, B$ ở lớp dưới, Backprop vẫn phải chạy xuyên qua $W_0$ và vẫn cần lưu activations!
- ❌ *Bẫy 2:* "LoRA bỏ qua softmax hay bỏ backprop phần lớn mạng." → **SAI!** Vẫn chạy đủ Forward & Backward toàn mạng.
- ✅ **Lý do thật sự:** Vì 99.5% trọng số gốc $W_0$ bị đóng băng (`requires_grad = False`), **Adam KHÔNG cần lưu Optimizer States (`master + m + v`, vốn chiếm 84 GB = 75% VRAM!) cho 99.5% trọng số đó nữa!** Bộ nhớ Adam tụt từ **84 GB** xuống còn **~0.4 GB**!

- **🔓 Checkpoint — Câu 4 (NLP - Standard):**
  > *LoRA reduces the amount of required training memory by:*  
  > **Đáp án C:** **Avoiding most of the optimization states for the model weights.**

---

### L4.3: LLM Inference & Serving 20/80
- **Điều kiện tiên quyết:** `L3.2`, `L1.6`.
1. **KV Cache:** Khi sinh câu trả lời từng từ một, thay vì tính lại vector Key ($K$) và Value ($V$) của toàn bộ câu cũ ở mỗi từ mới, ta lưu $K, V$ cũ vào VRAM (cache). Mỗi bước chỉ tính `1` từ mới rồi nối vào cache → nhanh hơn hàng chục lần!
2. **Sampling:** `Temperature` (thấp `0.1` = nghiêm túc/chính xác; cao `1.0` = sáng tạo), `Top-p` (chỉ chọn trong nhóm từ có tổng xác suất tích lũy $\ge p$, ví dụ `0.9`).
3. **Quantization (INT8 / INT4):** Nén mỗi trọng số từ `2 bytes` (FP16) xuống `0.5 bytes` (INT4) → giảm ~4× VRAM để chạy LLM ngay trên laptop cá nhân!

---

## 🧪 Mini-Lab Tổng Kết Nhánh 1

1. **Lab Level 2:** Chạy 1 mạng LSTM nhỏ với `chunk_len = 32`, thử bật/tắt `.detach()` để tận mắt thấy khác biệt VRAM của TBPTT.
2. **Lab Level 3:** Xem và gõ lại [nanoGPT của Andrej Karpathy](https://github.com/karpathy/ng-video-lecture) (~200 dòng PyTorch).
3. **Lab Level 4:** Tự viết lớp `LoRALinear` (15 dòng PyTorch) gắn vào 1 lớp `nn.Linear(4096, 4096)` và in ra dung lượng `optimizer.state_dict()` trước và sau khi đóng băng `W_0`.

👉 **Bước tiếp theo:** Sang [Nhánh 2: Reinforcement Learning & LLM Alignment](../02-rl-and-alignment/README.md).
