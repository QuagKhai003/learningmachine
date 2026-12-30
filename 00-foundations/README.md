# 🪵 Học Phần 00: Nền Tảng Toán Thực Dụng, ML & Deep Learning

**Vị trí trên cây:** Gốc và Thân cây (`Level 0 → Level 1`).  
**Điều kiện tiên quyết:** Biết lập trình cơ bản (biến, vòng lặp, mảng). Không giả định bạn nhớ Toán đại học hay biết bất kỳ ký hiệu ML nào.

---

## 🌲 Cấu Trúc Cây Của Học Phần 00

```text
00-foundations (Thân cây)
├── LEVEL 0: Toán Thực Dụng & Dữ Liệu (Công cụ bắt buộc)
│   ├── L0.1: Tensor, Shape, Axis (dim) & Broadcasting
│   ├── L0.2: Đại số tuyến tính (Vector, Dot Product, Nhân Ma trận, Low-Rank)
│   ├── L0.3: Giải tích (Đạo hàm, Gradient, Chain Rule & Vanishing Gradient)
│   └── L0.4: Xác suất & Thống kê (Mean, Variance, Covariance, Cross-Entropy)
│
└── LEVEL 1: Cốt Lõi Machine Learning & Deep Learning
    ├── L1.1: Quy trình ML (Train/Val/Test, Học thật vs Học vẹt)
    ├── L1.2: Từ Đường Thẳng đến Mạng Neural (Linear Layer & Activation)
    ├── L1.3: Forward Pass, Loss & Backpropagation (Cách máy tự sửa sai)
    ├── L1.4: Phân loại đa lớp (Chuỗi Linear → Softmax → Cross-Entropy, Saturation, Label Smoothing)
    ├── L1.5: Optimizer & Giải phẫu VRAM (SGD, Adam & tại sao tốn RAM?)
    └── L1.6: Tư duy Hiệu năng Hệ thống AI (Big-O & Định luật Amdahl)
```

---

## 🌱 LEVEL 0: Toán Thực Dụng & Dữ Liệu

### L0.1: Tensor, Shape, Axis (`dim`) & Broadcasting

Tensor thực chất chỉ là một mảng nhiều chiều chứa toàn số thực, tương tự Array trong JavaScript hay Python. Điểm khác biệt duy nhất là Tensor chạy trên thư viện C++ và GPU, nên có thể cộng hoặc nhân hàng triệu con số cùng lúc mà không cần viết vòng lặp `for`.

#### 1. Quy tắc đọc `shape` trong một câu

Thuộc tính `shape` là danh sách đếm số phần tử của từng lớp ngoặc vuông `[ ]` từ ngoài vào trong. Trong cặp ngoặc tròn `(...)` có bao nhiêu con số thì mảng có bấy nhiêu lớp ngoặc vuông lồng nhau, cũng chính là số chiều của mảng.

Một con số đơn như `x = 5` không có ngoặc vuông nào, nên là mảng 0 chiều (Scalar) với `shape = ()`.

Một dãy số như `x = [10, 20, 30, 40]` có 1 lớp ngoặc vuông chứa 4 phần tử, nên là mảng 1 chiều (Vector) với `shape = (4,)`. Dấu phẩy thừa ở `(4,)` hoàn toàn là cú pháp của Python để phân biệt một Tuple 1 phần tử với phép toán ngoặc đơn `(4)`.

Một bảng 2 chiều (Matrix) có 3 hàng và 4 cột sẽ có `shape = (3, 4)`:

```python
x = [
    [1, 2, 3, 4],   # hàng 0 (4 số)
    [5, 6, 7, 8],   # hàng 1 (4 số)
    [9, 0, 1, 2],   # hàng 2 (4 số)
]
```

Mở rộng lên 3 chiều, một bức ảnh màu `512 × 512` là 3 bảng số (Đỏ R, Xanh lá G, Xanh dương B) xếp chồng nhau, nên có `shape = (3, 512, 512)`. Khi gom 32 bức ảnh vào một lượt xử lý (1 Batch), ta có `shape = (32, 3, 512, 512)`.

Người mới rất hay nhầm ba cấu trúc trông gần giống nhau: `[1, 2, 3, 4]` có `shape = (4,)` (1 chiều); `[[1, 2, 3, 4]]` có `shape = (1, 4)` (bảng 1 hàng, 4 cột); và `[[1], [2], [3], [4]]` có `shape = (4, 1)` (bảng 4 hàng, 1 cột).

#### 2. Hiểu `dim` (hay `axis`)

Giả sử bạn có bảng điểm `X` gồm 2 học sinh (hàng) và 3 môn học (cột), nên `shape = (2, 3)`:

```python
X = [
    [6, 8, 10],   # Học sinh 0
    [4, 6,  8],   # Học sinh 1
]
```

Quy tắc nhớ rất gọn: truyền `dim = k` nghĩa là ép dẹp chiều số `k` lại thành một con số. Khi gọi `X.mean(dim=0)`, chiều 0 (2 học sinh) bị gộp lại, shape `(2, 3)` còn `(3,)` với kết quả `[5, 7, 9]` là điểm trung bình từng môn. Khi gọi `X.mean(dim=1)`, chiều 1 (3 môn) bị gộp lại, shape còn `(2,)` với kết quả `[8, 6]` là điểm trung bình từng học sinh.

#### 3. Cơ chế Broadcasting

Khi bạn cộng bảng `X` có `shape = (2, 3)` với mảng thưởng điểm `bonus = [1, 2, 3]` có `shape = (3,)`, bạn chỉ cần viết `X + bonus`. NumPy và PyTorch sẽ tự động copy ngầm `[1, 2, 3]` thành 2 hàng giống hệt nhau để khớp kích thước rồi cộng từng ô tương ứng:

```text
Code bạn viết:                 Máy tự copy ngầm (Broadcasting):        Kết quả:
[[6, 8, 10],                   [[6, 8, 10],     [[1, 2, 3],            [[7, 10, 13],
 [4, 6,  8]]  + [1, 2, 3] ──▶   [4, 6,  8]]  +   [1, 2, 3]] (ngầm)  =   [5,  8, 11]]
```

Để kiểm tra hai mảng có broadcast được với nhau không, hãy xếp hai `shape` thẳng hàng từ phải sang trái. Từng cặp số tương ứng phải bằng nhau hoặc một trong hai phải bằng 1.

---

### L0.2: Đại Số Tuyến Tính 20/80

Trong toàn bộ Đại số tuyến tính, bạn chỉ cần nắm chắc ba khái niệm: tích vô hướng (Dot Product), nhân ma trận và ma trận hạng thấp (Low-Rank).

#### 1. Dot Product (Tích vô hướng)

Dot Product lấy hai mảng 1 chiều cùng độ dài, nhân từng cặp phần tử cùng vị trí rồi cộng hết lại. Ký hiệu tổng $\sum_{i=1}^{d} a_i b_i$ chỉ đơn giản là một vòng lặp `for` cộng dồn từ `1` đến `d`:

$$a \cdot b = \sum_{i=1}^{d} a_i b_i$$

> Chú thích ký hiệu
> - **$a, b$**: hai vector (mảng 1 chiều) cùng độ dài $d$.
> - **$a_i, b_i$**: phần tử thứ $i$ của hai vector.
> - **$d$**: số phần tử (số chiều) của mỗi vector.

Giả sử sở thích của một người dùng theo 3 thể loại `[Hành động, Hài, Kinh dị]` là $\textcolor{#2563eb}{a = [5, 1, 0]}$, còn phim B có đặc trưng $\textcolor{#059669}{b = [4, 2, 0]}$. Thế số lần đầu vào công thức:

$$a \cdot b = \textcolor{#2563eb}{5}\cdot\textcolor{#059669}{4} + \textcolor{#2563eb}{1}\cdot\textcolor{#059669}{2} + \textcolor{#2563eb}{0}\cdot\textcolor{#059669}{0} = 20 + 2 + 0 = 22$$

Điểm ra 22 rất cao vì người dùng và phim B hợp gu nhau. Ngược lại, với phim thuần Kinh dị `c = [0, 0, 5]`, ta có `5×0 + 1×0 + 0×5 = 0`, nghĩa là hoàn toàn không liên quan (vuông góc).

Về mặt hình học, cùng một giá trị đó cũng bằng $\|a\| \cdot \|b\| \cdot \cos(\theta)$, trong đó $\|a\|$ là độ dài vector và $\theta$ là góc giữa hai vector. Bạn có thể kiểm chứng nhanh với 2 vector 2D: `a = [1, 0]` (dài 1, nằm ngang) và `b = [1, 1]` (dài $\sqrt{2}$, chéo góc $45^\circ$). Cách nhân tọa độ cho `1×1 + 0×1 = 1`, còn cách hình học cho $1 \times \sqrt{2} \times \frac{\sqrt{2}}{2} = 1$. Nhờ tính chất này, máy tính chỉ cần nhân cộng các số là tự động đo được góc giữa hai vector dù ở không gian hàng nghìn chiều.

#### 2. Nhân ma trận (`A @ B`)

Nhân ma trận thực chất là chạy nhiều phép Dot Product cùng một lúc. Để tính ô ở hàng `i`, cột `j` của kết quả `C = A @ B`, ta lấy hàng `i` của `A` đem Dot Product với cột `j` của `B`.

Quy tắc sống còn về kích thước là hai số ở giữa bắt buộc phải bằng nhau: `(M, K) @ (K, N)` sẽ cho ra `(M, N)`.

Xét hai ma trận `2 × 2`:

```text
A = [[1, 2],      B = [[5, 0],
     [3, 4]]           [1, 2]]
```

Tính từng ô một: ô `(0, 0)` lấy `[1, 2] · [5, 1] = 7`; ô `(0, 1)` lấy `[1, 2] · [0, 2] = 4`; ô `(1, 0)` lấy `[3, 4] · [5, 1] = 19`; ô `(1, 1)` lấy `[3, 4] · [0, 2] = 8`. Kết quả là `[[7, 4], [19, 8]]`.

Trong AI, nếu bạn có 32 câu hỏi và mỗi câu là vector 128 số (`shape = (32, 128)`), nhân với ma trận trọng số `W` có `shape = (128, 64)` sẽ biến đổi đồng loạt cả 32 câu sang không gian 64 số (`shape = (32, 64)`) chỉ trong một bước tính trên GPU.

#### 3. Chuyển vị ($A^T$) và Ma trận hạng thấp (Low-Rank)

Phép chuyển vị (`A.T`) lật ngang thành dọc (hàng thành cột), biến ma trận `(2, 3)` thành `(3, 2)`.

Khái niệm Low-Rank rất dễ hiểu qua một ma trận `3 × 3` mà cả ba hàng đều lặp lại cùng một quy luật:

```text
M = [[ 2,  4,  6],     [[1],
     [ 4,  8, 12],  =   [2],  @  [[2, 4, 6]]
     [ 6, 12, 18]]      [3]]
```

Thay vì lưu 9 con số, ta tách `M` thành tích của một cột `(3, 1)` và một hàng `(1, 3)`, chỉ tốn 6 số. Phóng to lên quy mô LLM, một ma trận `4096 × 4096` cần 16.7 triệu số; nhưng nếu tách thành hạng `r = 8` dạng `(4096, 8) @ (8, 4096)` thì chỉ cần `65,536` số, nhỏ hơn 256 lần. Đây là nền tảng toán học của kỹ thuật LoRA ở Nhánh 1.

---

### L0.3: Giải Tích 20/80

#### 1. Đạo hàm thường và Đạo hàm riêng

Bản chất cách tính của đạo hàm thường ($\frac{dy}{dx}$, chữ `d` thẳng) và đạo hàm riêng ($\frac{\partial L}{\partial w_1}$, chữ `∂` cong) giống hệt nhau. Chúng chỉ khác nhau ở số lượng biến đầu vào.

Khi hàm chỉ có một biến đầu vào như $y = x^2$, ta dùng đạo hàm thường. Theo quy tắc lũy thừa (Power Rule), ta hạ số mũ xuống nhân rồi giảm mũ đi 1: $x^2 \to 2x$, $5x \to 5$, còn hằng số đứng một mình có đạo hàm bằng 0. Tại $x = 3$ ($y = 9$), nếu nhích $x$ thêm $0.001$ thành $3.001$ thì $y = 9.006001$, tốc độ thay đổi là $\frac{0.006001}{0.001} \approx 6$, khớp đúng với $2 \times 3 = 6$.

Khi hàm có từ hai biến trở lên, ví dụ độ ngon của ly cà phê phụ thuộc vào lượng đường $w_1$ và lượng sữa $w_2$:

$$L(w_1, w_2) = 3 w_1^2 + 5 w_1 w_2 + 4 w_2$$

Muốn tính đạo hàm riêng theo $w_1$ ($\frac{\partial L}{\partial w_1}$), bạn khóa cứng $w_2$ như một hằng số bình thường rồi tính đạo hàm theo $w_1$: cụm $3w_1^2$ ra $6w_1$, cụm $5w_1w_2$ có hệ số $5w_2$ nên ra $5w_2$, cụm $4w_2$ không chứa $w_1$ nên ra $0$. Vậy $\frac{\partial L}{\partial w_1} = 6w_1 + 5w_2$.

Tương tự, khóa cứng $w_1$ để tính theo $w_2$, ta được $\frac{\partial L}{\partial w_2} = 5w_1 + 4$.

Một mô hình AI có hàng triệu nút vặn như vậy. Mảng gom toàn bộ các đạo hàm riêng lại được gọi là **Gradient** ($\nabla L$):

$$\nabla L = \left[\frac{\partial L}{\partial w_1},\; \frac{\partial L}{\partial w_2}\right] = [6 w_1 + 5 w_2,\; 5 w_1 + 4]$$

#### 2. Cách máy tự tìm đáy (Gradient Descent)

Tưởng tượng bạn bị bịt mắt đứng trên sườn đồi tối đen và muốn đi xuống đáy thung lũng, nơi hàm lỗi nhỏ nhất. Bạn dò độ dốc (đạo hàm) tại vị trí đang đứng: nếu độ dốc dương (đi sang phải là leo lên dốc) thì bước sang trái để giảm $w$; nếu độ dốc âm (đi sang phải là xuống dốc) thì bước sang phải để tăng $w$.

Cả hai trường hợp gộp lại thành một công thức duy nhất:

$$w_{\text{new}} = w_{\text{old}} - \eta \cdot \frac{dL}{dw}$$

> Chú thích ký hiệu
> - **$w_{\text{new}}$**: giá trị trọng số sau khi cập nhật.
> - **$w_{\text{old}}$**: giá trị trọng số trước khi cập nhật.
> - **$\eta$** (*ê-ta*): Learning Rate, tức độ dài mỗi bước đi (ví dụ 0.01).
> - **$\frac{dL}{dw}$**: đạo hàm (độ dốc) của hàm lỗi $L$ theo $w$.

Ví dụ thế số lần đầu với $\textcolor{#2563eb}{w_{\text{old}} = 3}$, $\textcolor{#059669}{\eta = 0.01}$ và độ dốc $\textcolor{#be123c}{\frac{dL}{dw} = -5}$ (âm, đi sang phải là xuống dốc):

$$w_{\text{new}} = \textcolor{#2563eb}{3} - \textcolor{#059669}{0.01} \times (\textcolor{#be123c}{-5}) = 3 + 0.05 = 3.05$$

Dấu trừ gặp số âm tự đổi thành dấu cộng, nên máy tự động tăng $w$ sang phải đúng hướng xuống đáy.

#### 3. Chain Rule trên mạng 2 lớp và công thức tổng quát $N$ lớp

Gắn vào bài toán dự đoán giá nhà với mạng 2 lớp để thấy rõ vai trò của từng biến. Diện tích nhà cố định là $x = 2$ (trăm m²), giá nhà thật là $y_{\text{true}} = 10$ (tỷ), hai trọng số khởi tạo là $w_1 = 3$ và $w_2 = 1$:

```python
u = w1 * x            # Lớp 1: u = 3 * 2 = 6   (biến tạm sau Lớp 1)
y = w2 * u            # Lớp 2: y = 1 * 6 = 6   (dự đoán cuối của AI)
L = (y - y_true)**2   # Loss = (6 - 10)^2 = 16 (điểm phạt vì đoán sai)
```

Đường đi của dữ liệu là `x → [w1] → u → [w2] → y → L`.

Với **Lớp 2 ($w_2$)**, biến $w_2$ nằm trực tiếp trong công thức $y = w_2 \cdot u$. Đi ngược từ $L$ về $w_2$ chỉ qua một trạm trung gian là $y$ (2 chặng):

$$\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial y} \times \frac{\partial y}{\partial w_2}$$

Thế số lần đầu với $\textcolor{#be123c}{\frac{\partial L}{\partial y} = -8}$ và $\textcolor{#2563eb}{\frac{\partial y}{\partial w_2} = u = 6}$:

$$\frac{\partial L}{\partial w_2} = (\textcolor{#be123c}{-8}) \times \textcolor{#2563eb}{6} = -48$$

Với **Lớp 1 ($w_1$)**, biến $w_1$ không xuất hiện trực tiếp trong $y$ mà nằm bên trong biến tạm $u$. Đi ngược từ $L$ về $w_1$ phải qua hai trạm trung gian là $y$ và $u$ (3 chặng):

$$\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial y} \times \frac{\partial y}{\partial u} \times \frac{\partial u}{\partial w_1}$$

Thế số với $\textcolor{#be123c}{\frac{\partial L}{\partial y} = -8}$, $\textcolor{#059669}{\frac{\partial y}{\partial u} = w_2 = 1}$ và $\textcolor{#c26d0a}{\frac{\partial u}{\partial w_1} = x = 2}$:

$$\frac{\partial L}{\partial w_1} = (\textcolor{#be123c}{-8}) \times \textcolor{#059669}{1} \times \textcolor{#c26d0a}{2} = -16$$

Mẹo kiểm tra công thức: nhìn các đạo hàm riêng như phân số nối đuôi nhau, $\partial y$ ở mẫu triệt tiêu $\partial y$ ở tử, $\partial u$ ở mẫu triệt tiêu $\partial u$ ở tử, cuối cùng còn đúng $\frac{\partial L}{\partial w_1}$.

Với mạng có **$N$ lớp**, ta đánh số lớp từ trái sang phải (`1` là lớp đầu, `N` là lớp cuối), nhưng khi tính đạo hàm thì đi ngược từ phải sang trái (từ $L$ lùi về):

```text
Chiều đánh số lớp (Forward, trái → phải):
   x ──▶ [Lớp 1] ──▶ [Lớp 2] ──▶ [Lớp 3] ──▶ [Lớp 4] ──▶ L
         (k = 1)     (k = 2)     (k = 3)     (k = N = 4)

Chiều Chain Rule chạy (Backward, đi ngược từ L bên phải ← về trái):
         ◀────────────── dài nhất (5 bước) ─────────────◀── L
                                             ◀─ ngắn nhất (2 bước) ─ L
```

$$\frac{\partial L}{\partial w_k} = \underbrace{\frac{\partial L}{\partial u_N} \times \frac{\partial u_N}{\partial u_{N-1}} \times \dots \times \frac{\partial u_{k+1}}{\partial u_k}}_{\text{chain from the last layer down to } u_k} \times \underbrace{\frac{\partial u_k}{\partial w_k}}_{\text{step inside layer } k}$$

> Chú thích ký hiệu
> - **$N$**: tổng số lớp của mạng.
> - **$k$**: số thứ tự của lớp đang xét, đếm từ trái sang phải ($1 \le k \le N$).
> - **$u_k$**: đầu ra trung gian của lớp thứ $k$ (với lớp cuối $u_N = y$).
> - **$w_k$**: trọng số nằm trong lớp thứ $k$.

Khi mạng có nhiều nhánh đan chéo, bạn chỉ cần nhớ hai quy tắc: đi nối tiếp trên một đường thì **nhân** các đạo hàm lại; khi một trọng số $w$ rẽ ra nhiều nhánh song song (ví dụ qua $a$ và $b$) rồi gộp lại ở $L$ thì **cộng** kết quả của tất cả các nhánh:

$$\frac{\partial L}{\partial w} = \left(\frac{\partial L}{\partial a} \times \frac{\partial a}{\partial w}\right) + \left(\frac{\partial L}{\partial b} \times \frac{\partial b}{\partial w}\right)$$

#### 4. Vanishing và Exploding Gradient: nguyên nhân và cách xử lý

Vì Chain Rule nhân nối tiếp qua nhiều lớp, nếu mỗi lớp có đạo hàm bằng 0.25 qua 20 lớp thì tích giảm còn $0.25^{20} \approx 0$ (**Vanishing Gradient**), làm các lớp đầu đứng im không học được. Ngược lại, nếu mỗi lớp là 2.0 qua 20 lớp thì tích nổ thành $2^{20} = 1,048,576$ (**Exploding Gradient**), dẫn tới `NaN`.

Để trị **Exploding Gradient**, cách chuẩn trong gần như mọi mô hình hiện đại là **Gradient Clipping**: đặt trần độ lớn (ví dụ `max_norm = 1.0`), nếu gradient vượt quá thì thu nhỏ độ dài về đúng 1.0 trong khi vẫn giữ nguyên hướng đi. Trong PyTorch, thao tác này chỉ tốn một dòng ngay trước `optimizer.step()`:

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Để trị **Vanishing Gradient**, các kiến trúc hiện đại kết hợp bốn giải pháp:

- Dùng hàm kích hoạt `ReLU` hoặc `GELU` thay cho `Sigmoid` (nhánh dương của ReLU có đạo hàm luôn bằng 1, thay vì tối đa 0.25 như Sigmoid).
- Nối đường tắt cộng (**Residual / Skip Connection**) $y = x + f(x)$ để đạo hàm có dạng $1 + f'(x)$, giữ lại số 1 làm đường cao tốc cho gradient chảy qua hàng trăm lớp.
- Dùng lớp chuẩn hóa (`LayerNorm` / `BatchNorm`) để kéo dữ liệu giữa các tầng về vùng ổn định (`Mean ≈ 0, Std ≈ 1`).
- Khởi tạo trọng số thông minh (`He` / `Xavier Init`) bằng cách chia cho $\sqrt{n_{\text{in}}}$ để tín hiệu không bị phình to hay teo nhỏ ngay từ vòng đầu.

---

### L0.4: Xác Suất & Thống Kê 20/80

#### 1. Mean ($\mu$) và Variance ($\sigma^2$)

Mean ($\mu$) là trung bình cộng, cho biết tâm của dữ liệu nằm ở đâu. Variance ($\sigma^2$) đo độ tản mác rộng hay hẹp của dữ liệu quanh tâm; lấy căn bậc hai của Variance ta được độ lệch chuẩn ($\sigma$).

Ví dụ, lớp A có điểm `[5, 5, 5, 5]` (Mean = 5, Variance = 0), còn lớp B có điểm `[1, 2, 8, 9]` (Mean vẫn bằng 5, nhưng Variance = 12.5 vì điểm phân hóa mạnh).

#### 2. Cộng nhiều số ngẫu nhiên và lý do chia cho $\sqrt{d}$

Xét phép Dot Product của hai mảng dài $d$ mà mỗi phần tử chỉ là số nhỏ $+1$ hoặc $-1$. Khi mảng ngắn ($d = 4$), kết quả loanh quanh mức 1 đến 2. Nhưng khi mảng dài ($d = 100$), giả sử có 65 cặp cùng dấu và 35 cặp trái dấu, tổng sẽ vọt lên $65 - 35 = 30$.

Nói chung, cộng $d$ số ngẫu nhiên độc lập có phương sai 1 sẽ làm phương sai tổng tăng lên $d$ (độ lệch chuẩn phình to $\sqrt{d}$ lần). Khi chia kết quả cho $\sqrt{d}$ (ở ví dụ trên là $30 / \sqrt{100} = 3.0$), ta kéo con số về lại kích cỡ gọn gàng quanh `±1`. Việc này rất quan trọng ở bài `L1.4` và Nhánh 1 vì các con số quá lớn đưa vào hàm mũ $e^x$ ($e^{30} \approx 10^{13}$) sẽ làm bão hòa đạo hàm.

#### 3. Covariance (Hiệp phương sai) và Ma trận Hiệp phương sai ($\Sigma$)

Nếu Variance đo độ dao động của một biến duy nhất, thì Covariance đo xem **một cặp hai biến** có tăng giảm cùng chiều với nhau không.

Lấy ví dụ 3 người có cặp `(Chiều cao X, Cân nặng Y)` là `(160, 50)`, `(170, 65)` và `(180, 80)`. Trung bình chiều cao là $\mu_X = 170$ và cân nặng là $\mu_Y = 65$. Ta đặt điểm trung bình `(170, 65)` làm tâm chữ thập chia mặt phẳng thành 4 góc, rồi nhân hai độ lệch `(X - 170)` và `(Y - 65)` của từng người:

- Người 1 (`-10`, `-15`): `(-10) × (-15) = +150` (cả hai đều thấp hơn trung bình, tích dương).
- Người 2 (`0`, `0`): `0 × 0 = 0`.
- Người 3 (`+10`, `+15`): `(+10) × (+15) = +150` (cả hai đều cao hơn trung bình, tích dương).

Lấy trung bình ba tích đó, ta được $\text{Cov}(X, Y) = (150 + 0 + 150) / 3 = +100$. Kết quả dương nghĩa là hai đại lượng biến động cùng chiều (cao hơn đi kèm nặng hơn). Kết quả âm nghĩa là ngược chiều (như giờ chơi game và điểm thi), còn xấp xỉ 0 nghĩa là không tương quan tuyến tính.

Khi có nhiều cột dữ liệu, ta lập một bảng đối chiếu từng cặp gọi là **Ma trận Hiệp phương sai ($\Sigma$)**: các ô trên đường chéo là `Variance` của từng cột (vì `Cov(X, X) = Var(X)`), còn các ô ngoài đường chéo là `Covariance` giữa các cặp cột. Ma trận này mô tả hình dáng và độ nghiêng của đám mây dữ liệu, được dùng để nén dữ liệu (PCA) và so sánh hai tập ảnh trong chỉ số FID ở Nhánh 4.

Lưu ý hai điểm về Covariance: thứ nhất, giá trị `+100` phụ thuộc vào đơn vị đo (đổi `cm` sang `m` thì giảm còn `+1.0`), nên muốn đo độ mạnh trên thang chuẩn `[-1, +1]` người ta chia cho $\sigma_X \sigma_Y$ để ra **Correlation**. Thứ hai, Mean và Covariance chỉ mô tả được một khung elip xấp xỉ quanh đám mây dữ liệu, nên một cụm đặc ở giữa và một vòng nhẫn rỗng ruột vẫn có thể có cùng Mean và Covariance.

#### 4. Phân biệt `L` (Loss) và `ln(p)` trong Cross-Entropy

Nhiều người mới hay nhầm giữa `L` và `ln(p)`. Thực chất, `L` (Loss) là **tên biến** lưu điểm phạt của AI (tùy bài toán có thể gán công thức bình phương sai số `(y - y_true)²` hoặc `-ln(p)`). Còn `ln(p)` (trong Python là `math.log(p)`) chỉ là **phép toán logarit tự nhiên**, hỏi số $e \approx 2.718$ mũ mấy thì bằng $p$. Vì xác suất $p$ nằm trong $(0, 1]$, `ln(p)` luôn ra số âm, nên ta thêm dấu trừ thành `-ln(p)` để điểm phạt là số dương.

Lý do chọn `-ln(p)` thay vì phạt tuyến tính `1 - p` nằm ở mức độ răn đe khi AI đoán sai nặng:

| AI đoán xác suất Mèo ($p$) | Phạt kiểu `1 - p` | Phạt Cross-Entropy `L = -ln(p)` | Nhận xét |
| :---: | :---: | :---: | :--- |
| `1.00` (đúng tuyệt đối) | `0.00` | `0.00` | Không phạt |
| `0.50` (lưỡng lự 50/50) | `0.50` | `0.69` | Phạt nhẹ |
| `0.01` (tự tin 99% sai bét) | `0.99` | `4.61` | `1 - p` quá nhẹ; `-ln(p)` phạt rất nặng |
| `0.0001` (sai không tưởng) | `0.9999` | `9.21` | `-ln(p)` vọt lên $+\infty$ ép AI sửa ngay |

---

## 🪵 LEVEL 1: Cốt Lõi Machine Learning & Deep Learning

### L1.1: Quy Trình ML Từ A Đến Z

Hãy đi theo 6 bước của một bài toán thực tế: xây AI phân loại 1,000 bức ảnh Mèo và Chó.

#### Bước 1: Chia dữ liệu thành 3 thư mục tách biệt

Cả 3 thư mục đều chứa ảnh kèm đáp án thật và không trùng nhau bất kỳ ảnh nào, nhưng cách máy đối xử với từng thư mục hoàn toàn khác nhau:

| Thư mục | Số ảnh | Có chạy `Backward` và sửa `w`? | Vai trò thực tế |
| :--- | :---: | :---: | :--- |
| `training/` | 800 ảnh | Có | Sách ôn tập để máy học từ sai lầm |
| `validation/` | 100 ảnh | Tuyệt đối không | Đề thi thử để bạn theo dõi và chọn cấu hình |
| `test/` (Held-out) | 100 ảnh | Tuyệt đối không | Đề thi thật khóa kín, chỉ mở chấm 1 lần cuối |

#### Bước 2: Phân biệt Trọng số và Hyperparameters

Trọng số (`w, b`) là hàng triệu con số bên trong mạng Neural do **máy tự sửa** khi học trên `training/`. Ngược lại, Hyperparameters (như `lr`, `batch_size`, số lớp) là cấu hình bên ngoài do **bạn tự gõ trong code** trước khi bấm chạy.

#### Bước 3: Vòng lặp Training (`Batch`, `Step`, `Epoch`)

Giả sử bạn đặt `lr = 0.01`, `batch_size = 100` và chạy 20 Epochs. Chia 800 ảnh thành 8 gói nhỏ, mỗi gói 100 ảnh gọi là **1 Batch**. Mỗi lần máy học xong 1 Batch (chạy Forward, tính Loss, Backward và cập nhật `w`) gọi là **1 Step**. Học hết sạch cả 800 ảnh (8 Steps) là xong **1 Epoch**.

Với 95% bài toán thông thường, ta chạy Validation sau mỗi 1 Epoch (không chạy sau mỗi Batch vì quá chậm, cũng không đợi hết 20 Epochs mới chấm 1 lần vì lỡ học vẹt sẽ mất bản tốt nhất ở giữa). Riêng với LLM khổng lồ mà 1 Epoch kéo dài hàng tuần, ta đếm `step` và chấm định kỳ bằng câu lệnh `if step % 1000 == 0:`.

```python
lr = 0.01  # Bạn tự chọn trước khi chạy

for epoch in range(1, 21):                 # 20 Epochs
    for batch_x, batch_y in training_set:  # 8 Steps mỗi Epoch
        loss = compute_loss(model(batch_x), batch_y)
        loss.backward()
        w = w - lr * w.grad                # Máy chỉ sửa w trên training_set

    with torch.no_grad():                  # Hết mỗi Epoch: chỉ chấm thử, cấm sửa w
        val_score = evaluate(model, validation_set)
        print(f"Epoch {epoch} | Điểm Validation = {val_score}%")
```

#### Bước 4: Đọc kết quả Validation

Validation giống như chạy `npm test` sau mỗi lần sửa code: nó không sửa code của bạn mà chỉ in ra hai nhóm thông số là `val_loss` (điểm phạt trung bình trên ảnh lạ) và các chỉ số tùy bài toán (`val_acc` cho phân loại, `MAE/RMSE` cho dự đoán số, `Perplexity` cho LLM, `IoU/mAP` cho Detection, `FID` cho tạo sinh ảnh).

Nhìn vào một bảng log thực tế khi chạy 15 Epoch:

```text
Epoch  1 | train_acc: 62%  train_loss: 0.65 | val_acc: 60%  val_loss: 0.67
Epoch  5 | train_acc: 88%  train_loss: 0.28 | val_acc: 86%  val_loss: 0.31
Epoch 10 | train_acc: 94%  train_loss: 0.15 | val_acc: 91%  val_loss: 0.22  <-- Đỉnh: lưu best_model.pt
Epoch 12 | train_acc: 98%  train_loss: 0.05 | val_acc: 88%  val_loss: 0.35  <-- val_loss tăng ngược: bắt đầu học vẹt
Epoch 15 | train_acc: 99%  train_loss: 0.01 | val_acc: 84%  val_loss: 0.52  <-- Học vẹt nặng: dừng
```

Từ bảng log này ta làm ba việc: lưu đúng bản tốt nhất tại Epoch 10 (`Save Best Checkpoint`), tự dừng sớm khi `val_loss` tăng liên tiếp để tiết kiệm GPU (`Early Stopping`), và so sánh giữa các lần chạy thử độc lập (ví dụ `lr = 0.1` được 72%, `lr = 0.01` được 91%, `lr = 0.0001` được 65%) để tự bạn chọn ra lần chạy thắng cuộc.

Hai căn bệnh nhìn thấy ngay qua bảng log là **Underfitting** (cả điểm `training/` lẫn `validation/` đều thấp) và **Overfitting / Học vẹt** (`train_acc` lên tới 99% nhưng `val_acc` tụt giảm và `val_loss` quay đầu tăng ngược).

#### Bước 5: Chấm điểm cuối trên `test/` (Held-out Set)

Vì bạn đã nhìn điểm `validation/` nhiều lần để chọn mô hình, lựa chọn của bạn đã hơi ăn khớp vào 100 ảnh đó. Bước cuối cùng, bạn mở két sắt `test/` chấm đúng một lần duy nhất trên 100 ảnh hoàn toàn mới để đo khả năng tổng quát hóa (Generalization) trung thực nhất.

#### Bước 6: Bốn cách chống Overfitting

Hãy tưởng tượng trong 800 ảnh `training/`, hầu hết ảnh Mèo chụp trên thảm cỏ xanh còn ảnh Chó chụp trên nền gạch trắng. Mô hình học vẹt sẽ chọn đường tắt "nền xanh là Mèo, nền trắng là Chó". Khi gặp bức ảnh Mèo nằm trên giường trắng ở `validation/`, nó đoán sai ngay. Bốn công cụ sau ngăn mô hình học đường tắt như vậy:

1. **Data Augmentation:** lật ảnh, cắt ngẫu nhiên, đổi ánh sáng và màu sắc để "nền xanh" không còn gắn cứng với "Mèo".
2. **Early Stopping:** dừng sớm khi `val_loss` bắt đầu tăng ngược như ở Bước 4.
3. **Dropout:** mỗi Step tắt ngẫu nhiên khoảng 20% neuron (gán đầu ra bằng 0) để mạng không thể ỷ lại vào một nhóm neuron cố định; khi chạy thật (`model.eval()`) thì bật lại toàn bộ.
4. **Weight Decay (phạt trọng số lớn):**

   Mô hình học vẹt thường cần trọng số rất lớn để vẽ đường ranh giới ngoằn ngoèo bám theo từng điểm nhiễu. Ta cộng thêm một khoản phạt tỉ lệ với độ lớn của trọng số vào hàm lỗi:

   $$L_{\text{total}} = L + \lambda \sum w^2$$

   > Chú thích ký hiệu
   > - **$L_{\text{total}}$**: tổng điểm phạt mới.
   > - **$L$**: điểm phạt gốc tính từ dữ liệu.
   > - **$\lambda$** (*lambda*): hệ số điều chỉnh độ mạnh của khoản phạt (ví dụ 0.01).
   > - **$\sum w^2$**: tổng bình phương tất cả các trọng số trong mạng.

   Đạo hàm của khoản phạt $\lambda w^2$ theo $w$ là $2\lambda w$, nên công thức cập nhật trọng số trở thành:

   $$w \leftarrow w - lr \cdot (g + 2\lambda w)$$

   > Chú thích ký hiệu
   > - **$w$**: trọng số đang cập nhật (dấu $\leftarrow$ nghĩa là gán giá trị mới cho $w$).
   > - **$lr$**: tốc độ học (Learning Rate).
   > - **$g$**: gradient từ dữ liệu ($g = \frac{\partial L}{\partial w}$), kéo $w$ theo hướng đoán đúng dữ liệu.
   > - **$2\lambda w$**: lực kéo nhẹ $w$ co dần về 0.

   Thế số lần đầu với $\textcolor{#2563eb}{w = 10}$, $\textcolor{#059669}{lr = 0.1}$, $\textcolor{#c26d0a}{\lambda = 0.01}$ và giả sử dữ liệu không cần trọng số này ($\textcolor{#be123c}{g = 0}$):

   $$w_{\text{new}} = \textcolor{#2563eb}{10} - \textcolor{#059669}{0.1} \cdot \big(\textcolor{#be123c}{0} + 2 \cdot \textcolor{#c26d0a}{0.01} \cdot \textcolor{#2563eb}{10}\big) = 10 - 0.02 = 9.98$$

   Mỗi bước $w$ giảm đi 0.2% (nhân với 0.998). Sau 1,000 bước, $0.998^{1000} \approx 0.135$, nên trọng số thừa bị kéo từ 10 xuống còn khoảng 1.35. Ngược lại, trọng số nào dữ liệu thật sự cần thì lực $g$ đủ mạnh để giữ nó lại. Trong thực tế ta dùng phiên bản `AdamW` (sẽ học ở mục `L1.5`).

---

### L1.2: Từ Đường Thẳng Đến Mạng Neural (Linear Layer & Activation)

Một lớp Linear thực hiện phép tính $y = W x + b$. Nếu bạn xếp 10 lớp Linear nối tiếp mà không có gì ở giữa, hàm bậc 1 lồng trong hàm bậc 1 vẫn chỉ ra một đường thẳng duy nhất (ví dụ $u = 2x + 1$ và $y = 3u + 4$ gộp lại vẫn là $y = 6x + 7$).

Để mạng uốn cong được thành mọi hình dạng phức tạp, ta chèn **Activation Function** (hàm phi tuyến) vào giữa các lớp:

- **ReLU** ($\max(0, x)$): cắt số âm về 0, giữ nguyên số dương. Đây là lựa chọn mặc định cho mạng sâu vì nhánh dương có đạo hàm luôn bằng 1.
- **Sigmoid** ($0 \to 1$): ép mọi số về khoảng $(0, 1)$, dùng làm xác suất nhị phân hoặc làm công tắc đóng/mở (Gate). Nhược điểm là đạo hàm tối đa chỉ 0.25 nên dễ gây Vanishing Gradient nếu xếp nhiều lớp.
- **Tanh** ($-1 \to +1$): tương tự Sigmoid nhưng có tâm tại 0, hay dùng trong RNN và LSTM.

#### Bức tranh toàn cảnh: Từ dữ liệu thô `x` → các lớp ẩn `h₁..hₙ` → đầu ra `p`

Khi xếp nhiều lớp chồng lên nhau, dữ liệu đi qua một dây chuyền nâng cấp ý nghĩa từng bước (**Representation Learning**):

```text
[Lớp 0: Input x]      Dữ liệu thô đổi thành số (pixel ảnh 0..1, mảng số của từ, hoặc bảng số)
       │
       ▼  Lớp đầu (h_1 .. h_10)
[Đặc trưng sơ cấp]    Phát hiện mảnh nhỏ (đường thẳng, góc sáng/tối; ngữ pháp cơ bản)
       │
       ▼  Lớp giữa (h_50)
[Đặc trưng trung cấp] Ghép mảnh thành bộ phận (mắt, tai, họa tiết lông; quan hệ các từ)
       │
       ▼  Lớp sâu (h_n — đầu vào của lớp cuối)
[Đặc trưng cấp cao]   Tóm gọn toàn cảnh ("có tai nhọn + có râu + dáng nằm" / ngữ cảnh câu)
       │
       ▼  Lớp cuối (Linear → Softmax)
[Đầu ra: z → p]       Xác suất % trả ra ngoài (ví dụ: Mèo 92%, Chó 6%, Chim 2%)
```

Các biến $h_1, h_2, \dots, h_n$ (tên từ *hidden*, trạng thái ẩn) chỉ là biến tạm bên trong mạng chuyền từ lớp trước sang lớp sau, tương đương biến $u$ ở bài `L0.3`. Không ai lập trình tay bảo lớp nào tìm cái gì; mạng tự học toàn bộ chuỗi biểu diễn này nhờ Backpropagation.

#### Ví dụ tính tay đầy đủ: Đưa ảnh màu `2 × 2` qua mạng MLP

Xét bức ảnh màu `2 × 2` (4 ô: Đỏ, Xanh lá, Vàng, Trắng, đã chia 255 về 0 và 1), gồm 3 bảng R, G, B có `shape = (3, 2, 2)`:

```text
Bảng R (Đỏ):       Bảng G (Xanh lá):   Bảng B (Xanh dương):
[ [1, 0],          [ [0, 1],           [ [0, 0],
  [1, 1] ]           [1, 1] ]            [0, 1] ]
```

Mạng MLP chỉ nhận đầu vào 1 chiều, nên bước 1 ta duỗi phẳng (`Flatten`) nối đuôi 3 bảng thành 12 số (`shape = (12,)`): `x = [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1]`.

Bước 2, cho `x` qua lớp ẩn Linear + ReLU gồm 2 neuron với `b = [0, 0]`. Neuron 1 có trọng số `w₁ = [1,1,1,1, 0,0,0,0, 0,0,0,0]` (gom tổng kênh Đỏ) tính ra $z_1 = 3.0 \implies h_1 = \text{ReLU}(3.0) = 3.0$. Neuron 2 có trọng số `w₂ = [0,0,0,0, 0,0,0,0, 1,1,1,1]` (gom tổng kênh Xanh dương) tính ra $z_2 = 1.0 \implies h_2 = \text{ReLU}(1.0) = 1.0$. Đầu ra lớp ẩn là `h = [3.0, 1.0]`.

Bước 3, đưa `h = [3.0, 1.0]` qua lớp cuối chấm điểm `[Ảnh tông ấm, Ảnh tông lạnh]` với `W_out = [[1, -1], [-1, 1]]`, ra logits `[+2.0, -2.0]`, qua Softmax thành `[98.2% Ấm, 1.8% Lạnh]`.

Hạn chế của MLP trên ảnh là thao tác duỗi phẳng làm mất thông tin vị trí trên–dưới–trái–phải, và với ảnh lớn `512 × 512 × 3` (786,432 số) thì ma trận trọng số quá khổng lồ. Bạn sẽ học các kiến trúc chuyên đọc ảnh ở Nhánh 3.

| Khái niệm vừa gặp | Hiện tại chỉ cần biết | Sẽ học sâu ở đâu? |
| :--- | :--- | :--- |
| Đổi chữ viết thành `x` (Tokenization & Embedding) | Chữ được cắt thành ID rồi tra bảng ra mảng số | [Nhánh 1: NLP & LLM (`L2.1`)](../01-nlp-and-llm/README.md) |
| Các lớp ẩn chuyên đọc ảnh (`Conv2D`, `ResNet`, `ViT`) | Lớp trượt bộ lọc gom pixel thành hình khối | [Nhánh 3: Computer Vision (`L3–L4`)](../03-computer-vision/README.md) |
| Softmax nằm giữa mạng (Self-Attention & chia $\sqrt{d}$) | Cho các từ hoặc vùng ảnh nhìn lẫn nhau | [Nhánh 1: NLP & LLM (`L3.1`)](../01-nlp-and-llm/README.md) |
| `AdamW` (Adam kết hợp Weight Decay) | Bộ tối ưu chuẩn công nghiệp | Ngay mục `L1.5` bên dưới |

---

### L1.3: Forward Pass, Loss & Backpropagation

Hãy tưởng tượng một pipeline `input -> hàm A -> hàm B -> kết quả`. Khi kết quả bị sai lệch, Backpropagation giống như chạy `git blame` ngược từ cuối về đầu để tính chính xác từng tham số chịu trách nhiệm bao nhiêu cho sai số đó, rồi chỉnh nhẹ chúng theo hướng giảm lỗi.

#### Phân biệt Loss và Gradient

| Khái niệm | Nó là gì | Kiểu giá trị | Trong ví dụ bên dưới |
| :--- | :--- | :--- | :--- |
| **Loss (`L`)** | Điểm phạt: AI đang sai bao nhiêu | 1 con số | `L = 4.5` |
| **Gradient (`∇L`)** | Đạo hàm của `L` theo từng tham số: vặn nút nào theo chiều nào | 1 mảng số cùng shape tham số | `dL/dw = -6`, `dL/db = -3` |

Loss là số trên cái cân (cho biết đang nặng bao nhiêu), còn Gradient là người chỉ đường (nên chỉnh từng nút theo hướng nào). Cụm từ "Loss biến mất" mà người mới hay nói thực ra là **Gradient về 0**: điểm phạt `L` vẫn còn đó, nhưng đạo hàm bằng 0 nên máy không biết sửa theo hướng nào.

Khi chạy ngược qua từng phép toán sơ cấp, chỉ cần nhớ hai quy tắc: gặp phép cộng `z = a + b` thì đạo hàm truyền nguyên xi (nhân 1) về cả `a` lẫn `b`; gặp phép nhân `z = a * b` thì đạo hàm về `a` nhân thêm `b`, còn về `b` nhân thêm `a`. Chính vì phép nhân cần dùng lại giá trị đầu vào lúc chạy xuôi, PyTorch bắt buộc phải lưu toàn bộ giá trị trung gian (**Activations**) trong suốt pha Forward.

#### Ví dụ tính tay một vòng học hoàn chỉnh

Cho đầu vào $x = 2$, trọng số khởi tạo $w = -1$, $b = 3$, đáp án đúng $y_{\text{true}} = 4$, tốc độ học $lr = 0.1$.

Ở **pha xuôi (Forward)**, ta tính và lưu các giá trị trung gian: $z = (-1)\cdot 2 + 3 = 1$, rồi $a = \text{ReLU}(1) = 1$, và điểm phạt $L = 0.5\cdot(a - 4)^2 = 0.5\cdot(1 - 4)^2 = 4.5$.

Ở **pha ngược (Backward)**, chuỗi phụ thuộc là `w, b → z → a → L`. Ta tính ngược từng chặng bằng Chain Rule:

1. Chặng 1 (có công thức trực tiếp $L = 0.5(a - 4)^2$):
   $$\frac{\partial L}{\partial a} = 0.5 \times 2(a - 4) = 1 - 4 = -3$$
2. Chặng 2 (vì $z = 1 > 0$ nên $a = \text{ReLU}(z) = z \implies \frac{\partial a}{\partial z} = 1$):
   $$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \times \frac{\partial a}{\partial z} = (-3) \times 1 = -3$$
3. Chặng 3 (vì $z = wx + b \implies \frac{\partial z}{\partial b} = 1$):
   $$\frac{\partial L}{\partial b} = \frac{\partial L}{\partial z} \times \frac{\partial z}{\partial b} = (-3) \times 1 = -3$$
4. Chặng 4 (vì $z = wx + b \implies \frac{\partial z}{\partial w} = x = 2$):
   $$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \times \frac{\partial z}{\partial w} = (-3) \times 2 = -6$$

Cuối cùng cập nhật trọng số: $w_{\text{new}} = -1 - 0.1(-6) = -0.4$ và $b_{\text{new}} = 3 - 0.1(-3) = 3.3$. Thử tính xuôi lại, $z_{\text{new}} = (-0.4)\cdot 2 + 3.3 = 2.5$, Loss giảm mạnh từ 4.5 xuống còn 1.125 chỉ sau một bước.

```python
import torch

x = torch.tensor(2.0)
w = torch.tensor(-1.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)

loss = 0.5 * (torch.relu(w * x + b) - 4.0) ** 2
loss.backward()
print("dL/dw =", w.grad.item(), "| dL/db =", b.grad.item())  # -6.0 | -3.0
```

---

### L1.4: Phân Loại Đa Lớp — Chuỗi Linear → Softmax → Cross-Entropy, Saturation & Label Smoothing

Mục này đi trọn vẹn mắt xích ở lớp cuối của mọi mô hình phân loại (kể cả LLM đoán từ tiếp theo), từ pha xuôi đến đạo hàm ở pha ngược.

#### 0. Bản đồ chuỗi và ví dụ xuyên suốt

```text
PHA XUÔI (Forward): chỉ tính giá trị
  h ──[Linear: z = W·h + b]──▶ z (logits) ──[Softmax]──▶ p (xác suất) ──[Cross-Entropy với y]──▶ L

PHA NGƯỢC (Backward): đi ngược, nhân các đạo hàm theo Chain Rule
  dL/dW, dL/db, dL/dh  ◀──  dL/dz  ◀──[đạo hàm Softmax]──  dL/dp  ◀──[đạo hàm Cross-Entropy]──  L
```

Hàm (Linear, Softmax, Cross-Entropy) chạy ở pha xuôi, còn đạo hàm của chúng chạy ở pha ngược theo thứ tự đảo ngược. Biến `h` là đặc trưng đã tóm tắt từ các lớp ẩn phía trước (không phải con số mô hình đoán); con số mô hình đoán là xác suất `p` sau Softmax.

Ví dụ xuyên suốt bài này là phân loại 3 lớp `[Mèo, Chó, Chim]`, ảnh thật là Mèo nên nhãn thật `y = [1, 0, 0]`. Lớp cuối nhận `h = [1, 2]` với $b = [0, 0, 0]$ và:

$$W = \begin{bmatrix} 1 & 0.5 \\ 0 & 0.5 \\ -1 & 0.5 \end{bmatrix}\ (\text{shape } (3,2))$$

#### 1. Mắt xích ①: Linear tạo ra Logits

Tính `z = W @ h + b` (`(3, 2) @ (2,) → (3,)`): $z_{\text{Mèo}} = 1\cdot 1 + 0.5\cdot 2 = 2$, $z_{\text{Chó}} = 0\cdot 1 + 0.5\cdot 2 = 1$, và $z_{\text{Chim}} = -1\cdot 1 + 0.5\cdot 2 = 0$.

Ta thu được logits `z = [2, 1, 0]`. Đây là điểm số thô (có thể âm hoặc dương tùy ý), chưa phải xác suất.

#### 2. Mắt xích ②: Softmax biến Logits thành xác suất

$$p_i = \frac{e^{z_i}}{S},\qquad S = \sum_j e^{z_j}$$

> Chú thích ký hiệu
> - **$i$**: chỉ số lớp đang tính (ví dụ Mèo).
> - **$p_i$**: xác suất đầu ra của lớp $i$.
> - **$z_i$**: điểm số thô (logit) của lớp $i$.
> - **$e$**: hằng số Euler ($\approx 2.718$), dùng hàm mũ $e^z$ để mọi số đều dương và giữ nguyên thứ tự lớn bé.
> - **$S$**: tổng các giá trị $e^{z_j}$ chạy qua tất cả các lớp $j$, dùng để chia sao cho tổng xác suất bằng đúng 1.

Thế số lần đầu với $\textcolor{#2563eb}{z_{\text{Mèo}} = 2}$, $\textcolor{#059669}{z_{\text{Chó}} = 1}$, $\textcolor{#c26d0a}{z_{\text{Chim}} = 0}$. Ta có $e^{\textcolor{#2563eb}{2}} = \textcolor{#2563eb}{7.389}$, $e^{\textcolor{#059669}{1}} = \textcolor{#059669}{2.718}$, $e^{\textcolor{#c26d0a}{0}} = \textcolor{#c26d0a}{1.000}$, tổng $S = 11.107$:

$$p = \left[\frac{\textcolor{#2563eb}{7.389}}{11.107},\ \frac{\textcolor{#059669}{2.718}}{11.107},\ \frac{\textcolor{#c26d0a}{1.000}}{11.107}\right] = [\,0.6652,\ 0.2447,\ 0.0900\,]$$

Kết quả là Mèo 66.5%, Chó 24.5%, Chim 9.0%, cộng lại đúng bằng 1.

Hai tính chất cần nhớ của Softmax: thứ nhất, nó chỉ phụ thuộc vào khoảng cách giữa các logit (cộng cùng một số vào mọi logit không đổi kết quả, nên thư viện luôn trừ `max(z)` trước khi lấy mũ để tránh tràn số). Thứ hai, mỗi xác suất $p_i$ phụ thuộc vào cả 3 logit vì mẫu số $S$ chứa cả ba; điều này làm đạo hàm Softmax có dạng bảng 3×3 ở mục 5.

#### 3. Mắt xích ③: Cross-Entropy chấm điểm phạt

Cross-Entropy nhận vào hai mảng: nhãn thật **$y$** (tức $y_{\text{true}}$ do con người dán sẵn, ở đây ảnh thật là Mèo nên $y = [1, 0, 0]$) và xác suất dự đoán **$p$** (tức $y_{\text{guess}}$ AI vừa tính ra ở bước 2, $p = [0.6652, 0.2447, 0.0900]$). Khi chạy thực tế cho người dùng (Inference) thì không có $y$ và không tính Loss.

Công thức tổng quát (bung dấu tổng $\sum$ ra đủ 3 lớp):

$$L = -\sum_i y_i \ln p_i = -\Big(y_{\text{Mèo}}\ln p_{\text{Mèo}} + y_{\text{Chó}}\ln p_{\text{Chó}} + y_{\text{Chim}}\ln p_{\text{Chim}}\Big)$$

> Chú thích ký hiệu
> - **$L$**: điểm phạt (Loss) cần tối thiểu hóa.
> - **$y_i$**: công tắc đáp án thật của lớp $i$ (1 nếu là lớp đúng, 0 nếu là lớp sai).
> - **$p_i$**: xác suất AI dự đoán cho lớp $i$.

Thế số lần đầu với $\textcolor{#2563eb}{y = [1, 0, 0]}$ và $\textcolor{#059669}{p = [0.6652, 0.2447, 0.0900]}$:

$$L = -\Big(\textcolor{#2563eb}{1}\cdot\ln(\textcolor{#059669}{0.6652}) + \textcolor{#2563eb}{0}\cdot\ln(\textcolor{#059669}{0.2447}) + \textcolor{#2563eb}{0}\cdot\ln(\textcolor{#059669}{0.0900})\Big) = -\ln(0.6652) = 0.408$$

Mọi ô có công tắc bằng 0 nhân lên đều biến mất, nên công thức tự rút gọn thành $-\ln p_c$ (với $c$ là lớp đúng). Trong PyTorch, hàm `nn.CrossEntropyLoss` đã gộp sẵn Softmax bên trong theo dạng log-sum-exp ổn định số học, nên bạn truyền thẳng logits $z$ vào:

$$L = -z_c + \ln\sum_j e^{z_j} = -2 + \ln(11.107) = 0.408$$

> Chú thích ký hiệu
> - **$c$**: chỉ số của lớp đáp án đúng (ở đây là Mèo).
> - **$z_c$**: logit của lớp đáp án đúng.
> - **$\sum_j e^{z_j}$**: tổng lũy thừa $e^{z_j}$ của tất cả các lớp $j$.

#### 4. Tổng kết pha xuôi

| Bước | Công thức | Kết quả |
| :---: | :--- | :--- |
| ① Linear | `z = W·h + b` | `[2, 1, 0]` |
| ② Softmax | `p = e^z / Σ e^z` | `[0.6652, 0.2447, 0.0900]` |
| ③ Cross-Entropy | `L = -ln(p_Mèo)` | `0.408` |

#### 5. Pha ngược: đạo hàm từng mắt xích (đi từ phải sang trái)

Ta cần tìm $\frac{\partial L}{\partial z}$ để truyền ngược tiếp về $W, b, h$.

**Bước (a) — Đạo hàm Cross-Entropy theo $p$:** vì đạo hàm của $\ln x$ là $\frac{1}{x}$, ta có $\frac{\partial L}{\partial p_i} = -\frac{y_i}{p_i}$. Với `y = [1, 0, 0]`, kết quả là $\frac{\partial L}{\partial p} = [-1.503,\ 0,\ 0]$.

**Bước (b) — Đạo hàm Softmax (bảng 3×3 Jacobian):** vì mỗi $p_i$ phụ thuộc cả 3 logit, ta có 9 đạo hàm riêng $\frac{\partial p_i}{\partial z_j}$. Dùng quy tắc thương cho $p_i = e^{z_i} / S$:

$$\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i), \qquad \frac{\partial p_i}{\partial z_j} = -p_i p_j \quad (i \ne j)$$

Gộp thành một công thức duy nhất: $\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$, trong đó $\delta_{ij} = 1$ nếu $i = j$ và bằng 0 nếu $i \ne j$. Thay số $p = [0.6652, 0.2447, 0.0900]$ vào ta được bảng Jacobian:

$$J = \begin{bmatrix} 0.2227 & -0.1628 & -0.0599 \\ -0.1628 & 0.1848 & -0.0220 \\ -0.0599 & -0.0220 & 0.0819 \end{bmatrix}$$

Đường chéo mang dấu dương ($p_i(1-p_i)$), các ô còn lại mang dấu âm ($-p_i p_j$), và mỗi hàng luôn cộng lại bằng 0 vì tổng xác suất không đổi bằng 1.

**Bước (c) — Ghép bằng Chain Rule:** logit $z_j$ ảnh hưởng đến $L$ qua cả 3 xác suất, nên ta cộng 3 nhánh lại:

$$\frac{\partial L}{\partial z_j} = \sum_{i=1}^{3} \frac{\partial L}{\partial p_i}\cdot\frac{\partial p_i}{\partial z_j}$$

Vì chỉ có ô Mèo của $\frac{\partial L}{\partial p}$ khác 0 ($-1.503$), ta nhân $-1.503$ với hàng đầu của $J$, thu được $\frac{\partial L}{\partial z} = [-0.335,\ +0.245,\ +0.090]$, trùng khớp hoàn toàn với **`p - y`** $= [0.6652 - 1,\ 0.2447 - 0,\ 0.0900 - 0]$.

**Bước (d) — Chứng minh tổng quát:** với lớp đúng $c$, $\left(-\frac{1}{p_c}\right) \cdot p_c(1 - p_c) = p_c - 1$ (số $p_c$ ở mẫu triệt tiêu $p_c$ trong đạo hàm Softmax). Với lớp sai $j$, $\left(-\frac{1}{p_c}\right) \cdot (-p_c p_j) = p_j$. Quy luật `p - y` đúng cho cả nhãn mềm bất kỳ có tổng bằng 1 (như Label Smoothing).

**Bước (e) — Đi tiếp ngược qua lớp Linear:** đặt $\delta = \frac{\partial L}{\partial z} = [-0.3348,\ 0.2447,\ 0.0900]$. Ta có $\frac{\partial L}{\partial W} = \delta h^\top$, $\frac{\partial L}{\partial b} = \delta$, và $\frac{\partial L}{\partial h} = W^\top \delta = [-0.4248,\ 0]$ để chảy tiếp về các lớp phía trước. Sau 1 bước cập nhật với `lr = 0.5` và chạy xuôi lại, $p_{\text{Mèo}}$ tăng từ 0.665 lên 0.907, còn Loss giảm từ 0.408 xuống 0.098.

```python
import torch, torch.nn.functional as F

z = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)   # logits, shape (1, 3)
y = torch.tensor([0])                                      # lớp đúng = Mèo (chỉ số 0)
loss = F.cross_entropy(z, y)                               # đã gồm Softmax bên trong
loss.backward()
print(loss.item())   # 0.4076
print(z.grad)        # [[-0.3348, 0.2447, 0.0900]] (đúng bằng p - y)
```

| Mắt xích | Pha xuôi | Đạo hàm ở pha ngược |
| :---: | :--- | :--- |
| ③ Cross-Entropy | $L = -\sum y_i\ln p_i$ | $\dfrac{\partial L}{\partial p_i} = -\dfrac{y_i}{p_i}$ |
| ② Softmax | $p_i = \dfrac{e^{z_i}}{\sum e^{z_j}}$ | $\dfrac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$ |
| ② + ③ gộp | | $\dfrac{\partial L}{\partial z} = p - y$ |
| ① Linear | $z = Wh + b$ | $\dfrac{\partial L}{\partial W} = \delta\,h^\top,\ \dfrac{\partial L}{\partial b} = \delta,\ \dfrac{\partial L}{\partial h} = W^\top\delta$ |

#### 6. Cạm bẫy Bão Hòa Softmax (Softmax Saturation)

Nếu đầu vào của Softmax quá lớn, ví dụ `z = [20.0, 5.0, 0.0]`, ta có $e^{20} \approx 485{,}165{,}195$ còn $e^5 \approx 148$, nên xác suất thành `[99.99997%, 0.00003%, 0%]`. Khi đó hệ số đạo hàm $p_1(1 - p_1) \approx 0.0000003 \approx 0$, khiến toàn bộ bảng Jacobian $J$ gần như bằng 0 và gradient bị bóp nghẹt.

Khi Softmax nằm ở lớp cuối ngay trước Cross-Entropy, hai đạo hàm gộp thành `p - y` nên hệ số $p(1-p)$ đã bị triệt tiêu và an toàn. Nhưng khi Softmax nằm ở giữa mạng (như trong Attention của Transformer, không có Cross-Entropy ngay sau), $p(1-p)$ giữ nguyên nên ta phải chia cho $\sqrt{d}$ trước Softmax.

#### 7. Overconfidence, Label Smoothing và Z-Loss

Khi dùng nhãn cứng One-hot `[1, 0, 0]`, để Loss $-\ln(p_{\text{Mèo}})$ tiến về 0 thì $p_{\text{Mèo}}$ phải tiến sát 100%, ép mô hình đẩy logit lớp đúng lên vô cực (như `[+50, -20, -20]`). Hệ quả là mô hình mắc bệnh quá tự tin (Overconfidence): kể cả khi gặp ảnh mờ và đoán sai, nó vẫn báo tự tin 99.9%, tức độ hiệu chuẩn (Calibration) rất kém.

**Label Smoothing** làm mềm nhãn cứng bằng cách bớt đi một tỷ lệ nhỏ rồi chia đều cho cả $C$ lớp:

$$y_i^{\text{smooth}} = (1 - \epsilon) \cdot y_i + \frac{\epsilon}{C}$$

> Chú thích ký hiệu
> - **$y_i^{\text{smooth}}$**: nhãn mềm mới của lớp $i$.
> - **$y_i$**: nhãn cứng gốc (1 cho lớp đúng, 0 cho lớp sai).
> - **$\epsilon$** (*epsilon*): tỷ lệ làm mềm do bạn chọn (ví dụ 0.1).
> - **$C$**: tổng số lớp (ở đây là 3).

Thế số lần đầu với $\textcolor{#059669}{\epsilon = 0.1}$ và $\textcolor{#c26d0a}{C = 3}$ (nên $\frac{\epsilon}{C} \approx 0.033$):

- Mèo ($\textcolor{#2563eb}{y_0 = 1}$): $(1 - \textcolor{#059669}{0.1}) \times \textcolor{#2563eb}{1} + \frac{\textcolor{#059669}{0.1}}{\textcolor{#c26d0a}{3}} = 0.933$ (93.3%)
- Chó ($\textcolor{#2563eb}{y_1 = 0}$): $(1 - \textcolor{#059669}{0.1}) \times \textcolor{#2563eb}{0} + \frac{\textcolor{#059669}{0.1}}{\textcolor{#c26d0a}{3}} = 0.033$ (3.3%)
- Chim ($\textcolor{#2563eb}{y_2 = 0}$): $(1 - \textcolor{#059669}{0.1}) \times \textcolor{#2563eb}{0} + \frac{\textcolor{#059669}{0.1}}{\textcolor{#c26d0a}{3}} = 0.033$ (3.3%)

Nếu mô hình cố đẩy logit lên `[+50, -20, -20]` để ra 99.999%, nó sẽ bị phạt ngược lại vì vượt quá mục tiêu 93.3%. Nhờ vậy mô hình dừng ở khoảng cách logit vừa phải ($\ln(0.933 / 0.033) \approx 3.3$), ngăn phân phối quá tự tin và cải thiện Calibration, đánh đổi bằng việc log-likelihood trên nhãn cứng giảm nhẹ. Lưu ý rằng Label Smoothing chỉ giới hạn độ tự tin, không chặn trần độ chính xác (Accuracy) vì quyết định cuối dùng `argmax` chọn lớp lớn nhất.

Một hướng khác giữ nguyên nhãn cứng 100% (dùng trong các mô hình lớn như PaLM để ổn định số học) là **Z-Loss**, cộng thêm khoản phạt nhỏ lên bình phương log-normalizer:

$$L_{\text{total}} = L_{\text{CE}} + \alpha \cdot \Big(\log \sum_i e^{z_i}\Big)^2$$

> Chú thích ký hiệu
> - **$L_{\text{total}}$**: tổng điểm phạt mới.
> - **$L_{\text{CE}}$**: điểm phạt Cross-Entropy gốc.
> - **$\alpha$** (*alpha*): hệ số phạt rất nhỏ (ví dụ $10^{-4}$).
> - **$z_i$**: logit của lớp thứ $i$.

Với 2 lớp `[z, 0]` và $\alpha = 10^{-4}$, tổng Loss đạt đáy tại $z \approx 6.5$ (`0.0057`), vượt qua mốc đó (lên 10 hay 20) khoản phạt Z-Loss đẩy tổng Loss tăng ngược lên, giữ logits không chạy tới vô cực.

---

### L1.5: Optimizer & Giải Phẫu VRAM

Thuật toán SGD thuần (`w = w - lr * g`) dùng chung một tốc độ học cho mọi tham số. Trong thực tế, chuẩn công nghiệp là **Adam / AdamW**, tự điều chỉnh bước nhảy riêng cho từng tham số bằng cách lưu thêm hai biến trạng thái (Optimizer States) cho mỗi trọng số được huấn luyện: `m` (Momentum, quán tính giúp đi mượt) và `v` (Variance, tự giảm bước nhảy cho tham số biến động mạnh).

Điều này giải thích tại sao train AI tốn VRAM gấp nhiều lần chạy Inference. Với một mô hình 7 tỷ tham số (7B) chạy Mixed Precision (trọng số FP16 = 2 bytes, trạng thái Adam FP32 = 4 bytes):

| Thành phần lưu trên GPU VRAM | Kiểu số | Bytes / tham số | Tổng VRAM (7B) |
| :--- | :---: | :---: | :---: |
| 1. Model Weights (chạy Forward/Backward) | FP16 | 2 bytes | 14 GB |
| 2. Gradients (lưu kết quả `backward()`) | FP16 | 2 bytes | 14 GB |
| 3. Adam Master Weights (bản sao chính xác) | FP32 | 4 bytes | 28 GB |
| 4. Adam Momentum (`m`) | FP32 | 4 bytes | 28 GB |
| 5. Adam Variance (`v`) | FP32 | 4 bytes | 28 GB |
| **Tổng bộ nhớ tĩnh (chưa tính Activations)** | — | **16 bytes** | **112 GB** |

Riêng Adam Optimizer States (mục 3, 4 và 5) chiếm tới 84 GB, tương đương 75% tổng VRAM tĩnh. Nếu đóng băng 99% trọng số gốc để không lưu trạng thái Adam cho chúng, VRAM sẽ giảm mạnh. Đây chính là lý do kỹ thuật LoRA ở Nhánh 1 tiết kiệm bộ nhớ khổng lồ.

---

### L1.6: Tư Duy Hiệu Năng Hệ Thống AI

Hai quy luật hệ thống dưới đây sẽ xuất hiện xuyên suốt ở Transformer và Diffusion Models.

Thứ nhất là quy luật bậc hai **$O(N^2)$**. Khi một phép toán bắt mỗi phần tử tương tác với mọi phần tử khác (tương tự hai vòng `for` lồng nhau độ dài $N$), số phép tính tăng theo bình phương của $N$: nếu $N$ tăng gấp 2 lần thì chi phí tăng $2^2 = 4$ lần; nếu $N$ tăng gấp 4 lần thì chi phí tăng $4^2 = 16$ lần.

Thứ hai là mô hình thời gian thực thi tuyến tính theo Định luật Amdahl. Mọi pipeline AI có vòng lặp $k$ bước (như sinh ảnh Diffusion) đều gồm một phần chi phí cố định không đổi cộng với chi phí của $k$ bước lặp:

$$T(k) = T_{\text{fixed}} + k \cdot T_{\text{step}}$$

> Chú thích ký hiệu
> - **$T(k)$**: tổng thời gian xử lý 1 request khi chạy $k$ bước (giây).
> - **$T_{\text{fixed}}$**: chi phí cố định chạy đúng 1 lần (như mã hóa đầu vào, giải mã đầu ra).
> - **$k$**: số bước lặp.
> - **$T_{\text{step}}$**: thời gian thực thi của 1 bước lặp.

Thông lượng (số request mỗi giây) là nghịch đảo $\frac{1}{T(k)}$. Khi có 2 mốc đo thực tế ở $k_1$ và $k_2$, ta luôn giải được hệ hai phương trình bậc nhất để tìm chính xác $T_{\text{fixed}}$ và $T_{\text{step}}$, rồi dự đoán đúng tốc độ ở bất kỳ mức $k$ nào khác.

---

## 🧪 Mini-Lab Tổng Kết Thân Cây

1. Tạo tensor `torch.randn(3, 4)` và kiểm chứng sự khác nhau giữa `.mean(dim=0)` (shape `(4,)`) và `.mean(dim=1)` (shape `(3,)`).
2. Chạy đoạn code kiểm chứng quy tắc phương sai $\sqrt{d}$:
   ```python
   import torch
   for d in [16, 64, 512]:
       q, k = torch.randn(10000, d), torch.randn(10000, d)
       dots = (q * k).sum(dim=1)
       print(f"d={d:3d} | Var(q·k)={dots.var():.1f} | Sau khi chia √d: {(dots / d**0.5).var():.2f}")
   ```
3. Xem và tự gõ lại [micrograd](https://github.com/karpathy/micrograd) của Andrej Karpathy (~100 dòng Python tự xây Backpropagation từ con số 0).

👉 **Bước tiếp theo:** Chọn [Nhánh 1: NLP & LLMs](../01-nlp-and-llm/README.md) hoặc [Nhánh 3: Computer Vision](../03-computer-vision/README.md).
