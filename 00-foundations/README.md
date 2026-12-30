# 🪵 Học Phần 00: Nền Tảng Toán Thực Dụng, ML & Deep Learning (Thân Cây)

> **Vị trí trên cây:** Gốc & Thân cây (`Level 0 → Level 1`).  
> **Điều kiện tiên quyết:** Biết lập trình cơ bản (biến, vòng lặp, mảng). **Không giả định bạn nhớ Toán đại học hay biết bất kỳ ký hiệu ML nào.**  
> **Cam kết sư phạm:** Mọi ký hiệu lạ (`(4,)`, `dim=0`, $\sum$, $\partial$, $\nabla$, `log`, `e^x`) đều được giải thích rõ **nó là gì, đọc thế nào, và chạy ra số gì** trước khi dùng.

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
    ├── L1.4: Phân loại đa lớp (Chuỗi Linear → Softmax → Cross-Entropy xuôi & ngược, Saturation, Label Smoothing)
    ├── L1.5: Optimizer & Giải phẫu VRAM (SGD, Adam & tại sao tốn RAM?)
    └── L1.6: Tư duy Hiệu năng Hệ thống AI (Big-O & Định luật Amdahl)
```

---

## 🌱 LEVEL 0: Toán Thực Dụng & Dữ Liệu (Tuần 1)

### L0.1: Tensor, Shape, Axis (`dim`) & Broadcasting
- **Điều kiện tiên quyết:** Biết Array trong JS/Python.
- **Ẩn dụ Web Dev:** **Tensor** chỉ là một **Array nhiều chiều chứa toàn số thực**, được đặt tên sang chảnh hơn thôi! Điểm khác biệt duy nhất là Tensor chạy trên thư viện C++/GPU nên cộng/nhân hàng triệu số cùng lúc mà không cần bạn tự viết vòng lặp `for`.

#### 1. Hiểu `shape` trong 1 câu (Quy tắc đếm ngoặc vuông `[ ]`)
> **`shape` là danh sách đếm số phần tử của từng lớp ngoặc vuông `[ ]` từ ngoài vào trong.**  
> **Trong `(...)` có bao nhiêu con số = có bấy nhiêu lớp ngoặc `[ ]` lồng nhau (= số chiều)!**

Hãy nhìn trực tiếp từng cấp độ:
- **`shape = ()` — 0 chiều (Scalar / 1 con số đơn):**
  ```python
  x = 5   # Không có dấu ngoặc [ ] nào -> 0 chiều -> danh sách rỗng ()
  ```
- **`shape = (4,)` — 1 chiều (Vector / Mảng 1 chiều):**
  ```python
  x = [10, 20, 30, 40]   # 1 lớp ngoặc [ ], bên trong có 4 số -> (4,)
  ```
  > 💡 **Tại sao lại có dấu phẩy thừa ở `(4,)`?** Chỉ là **cú pháp Python**, không liên quan đến Toán! Trong Python, `(4)` là số nguyên `4` đặt trong ngoặc toán học; muốn tạo 1 **Tuple (danh sách cố định) gồm 1 phần tử**, Python bắt buộc viết thêm dấu phẩy `(4,)`.
- **`shape = (3, 4)` — 2 chiều (Matrix / Bảng Excel 3 hàng × 4 cột):**
  ```python
  x = [
      [1, 2, 3, 4],   # hàng 0 (4 số)
      [5, 6, 7, 8],   # hàng 1 (4 số)
      [9, 0, 1, 2],   # hàng 2 (4 số)
  ]
  # Đếm từ ngoài vào trong: ngoài có 3 hàng, mỗi hàng có 4 số -> (3, 4)
  ```
- **`shape = (2, 3, 4)` — 3 chiều (2 bảng Excel `3×4` xếp chồng nhau):**
  - Ứng dụng thật: 1 bức ảnh màu `512×512` là **3 bảng số** (Đỏ R, Xanh lá G, Xanh dương B) xếp chồng nhau → `shape = (3, 512, 512)`.
  - Nếu gom **32 bức ảnh** vào 1 lượt xử lý (gọi là 1 **Batch**): `shape = (32, 3, 512, 512)`.

**⚠️ Bẫy dễ nhầm nhất — So sánh 3 mảng trông gần giống nhau:**
- `[1, 2, 3, 4]` → `shape = (4,)` (1 chiều: 1 dãy 4 số)
- `[[1, 2, 3, 4]]` → `shape = (1, 4)` (2 chiều: 1 bảng có **1 hàng, 4 cột**)
- `[[1], [2], [3], [4]]` → `shape = (4, 1)` (2 chiều: 1 bảng có **4 hàng, 1 cột**)

#### 2. Hiểu `dim` (hay `axis`) mà không bao giờ nhầm hàng/cột
Giả sử bạn có bảng điểm `X` gồm **2 học sinh** (hàng) và **3 môn học** (cột) → `shape = (2, 3)`:
```python
X = [
    [6, 8, 10],   # Học sinh 0 (dim=0 chỉ số 0)
    [4, 6,  8],   # Học sinh 1 (dim=0 chỉ số 1)
]
```
> **Quy tắc nhớ:** Truyền `dim=k` nghĩa là **"ép dẹp / gộp chiều số `k` lại thành 1 con số"**:
- `X.mean(dim=0)` → ép chiều `0` (gộp 2 học sinh lại) → shape `(2, 3)` mất số `2`, còn `(3,)` = **`[5, 7, 9]`** (điểm trung bình **từng môn**).
- `X.mean(dim=1)` → ép chiều `1` (gộp 3 môn lại) → shape `(2, 3)` mất số `3`, còn `(2,)` = **`[8, 6]`** (điểm trung bình **từng học sinh**).

#### 3. Hiểu Broadcasting (Tự động nhân bản để khớp kích thước)
Nếu bạn cộng bảng `X` có shape `(2, 3)` với mảng thưởng điểm `bonus = [1, 2, 3]` có shape `(3,)`:
- Bạn không cần viết vòng lặp `for` cho từng học sinh! Bạn **chỉ gõ `X + [1, 2, 3]`** (1 hàng duy nhất); NumPy/PyTorch sẽ **tự động copy ngầm** `[1, 2, 3]` ra thành 2 hàng giống hệt nhau để khớp với `X`:
  ```text
  Code bạn viết:                 Máy tự copy ngầm (Broadcasting):        Kết quả:
  [[6, 8, 10],                   [[6, 8, 10],     [[1, 2, 3],            [[7, 10, 13],
   [4, 6,  8]]  + [1, 2, 3] ──▶   [4, 6,  8]]  +   [1, 2, 3]] (ngầm)  =   [5,  8, 11]]
  ```
- **Quy tắc kiểm tra hợp lệ:** Xếp 2 shape thẳng hàng từ **phải sang trái**. Từng cặp số phải **bằng nhau** hoặc **một trong hai bằng `1`**. Nếu không khớp → báo lỗi.

> ✅ **Tự kiểm tra nhanh (5 giây):** Mảng `[[10, 20], [30, 40], [50, 60]]` có `shape` là gì?  
> *Gợi ý:* Ngoài có 3 mảng con, trong mỗi mảng con có 2 số → `(3, 2)`.

---

### L0.2: Đại Số Tuyến Tính 20/80 (Vector, Dot Product, Nhân Ma Trận & Low-Rank)
- **Điều kiện tiên quyết:** `L0.1`.
- **Giải mã ký hiệu lạ:** Ký hiệu $\sum_{i=1}^{d} a_i b_i$ đọc là *"vòng lặp `for` từ `i = 1` đến `d`, lấy `a[i] * b[i]` rồi cộng dồn tất cả lại"*.

#### 1. Dot Product (Tích vô hướng) — Hàm đo độ "cùng chí hướng"
Cho 2 mảng 1 chiều cùng độ dài, ví dụ sở thích của User A và phim B theo 3 thể loại `[Hành động, Hài, Kinh dị]`:
- User A: `a = [5, 1, 0]` (rất thích Hành động, không thích Kinh dị)
- Phim B: `b = [4, 2, 0]` (phim Hành động pha Hài)
- Phim C: `c = [0, 0, 5]` (phim thuần Kinh dị)

Cách tính **Dot Product** (nhân từng cặp cùng vị trí rồi cộng hết lại):
- `dot(a, b) = 5×4 + 1×2 + 0×0 = 20 + 2 + 0 = 22` → **Điểm rất cao** (rất hợp gu!).
- `dot(a, c) = 5×0 + 1×0 + 0×5 = 0` → **Bằng 0** (hoàn toàn không liên quan — trong hình học gọi là **vuông góc**!).

**Tại sao có tới 2 công thức (1 cái chỉ nhân cộng số, 1 cái có $\cos(\theta)$)?**
- Đây là **2 cách viết khác nhau của CÙNG MỘT GIÁ TRỊ** (được chứng minh bằng Định lý Hàm số Cos trong hình học):
  1. **Cách Đại số (máy tính luôn dùng):** $a \cdot b = a_1 b_1 + a_2 b_2 + \dots$ — chỉ cần nhân cộng các tọa độ, **không cần đo góc $\theta$**.
  2. **Cách Hình học (để hiểu ý nghĩa):** $a \cdot b = \|a\| \cdot \|b\| \cdot \cos(\theta)$, với $\|a\| = \sqrt{a_1^2 + a_2^2 + \dots}$ là độ dài mũi tên vector.
- **Kiểm chứng bằng ví dụ 2D thật:** Cho `a = [1, 0]` (nằm ngang trục X, dài `1`) và `b = [1, 1]` (chéo góc **`45°`**, dài $\sqrt{1^2+1^2} = \sqrt{2}$):
  - *Tính bằng tọa độ (nhân cộng):* `1×1 + 0×1 = 1`
  - *Tính bằng hình học ($\cos 45^\circ = \frac{\sqrt{2}}{2}$):* $1 \times \sqrt{2} \times \frac{\sqrt{2}}{2} = \mathbf{1}$ → **Khớp nhau 100%!**
- Nhờ sự kỳ diệu này, máy tính chỉ cần làm phép nhân cộng siêu nhanh là **tự động biết được góc $\theta$ giữa 2 vector**:
  - Cùng hướng ($\theta = 0^\circ, \cos = 1$) → số dương lớn.
  - Vuông góc ($\theta = 90^\circ, \cos = 0$) → đúng bằng `0`.
  - Ngược hướng ($\theta = 180^\circ, \cos = -1$) → số âm lớn.

#### 2. Matrix Multiplication (Nhân Ma Trận `A @ B`)
**Đừng học thuộc lòng công thức khô khan!** Hãy hiểu nó chỉ là **chạy nhiều phép Dot Product cùng một lúc**:
- Muốn tính ô nằm ở **hàng `i`, cột `j`** của kết quả `C = A @ B`: ta lấy **hàng `i` của `A`** đem **Dot Product** với **cột `j` của `B`**.
- **Quy tắc sống còn về `shape`:**
  ```text
  (M, K)  @  (K, N)  --->  (M, N)
      ▲       ▲
   2 số ở giữa BẮT BUỘC phải bằng nhau (cùng bằng K)!
  ```
- **Ví dụ tính tay từng ô:** Cho $A$ `(2, 2)` và $B$ `(2, 2)`:
  ```text
  A = [[1, 2],      B = [[5, 0],
       [3, 4]]           [1, 2]]
  ```
  - Ô `(hàng 0, cột 0)`: Hàng 0 của A `[1, 2]` · Cột 0 của B `[5, 1]` = `1×5 + 2×1 = 7`
  - Ô `(hàng 0, cột 1)`: Hàng 0 của A `[1, 2]` · Cột 1 của B `[0, 2]` = `1×0 + 2×2 = 4`
  - Ô `(hàng 1, cột 0)`: Hàng 1 của A `[3, 4]` · Cột 0 của B `[5, 1]` = `3×5 + 4×1 = 19`
  - Ô `(hàng 1, cột 1)`: Hàng 1 của A `[3, 4]` · Cột 1 của B `[0, 2]` = `3×0 + 4×2 = 8`
  $\implies C = \begin{bmatrix} 7 & 4 \\ 19 & 8 \end{bmatrix}$.
- **Ứng dụng trong AI:** Nếu bạn có 32 câu hỏi, mỗi câu là vector 128 số (`shape = (32, 128)`), bạn nhân với 1 ma trận trọng số `W` có `shape = (128, 64)` → máy biến đổi cả 32 câu sang không gian 64 số (`shape = (32, 64)`) trong **1 phát tính duy nhất**!

#### 3. Transpose ($A^T$) & Low-Rank Matrix (Ma trận hạng thấp)
- **Transpose (`A.T`):** Lật ngang thành dọc (hàng thành cột). Ma trận `(2, 3)` sau khi `.T` thành `(3, 2)`.
- **Low-Rank (Hạng thấp) — Khái niệm cực kỳ dễ hiểu:**
  Nhìn ma trận `3 × 3` (9 con số) dưới đây:
  ```text
  M = [[ 2,  4,  6],   <-- gấp 1 lần [2, 4, 6]
       [ 4,  8, 12],   <-- gấp 2 lần [2, 4, 6]
       [ 6, 12, 18]]   <-- gấp 3 lần [2, 4, 6]
  ```
  Thực chất cả 3 hàng đều lặp lại cùng 1 thông tin! Ta chỉ cần tách nó thành tích của **1 cột `(3, 1)`** và **1 hàng `(1, 3)`**:
  ```text
  [[1],                 
   [2],   @  [[2, 4, 6]]   =   M
   [3]]
  ```
  - Thay vì lưu `3 × 3 = 9` số, ta chỉ cần lưu `3 + 3 = 6` số.
  - Phóng to lên đời thực trong AI: một ma trận `4096 × 4096` cần **`16,777,216` số**. Nhưng nếu nó có **Rank = 8** (tách thành `(4096, 8) @ (8, 4096)`), ta chỉ cần lưu `4096×8 + 8×4096 = 65,536` số — **nhỏ hơn 256 lần!** *(Sau này ở Nhánh 1, bạn sẽ thấy đây chính là bí mật của LoRA).*

> ✅ **Tự kiểm tra nhanh:** Ma trận `(10, 64)` có nhân được với `(64, 32)` không? Kết quả ra `shape` gì?  
> *Gợi ý:* Hai số ở giữa đều là `64` → nhân được, kết quả ra `(10, 32)`.

---

### L0.3: Giải Tích 20/80 (Đạo Hàm, Đạo Hàm Riêng, Gradient & Chain Rule)
- **Điều kiện tiên quyết:** `L0.2`.

#### 1. Đạo hàm vs Đạo hàm riêng khác gì nhau? (Ẩn dụ Nút Vặn / Slider)
Bản chất **cách tính giống hệt nhau 100%** — chúng chỉ khác nhau ở **số lượng biến đầu vào (số nút vặn)**:

| Tiêu chí | Đạo hàm thường ($\frac{dy}{dx}$ — chữ `d` thẳng) | Đạo hàm riêng ($\frac{\partial L}{\partial w_1}$ — chữ `∂` cong) |
| :--- | :--- | :--- |
| **Khi nào dùng?** | Hàm chỉ có **1 biến đầu vào** (`f(x)`) | Hàm có **từ 2 biến trở lên** (`L(w1, w2, ...)`) |
| **Cách hiểu** | Nhích nút `x` lên 1 chút → `y` đổi gấp mấy lần? | **Khóa cứng** mọi nút khác, chỉ nhích **riêng nút `w1`** → `L` đổi gấp mấy lần? |
| **Cách tính** | Tính đạo hàm bình thường theo `x` | Coi mọi biến khác là **hằng số cố định**, tính đạo hàm bình thường theo `w1` |

- **Quy tắc tính nhanh nhớ suốt đời (Power Rule):**
  - Hằng số đứng một mình (ví dụ `7`) không đổi khi vặn `x` $\implies$ đạo hàm = **`0`**.
  - $c \cdot x$ (ví dụ `5x`) $\implies$ đạo hàm = **`c`** (`5`).
  - $x^n$ $\implies$ hạ mũ `n` xuống nhân, rồi giảm mũ đi 1: $n \cdot x^{n-1}$ (ví dụ $x^2 \to 2x$, $3x^2 \to 6x$).

- **Ví dụ 1 — Đạo hàm thường (1 nút vặn `x`):** Cho $y = x^2$.
  - Đạo hàm: $\frac{dy}{dx} = 2x$.
  - Kiểm chứng bằng số thật tại `x = 3` (`y = 9`): nhích `x` thêm `+0.001` thành `3.001` $\implies y = 3.001^2 = 9.006001$.
  - Tốc độ thay đổi: $\frac{9.006001 - 9}{0.001} = 6.001 \approx \mathbf{6}$ — khớp đúng `2 × 3 = 6`!

- **Ví dụ 2 — Đạo hàm riêng (2 nút vặn `w1` và `w2`):** Cho $L(w_1, w_2) = 3 w_1^2 + 5 w_1 w_2 + 4 w_2$.
  - **Muốn tính $\frac{\partial L}{\partial w_1}$ (chỉ vặn `w1`, KHÓA CỨNG `w2` như một con số thường):**
    - `3 w1²` $\to$ `6 w1`
    - `5 w1 w2` (coi `5 w2` là hằng số đứng trước `w1`!) $\to$ `5 w2`
    - `4 w2` (không chứa `w1` nào → đứng im!) $\to$ `0`
    - $\implies \frac{\partial L}{\partial w_1} = \mathbf{6 w_1 + 5 w_2}$.
  - **Muốn tính $\frac{\partial L}{\partial w_2}$ (ngược lại, KHÓA CỨNG `w1`, chỉ vặn `w2`):**
    - `3 w1²` (không chứa `w2`!) $\to$ `0`
    - `5 w1 w2` (coi `5 w1` là hằng số đứng trước `w2`!) $\to$ `5 w1`
    - `4 w2` $\to$ `4`
    - $\implies \frac{\partial L}{\partial w_2} = \mathbf{5 w_1 + 4}$.

- **Gradient ($\nabla L$ — đọc là "gra-đi-ân") là gì?**
  - Một mô hình AI không có 1 nút vặn mà có hàng triệu nút vặn (`w1, w2, ...`).
  - **Gradient $\nabla L$** chỉ là một **mảng (vector) gom tất cả các đạo hàm riêng lại**:
    $$\nabla L = \left[\frac{\partial L}{\partial w_1},\; \frac{\partial L}{\partial w_2}\right] = [6 w_1 + 5 w_2,\; 5 w_1 + 4]$$

#### 2. Cách máy tự tìm đáy (Gradient Descent)

Tưởng tượng bạn bị bịt mắt đứng trên sườn đồi tối đen và muốn đi xuống đáy thung lũng, nơi hàm lỗi nhỏ nhất. Bạn dò độ dốc (đạo hàm) tại vị trí đang đứng: nếu độ dốc dương (đi sang phải là leo lên dốc) thì bạn bước sang trái để giảm $w$; nếu độ dốc âm (đi sang phải là xuống dốc) thì bạn bước sang phải để tăng $w$.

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

Thế số với $\textcolor{#be123c}{\frac{\partial L}{\partial y} = -8}$ và $\textcolor{#2563eb}{\frac{\partial y}{\partial w_2} = u = 6}$:

$$\frac{\partial L}{\partial w_2} = (\textcolor{#be123c}{-8}) \times \textcolor{#2563eb}{6} = -48$$

Với **Lớp 1 ($w_1$)**, biến $w_1$ không xuất hiện trực tiếp trong $y$ mà nằm bên trong biến tạm $u$. Đi ngược từ $L$ về $w_1$ phải qua hai trạm trung gian là $y$ và $u$ (3 chặng):

$$\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial y} \times \frac{\partial y}{\partial u} \times \frac{\partial u}{\partial w_1}$$

Thế số với $\textcolor{#be123c}{\frac{\partial L}{\partial y} = -8}$, $\textcolor{#059669}{\frac{\partial y}{\partial u} = w_2 = 1}$ và $\textcolor{#c26d0a}{\frac{\partial u}{\partial w_1} = x = 2}$:

$$\frac{\partial L}{\partial w_1} = (\textcolor{#be123c}{-8}) \times \textcolor{#059669}{1} \times \textcolor{#c26d0a}{2} = -16$$

Mẹo kiểm tra công thức: nhìn các đạo hàm riêng như phân số nối đuôi nhau, $\partial y$ ở mẫu triệt tiêu $\partial y$ ở tử, $\partial u$ ở mẫu triệt tiêu $\partial u$ ở tử, cuối cùng còn đúng $\frac{\partial L}{\partial w_1}$.

Với mạng có **$N$ lớp** (`x → u_1 → u_2 → ... → u_N (= y) → L`), ta đánh số lớp từ trái sang phải (`1` là lớp đầu, `N` là lớp cuối), nhưng khi tính đạo hàm thì đi ngược từ phải sang trái (từ $L$ lùi về):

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

#### 4. Vanishing & Exploding Gradient — Nguyên Nhân & Cách Xử Lý Chuẩn Công Nghiệp
- **Nguyên nhân:** Vì Chain Rule nhân nối tiếp qua nhiều lớp:
  - Nếu mỗi lớp có đạo hàm `= 0.25` qua `20` lớp: $0.25^{20} \approx 9 \times 10^{-13} \approx 0$ → **Vanishing Gradient** (các lớp đầu đứng im không học).
  - Nếu mỗi lớp có đạo hàm `= 2.0` qua `20` lớp: $2^{20} = 1,048,576$ → nổ thành `NaN` → **Exploding Gradient**.

- **Cách xử lý Exploding Gradient:**
  - **Gradient Clipping (Vũ khí số 1 — 1 dòng PyTorch):** Đặt trần `max_norm = 1.0`, nếu gradient vượt ngưỡng thì bóp độ dài nó về đúng `1.0` (vẫn giữ nguyên hướng đi đúng!):
    ```python
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    ```
  - Kết hợp giảm Learning Rate (`lr`).

- **Cách xử lý Vanishing Gradient (4 vũ khí chuẩn dùng kết hợp trong mọi mạng hiện đại):**
  1. **Dùng `ReLU` / `GELU` thay cho `Sigmoid`:** Sigmoid có đạo hàm tối đa chỉ `0.25`; còn ReLU ở nhánh dương có đạo hàm luôn bằng **`1.0`**.
  2. **Residual / Skip Connection (`y = x + f(x)` — Vũ khí mạnh nhất!):** Đạo hàm $\frac{\partial y}{\partial x} = \mathbf{1} + f'(x)$ — số **`1`** mở đường cao tốc cộng cho gradient chảy xuyên suốt 100 lớp!
  3. **Normalization (`LayerNorm` / `BatchNorm`):** Liên tục kéo dữ liệu giữa các tầng về vùng gọn gàng (`Mean ≈ 0, Std ≈ 1`).
  4. **Khởi tạo trọng số thông minh (`He` / `Xavier Init`):** Chia trọng số khởi tạo cho $\sqrt{n_{\text{in}}}$ để tín hiệu không phình to hay teo nhỏ ngay từ vòng đầu.

---

### L0.4: Xác Suất & Thống Kê 20/80
- **Điều kiện tiên quyết:** `L0.1`.

#### 1. Mean (Trung bình $\mu$) & Variance (Phương sai $\sigma^2$)
- **Mean ($\mu$):** Trung bình cộng — cho biết **tâm** của dữ liệu nằm ở đâu.
- **Variance ($\sigma^2$):** Đo độ **tản mác** (rộng hay hẹp) của dữ liệu quanh tâm. Lấy căn bậc 2 của Variance ra **Standard Deviation ($\sigma$ — Độ lệch chuẩn)**.
  - *Ví dụ:* Lớp A có điểm `[5, 5, 5, 5]` → Mean = `5`, Variance = `0` (đều tăm tắp).
  - Lớp B có điểm `[1, 2, 8, 9]` → Mean vẫn = `5`, nhưng Variance = `12.5` (phân hóa cực mạnh!).

#### 2. Cộng nhiều số ngẫu nhiên & Tại sao hay chia cho $\sqrt{d}$?
- **Vấn đề khi Dot Product 2 mảng dài `d`:** Giả sử mỗi phần tử trong mảng chỉ là số nhỏ **`+1` hoặc `-1`**:
  - **Mảng ngắn (`d = 4`):** `[1, 1, 1, -1] · [1, 1, -1, -1] = 2`. Chia cho $\sqrt{4} = 2 \implies \mathbf{1.0}$ (gọn gàng).
  - **Mảng dài (`d = 100`):** Giả sử có `65` cặp cùng dấu (`+1`) và `35` cặp trái dấu (`-1`) → Dot Product = `65 - 35 = 30`! Dù từng phần tử vẫn chỉ là `±1`, mảng càng dài thì tổng càng phình to ra cỡ **$\sqrt{d}$ lần** (tương đương phương sai tăng `d` lần).
- **Chia cho $\sqrt{d}$ ĐƯỢC GÌ và ĐỂ LÀM GÌ?**
  - **Được gì:** Chia `30` cho $\sqrt{100} = 10 \implies \mathbf{3.0}$ — kéo con số về lại kích cỡ gọn gàng `[-1, +1]` bất kể mảng dài `4` hay `1000`.
  - **Để làm gì:** Ở bài `L1.4` (Softmax) và `Nhánh 1` (Transformer), con số này sẽ được đưa vào hàm mũ **$e^x$**. Nếu không chia $\sqrt{d}$, $e^{30} \approx 10^{13}$ (10 nghìn tỷ!) sẽ làm "đơ" luôn đạo hàm về `0`!

#### 3. Covariance (Hiệp phương sai) — Tính tay & Dùng để làm gì?
`Co-` (cùng nhau) + `Variance` (biến động) = **đo xem 2 đại lượng có tăng/giảm CÙNG CHIỀU với nhau không.**

- **Ví dụ tính tay 3 người (Chiều cao `X`, Cân nặng `Y`):**
  - Người 1: `(160 cm, 50 kg)` | Người 2: `(170 cm, 65 kg)` | Người 3: `(180 cm, 80 kg)`.
  - **Bước 1 (Mean):** Cao TB = `170`, Nặng TB = `65`.
  - **Bước 2 (Nhân 2 độ lệch khỏi trung bình):**
    - Người 1 (`-10`, `-15`): `(-10) × (-15) = +150`
    - Người 2 (`0`, `0`): `0 × 0 = 0`
    - Người 3 (`+10`, `+15`): `(+10) × (+15) = +150`
  - **Bước 3 (Trung bình các tích):** $\text{Cov}(X, Y) = \frac{150 + 0 + 150}{3} = \mathbf{+100}$.
  - *Đọc dấu:* **Dương (`> 0`)** = đi cùng chiều (cao hơn → nặng hơn); **Âm (`< 0`)** = đi ngược chiều (chơi game nhiều → điểm thi thấp); **`≈ 0`** = không liên quan.
- **Số `Cov = +100` dùng để làm gì trong AI?**
  1. **Mô tả hình dáng & độ nghiêng đám mây dữ liệu (Ma trận Hiệp phương sai $\Sigma$):** `Cov = 0` → đám mây tròn; `Cov > 0` → đám mây nghiêng chéo lên; `Cov < 0` → nghiêng chéo xuống.
  2. **So sánh 2 tập dữ liệu lớn (Chấm điểm ảnh AI bằng FID ở Nhánh 4):** So khoảng cách giữa `(Mean, Σ)` của 10,000 ảnh thật với `(Mean, Σ)` của 10,000 ảnh AI vẽ.
  3. **Nén dữ liệu / Lọc cột thừa (PCA):** Gộp các cột có tương quan mạnh lại cho gọn. *(Nếu muốn đo độ mạnh trên thang chuẩn `[-1, +1]` không phụ thuộc đơn vị cm/kg, chia `Cov` cho $\sigma_X \sigma_Y$ ra **Correlation**).*
- **Cạm bẫy quan trọng:** Mean (mô-men bậc 1) và Covariance (mô-men bậc 2) chỉ vẽ được **1 cái vỏ elip xấp xỉ** — 1 cục chấm đặc ở giữa vs 1 vòng nhẫn rỗng ruột có thể có cùng Mean và Covariance!

#### 4. `ln(p)` vs `L` (Loss) & Tại sao Cross-Entropy dùng `-ln(p)`?
- **Phân biệt `L` và `ln(p)`:**
  - **`L` (Loss — Điểm phạt):** Là **tên biến** lưu xem AI đang đoán sai bao nhiêu (tùy bài toán có thể gán `L = (y - y_true)²` cho đoán giá nhà, hoặc `L = -ln(p)` cho đoán xác suất!).
  - **`ln(p)` (Natural Log — `math.log(p)`):** Chỉ là **phép toán** hỏi *"số $e \approx 2.718$ mũ mấy thì bằng `p`?"* (vì `p ∈ (0, 1]` nên `ln(p)` luôn âm → thêm dấu `-` thành `-ln(p)` để điểm phạt là số dương!).
- **Tại sao không phạt đơn giản là `1 - p` mà lại dùng `-ln(p)`?**

| AI đoán xác suất Mèo (`p`) | Phạt kiểu `1 - p` | Phạt Cross-Entropy `L = -ln(p)` | Nhận xét |
| :---: | :---: | :---: | :--- |
| `1.00` (đúng tuyệt đối) | `0.00` | **`0.00`** | Không phạt |
| `0.50` (lưỡng lự 50/50) | `0.50` | **`0.69`** | Phạt nhẹ |
| `0.01` (tự tin 99% sai bét!) | `0.99` | **`4.61`** | `1 - p` quá nhẹ tay; **`-ln(p)` phạt cực nặng!** |
| `0.0001` (sai không tưởng!) | `0.9999` | **`9.21`** | **`-ln(p)` vọt lên $+\infty$** ép AI sửa sai ngay! |

---

## 🪵 LEVEL 1: Cốt Lõi Machine Learning & Deep Learning (Tuần 2 – 4)

### L1.1: Quy Trình ML Từ A Đến Z (Training, Validation, Test, Epoch & Học Vẹt)
- **Điều kiện tiên quyết:** Level 0.
- Hãy đi chậm theo đúng **5 bước** của một bài toán thật: **Xây AI phân loại `1,000` bức ảnh Mèo & Chó**.

#### Bước 1: Chia `1,000` ảnh thành 3 thư mục tách biệt (không trùng ảnh nào)
Cả 3 thư mục đều có ảnh + đáp án thật, nhưng cách máy đối xử với từng thư mục khác nhau 100%:

| Thư mục | Số ảnh | Máy có chạy `Backward` & **sửa trọng số `w`** không? | Vai trò thực tế |
| :--- | :---: | :---: | :--- |
| **`training/`** | 800 ảnh | ✅ **CÓ** (học từ sai lầm) | Sách ôn tập để dạy máy học |
| **`validation/`** | 100 ảnh | ❌ **TUYỆT ĐỐI KHÔNG** (chỉ chấm điểm) | Đề thi thử giúp **bạn** theo dõi & chọn cấu hình |
| **`test/` (Held-out)** | 100 ảnh | ❌ **TUYỆT ĐỐI KHÔNG** (khóa két sắt) | Đề thi thật mở ra chấm đúng **1 lần cuối cùng** |

#### Bước 2: Phân biệt rõ 2 thứ có thể thay đổi
- **Trọng số (`w, b`):** Hàng triệu con số bên trong mạng Neural → **MÁY TỰ SỬA** trong lúc chạy trên `training/`.
- **Cấu hình bên ngoài (Hyperparameters — như `lr`, số lớp, `batch_size`):** → **BẠN (lập trình viên) TỰ GÕ TRONG CODE** *trước* khi bấm chạy!

#### Bước 3: 1 lần chạy Training diễn ra như thế nào? (`Batch`, `Step`, `Epoch`)
Giả sử bạn gõ `lr = 0.01`, `batch_size = 100`, chạy `20 Epochs`:
- **Batch (`100` ảnh):** Chia `800` ảnh thành `8` gói nhỏ, mỗi gói `100` ảnh để khỏi tràn VRAM.
- **1 Step:** Máy học xong `1` gói (`100` ảnh) → tính `Loss` → `Backward` → **sửa trọng số `w` 1 lần** bằng `lr = 0.01`.
- **1 Epoch:** Máy học xong **hết sạch 100% tập `training/` ĐÚNG 1 LẦN** (`800 / 100 = 8` Steps).
- **Khi nào chạy Validation?**
  - **Chuẩn mặc định (95% bài toán):** Chạy **sau mỗi `1` Epoch** (không chạy sau mỗi Batch vì quá chậm; cũng không đợi hết cả 20 Epochs mới chấm 1 lần ở cuối vì lỡ học vẹt thì mất bản đỉnh ở giữa!).
  - **Ngoại lệ với LLM khổng lồ:** Khi 1 Epoch có tận `100,000` Steps (chạy cả tháng mới hết 1 Epoch), ta thêm biến đếm `step` và chấm định kỳ bằng `if step % 1000 == 0:` (cứ sửa `w` được `1,000` lần thì tạm ngưng chấm Validation & lưu checkpoint 1 lần).

```python
lr = 0.01  # <-- BẠN tự chọn trước khi chạy

for epoch in range(1, 21):                 # 20 Epochs (ôn đi ôn lại 800 ảnh 20 lần)
    for batch_x, batch_y in training_set:  # 8 Steps mỗi Epoch (mỗi lần 100 ảnh)
        loss = compute_loss(model(batch_x), batch_y)
        loss.backward()
        w = w - lr * w.grad                # Máy CÓ chạy Loss, Backward & sửa w ở đây!

    with torch.no_grad():                  # Hết mỗi Epoch -> Chỉ chấm điểm thử, CẤM sửa w!
        val_score = evaluate(model, validation_set)
        print(f"Epoch {epoch} | Điểm Validation = {val_score}%")
```

#### Bước 4: Chấm thử `validation/` tạo ra những con số gì & dùng để làm gì?
**Ẩn dụ Web Dev:** `validation/` giống hệt **chạy `npm test` sau mỗi lần sửa code** — nó không sửa code (`w`) của bạn, mà chỉ in ra kết quả Pass/Fail để bạn ra quyết định!

1. **Chạy Validation tạo ra 2 nhóm thông số (không giấu bất cứ thứ gì!):**
   - **`val_loss` (luôn có):** Điểm phạt trung bình trên 100 ảnh lạ (dùng đúng hàm Loss của bài toán — càng nhỏ càng tốt).
   - **Chỉ số đánh giá tùy bài toán (`Validation Metrics`):**
     - Phân loại (Mèo/Chó): **`val_acc`** (tỷ lệ đoán đúng), và nếu dữ liệu lệch thì xem thêm **Precision / Recall / F1**.
     - Dự đoán số (Giá nhà): **MAE / RMSE** (sai số trung bình bao nhiêu tỷ).
     - Ngôn ngữ / LLM (Nhánh 1): **Perplexity** ($e^{\text{val\_loss}}$).
     - Phát hiện vật thể (Nhánh 3): **IoU / mAP**. Tạo sinh ảnh (Nhánh 4): **FID**.

2. **Nhìn bảng log terminal thật để thấy cách dùng 2 con số đó:**
   ```text
   Epoch  1 | train_acc: 62%  train_loss: 0.65 | val_acc: 60%  val_loss: 0.67
   Epoch  5 | train_acc: 88%  train_loss: 0.28 | val_acc: 86%  val_loss: 0.31
   Epoch 10 | train_acc: 94%  train_loss: 0.15 | val_acc: 91%  val_loss: 0.22  <-- ⭐ ĐỈNH! Lưu best_model.pt
   Epoch 12 | train_acc: 98%  train_loss: 0.05 | val_acc: 88%  val_loss: 0.35  <-- ⚠️ val_loss tăng ngược = Học vẹt!
   Epoch 15 | train_acc: 99%  train_loss: 0.01 | val_acc: 84%  val_loss: 0.52  <-- ❌ Học vẹt nặng -> DỪNG!
   ```
   - **Việc 1 — Lưu đúng bản tốt nhất (`Save Best Checkpoint`):** `if val_loss < best_val_loss: save("best_model.pt")` (nhờ đó giữ được bản đỉnh ở **Epoch 10 — `91%`**, tránh lấy nhầm bản học vẹt ở Epoch 15 — `84%`).
   - **Việc 2 — Dừng sớm tiết kiệm GPU (`Early Stopping`):** Thấy `val_loss` tăng liên tiếp vài Epoch (học vẹt) là `break` dừng vòng lặp. *(Đôi khi còn dùng câu lệnh `if` gọi là `ReduceLROnPlateau`: nếu `val_loss` đứng im 3 Epoch không giảm thì tự giảm `lr` xuống một nửa).*
   - **Việc 3 — So sánh giữa các lần thí nghiệm ĐỘC LẬP từ đầu để BẠN tự chọn `lr` / kiến trúc:**
     - Lần chạy 1 (mô hình mới tinh, bạn gõ `lr = 0.1`): `best val_acc = 72%`.
     - Lần chạy 2 (reset mới tinh, bạn gõ `lr = 0.01`): `best val_acc = 91%` ✅ *(Bạn chốt lấy file `best_model.pt` của lần chạy này!)*
     - Lần chạy 3 (reset mới tinh, bạn gõ `lr = 0.0001`): `best val_acc = 65%`.
   - **Bắt 2 căn bệnh qua bảng log:**
     - **Underfitting (Chưa học tới):** Cả `train_acc` (`60%`) lẫn `val_acc` (`58%`) đều thấp.
     - **Overfitting / Học vẹt (Memorization):** `train_acc` rất cao (`99%`) nhưng `val_acc` tụt giảm và `val_loss` quay đầu tăng ngược!

#### Bước 5: Mở két sắt `test/` (Held-out Set) chấm điểm thật
- Sau khi bạn thử nhiều cấu hình và chọn cái cao điểm nhất trên `validation/`, vô tình lựa chọn của bạn đã hơi "ăn khớp" vào 100 ảnh đó.
- Bước cuối cùng, bạn lấy mô hình đã chốt đem chấm **đúng 1 lần duy nhất** trên `100` ảnh hoàn toàn mới trong `test/` — con số này mới là thước đo trung thực khả năng **Tổng quát hóa (Generalization)** của AI ngoài đời thực!

---

#### Bước 6: Cách chống Overfitting (4 công cụ chuẩn)
**Ví dụ học vẹt cụ thể:** bạn dạy AI phân biệt Mèo/Chó, nhưng trong 800 ảnh `training/` hầu hết ảnh Mèo chụp trên **thảm cỏ xanh**, ảnh Chó chụp **trong nhà nền gạch trắng**. AI chọn đường tắt: "nền xanh = Mèo, nền trắng = Chó".
- Trên `training/` nó đúng `99.9%`. Ảnh **Mèo nằm trên giường trắng** ở `validation/` bị đoán là Chó, `val_acc` tụt còn ~`60%`.
- Bốn công cụ dưới đây đều nhằm ngăn AI học đường tắt kiểu đó:
1. **Thêm dữ liệu / Data Augmentation:** lật ảnh, cắt ngẫu nhiên, đổi màu nền... để "nền xanh" không còn đi kèm "Mèo" một cách cố định.
2. **Early Stopping:** dừng khi `val_loss` bắt đầu tăng ngược (đã học ở Bước 4).
3. **Dropout:** mỗi Step, **tắt ngẫu nhiên khoảng `20%` neuron** (cho đầu ra bằng `0`). Mạng không thể dựa vào một nhóm neuron cố định (ví dụ nhóm chuyên nhận diện màu xanh) nên phải học nhiều dấu hiệu khác nhau. Khi chạy thật (`model.eval()`) thì bật lại toàn bộ neuron.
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
- **Điều kiện tiên quyết:** `L0.2`, `L1.1`.
- **1 lớp Linear** chỉ đơn giản là phép tính $y = W x + b$ (nhân input với trọng số `W` rồi cộng độ lệch `b`).
- **Tại sao không xếp thẳng 10 lớp Linear chồng lên nhau?**
  - Thử với số đơn giản: Lớp 1 tính `u = 2x + 1`; Lớp 2 tính `y = 3u + 4`.
  - Thay vào nhau: `y = 3(2x + 1) + 4 = 6x + 7` — **vẫn chỉ là 1 đường thẳng bậc 1!** Xếp 1,000 lớp Linear không có gì ở giữa vẫn chỉ mạnh bằng đúng 1 lớp Linear!
- **Giải pháp — Chèn Activation Function (Hàm bẻ cong phi tuyến) vào giữa các lớp:**
  - **ReLU (`max(0, x)`):** Số âm thì cắt về `0`, số dương giữ nguyên! Cực kỳ đơn giản (1 câu `if x > 0 else 0`), nhưng khi ghép nhiều đường gấp khúc ReLU lại với nhau, mạng Neural có thể uốn thành **bất kỳ đường cong phức tạp nào**!
  - **Sigmoid (`0 → 1`):** Ép mọi số về khoảng `(0, 1)` → dùng làm xác suất hoặc làm **công tắc mở/đóng (Gate)** `0%..100%`. Nhược điểm: đạo hàm tối đa chỉ `0.25` nên dễ gây Vanishing Gradient nếu xếp nhiều lớp.
  - **Tanh (`-1 → +1`):** Giống Sigmoid nhưng có tâm ở `0` (hay dùng trong RNN/LSTM).

#### Bức tranh toàn cảnh: Từ dữ liệu thô `x` → các lớp ẩn `h₁..hₙ` → đầu ra `p`
Khi bạn xếp nhiều lớp chồng lên nhau (mạng sâu — *Deep Learning*), dữ liệu đi theo một dây chuyền nâng cấp ý nghĩa từng bước (**Representation Learning**):

```text
[Lớp 0: Input x]     Dữ liệu thô đổi thành số (pixel ảnh 0..1, hoặc mảng số của từ, hoặc bảng số)
       │
       ▼  Lớp đầu (h_1 .. h_10)
[Đặc trưng sơ cấp]   Phát hiện mảnh nhỏ (đường thẳng, góc sáng/tối trong ảnh; ngữ pháp cơ bản trong câu)
       │
       ▼  Lớp giữa (h_50)
[Đặc trưng trung cấp] Ghép mảnh thành bộ phận (mắt, tai, họa tiết lông; quan hệ giữa các từ trong câu)
       │
       ▼  Lớp sâu (h_n — đầu vào của lớp cuối!)
[Đặc trưng cấp cao]  Tóm gọn toàn cảnh ("có tai nhọn + có râu + dáng nằm" / trọn ngữ cảnh câu)
       │
       ▼  Lớp cuối (Linear → Softmax)
[Đầu ra: z → p]      Xác suất % trả ra ngoài cho người dùng (ví dụ: Mèo 92%, Chó 6%, Chim 2%)
```

- **Đầu vào lớp đầu tiên (`x`)** là dữ liệu thô ngoài đời thực đổi thành số.
- **Các biến `h₁, h₂, ..., hₙ`** (tên từ *hidden* — trạng thái ẩn) chỉ là **biến tạm bên trong mạng** chuyền từ lớp trước sang lớp sau (chính là biến `u` ở bài Chain Rule `L0.3`). Không ai lập trình tay bảo lớp nào tìm cái gì — mạng **tự học toàn bộ chuỗi `h₁ → hₙ`** nhờ Backpropagation!

#### Ví dụ tính tay đầy đủ: Đưa 1 ảnh màu `2 × 2` qua mạng MLP cơ bản
Giả sử có 1 bức ảnh màu `2 × 2` (4 ô: Đỏ, Xanh lá, Vàng, Trắng — đã chia `255` về `0` và `1`), gồm **3 bảng R, G, B** (`shape = (3, 2, 2)`):
```text
Bảng R (Đỏ):       Bảng G (Xanh lá):   Bảng B (Xanh dương):
[ [1, 0],          [ [0, 1],           [ [0, 0],
  [1, 1] ]           [1, 1] ]            [0, 1] ]
```
1. **Bước 1 — Duỗi phẳng (`Flatten`) thành mảng 1 chiều (`shape = (12,)`):**
   Mạng MLP chỉ nhận đầu vào 1 chiều nên ta nối đuôi 3 bảng lại thành 1 hàng `12` số:
   `x = [1, 0, 1, 1,   0, 1, 1, 1,   0, 0, 0, 1]`
2. **Bước 2 — Qua lớp ẩn Linear + ReLU gồm `2` neuron (`W` có `shape = (2, 12)`, `b = [0, 0]`):**
   - **Neuron 1** (trọng số `w₁ = [1,1,1,1, 0,0,0,0, 0,0,0,0]` — gom tổng kênh Đỏ):
     $$z_1 = (1\cdot1 + 1\cdot0 + 1\cdot1 + 1\cdot1) + 0 + 0 = 3.0 \implies h_1 = \text{ReLU}(3.0) = \mathbf{3.0}$$
   - **Neuron 2** (trọng số `w₂ = [0,0,0,0, 0,0,0,0, 1,1,1,1]` — gom tổng kênh Xanh dương):
     $$z_2 = 0 + 0 + (1\cdot0 + 1\cdot0 + 1\cdot0 + 1\cdot1) = 1.0 \implies h_2 = \text{ReLU}(1.0) = \mathbf{1.0}$$
   - Đầu ra lớp ẩn: **`h = [3.0, 1.0]`** (`shape = (2,)` — chính là biến `h` chuyền sang lớp cuối!).
3. **Bước 3 — Qua lớp cuối chấm điểm `[Ảnh tông ấm, Ảnh tông lạnh]`** (`W_out` có `shape = (2, 2)`):
   - Ví dụ `W_out = [[1, -1], [-1, 1]]`, `b_out = [0, 0]`:
     - `z_ấm = 1·3.0 + (-1)·1.0 = +2.0`
     - `z_lạnh = (-1)·3.0 + 1·1.0 = -2.0`
   - Đưa `[+2.0, -2.0]` qua Softmax (sẽ học ở `L1.4`) → **`[98.2% Ấm, 1.8% Lạnh]`**!
- **Hạn chế của MLP trên ảnh:** Duỗi phẳng làm mất vị trí trên–dưới–trái–phải (và với ảnh `512×512×3` = `786,432` số thì ma trận `W` quá khổng lồ!). Để giải quyết, **Nhánh 3 (`03-computer-vision`)** sẽ đi sâu vào **CNN** và **ViT** thay thế!

- **Bản đồ chỉ đường (Giới thiệu sơ — bạn sẽ học sâu ở đúng vị trí của nó):**

  | Khái niệm vừa thấy ở bức tranh trên | Hiện tại chỉ cần biết | Sẽ học sâu ở đâu? |
  | :--- | :--- | :--- |
  | Đổi **chữ viết** thành `x` (Tokenization & Embedding) | Chữ được cắt thành ID rồi tra bảng ra mảng số | [Nhánh 1: NLP & LLM (`L2.1`)](../01-nlp-and-llm/README.md) |
  | Các lớp ẩn chuyên đọc **ảnh** (`Conv2D`, `ResNet`, `ViT`) | Lớp trượt bộ lọc gom pixel thành hình khối | [Nhánh 3: Computer Vision (`L3–L4`)](../03-computer-vision/README.md) |
  | **Softmax nằm ở giữa mạng** (Self-Attention & chia $\sqrt{d}$) | Cho các từ/vùng ảnh nhìn lẫn nhau | [Nhánh 1: NLP & LLM (`L3.1`)](../01-nlp-and-llm/README.md) |
  | **AdamW** (Adam kết hợp Weight Decay) | Bộ tối ưu chuẩn công nghiệp | Ngay mục **`L1.5`** bên dưới |

---

### L1.3: Forward Pass, Loss & Backpropagation (Cách Máy Tự Sửa Sai)
- **Điều kiện tiên quyết:** `L0.3`, `L1.2`.
- **Ẩn dụ Web Dev:** Bạn có 1 pipeline `input -> hàm A -> hàm B -> kết quả`. Kết quả sai lệch so với mong muốn. **Backpropagation** giống như chạy `git blame` ngược từ cuối về đầu để tính chính xác **mỗi tham số chịu trách nhiệm bao nhiêu phần trăm cho sai số đó**, rồi chỉnh nhẹ từng tham số theo hướng giảm lỗi!

#### Phân biệt Loss và Gradient (hay bị nhầm)
Hai thứ này đều xuất hiện trong ví dụ bên dưới, nhưng vai trò khác nhau:

| Khái niệm | Nó là gì | Kiểu giá trị | Trong ví dụ bên dưới |
| :--- | :--- | :--- | :--- |
| **Loss (`L`)** | Điểm phạt: AI đang sai bao nhiêu | **1 con số** | `L = 4.5` |
| **Gradient (`∇L`)** | Đạo hàm của `L` theo từng tham số: nút nào cần vặn theo chiều nào, mạnh bao nhiêu | **Một mảng số**, cùng shape với tham số | `dL/dw = -6`, `dL/db = -3` |

- **Loss** là tên chung; mỗi bài toán chọn một công thức tính `L`. Ví dụ dưới dùng bình phương sai số `L = 0.5·(a - y_true)²`. Bài toán phân loại dùng **Cross-Entropy** (học ở `L1.4`, nơi ta đi hết chuỗi Softmax → Cross-Entropy).
- **Gradient không phải điểm phạt**, mà là la bàn: `dL/dw = -6` (âm) nghĩa là **tăng** `w` thì `L` giảm.
- Cụm "Loss biến mất" thực ra là **Gradient về `0`**: `L` vẫn là một số bình thường, nhưng đạo hàm bằng `0` nên máy không biết sửa theo hướng nào.
- **Ẩn dụ:** Loss là số trên **cái cân** (đang nặng bao nhiêu). Gradient là **bác sĩ chỉ đường** (ăn bớt món nào, tập thêm bài nào).

```python
loss = compute_loss(model(x), y)    # (1) Loss: 1 con số
loss.backward()                     # (2) Đi ngược, tính Gradient cho mọi w
w = w - lr * w.grad                 # (3) Dùng Gradient để sửa w
```

#### Hai quy tắc cục bộ cực dễ nhớ khi chạy ngược (Backward)
1. **Gặp phép Cộng (`z = a + b`):** Đạo hàm từ `z` truyền nguyên xi (nhân `1`) về cả `a` lẫn `b`.
2. **Gặp phép Nhân (`z = a * b`):** Đạo hàm về `a` bằng `đạo hàm của z × b`; đạo hàm về `b` bằng `đạo hàm của z × a`.
   - ⚠️ **Ghi nhớ cực quan trọng về RAM/VRAM:** Vì khi chạy ngược qua phép nhân `w * x`, ta **bắt buộc cần lại giá trị `x` lúc chạy xuôi** → PyTorch phải **lưu toàn bộ các giá trị trung gian (Activations / Hidden States)** trong suốt lượt chạy xuôi (Forward Pass)!

#### Ví dụ tính tay 1 vòng học hoàn chỉnh (4 bước)
Cho đầu vào `x = 2`, trọng số khởi tạo `w = -1`, `b = 3`, đáp án đúng `y_true = 4`:
1. **Bước 1 — Forward (Chạy xuôi & lưu kết quả trung gian):**
   - `z = w * x + b = (-1) * 2 + 3 = 1`
   - `a = ReLU(z) = max(0, 1) = 1`
2. **Bước 2 — Tính Loss (Đo sai số):**
   - `L = 0.5 * (a - y_true)² = 0.5 * (1 - 4)² = 4.5`
3. **Bước 3 — Backward (Đi ngược từng chặng bằng Chain Rule — không tắt bước):**
   Chuỗi phụ thuộc của ta là: `w, b ──▶ z = w*x + b ──▶ a = ReLU(z) ──▶ L = 0.5 * (a - 4)²`
   - **Chặng 1 (Tính $\frac{\partial L}{\partial a}$):** Có công thức trực tiếp $L = 0.5(a - 4)^2$:
     $$\frac{\partial L}{\partial a} = 0.5 \times 2(a - 4) = a - 4 = 1 - 4 = \mathbf{-3}$$
   - **Chặng 2 (Tính $\frac{\partial L}{\partial z}$):** Vì `L` không chứa trực tiếp `z` mà đi qua cầu nối `a`, dùng Chain Rule $\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \times \frac{\partial a}{\partial z}$. Vì $z = 1 > 0$ nên $a = \text{ReLU}(z) = z \implies \frac{\partial a}{\partial z} = 1$:
     $$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \times \frac{\partial a}{\partial z} = (-3) \times 1 = \mathbf{-3}$$
   - **Chặng 3 (Tính $\frac{\partial L}{\partial b}$):** Đi qua cầu nối `z` (vì $z = w \cdot x + b \implies \frac{\partial z}{\partial b} = 1$):
     $$\frac{\partial L}{\partial b} = \frac{\partial L}{\partial z} \times \frac{\partial z}{\partial b} = (-3) \times 1 = \mathbf{-3}$$
   - **Chặng 4 (Tính $\frac{\partial L}{\partial w}$):** Đi qua cầu nối `z` (vì $z = w \cdot x + b \implies \frac{\partial z}{\partial w} = x = 2$):
     $$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \times \frac{\partial z}{\partial w} = (-3) \times 2 = \mathbf{-6}$$
4. **Bước 4 — Cập nhật trọng số (Learning rate `lr = 0.1`):**
   - `w_mới = -1 - 0.1 * (-6) = -0.4`
   - `b_mới = 3 - 0.1 * (-3) = 3.3`
   - *Thử lại ngay:* `z_mới = (-0.4)*2 + 3.3 = 2.5` → Loss giảm từ **`4.5`** xuống còn **`1.125`** chỉ sau 1 bước!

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

### L1.4: Phân Loại Đa Lớp — Chuỗi Linear → Softmax → Cross-Entropy (Xuôi & Ngược), Saturation & Label Smoothing
- **Điều kiện tiên quyết:** `L0.3` (Chain Rule, quy tắc cộng khi rẽ nhánh), `L0.4` (`-ln(p)`), `L1.3` (Loss, Backward).
- **Mục tiêu:** hiểu trọn một mắt xích dùng ở **lớp cuối của mọi mô hình phân loại** (kể cả LLM đoán từ tiếp theo): công thức từng bước, đi xuôi qua các lớp, rồi đạo hàm ngược lại từng mắt xích.

#### 0. Bản đồ chuỗi (đọc trước khi vào công thức)
```text
PHA XUÔI (Forward): chỉ tính giá trị
  h ──[Linear: z = W·h + b]──▶ z (logits) ──[Softmax]──▶ p (xác suất) ──[Cross-Entropy với y]──▶ L (1 con số)

PHA NGƯỢC (Backward): đi ngược, nhân các đạo hàm theo Chain Rule
  dL/dW, dL/db, dL/dh  ◀──  dL/dz  ◀──[đạo hàm Softmax]──  dL/dp  ◀──[đạo hàm Cross-Entropy]──  L
```
- `h` là đầu ra của các lớp phía trước (mảng đặc trưng của ảnh/câu). `y` là đáp án thật, viết dạng One-hot.
- **`h` không phải con số mô hình đoán.** `h` là đầu vào của lớp cuối, tên chữ `h` đến từ *hidden* (ẩn: giá trị nằm giữa mạng). Con số mô hình đoán là **`p`** (sau Softmax).

  | Ký hiệu | Là gì | Trong ví dụ |
  | :--- | :--- | :--- |
  | `h` | Đầu vào của lớp cuối (đặc trưng ảnh đã tóm tắt) | `[1, 2]` |
  | `z` (logits) | Điểm số thô của từng lớp | `[2, 1, 0]` |
  | `p` | **Xác suất mô hình đoán** | `[0.665, 0.245, 0.090]` |
  | `y` | Đáp án thật | `[1, 0, 0]` |
  | `L` | Điểm phạt khi so `p` với `y` | `0.408` |
- **Hàm** (Linear, Softmax, Cross-Entropy) chạy ở pha xuôi. **Đạo hàm** của chúng chỉ chạy ở pha ngược, theo **thứ tự đảo ngược**.

**Ví dụ xuyên suốt:** phân loại 3 lớp `[Mèo, Chó, Chim]`, ảnh thật là **Mèo**, nên `y = [1, 0, 0]`. Lớp cuối nhận `h = [1, 2]` và có
$$W = \begin{bmatrix} 1 & 0.5 \\ 0 & 0.5 \\ -1 & 0.5 \end{bmatrix}\ (\text{shape } (3,2)),\qquad b = [0, 0, 0]$$

#### 1. Mắt xích ① — Linear tạo ra Logits
- **Công thức:** $z_j = \sum_k W_{jk}\,h_k + b_j$, tức `z = W @ h + b`. Shape: `(3,2) @ (2,) → (3,)`.
- **Tính tay:**
  - $z_{\text{Mèo}} = 1\cdot1 + 0.5\cdot2 + 0 = 2$
  - $z_{\text{Chó}} = 0\cdot1 + 0.5\cdot2 + 0 = 1$
  - $z_{\text{Chim}} = -1\cdot1 + 0.5\cdot2 + 0 = 0$
- Kết quả: **logits `z = [2, 1, 0]`**. Đây là điểm số thô, có thể âm hoặc dương tùy ý, chưa phải xác suất.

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

Mọi ô có công tắc bằng 0 nhân lên đều biến mất, nên công thức tự rút gọn thành $-\ln p_c$ (với $c$ là lớp đúng). Về trực giác, ảnh thật là 100% Mèo mà AI mới đoán 66.5% (thiếu 33.5%); thay vì phạt tuyến tính $1 - p = 0.335$, Cross-Entropy dùng thang cong $-\ln(p) = 0.408$ để khi AI đoán sai nặng (như 1%) thì tiền phạt vọt lên 4.61.

Trong PyTorch, hàm `nn.CrossEntropyLoss` đã gộp sẵn Softmax bên trong theo dạng log-sum-exp ổn định số học, nên bạn truyền thẳng logits $z$ vào:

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

#### 5. Pha ngược — đạo hàm từng mắt xích (đi từ phải sang trái)
Ta cần `dL/dz` (để đi tiếp về `W`, `b`, `h`). Vì `L` không chứa `z` trực tiếp mà đi qua `p`, dùng Chain Rule.

**(a) Đạo hàm của Cross-Entropy theo `p`** (nhắc lại: $\frac{d}{dx}\ln x = \frac1x$):
- $L = -\sum y_i \ln p_i \Rightarrow \dfrac{\partial L}{\partial p_i} = -\dfrac{y_i}{p_i}$.
- Với `y = [1, 0, 0]`: $\dfrac{\partial L}{\partial p} = \Big[-\tfrac{1}{0.6652},\ 0,\ 0\Big] = [\,-1.503,\ 0,\ 0\,]$.

**(b) Đạo hàm của Softmax: một bảng 3×3 (Jacobian)**
- Vì mỗi $p_i$ phụ thuộc cả 3 logit, có $3 \times 3 = 9$ đạo hàm riêng $\dfrac{\partial p_i}{\partial z_j}$. Dùng quy tắc thương $\left(\dfrac{f}{g}\right)' = \dfrac{f'g - fg'}{g^2}$ với $p_i = \dfrac{e^{z_i}}{S}$ và $\dfrac{\partial S}{\partial z_j} = e^{z_j}$:
  - **Trường hợp $i = j$** (logit tác động lên chính xác suất của nó):
    $$\frac{\partial p_i}{\partial z_i} = \frac{e^{z_i}S - e^{z_i}e^{z_i}}{S^2} = p_i - p_i^2 = \mathbf{p_i(1 - p_i)}$$
  - **Trường hợp $i \neq j$** (logit của lớp khác tác động lên $p_i$; tử số chỉ còn $-e^{z_i}e^{z_j}$):
    $$\frac{\partial p_i}{\partial z_j} = \frac{0 - e^{z_i}e^{z_j}}{S^2} = \mathbf{-\,p_i\,p_j}$$
- **Gộp một công thức:** $\dfrac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$, với $\delta_{ij} = 1$ nếu $i = j$, ngược lại bằng `0`.
- **Thay số** ($p = [0.6652, 0.2447, 0.0900]$):
  $$J = \begin{bmatrix} 0.2227 & -0.1628 & -0.0599 \\ -0.1628 & 0.1848 & -0.0220 \\ -0.0599 & -0.0220 & 0.0819 \end{bmatrix}$$
  - Đường chéo là $p_i(1-p_i)$ (dương), các ô còn lại là $-p_ip_j$ (âm).
  - **Mỗi hàng cộng lại bằng `0`** (ví dụ `0.2227 - 0.1628 - 0.0599 = 0`). Lý do: tổng các `p` luôn bằng `1`, nên khi một xác suất tăng thì các xác suất khác phải giảm đúng bằng đó.

**(c) Ghép bằng Chain Rule (đây là chỗ cộng nhiều nhánh của `L0.3`)**
- Logit $z_j$ ảnh hưởng đến `L` qua **cả 3 xác suất**, nên ta **cộng** ba đường:
  $$\frac{\partial L}{\partial z_j} = \sum_{i=1}^{3} \frac{\partial L}{\partial p_i}\cdot\frac{\partial p_i}{\partial z_j}$$
- Vì chỉ $\dfrac{\partial L}{\partial p_{\text{Mèo}}} \ne 0$, mỗi tổng chỉ còn một số hạng, bằng $-1.503 \times$ (hàng Mèo của `J`):
  - $\dfrac{\partial L}{\partial z_{\text{Mèo}}} = -1.503 \times 0.2227 = \mathbf{-0.335}$
  - $\dfrac{\partial L}{\partial z_{\text{Chó}}} = -1.503 \times (-0.1628) = \mathbf{+0.245}$
  - $\dfrac{\partial L}{\partial z_{\text{Chim}}} = -1.503 \times (-0.0599) = \mathbf{+0.090}$
- Kết quả $\dfrac{\partial L}{\partial z} = [-0.335,\ +0.245,\ +0.090]$ chính là **`p - y`** $= [0.6652 - 1,\ 0.2447 - 0,\ 0.0900 - 0]$.

**(d) Vì sao ra `p - y` (chứng minh tổng quát, không phụ thuộc số)**
- Với lớp Mèo (`c`): $\dfrac{\partial L}{\partial z_c} = \Big(-\dfrac{1}{p_c}\Big)\cdot p_c(1-p_c) = -(1-p_c) = p_c - 1$. Số `p_c` ở mẫu **triệt tiêu** số `p_c` ở đạo hàm Softmax.
- Với lớp sai `j`: $\dfrac{\partial L}{\partial z_j} = \Big(-\dfrac{1}{p_c}\Big)\cdot(-p_c\,p_j) = p_j$.
- **Với nhãn mềm bất kỳ** (như Label Smoothing, các $y_i$ cộng lại bằng 1): $\dfrac{\partial L}{\partial z_j} = -\sum_i y_i(\delta_{ij} - p_j) = -y_j + p_j\sum_i y_i = p_j - y_j$. Vậy `p - y` đúng cho mọi nhãn.
- **Kiểm tra chéo bằng dạng log-sum-exp:** $L = -z_c + \ln\sum e^{z}$, đạo hàm theo $z_j$ là $-\delta_{jc} + p_j = p_j - y_j$. Hai con đường cho cùng kết quả.

**(e) Đi tiếp ngược qua lớp Linear** (`z = W·h + b`; đặt $\delta = \dfrac{\partial L}{\partial z} = [-0.3348,\ 0.2447,\ 0.0900]$):
- $\dfrac{\partial z_j}{\partial W_{jk}} = h_k$, $\dfrac{\partial z_j}{\partial b_j} = 1$, $\dfrac{\partial z_j}{\partial h_k} = W_{jk}$. Suy ra:
  - $\dfrac{\partial L}{\partial W_{jk}} = \delta_j\,h_k$ (tích ngoài của `δ` và `h`):
    $$\frac{\partial L}{\partial W} = \begin{bmatrix} -0.3348 & -0.6695 \\ 0.2447 & 0.4895 \\ 0.0900 & 0.1801 \end{bmatrix}$$
  - $\dfrac{\partial L}{\partial b} = \delta = [-0.3348,\ 0.2447,\ 0.0900]$
  - $\dfrac{\partial L}{\partial h_k} = \sum_j W_{jk}\,\delta_j$, tức `Wᵀ·δ` = $[-0.4248,\ 0]$. Gradient này chảy tiếp về các lớp phía trước.
- **Cập nhật một Step** (chỉ số `new` nghĩa là giá trị sau khi cập nhật) với `lr = 0.5`, $W \leftarrow W - lr\cdot\dfrac{\partial L}{\partial W}$, $b \leftarrow b - lr\cdot\delta$:
  $$W_{\text{new}} = \begin{bmatrix} 1.1674 & 0.8348 \\ -0.1224 & 0.2553 \\ -1.0450 & 0.4100 \end{bmatrix},\quad b_{\text{new}} = [0.1674,\ -0.1224,\ -0.0450]$$
- **Chạy xuôi lại:** `z = [3.004, 0.266, -0.270]`, `p_Mèo = 0.907`, Loss giảm từ **`0.408` xuống `0.098`** chỉ sau 1 Step.

**(f) Kiểm chứng bằng PyTorch**
```python
import torch, torch.nn.functional as F

z = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)   # logits, shape (1, 3)
y = torch.tensor([0])                                      # lớp đúng = Mèo (chỉ số 0)
loss = F.cross_entropy(z, y)                               # đã gồm Softmax bên trong
loss.backward()
print(loss.item())   # 0.4076
print(z.grad)        # [[-0.3348, 0.2447, 0.0900]]  (đúng bằng p - y)
```

**(g) Bảng tổng kết chuỗi**
| Mắt xích | Pha xuôi | Đạo hàm ở pha ngược |
| :---: | :--- | :--- |
| ③ Cross-Entropy | $L = -\sum y_i\ln p_i$ | $\dfrac{\partial L}{\partial p_i} = -\dfrac{y_i}{p_i}$ |
| ② Softmax | $p_i = \dfrac{e^{z_i}}{\sum e^{z_j}}$ | $\dfrac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$ |
| ②+③ gộp | | $\dfrac{\partial L}{\partial z} = p - y$ |
| ① Linear | $z = Wh + b$ | $\dfrac{\partial L}{\partial W} = \delta\,h^\top,\ \dfrac{\partial L}{\partial b} = \delta,\ \dfrac{\partial L}{\partial h} = W^\top\delta$ |

#### 6. Cạm bẫy Bão Hòa Softmax (Softmax Saturation) — Tính thử bằng số
Điều gì xảy ra nếu logits quá lớn, ví dụ `z = [20.0, 5.0, 0.0]`?
- $e^{20} \approx 485{,}165{,}195$ còn $e^{5} \approx 148$.
- Xác suất ra: **`[99.99997%, 0.00003%, 0.00000%]`**.
- **Hậu quả:** các ô của `J` đều chứa tích dạng $p_i(1-p_i)$ và $p_ip_j$. Khi $p_1 = 0.9999997$:
  $$p_1(1-p_1) = 0.9999997 \times 0.0000003 \approx \mathbf{0.0000003 \approx 0}$$
  Softmax **phẳng lì**, mọi ô của `J` gần `0`, nên gradient đi qua nó bị triệt tiêu và các lớp phía trước ngừng học.
- **Khi Softmax nằm ở lớp cuối, ngay trước Cross-Entropy:** hai đạo hàm gộp lại thành `p - y`, hệ số `p(1-p)` đã bị triệt tiêu ở (d). Nếu mô hình đang sai (ví dụ đáp án là Chó mà `p_Chó ≈ 0`), gradient của logit Chó là `p - y ≈ -1`, vẫn mạnh. Vì vậy Softmax + Cross-Entropy ở lớp cuối an toàn.
- **Khi Softmax nằm giữa mạng** (như trong Attention của Transformer, không có Cross-Entropy ngay sau): `J` giữ nguyên các hệ số nhỏ nên gradient chết. Đó là lý do phải chia `√d` trước Softmax (sẽ học ở Nhánh 1).

#### 7. Overconfidence & Label Smoothing (Đi chậm từng bước — không nhảy cóc)
Xét bài toán phân loại 3 con vật `[Mèo, Chó, Chim]`, với bức ảnh thật là **Mèo**:

1. **Nhãn cứng One-hot là gì?** Đáp án chuẩn viết dạng mảng **`y = [1.0, 0.0, 0.0]`** (`100%` Mèo, `0%` Chó, `0%` Chim).
2. **Tại sao nhãn cứng gây bệnh Quá Tự Tin (Overconfidence / Calibration kém)?**
   - Để hàm phạt `Loss = -ln(p_Mèo)` giảm về `0`, xác suất `p_Mèo` phải tiến sát **`1.00` (100%)**.
   - Nhìn công thức Softmax ở mục 2: muốn `p_Mèo` đạt `99.999%`, máy phải **đẩy điểm số thô (logit) của Mèo lên cực lớn** (ví dụ `[+50, -20, -20]`, tiến tới $+\infty$)!
   - **Hậu quả:** Vì bị ép lúc nào cũng phải đẩy logit lên cực lớn, khi gặp một bức ảnh **mờ nhòe rất khó đoán** (đáng ra nên báo khiêm tốn `55% Mèo, 45% Chó`), mô hình vẫn phán chắc nịch **`99.9% là Chó`** — đoán sai mà vẫn tự tin 99.9%!
   - **Calibration (Hiệu chuẩn độ tự tin)** nghĩa là: *nếu AI bảo "tôi tự tin 70%" trên 100 ảnh, thì thực tế nó phải đúng khoảng 70 ảnh.* Báo `99%` nhưng thực tế chỉ đúng `70%` gọi là **Calibration kém**.
3. **Label Smoothing chữa bằng cách nào?**

   Thay vì ép đáp án cứng `[1.0, 0.0, 0.0]`, ta làm mềm đi một tỷ lệ nhỏ rồi chia đều cho cả $C$ lớp:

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

   Tổng ba lớp vẫn đúng bằng 1.000.
4. **Kết quả:** Nếu mô hình cố đẩy logit lên `[+50, -20, -20]` để ra `99.999%`, nó sẽ **bị phạt ngược lại** vì lệch xa mục tiêu `93.3%`! Nhờ vậy, mô hình dừng lại ở mức logit vừa phải → **ngăn tạo ra phân phối quá tự tin (overconfident)** và **cải thiện Calibration**, dù giá trị log-likelihood trên nhãn cứng có thể giảm nhẹ (vì `ln(0.933)` hơi thấp hơn `ln(0.999)`).
5. **Label Smoothing giới hạn độ tự tin, không giới hạn độ chính xác (Accuracy):**
   - Softmax chỉ phụ thuộc vào **khoảng cách giữa các logit** (cộng cùng một số vào mọi logit không đổi kết quả). Với 3 lớp và nhãn mềm `[0.933, 0.033, 0.033]`, điểm tối ưu của Loss nằm ở khoảng cách `z_Mèo - z_Chó = ln(0.933 / 0.033) ≈ 3.3`. Ví dụ `z = [3.3, 0, 0]` cho `p_Mèo = 93.3%`.
   - *(Nếu chỉ có 2 lớp, `ε = 0.1` cho mục tiêu `[0.95, 0.05]`, khoảng cách tối ưu là `ln(19) ≈ 2.9`. Con số `2.6` tôi nêu trong buổi trao đổi chỉ là minh họa gần đúng.)*
   - **Chọn đáp án** bằng `argmax` (lớp có logit lớn nhất). Chỉ cần Mèo vẫn lớn nhất thì đáp án vẫn đúng, dù báo `93%` hay `99.99%`. Nên Label Smoothing **không chặn trần Accuracy ở 93%**.
   - **Cái bị giới hạn** là mức tự tin: mô hình không còn báo `99.99%` cho những ảnh khó. Đây là một đánh đổi thật: likelihood trên nhãn cứng giảm nhẹ, đổi lại Calibration tốt hơn. Nó không phải "miễn phí".
   - **Lưu ý:** mô hình không bị chặn cứng ở `3.3`. Đi quá điểm đó Loss chỉ tăng dần, nên mô hình tự dừng gần đó.
6. **Z-Loss: giữ nhãn cứng 100% nhưng vẫn chặn logits phình to**

   Cộng thêm vào Loss một khoản phạt nhỏ lên $\log \sum e^{z_i}$ (đại lượng xấp xỉ giá trị logit lớn nhất):

   $$L_{\text{total}} = L_{\text{CE}} + \alpha \cdot \Big(\log \sum_i e^{z_i}\Big)^2$$

   > Chú thích ký hiệu
   > - **$L_{\text{total}}$**: tổng điểm phạt mới.
   > - **$L_{\text{CE}}$**: điểm phạt Cross-Entropy gốc.
   > - **$\alpha$** (*alpha*): hệ số phạt rất nhỏ (ví dụ $10^{-4}$).
   > - **$z_i$**: logit của lớp thứ $i$.
   - **Tính tay** với 2 lớp, logits `[z, 0]`, `α = 10^-4`, nhãn cứng `[1, 0]`:

     | `z` | Cross-Entropy | Khoản phạt Z-Loss | **Tổng** |
     | :---: | :---: | :---: | :---: |
     | `2` | `0.127` | `0.0005` | `0.1274` |
     | `5` | `0.0067` | `0.0025` | `0.0092` |
     | **`6.5`** | `0.0015` | `0.0042` | **`0.0057` (đáy)** |
     | `10` | `0.00005` | `0.0100` | `0.0100` |
     | `20` | `≈ 0` | `0.0400` | `0.0400` |
     | `50` | `≈ 0` | `0.2500` | `0.2500` |
   - Tổng Loss có đáy ở `z ≈ 6.5`, vượt qua thì tăng trở lại. Logit không còn chạy tới vô cực, trong khi **nhãn vẫn là `100%`** (khác Label Smoothing, vốn đổi nhãn).
   - **Mục đích chính** (như trong PaLM) là giữ Softmax ổn định về số học khi huấn luyện lâu với số nhỏ như `bfloat16`. Cải thiện Calibration là lợi ích phụ.

---

### L1.5: Optimizer & Giải Phẫu VRAM (Tại Sao Train AI Tốn Gấp 8 Lần RAM?)
- **Điều kiện tiên quyết:** `L1.3`.

#### 1. Tại sao dùng Adam thay vì SGD thuần?
- **SGD thuần:** `w = w - lr * grad`. Dùng chung 1 tốc độ học `lr` cho mọi tham số.
- **Adam (Chuẩn công nghiệp):** Tự động điều chỉnh tốc độ học riêng cho **từng tham số một** bằng cách lưu thêm **2 biến trạng thái (Optimizer States)** cho mỗi trọng số trainable:
  1. **`m` (Momentum):** Quán tính (trung bình trượt của gradient) giúp đi mượt, không rung lắc.
  2. **`v` (Variance):** Trung bình trượt của bình phương gradient giúp tự giảm bước nhảy cho tham số nào biến động mạnh.

#### 2. Giải phẫu VRAM của mô hình 7 Tỷ tham số (7B) khi Train bằng Adam
Mỗi con số `FP16` (16-bit) tốn **2 bytes**; mỗi con số `FP32` (32-bit chính xác cao) tốn **4 bytes**. Với **7 tỷ tham số**:

| Thành phần lưu trên GPU VRAM | Kiểu số | Bytes / tham số | Tổng VRAM (7B) |
| :--- | :---: | :---: | :---: |
| 1. Model Weights (chạy Forward/Backward) | FP16 | `2 bytes` | **14 GB** |
| 2. Gradients (lưu kết quả `loss.backward()`) | FP16 | `2 bytes` | **14 GB** |
| 3. **Adam Master Weights** (bản sao chính xác) | FP32 | `4 bytes` | **28 GB** |
| 4. **Adam Momentum (`m`)** | FP32 | `4 bytes` | **28 GB** |
| 5. **Adam Variance (`v`)** | FP32 | `4 bytes` | **28 GB** |
| **TỔNG BỘ NHỚ TĨNH (chưa tính Activations)** | — | **`16 bytes`** | **112 GB VRAM!** |

> 💡 **Nhìn con số này là hiểu ngay tại sao kỹ sư AI ám ảnh về VRAM:** Riêng **Adam Optimizer States (3 + 4 + 5) chiếm tới 84 GB = 75% tổng VRAM tĩnh!** Chỉ cần đóng băng 99% trọng số gốc (không tính Adam states cho chúng), VRAM lập tức sụp từ 112 GB xuống còn ~15 GB!

---

### L1.6: Tư Duy Hiệu Năng Hệ Thống AI (Big-O & Định Luật Amdahl)
- **Điều kiện tiên quyết:** Biết Big-O và đo thời gian chạy API trong Web Dev.

1. **Quy luật bậc hai $O(N^2)$:**
   - Khi một phép toán bắt **mỗi phần tử so sánh với mọi phần tử khác** (giống 2 vòng `for` lồng nhau độ dài `N`), số phép tính tỉ lệ với $N^2$.
   - Nếu `N` tăng **2 lần** $\implies$ chi phí tăng $2^2 = \mathbf{4\text{ lần}}$.
   - Nếu `N` tăng **4 lần** $\implies$ chi phí tăng $4^2 = \mathbf{16\text{ lần}}$.
2. **Thời gian thực thi = Chi phí cố định + Chi phí vòng lặp:**
   - Giống 1 API backend tốn `50ms` để xác thực Auth + kết nối DB ($T_{\text{fixed}}$), rồi chạy vòng lặp $k$ lần, mỗi lần tốn `10ms` ($T_{\text{step}}$):
     $$T(k) = T_{\text{fixed}} + k \cdot T_{\text{step}}$$
   - **Tốc độ xử lý (Throughput — request/giây):** $\text{FPS} = \frac{1}{T(k)}$.
   - Nếu có 2 lần đo thực tế ở $k_1$ và $k_2$, bạn **luôn giải được hệ 2 phương trình bậc nhất** để tìm ra chính xác $T_{\text{fixed}}$ và $T_{\text{step}}$, rồi suy ra tốc độ ở mọi giá trị $k$ khác!

---

## 🧪 Mini-Lab Tổng Kết Thân Cây (Level 0 – 1)

1. **Bài tập 1 (Shape & Dim):** Tạo 1 tensor ngẫu nhiên `torch.randn(3, 4)` và kiểm chứng kết quả của `.mean(dim=0)` (shape `(4,)`) vs `.mean(dim=1)` (shape `(3,)`).
2. **Bài tập 2 (Kiểm chứng $\sqrt{d}$):** Chạy 5 dòng code sau để tận mắt thấy phương sai của tích vô hướng `q · k` tăng đúng bằng `d`:
   ```python
   import torch
   for d in [16, 64, 512]:
       q, k = torch.randn(10000, d), torch.randn(10000, d)
       dots = (q * k).sum(dim=1)
       print(f"d={d:3d} | Var(q·k)={dots.var():.1f} | Sau khi chia √d: {(dots / d**0.5).var():.2f}")
   ```
3. **Bài tập 3 (Autograd từ con số 0):** Xem video [micrograd](https://github.com/karpathy/micrograd) của Andrej Karpathy (~100 dòng Python tự viết lại Backprop).

👉 **Bước tiếp theo:** Chọn [Nhánh 1: NLP & LLMs](../01-nlp-and-llm/README.md) hoặc [Nhánh 3: Computer Vision](../03-computer-vision/README.md).
