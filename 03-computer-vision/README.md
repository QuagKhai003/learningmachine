# 👁️ Nhánh 3: Computer Vision (Từ Pixel, Hình Học 3D Đến Deep Vision)

> **Vị trí trên cây:** Nhánh 3 (`Level 2 → Level 4`).  
> **Điều kiện tiên quyết:** Đã hoàn thành [00-foundations](../00-foundations/README.md). *(Riêng mục `L4.1` ViT sẽ dễ hiểu nhất sau khi đã đọc `L3.1` Self-Attention ở Nhánh 1).*  
> **Cam kết sư phạm:** Giải thích trực quan từng ký hiệu hình học (`[u, v, 1]`, dấu `~`, `up to scale`, `(x')^T F x = 0`, `dilation`, `receptive field`) bằng hình vẽ ASCII và con số cụ thể.

---

## 🌲 Cấu Trúc Cây Của Nhánh 3

```text
03-computer-vision
├── LEVEL 2a: Xử Lý Ảnh Số Cơ Bản (Pixel & Patching)
│   ├── L2a.1: Ảnh là Tensor (HWC vs CHW) & Chuẩn hóa Pixel
│   ├── L2a.2: Alpha Blending / Ghép ảnh với Mask (A*(1-M) + B*M)       [🔓 Câu 9]
│   └── L2a.3: Sliding Window, Patching & Bài toán Chồng lấn (Overlap)  [🔓 Câu 10]
│
├── LEVEL 2b: Hình Học 2D/3D Cổ Điển (Multi-View Geometry — Nhánh song song)
│   ├── L2b.1: Tọa độ thuần nhất [u, v, 1] & Dấu "up to scale" (~)
│   ├── L2b.2: Planar Homography (8 bậc tự do & Bài toán 4 cặp điểm)    [🔓 Câu 15]
│   └── L2b.3: Epipolar Geometry & Phương trình (x')^T F x = 0          [🔓 Câu 14]
│
├── LEVEL 3: Deep Vision — Mạng Tích Chập (CNN)
│   ├── L3.1: Conv2D, Kernel, Padding, Stride, Pooling & Đếm tham số
│   ├── L3.2: Dilated Convolution & Tính tay Receptive Field            [🔓 Câu 16]
│   └── L3.3: Kiến trúc xương sống (ResNet & U-Net)
│
└── LEVEL 4: Modern Computer Vision (20/80)
    ├── L4.1: Vision Transformer (ViT — Biến Patch ảnh thành Token)
    └── L4.2: Object Detection (IoU, NMS, YOLO) & Segmentation (SAM)
```

---

## 🌿 LEVEL 2a: Xử Lý Ảnh Số Cơ Bản (Tuần 1)

### L2a.1: Ảnh Là Tensor (`HWC` vs `CHW`)
- **Điều kiện tiên quyết:** `L0.1` (`shape`).
- Một ảnh màu kích thước cao `512` pixel, rộng `512` pixel có `3` kênh màu Đỏ–Xanh lá–Xanh dương (`R, G, B`), mỗi pixel là số nguyên từ `0` (đen) đến `255` (trắng/sáng nhất).
- **Chú ý duy nhất về `shape` khi code:**
  - Thư viện xử lý ảnh (OpenCV, PIL, Canvas) lưu dạng **`(H, W, C)`** → `(512, 512, 3)`.
  - PyTorch lưu dạng **`(Batch, C, H, W)`** → `(16, 3, 512, 512)` (16 ảnh, mỗi ảnh 3 bảng `512×512`).
- Trước khi đưa vào mạng Neural, ta chia cho `255.0` để đưa mọi pixel về số thực trong khoảng **`[0.0, 1.0]`**.
- **Ví dụ trực quan — Ảnh màu `2 × 2` (4 màu: Đỏ, Xanh lá, Vàng, Trắng):**
  ```text
  Chuẩn PyTorch (C, H, W) = (3, 2, 2) — tách thành 3 bảng R, G, B xếp chồng (sau khi chia 255):
  Bảng 0 (Đỏ - R):     Bảng 1 (Xanh lá - G):    Bảng 2 (Xanh dương - B):
  [ [1, 0],            [ [0, 1],                [ [0, 0],
    [1, 1] ]             [1, 1] ]                 [0, 1] ]
  ```
  - Đâm 1 cây kim xuyên qua vị trí `(hàng 1, cột 0)` (ô dưới-trái) ở cả 3 bảng: `R=1, G=1, B=0` → **Màu Vàng!**
  - Còn chuẩn Web/OpenCV `(H, W, C) = (2, 2, 3)` gom 3 màu của cùng 1 pixel đứng cạnh nhau: `[[[1,0,0], [0,1,0]], [[1,1,0], [1,1,1]]]`. Cùng đúng `12` con số, chỉ khác cách xếp trục!

---

### L2a.2: Alpha Blending (Ghép Vật Thể Lên Nền Bằng Mask)
- **Điều kiện tiên quyết:** `L0.1`, `L2a.1`.
- **Ẩn dụ Web Dev:** Giống ghép 2 layer ảnh trong Photoshop / CSS `mask-image`.
- Cho:
  - **$A$:** Ảnh nền (Background).
  - **$B$:** Ảnh vật thể muốn ghép vào (Foreground).
  - **$M \in [0, 1]$:** Mặt nạ (Alpha Mask) — nơi nào có vật thể $B$ thì $M = 1$ (màu trắng); nơi nào là nền $A$ thì $M = 0$ (màu đen); ở rìa tóc mờ thì $M = 0.5$ (màu xám).
- **Công thức ghép ảnh chuẩn:**
  $$\text{Output} = A \cdot (1 - M) + B \cdot M$$
- **Thử thay số cho 1 pixel màu Đỏ** (Nền $A = 100$, Vật thể $B = 200$):
  - Tại vùng **vật thể** ($M = 1$): `100 × (1 - 1) + 200 × 1 = 0 + 200 = 200` (lấy 100% vật thể $B$ ✅).
  - Tại vùng **nền** ($M = 0$): `100 × (1 - 0) + 200 × 0 = 100 + 0 = 100` (lấy 100% nền $A$ ✅).
  - Tại **viền mờ** ($M = 0.5$): `100 × 0.5 + 200 × 0.5 = 150` (trộn đều 50/50 mượt mà ✅).

- **🔓 Checkpoint — Câu 9 (CV - Standard):**
  > *Given an image A for background content and an image B for the foreground object with mask M. Write the formula to compute the blended image.*  
  > **Đáp án C:** **`A * (1 - M) + B * M`**.

---

### L2a.3: Sliding Window, Patching & Bài Toán Chồng Lấn (Overlap)
- **Điều kiện tiên quyết:** `L2a.1`.
- **Bài toán:** Bạn có 1 bức ảnh rộng `L = 512` pixel, cần cắt thành các ô vuông (patch) kích thước `P = 128` pixel. Để ghép lại không bị đường ranh xấu, 2 ô kề nhau phải **chồng lấn (overlap)** lên nhau ít nhất **50% diện tích ô**. Hỏi cần tối thiểu mấy ô?

#### Tính chậm từng bước (không nhảy cóc!)
1. **Tìm đoạn chồng lấn $O$ theo 1 chiều (ngang hoặc dọc):**
   - 1 ô có kích thước `128 × 128`. Để 2 ô kề nhau theo chiều ngang chồng lên nhau ít nhất `50%` diện tích, đoạn chồng lên nhau theo chiều ngang phải ít nhất $O = 50\% \times 128 = \mathbf{64}$ pixel.
2. **Tìm bước nhảy tối đa (**Stride $S$**) sang ô tiếp theo:**
   - Ô 1 bắt đầu ở `0` (chiếm `0 → 128`). Để Ô 2 chồng lên Ô 1 đúng `64` pixel, Ô 2 chỉ được nhảy sang phải tối đa:
     $$S = P - O = 128 - 64 = \mathbf{64\text{ pixel}}$$
3. **Đếm trực tiếp từng ô dọc theo chiều dài `512` pixel:**
   ```text
   Ô 1: [  0 ── 128]
   Ô 2:      [ 64 ── 192]
   Ô 3:           [128 ── 256]
   Ô 4:                [192 ── 320]
   Ô 5:                     [256 ── 384]
   Ô 6:                          [320 ── 448]
   Ô 7:                               [384 ── 512]  <-- Vừa khít mép 512!
   ```
   - Hoặc dùng công thức tổng quát: $N = \left\lceil \frac{L - P}{S} \right\rceil + 1 = \frac{512 - 128}{64} + 1 = 6 + 1 = \mathbf{7}$ ô theo 1 chiều!
4. **Tính cho cả 2 chiều (ngang × dọc):** **`7 × 7`** = 49 patches!

- **🔓 Checkpoint — Câu 10 (CV - Standard):**
  > *Image 512×512, patch size 128, overlapping region on each side ≥ 50% patch area. Compute minimum number of patches.*  
  > **Đáp án C:** **`7x7`**.

---

## 🌿 LEVEL 2b: Hình Học 2D/3D Cổ Điển — Multi-View Geometry (Tuần 2)

> **Lưu ý:** Nhánh này nằm cùng cấp độ `Level 2` với `L2a`, chỉ dùng kiến thức nhân ma trận ở `L0.2`.

### L2b.1: Tọa Độ Thuần Nhất `[u, v, 1]` & Ý Nghĩa Của "Up To Scale" (`~`)
- **Điều kiện tiên quyết:** `L0.2`.
- **Tại sao trong Hình học 3D, một điểm 2D `(u, v)` lại viết thêm số `1` thành mảng 3 số `[u, v, 1]`?**
  - Vì nếu chỉ viết 2 số `[u, v]`, bạn có thể xoay/phóng to bằng ma trận `2×2`, nhưng **không thể tịnh tiến (dịch chuyển cộng thêm `tx, ty`)** hay **chiếu phối cảnh** bằng 1 phép nhân ma trận duy nhất!
  - Khi thêm số `1` vào cuối thành `x = [u, v, 1]^T` (gọi là **Tọa độ thuần nhất — Homogeneous Coordinates**), mọi phép xoay + tịnh tiến + bóp méo phối cảnh đều gói gọn vào **1 ma trận `3×3`**!
- **Quy tắc "Up to scale" (Bất biến tỉ lệ — ký hiệu dấu ngã `~`):**
  - Cách đổi ngược từ tọa độ thuần nhất `[a, b, c]` về tọa độ pixel 2D thật: **chia 2 số đầu cho số thứ 3** $\implies \left(\frac{a}{c}, \frac{b}{c}\right)$.
  - **Ví dụ:** `[3, 4, 1]` và `[6, 8, 2]` (nhân gấp đôi!) khi chia cho số thứ 3 đều ra đúng cùng 1 điểm pixel **`(3, 4)`**!
  - Do đó ta viết `[6, 8, 2] ~ [3, 4, 1]` (bằng nhau **up to scale** — sai khác 1 hằng số nhân không làm đổi điểm 2D!).
- **Phương trình đường thẳng cực gọn:** Một đường thẳng $au + bv + c = 0$ viết thành vector $l = [a, b, c]^T$. Điểm $x = [u, v, 1]^T$ **nằm trên** đường thẳng $l$ khi và chỉ khi Dot Product bằng `0`:
  $$x^T l = 0$$

---

### L2b.2: Planar Homography (Ma Trận $H$ — 8 Bậc Tự Do & Bài Toán 4 Điểm)
- **Điều kiện tiên quyết:** `L2b.1`.
- **Ví dụ thực tế:** Bạn dùng điện thoại chụp nghiêng một **tờ giấy hóa đơn phẳng** (Ảnh 1) rồi app CamScanner kéo thẳng nó thành hình chữ nhật vuông vức (Ảnh 2).
- **Quy luật hình học:** Khi mọi điểm ngoài đời thực đều nằm trên **cùng 1 mặt phẳng** (tờ giấy, bức tường, sân bóng), mọi điểm $x$ ở Ảnh 1 đều biến sang điểm $x'$ ở Ảnh 2 qua **1 ma trận `3×3` gọi là Planar Homography ($H$)**:
  $$x' \sim H x$$
- **Tại sao chỉ cần đúng 4 cặp điểm để tìm ra $H$?** (Đếm rất đơn giản!)
  1. Ma trận $H$ kích thước `3×3` có **`9` ô số**.
  2. Nhưng vì có dấu `~` (**up to scale** — nhân cả 9 ô với `2` hay `100` đều ra cùng 1 phép biến đổi!), ta có thể cố định 1 ô (ví dụ đặt ô cuối $h_{33} = 1$) → thực chất chỉ còn **`8` ẩn số** (**8 bậc tự do — 8 DoF**)!
  3. Mỗi cặp điểm tương ứng `(u, v) ↔ (u', v')` cho ta **`2` phương trình** (1 phương trình cho tọa độ ngang $u'$, 1 phương trình cho tọa độ dọc $v'$).
  4. Vậy **`4` cặp điểm** (không có 3 điểm nào thẳng hàng) cho ta đúng $4 \times 2 = \mathbf{8}$ **phương trình** → **vừa đủ giải duy nhất ma trận Planar Homography $H$ (up to scale)!**
- **Tại sao 3 đáp án sai kia lại sai?**
  - *A sai:* Fundamental Matrix $F$ cần 7–8 cặp điểm, hơn nữa khi các điểm nằm trên 1 mặt phẳng thì bài toán tìm $F$ bị suy biến (vô số nghiệm).
  - *C sai:* Muốn tách góc xoay $R$ và tịnh tiến $t$ bắt buộc phải biết thông số ống kính (Camera Calibration $K$).
  - *D sai:* Tuy $H$ có 9 phần tử nhưng vì *up to scale* nên chỉ có 8 bậc tự do, 4 cặp điểm (8 phương trình) là đủ!

- **🔓 Checkpoint — Câu 15 (CV - Standard):**
  > *Four exact point correspondences between two images are available, all on the same physical plane, no three source points collinear. Which statement is most accurate?*  
  > **Đáp án B:** **They are sufficient to determine a planar homography up to scale.**

---

### L2b.3: Epipolar Geometry & Phương Trình $(x')^T F x = 0$
- **Điều kiện tiên quyết:** `L2b.1`, `L2b.2`.
- **Bài toán 3D thực tế:** Bạn đặt 2 chiếc Camera (Trái và Phải) chụp một căn phòng 3D (có bàn, ghế, tủ ở độ sâu khác nhau — không nằm trên 1 mặt phẳng).
  - Bạn chỉ vào 1 điểm $x$ (ví dụ mũi cái ghế) trên Ảnh Trái.
  - Vì Ảnh Trái là ảnh 2D nên ta không biết cái ghế cách Camera Trái 1m hay 5m — điểm $x$ tương ứng với **1 tia thẳng** bắn từ Camera Trái ra không gian 3D.
  - Khi nhìn tia thẳng đó từ Camera Phải, nó hiện lên trên Ảnh Phải thành **1 đường thẳng** gọi là **Epipolar Line**:
    $$l' = F x$$
    *(trong đó $F$ là ma trận `3×3` gọi là **Fundamental Matrix**, mã hóa vị trí tương đối giữa 2 camera).*
  - Vì điểm tương ứng $x'$ trên Ảnh Phải **chắc chắn phải nằm trên đường thẳng $l'$**, áp dụng công thức điểm nằm trên đường thẳng (`L2b.1`: $(x')^T l' = 0$), ta thay $l' = F x$ vào là ra ngay **Epipolar Constraint**:
    $$(x')^T F x = 0$$
- **Mẹo kiểm tra `shape` để không bao giờ viết nhầm thứ tự:**
  - `(x')^T` là hàng ngang `(1, 3)` · `F` là `(3, 3)` · `x` là cột dọc `(3, 1)` $\implies$ nhân lại ra **`(1, 1)` = 1 con số duy nhất bằng `0`**! ✅

- **🔓 Checkpoint — Câu 14 (CV - Standard):**
  > *For corresponding image points $x$ and $x'$, which expression is the epipolar constraint?*  
  > **Đáp án A:** **$(x')^T F x = 0$**.

---

## 🌳 LEVEL 3: Deep Vision — Mạng Tích Chập CNN (Tuần 3)

### L3.1: Conv2D, Kernel, Padding, Stride & Pooling
- **Điều kiện tiên quyết:** `L1.2`, `L2a.1`.
- **Ẩn dụ:** Thay vì nối từng pixel vào lớp Linear (quá khổng lồ!), **Conv2D** dùng một ô cửa sổ nhỏ gọi là **Kernel / Filter** (ví dụ `3×3` chứa 9 trọng số) trượt qua từng góc ảnh, nhân từng cặp rồi cộng lại để tạo ra 1 pixel ở ảnh đầu ra (**Feature Map**).
- **3 thông số phải nhớ:**
  - **Kernel size (`k`):** Kích thước ô trượt (ví dụ `3` nghĩa là `3×3`).
  - **Padding (`p`):** Độn thêm viền số `0` quanh ảnh để giữ nguyên kích thước đầu ra.
  - **Stride (`s`):** Mỗi lần trượt nhảy mấy pixel (`s=1` trượt từng pixel; `s=2` nhảy cóc 2 pixel → ảnh nhỏ đi một nửa!).
- **Công thức kích thước đầu ra:** $H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$.

#### Ví dụ tính tay đầy đủ — Bộ lọc 3D của CNN trượt trên ảnh màu `3 × 3`
Khác với MLP ở `00-foundations` (phải duỗi phẳng làm mất vị trí), **CNN giữ nguyên khối ảnh 3D `(C, H, W)`**.

Cho bức ảnh màu `3 × 3` (`shape = (3, 3, 3)`, đã chia `255` về `0` và `1`):
```text
Bảng R (Đỏ):          Bảng G (Xanh lá):     Bảng B (Xanh dương):
[ [1, 0, 1],          [ [0, 1, 0],          [ [0, 0, 1],
  [1, 1, 0],            [1, 1, 0],            [0, 1, 1],
  [0, 1, 0] ]           [0, 0, 1] ]           [1, 0, 0] ]
```
Ta chạy lớp **`Conv2d(C_in=3, C_out=2, kernel_size=2, stride=1, padding=0)`**:
- **Bước 1 — Tính kích thước Feature Map đầu ra:**
  $$H_{\text{out}} = \frac{3 + 0 - 2}{1} + 1 = \mathbf{2} \implies \text{mỗi bộ lọc sẽ xuất ra 1 bảng } \mathbf{2 \times 2}\text{!}$$
- **Bước 2 — Cấu tạo của Bộ lọc 1 (`Filter 1`, `shape = (3, 2, 2)`, `bias = 0`):**
  Vì ảnh có `3` kênh màu, **1 bộ lọc `2×2` phải là 1 khối gồm 3 tấm lọc `2×2`** (1 tấm cho R, 1 cho G, 1 cho B). Ví dụ `Filter 1` chuyên tìm **màu Đỏ**:
  ```text
  Tấm lọc R:        Tấm lọc G:        Tấm lọc B:
  [ [1, 1],         [ [0, 0],         [ [0, 0],
    [1, 1] ]          [0, 0] ]          [0, 0] ]
  ```
- **Bước 3 — Trượt `Filter 1` qua cả 4 vị trí `2 × 2` trên ảnh (nhân từng cặp ở cả 3 bảng rồi cộng tổng lại):**
  - **Vị trí `(0, 0)` (góc trên-trái `hàng 0..1, cột 0..1`):**
    - Trên bảng R `[[1,0],[1,1]]`: `1·1 + 1·0 + 1·1 + 1·1 = 3`
    - Trên bảng G & B (tấm lọc toàn `0`): `+ 0 + 0` $\implies$ **Ô `(0, 0)` = `3`**
  - **Vị trí `(0, 1)` (dịch sang phải 1 ô: `hàng 0..1, cột 1..2`):**
    - Trên bảng R `[[0,1],[1,0]]`: `0 + 1 + 1 + 0 = 2` $\implies$ **Ô `(0, 1)` = `2`**
  - **Vị trí `(1, 0)` (dịch xuống dưới 1 ô: `hàng 1..2, cột 0..1`):**
    - Trên bảng R `[[1,1],[0,1]]`: `1 + 1 + 0 + 1 = 3` $\implies$ **Ô `(1, 0)` = `3`**
  - **Vị trí `(1, 1)` (góc dưới-phải: `hàng 1..2, cột 1..2`):**
    - Trên bảng R `[[1,0],[1,0]]`: `1 + 0 + 1 + 0 = 2` $\implies$ **Ô `(1, 1)` = `2`**
  - $\implies$ **Feature Map 1 (bản đồ màu Đỏ):** `[[3, 2], [3, 2]]` (`shape = (2, 2)`).
- **Bước 4 — Chạy song song Bộ lọc 2 (`Filter 2`, chuyên tìm màu Xanh dương: tấm B toàn `1`, tấm R & G toàn `0`, `bias = 0`):**
  - Vị trí `(0, 0)` trên bảng B `[[0,0],[0,1]]` $\implies$ `1`
  - Vị trí `(0, 1)` trên bảng B `[[0,1],[1,1]]` $\implies$ `3`
  - Vị trí `(1, 0)` trên bảng B `[[0,1],[1,0]]` $\implies$ `2`
  - Vị trí `(1, 1)` trên bảng B `[[1,1],[0,0]]` $\implies$ `2`
  - $\implies$ **Feature Map 2 (bản đồ màu Xanh dương):** `[[1, 3], [2, 2]]`.
- **Bước 5 — Xếp chồng 2 Feature Map lại thành đầu ra của lớp Conv2D:**
  - Đầu ra có **`shape = (2, 2, 2)`** (`2` kênh đặc trưng, mỗi kênh `2 × 2`) — vẫn giữ nguyên 100% vị trí trên–dưới–trái–phải!
  - **Đếm số tham số:** `C_out × C_in × k × k = 2 × 3 × 2 × 2 = 24` trọng số (+ `2` bias = `26` tham số), nhỏ gọn hơn MLP rất nhiều!

---

### L3.2: Dilated Convolution & Tính Tay Receptive Field
- **Điều kiện tiên quyết:** `L3.1`.

#### 1. Dilated Convolution (`dilation = d`) là gì?
Trong các bài toán cần giữ nguyên độ phân giải chi tiết như phân vùng từng pixel (Semantic Segmentation), ta muốn mỗi neuron nhìn thấy vùng ngữ cảnh thật rộng (ví dụ nhận ra cả chiếc xe buýt chứ không chỉ 1 mảng sơn vàng). Nếu dùng `stride = 2` hoặc Pooling để gom rộng thì ảnh bị thu nhỏ và làm mờ mất các vật thể mảnh như cột đèn; còn nếu tăng kích thước Kernel từ `5×5` lên `9×9` thì số trọng số phình từ `25` lên `81`.

**Dilated Convolution** giải quyết đúng bài toán này: thay vì đặt các điểm của Kernel sát nhau, ta **chèn `d - 1` ô trống (`.`)** vào giữa để mở rộng vùng nhìn mà **không tốn thêm trọng số và không làm giảm kích thước ảnh**:
```text
Kernel k = 5, dilation d = 1 (bình thường):
[ X  X  X  X  X ]             --> Độ rộng thực tế k_eff = 5 pixel

Kernel k = 5, dilation d = 2 (chèn 1 ô trống giữa mỗi cặp X):
[ X  .  X  .  X  .  X  .  X ] --> Độ rộng thực tế k_eff = 9 pixel!
```
- **Công thức tính nhanh Effective Kernel Size ($k_{\text{eff}}$):**
  $$k_{\text{eff}} = k + (k - 1)(d - 1)$$

  > Chú thích ký hiệu
  > - **$k$**: kích thước gốc của kernel (số điểm có trọng số).
  > - **$d$**: hệ số giãn cách (dilation rate); $d = 1$ là tích chập thường, $d = 2$ là chèn 1 ô trống giữa mỗi cặp điểm.
  > - **$k_{\text{eff}}$**: độ rộng thực tế mà kernel bao phủ trên ảnh.

  *Kiểm tra:* với $\textcolor{#2563eb}{k = 5}$ và $\textcolor{#059669}{d = 2}$ $\implies \textcolor{#2563eb}{5} + (\textcolor{#2563eb}{5} - 1)(\textcolor{#059669}{2} - 1) = 5 + 4 = \mathbf{9}$ (khớp hình vẽ ở trên).

#### 2. Receptive Field ($RF$) — 1 pixel ở lớp cuối "nhìn thấy" bao nhiêu pixel ảnh gốc?
- Ở ảnh gốc (lớp 0): 1 pixel nhìn thấy chính nó $\implies RF_0 = 1$, bước nhảy tích lũy $j_0 = 1$.
- Qua mỗi lớp Conv thứ $l$ (có $k_{\text{eff}, l}$ và stride $s_l$):
  $$RF_l = RF_{l-1} + (k_{\text{eff}, l} - 1) \cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot s_l$$
- **Ví dụ tính tay chi tiết (5 lớp Conv2D, `k = 5, d = 2, s = 1`):**
  - Bước 1: Tính độ rộng thực tế của 1 lớp: $k_{\text{eff}} = 5 + 4 \times 1 = 9$.
  - Bước 2: Vì mọi lớp đều có `stride s = 1`, bước nhảy $j$ luôn bằng `1`. Vậy mỗi lớp chỉ đơn giản **cộng thêm `k_eff - 1 = 8` pixel** vào vùng nhìn:
    - Lớp 0 (ảnh gốc): `1`
    - Sau Lớp 1: `1 + 8 = 9`
    - Sau Lớp 2: `9 + 8 = 17`
    - Sau Lớp 3: `17 + 8 = 25`
    - Sau Lớp 4: `25 + 8 = 33`
    - Sau Lớp 5: `33 + 8 = 41`! *(Tính nhanh: $1 + 5 \times 8 = \mathbf{41}$).*

```python
import torch, torch.nn as nn

# Code PyTorch tự kiểm chứng RF = 41 chỉ trong 8 dòng:
layers = [nn.Conv2d(1, 1, kernel_size=5, dilation=2, stride=1, padding=4, bias=False) for _ in range(5)]
for c in layers: nn.init.ones_(c.weight)
x = torch.zeros(1, 1, 101, 101); x[0, 0, 50, 50] = 1.0
out = nn.Sequential(*layers)(x)
print("Receptive Field đo được:", (out[0, 0, 50, :] > 0).sum().item())  # 41
```

- **🔓 Checkpoint — Câu 16 (CV - Difficult):**
  > *CNN with 5 Conv2D layers, each kernel size 5×5, dilation 2, stride 1. Compute receptive field of neurons in the last layer.*  
  > **Đáp án D:** **`41`**.

---

### L3.3: Kiến Trúc Xương Sống — ResNet & U-Net

Khi xếp chồng hàng chục lớp CNN liên tiếp để học đặc trưng phức tạp hơn, mạng thường gặp hai vấn đề lớn tùy theo bài toán, và ResNet cùng U-Net là hai kiến trúc giải quyết trực diện hai vấn đề đó.

**ResNet (Residual Network)** giải quyết hiện tượng mạng càng sâu càng khó học (Vanishing Gradient và thoái hóa độ chính xác ở mạng 50–152 lớp). Thay vì bắt một khối Conv học trực tiếp đầu ra $y = \text{Conv}(x)$, ResNet cộng thêm một đường tắt từ đầu vào: $y = \text{Conv}(x) + x$. Khi chạy Backprop, đạo hàm đi thẳng qua nhánh `+ x` với hệ số bằng `1`, nên tín hiệu sửa lỗi chảy thông suốt về tận lớp đầu tiên. Trong thực tế, ResNet là xương sống phổ biến cho phân loại ảnh và trích xuất đặc trưng trong nhiều hệ thống thị giác.

**U-Net** giải quyết bài toán mất chi tiết vị trí khi ảnh đi qua nhiều lớp thu nhỏ (`stride = 2` hoặc Pooling). Trong Segmentation (ví dụ tách chính xác đường viền khối u trên ảnh chụp X-quang) hay Diffusion (khử nhiễu từng pixel), nhánh nén (Encoder) giúp mạng hiểu bức ảnh chứa "cái gì", còn nhánh phóng to (Decoder) phải vẽ lại "ở đâu". Nếu chỉ phóng to từ nút cổ chai nhỏ xíu, đường viền ảnh đầu ra sẽ bị nhòe. U-Net nối các đường tắt (Skip Connection) chép thẳng bản đồ đặc trưng độ phân giải cao từ Encoder sang ghép với Decoder, giúp giữ lại đường viền sắc nét đến từng pixel.

---

## 🚀 LEVEL 4: Modern Computer Vision (Tuần 4)

### L4.1: Vision Transformer (ViT)
- **Điều kiện tiên quyết:** `L2a.3` (Patching), `01-nlp-and-llm` (`L3.1` Self-Attention).
- **Ý tưởng cực gọn:** Cắt ảnh `H × W` thành các ô vuông không chồng lấn `P × P` → biến mỗi ô thành 1 vector (giống hệt 1 từ trong NLP!) rồi đưa vào Transformer.
- **Số lượng token $N$:** $N = \frac{H}{P} \times \frac{W}{P}$.

#### Ví dụ từng bước đầy đủ — Đưa ảnh màu `4 × 4` (`shape = (3, 4, 4)`) qua Vision Transformer (ViT)
Ta chọn kích thước mảnh cắt (Patch size) `P = 2` và chiều ẩn của Transformer `d_model = 8`:
1. **Bước 1 — Cắt ảnh `4 × 4` thành các Patch `2 × 2` không chồng lấn:**
   - Số mảnh: $N = \frac{4}{2} \times \frac{4}{2} = 2 \times 2 = \mathbf{4\text{ Patches}}$:
     - `Patch 1` (góc trên-trái: `hàng 0..1, cột 0..1`) → khối `(3, 2, 2)` = `12` số.
     - `Patch 2` (góc trên-phải: `hàng 0..1, cột 2..3`) → khối `(3, 2, 2)` = `12` số.
     - `Patch 3` (góc dưới-trái: `hàng 2..3, cột 0..1`) → khối `(3, 2, 2)` = `12` số.
     - `Patch 4` (góc dưới-phải: `hàng 2..3, cột 2..3`) → khối `(3, 2, 2)` = `12` số.
2. **Bước 2 — Duỗi từng Patch thành 1 hàng vector thô:**
   - Mỗi Patch `(3, 2, 2)` duỗi thành 1 mảng `12` số → gom 4 Patch lại thành ma trận `X_patches` có **`shape = (4, 12)`**.
3. **Bước 3 — Patch Embedding (chiếu từ `12` chiều sang `d_model = 8` chiều):**
   - Nhân `X_patches` `(4, 12)` với ma trận trọng số học được `W_embed` `(12, 8)` → ra **`shape = (4, 8)`** (4 Token, mỗi Token dài `8` số — **y hệt một câu 4 từ trong `01-nlp-and-llm`!**).
4. **Bước 4 — Cộng Positional Embedding (đánh dấu vị trí 4 góc):**
   - Cộng thêm ma trận vị trí `P` có `shape = (4, 8)` để mạng biết Token 1 nằm ở góc trên-trái, Token 4 nằm ở góc dưới-phải.
5. **Bước 5 — Chạy qua Self-Attention & Phân loại:**
   - Tạo `Q, K, V` đều có `shape = (4, 8)`.
   - Tính $\frac{Q K^T}{\sqrt{8}}$ → ra ma trận tương tác **`shape = (4, 4)`** (cho 4 góc ảnh tự chấm điểm chú ý lẫn nhau!) → qua Softmax → nhân `V` → ra `shape = (4, 8)`.
   - Lấy trung bình 4 Token (hoặc dùng `[CLS]` token) ra 1 vector `(8,)` → đưa qua lớp Linear cuối + Softmax để phân loại ảnh!
- **Quy luật Scaling theo độ phân giải:** Khi tăng mỗi cạnh ảnh lên **`2×`** (ví dụ `512×512 → 1024×1024`), diện tích tăng `2 × 2 = 4×` $\implies$ **số token $N$ tăng `4×`** $\implies$ chi phí Self-Attention $O(N^2)$ tăng **`4² = 16×`**!

### L4.2: Object Detection & Segmentation (20/80)
- **Object Detection (YOLO, DETR):** Vẽ khung chữ nhật `(x, y, w, h)` quanh vật thể. Dùng **IoU** (tỉ lệ phần giao / phần hợp của 2 khung) để chấm độ khớp. Khi chạy thực tế, mạng thường vẽ nhiều khung chồng chéo lên cùng một vật thể (ví dụ 3 khung quanh cùng 1 chiếc ô tô với độ tự tin `0.92`, `0.81`, `0.75` và IoU với nhau là `0.85`); thuật toán **NMS (Non-Maximum Suppression)** sẽ giữ lại khung điểm cao nhất (`0.92`) và xóa sạch các khung trùng lặp phía dưới.
- **Segmentation (U-Net, SAM):** Tô màu từng pixel thuộc vật thể (chính là bước tạo ra Mask $M$ dùng cho Alpha Blending ở `L2a.2`!).

---

## 🧪 Mini-Lab Tổng Kết Nhánh 3

1. **Lab Level 2a:** Viết 10 dòng NumPy ghép ảnh bằng `A*(1-M) + B*M` và cắt ảnh `512×512` thành `7×7` patches chồng lấn 50%.
2. **Lab Level 2b:** Dùng `cv2.getPerspectiveTransform` với 4 điểm góc để làm app CamScanner kéo phẳng tờ giấy chụp nghiêng.
3. **Lab Level 3:** Chạy đoạn code PyTorch ở `L3.2` để thấy tận mắt con số **`41`**.

👉 **Bước tiếp theo:** Sang [Nhánh 4: Generative AI & Diffusion Models](../04-generative-ai-diffusion/README.md).
