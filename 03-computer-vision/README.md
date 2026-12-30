# 👁️ Nhánh 3: Computer Vision (Từ Pixel, Hình Học 3D Đến Deep Vision)

**Vị trí trên cây:** Nhánh 3 (`Level 2 → Level 4`).  
**Điều kiện tiên quyết:** Đã hoàn thành [00-foundations](../00-foundations/README.md). Riêng mục `L4.1` về ViT sẽ rõ nhất sau khi đã học `L3.1` Self-Attention ở Nhánh 1.

---

## 🧭 Toàn Cảnh Chu Trình Thị Giác Máy Tính (2 Nhánh Song Song → Deep Vision)

```text
                         ┌──▶ [L2a. Tiền xử lý Pixel & Tiling] (Alpha Blending, Overlapping Patches) ──┐
[Ảnh thô (C, H, W)] ─────┤                                                                             ├──▶ [L3. CNN] ──▶ [L4. ViT, Detection, Segmentation]
                         └──▶ [L2b. Hình học 2D/3D Cổ điển] (Camera, Homography, Epipolar Geometry)  ──┘
```

---

## 🌲 Cấu Trúc Cây Của Nhánh 3

```text
03-computer-vision
├── LEVEL 2a: Xử Lý Ảnh Số Cơ Bản (Pixel & Patching)
│   ├── L2a.1: Ảnh là Tensor (HWC vs CHW) & Chuẩn hóa Pixel
│   ├── L2a.2: Alpha Blending — Ghép ảnh với Mask                       [🔓 Câu 9]
│   └── L2a.3: Sliding Window, Patching & Bài toán Chồng lấn (Overlap)  [🔓 Câu 10]
│
├── LEVEL 2b: Hình Học 2D/3D Cổ Điển (Multi-View Geometry)
│   ├── L2b.1: Tọa độ thuần nhất [u, v, 1] & Dấu "up to scale" (~)
│   ├── L2b.2: Planar Homography (8 bậc tự do & Bài toán 4 cặp điểm)    [🔓 Câu 15]
│   └── L2b.3: Epipolar Geometry & Phương trình (x')^T F x = 0          [🔓 Câu 14]
│
├── LEVEL 3: Deep Vision — Mạng Tích Chập (CNN)
│   ├── L3.1: Conv2D, Kernel, Padding, Stride & Ví dụ trượt 3D đầy đủ
│   ├── L3.2: Dilated Convolution & Tính tay Receptive Field            [🔓 Câu 16]
│   └── L3.3: Kiến trúc xương sống (ResNet & U-Net)
│
└── LEVEL 4: Modern Computer Vision
    ├── L4.1: Vision Transformer (ViT — Biến Patch ảnh thành Token)
    └── L4.2: Object Detection (IoU, NMS, YOLO) & Segmentation (SAM)
```

---

## 🌿 LEVEL 2a: Xử Lý Ảnh Số Cơ Bản

### L2a.1: Ảnh Là Tensor (`HWC` vs `CHW`)

**Vị trí trong chu trình:** Đầu vào gốc của mọi bài toán thị giác máy tính.

Một bức ảnh màu `512 × 512` gồm 3 bảng số cho ba kênh Đỏ (`R`), Xanh lá (`G`), Xanh dương (`B`), mỗi pixel có giá trị nguyên từ 0 đến 255. Trước khi đưa vào AI, ta chia hết cho 255.0 để đưa về số thực trong khoảng `[0.0, 1.0]`.

Cần lưu ý hai quy ước sắp xếp trục trong bộ nhớ: thư viện Web, HTML Canvas và OpenCV xếp theo `(H, W, C)` (gom 3 màu của cùng 1 pixel đứng cạnh nhau), còn PyTorch xếp theo `(Batch, C, H, W)` (tách riêng 3 bảng R, G, B xếp chồng). Ví dụ với ảnh màu `2 × 2` gồm 4 màu Đỏ, Xanh lá, Vàng, Trắng (đã chia 255):

```text
Chuẩn PyTorch (C, H, W) = (3, 2, 2):
Bảng 0 (Đỏ - R):     Bảng 1 (Xanh lá - G):    Bảng 2 (Xanh dương - B):
[ [1, 0],            [ [0, 1],                [ [0, 0],
  [1, 1] ]             [1, 1] ]                 [0, 1] ]
```

Đâm một cây kim xuyên qua vị trí `(hàng 1, cột 0)` ở cả 3 bảng, ta đọc được `R = 1, G = 1, B = 0`, chính là màu Vàng.

---

### L2a.2: Alpha Blending (Ghép Vật Thể Lên Nền Bằng Mask)

**Vị trí trong chu trình:** Hậu xử lý ghép ảnh (Background Removal, xóa phông Zoom/Meet, tách nền sản phẩm, chỉnh sửa ảnh AI).

**Vấn đề thực tế (Before):** Sau khi mô hình Segmentation tách được một người ra khỏi nền và tạo ra mặt nạ $M \in [0, 1]$ (1 là người, 0 là nền cũ, 0.5 là viền tóc mờ), nếu bạn cộng thẳng `A + B * M` lên ảnh nền mới `A`, thì tại vị trí người ($M = 1$) màu sẽ bị cộng chồng thành `A + B` gây cháy sáng và nhìn xuyên thấu nền.

**Giải pháp (Alpha Blending):** Dùng công thức nội suy tuyến tính để tại nơi có vật thể thì xóa nền đi bằng hệ số $(1 - M)$:

$$\text{Out} = A \cdot (1 - M) + B \cdot M$$

> Chú thích ký hiệu
> - **$A$**: ảnh nền mới (Background).
> - **$B$**: ảnh chứa vật thể cần ghép (Foreground).
> - **$M$**: mặt nạ (Alpha Mask), giá trị trong $[0, 1]$ (1 là giữ vật thể, 0 là giữ nền).

Thế số lần đầu cho một pixel có nền $\textcolor{#2563eb}{A = 100}$, vật thể $\textcolor{#059669}{B = 200}$ tại vị trí viền tóc mờ $\textcolor{#c26d0a}{M = 0.5}$:

$$\text{Out} = \textcolor{#2563eb}{100}\cdot(1 - \textcolor{#c26d0a}{0.5}) + \textcolor{#059669}{200}\cdot\textcolor{#c26d0a}{0.5} = 50 + 100 = 150$$

Tại vùng thân người ($M = 1$) kết quả ra đúng `200` (100% vật thể $B$); tại vùng nền ($M = 0$) ra đúng `100` (100% nền $A$); tại viền tóc ($M = 0.5$) trộn mượt 50/50 không bị răng cưa.

🔓 **Checkpoint — Câu 9 (CV - Standard):**
> *Given an image A for background content and an image B for the foreground object with mask M. Write the formula to compute the blended image.*  
> **Đáp án C:** **`A * (1 - M) + B * M`**.

---

### L2a.3: Sliding Window, Patching & Bài Toán Chồng Lấn (Overlap)

**Vị trí trong chu trình:** Tiền xử lý ảnh độ phân giải cao (ảnh y tế, ảnh vệ tinh, tăng nét ảnh 4K bằng AI).

**Vấn đề thực tế (Before):** Ảnh lớn không đưa thẳng vào GPU được nên ta phải cắt thành các ô nhỏ (patches) để xử lý rồi ghép lại. Nếu cắt khít không chồng lấn, mô hình ở rìa mỗi ô không nhìn thấy ngữ cảnh ô bên cạnh, khiến ảnh sau khi ghép lại lộ rõ các đường kẻ lưới xấu xí.

**Giải pháp (Overlapping Patches):** Cho các ô liền kề chồng lấn lên nhau một đoạn tối thiểu $O$, tức bước nhảy tối đa (Stride) là $S = P - O$. Số ô tối thiểu theo một chiều dài $L$ là:

$$N = \left\lceil \frac{L - P}{S} \right\rceil + 1$$

> Chú thích ký hiệu
> - **$L$**: chiều dài cạnh ảnh gốc (pixel).
> - **$P$**: kích thước mỗi ô patch (pixel).
> - **$S$**: bước nhảy (Stride) giữa hai ô liên tiếp ($S = P - O$, với $O$ là độ chồng lấn).
> - **$\lceil \cdot \rceil$**: phép làm tròn lên để đảm bảo phủ kín mép cuối.

Áp dụng cho ảnh $\textcolor{#2563eb}{L = 512}$, patch $\textcolor{#059669}{P = 128}$, yêu cầu vùng chồng lấn ở mỗi cạnh ít nhất 50% diện tích patch (tức $O = 64$, nên $\textcolor{#c26d0a}{S = 128 - 64 = 64}$):

$$N = \left\lceil \frac{\textcolor{#2563eb}{512} - \textcolor{#059669}{128}}{\textcolor{#c26d0a}{64}} \right\rceil + 1 = \frac{384}{64} + 1 = 7$$

Liệt kê 7 đoạn phủ khít từ 0 đến 512: `[0..128]`, `[64..192]`, `[128..256]`, `[192..320]`, `[256..384]`, `[320..448]`, `[384..512]`. Cả hai chiều ngang và dọc cần tối thiểu `7 × 7` = 49 patches.

🔓 **Checkpoint — Câu 10 (CV - Standard):**
> *Image 512×512, patch size 128, overlapping region on each side ≥ 50% patch area. Compute minimum number of patches.*  
> **Đáp án C:** **`7x7`**.

---

## 🌿 LEVEL 2b: Hình Học 2D/3D Cổ Điển (Multi-View Geometry)

Nhánh này nằm song song ở Level 2, ứng dụng Đại số tuyến tính (`L0.2`) cho các hệ thống thực tế như CamScanner (kéo phẳng giấy), ghép ảnh Panorama, AR/VR và Robotics/SLAM.

### L2b.1: Tọa Độ Thuần Nhất `[u, v, 1]` & Quy Tắc "Up To Scale" (`~`)

Nếu chỉ dùng tọa độ 2D `(u, v)`, phép nhân ma trận `2 × 2` có thể xoay hay phóng to nhưng không biểu diễn được phép dịch chuyển hay chiếu phối cảnh 3D. Khi thêm số 1 vào cuối thành **tọa độ thuần nhất** $x = [u, v, 1]^T$, mọi phép biến đổi hình học đều gói gọn vào một ma trận `3 × 3`.

Để đổi ngược một vector `[a, b, c]` về tọa độ pixel 2D thật, ta chia hai số đầu cho số thứ ba: `(a/c, b/c)`. Vì vậy `[6, 8, 2]` và `[3, 4, 1]` đều chỉ cùng một điểm `(3, 4)` — ta nói chúng bằng nhau theo tỉ lệ (**up to scale**, ký hiệu `~`). Ngoài ra, một điểm $x$ nằm trên đường thẳng $l = [a, b, c]^T$ khi và chỉ khi $x^T l = 0$.

---

### L2b.2: Planar Homography (8 Bậc Tự Do & Bài Toán 4 Điểm)

**Vị trí trong chu trình:** Kéo phẳng tài liệu chụp nghiêng (CamScanner), ghép ảnh Panorama, chèn biển quảng cáo ảo lên sân bóng.

**Vấn đề thực tế:** Bạn chụp nghiêng một tờ hóa đơn phẳng (Ảnh 1) và muốn biến đổi toàn bộ pixel của tờ hóa đơn đó thành hình chữ nhật phẳng vuông vức (Ảnh 2). Cần chấm tối thiểu bao nhiêu cặp điểm góc để máy tính giải ra phép biến đổi chính xác?

**Giải pháp (Planar Homography $H$):** Khi mọi điểm 3D đều nằm trên cùng một mặt phẳng vật lý, điểm $x$ trên Ảnh 1 liên hệ với điểm tương ứng $x'$ trên Ảnh 2 qua một ma trận `3 × 3`:

$$x' \sim H x$$

> Chú thích ký hiệu
> - **$x, x'$**: tọa độ thuần nhất `[u, v, 1]` của cùng một điểm trên Ảnh 1 và Ảnh 2.
> - **$H$**: ma trận Planar Homography kích thước `3 × 3`.
> - **$\sim$**: bằng nhau theo tỉ lệ (up to scale).

Ma trận $H$ có 9 phần tử, nhưng vì tính chất *up to scale* (nhân cả 9 số với bất kỳ hằng số nào không làm đổi kết quả), ta có thể cố định 1 phần tử nên $H$ chỉ có **8 bậc tự do (8 ẩn)**. Mỗi cặp điểm tương ứng cho 2 phương trình (1 cho trục ngang $u'$, 1 cho trục dọc $v'$), nên chỉ cần đúng **4 cặp điểm** (không có 3 điểm nào thẳng hàng) là có $4 \times 2 = 8$ phương trình, đủ xác định duy nhất $H$ up to scale. Ngược lại, 4 điểm đồng phẳng không đủ để tìm Fundamental Matrix $F$ (cần 7–8 điểm không đồng phẳng) và không tách được xoay–tịnh tiến $(R, t)$ nếu thiếu thông số ống kính $K$.

🔓 **Checkpoint — Câu 15 (CV - Standard):**
> *Four exact point correspondences between two images are available, all on the same physical plane, no three source points collinear. Which statement is most accurate?*  
> **Đáp án B:** **They are sufficient to determine a planar homography up to scale.**

---

### L2b.3: Epipolar Geometry & Phương Trình $(x')^T F x = 0$

**Vị trí trong chu trình:** Tái tạo độ sâu 3D từ 2 camera (xe tự lái, drone, kính AR/VR).

**Vấn đề thực tế (Before):** Hai camera đặt ở hai vị trí khác nhau chụp một căn phòng 3D (vật thể ở độ sâu khác nhau, không nằm trên 1 mặt phẳng). Cho một điểm $x$ trên Ảnh Trái, nếu tìm điểm khớp $x'$ bằng cách quét hết cả Ảnh Phải `1000 × 1000` (1 triệu pixel) thì quá chậm và dễ khớp nhầm.

**Giải pháp (Epipolar Constraint):** Điểm $x$ trên Ảnh Trái tương ứng với một tia thẳng bắn ra không gian 3D; khi nhìn từ Camera Phải, tia đó hiện lên thành một đường thẳng gọi là **Epipolar Line** $l' = F x$. Vì điểm thật $x'$ bắt buộc phải nằm trên đường thẳng $l'$, áp dụng điều kiện điểm nằm trên đường thẳng $(x')^T l' = 0$, ta thu được:

$$(x')^T F x = 0$$

> Chú thích ký hiệu
> - **$x, x'$**: tọa độ thuần nhất của cùng một điểm 3D chiếu lên Ảnh Trái và Ảnh Phải.
> - **$F$**: Fundamental Matrix (`3 × 3`), mã hóa hình học tương đối giữa hai camera.

Nhờ ràng buộc này, bài toán tìm điểm khớp giảm từ quét cả mặt phẳng 2D (1 triệu pixel) xuống chỉ quét dọc theo một đường thẳng 1D (~1,000 pixel), nhanh hơn hàng nghìn lần.

🔓 **Checkpoint — Câu 14 (CV - Standard):**
> *For corresponding image points $x$ and $x'$, which expression is the epipolar constraint?*  
> **Đáp án A:** **$(x')^T F x = 0$**.

---

## 🌳 LEVEL 3: Deep Vision — Mạng Tích Chập (CNN)

### L3.1: Conv2D, Kernel, Padding, Stride & Ví Dụ Trượt 3D Đầy Đủ

**Vị trí trong chu trình:** Trích xuất đặc trưng không gian thay thế cho lớp Linear/MLP trên dữ liệu ảnh.

**Vấn đề thực tế của MLP trên ảnh (Before):** Như đã thấy ở `00-foundations (L1.2)`, một ảnh `512 × 512 × 3` có 786,432 pixel. Duỗi phẳng đưa vào 1 lớp MLP 1,000 neuron sẽ ngốn gần 800 triệu tham số ngay tầng đầu tiên và làm mất hoàn toàn cấu trúc trên–dưới–trái–phải.

**Giải pháp (Conv2D):** Giữ nguyên khối ảnh 3D `(C, H, W)` và trượt một bộ lọc nhỏ (Kernel) chia sẻ trọng số khắp ảnh. Kích thước đầu ra theo mỗi chiều được tính bằng:

$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$$

> Chú thích ký hiệu
> - **$H_{\text{in}}, H_{\text{out}}$**: chiều cao (hoặc rộng) đầu vào và đầu ra.
> - **$k$**: kích thước cửa sổ lọc (Kernel size, ví dụ 3 là `3 × 3`).
> - **$p$**: độ dày viền số 0 độn thêm xung quanh ảnh (Padding).
> - **$s$**: bước nhảy khi trượt bộ lọc (Stride; `s = 2` giảm nửa kích thước ảnh).

**Ví dụ tính tay đầy đủ trên ảnh màu `3 × 3` (`shape = (3, 3, 3)`):**

```text
Bảng R (Đỏ):          Bảng G (Xanh lá):     Bảng B (Xanh dương):
[ [1, 0, 1],          [ [0, 1, 0],          [ [0, 0, 1],
  [1, 1, 0],            [1, 1, 0],            [0, 1, 1],
  [0, 1, 0] ]           [0, 0, 1] ]           [1, 0, 0] ]
```

Chạy lớp `Conv2d(C_in=3, C_out=2, k=2, s=1, p=0)`. Đầu tiên tính kích thước đầu ra với $\textcolor{#2563eb}{H_{\text{in}} = 3}$, $\textcolor{#059669}{p = 0}$, $\textcolor{#c26d0a}{k = 2}$, $\textcolor{#be123c}{s = 1}$:

$$H_{\text{out}} = \frac{\textcolor{#2563eb}{3} + 2\cdot\textcolor{#059669}{0} - \textcolor{#c26d0a}{2}}{\textcolor{#be123c}{1}} + 1 = 2$$

Mỗi bộ lọc sẽ xuất ra một bảng `2 × 2`. Vì ảnh có 3 kênh màu, **Bộ lọc 1** (chuyên tìm màu Đỏ, `bias = 0`) là một khối `(3, 2, 2)` gồm tấm lọc R toàn số `1`, còn tấm G và B toàn số `0`. Trượt Bộ lọc 1 qua cả 4 góc `2 × 2` của ảnh (nhân từng cặp trên cả 3 bảng rồi cộng tổng):

- Góc `(0, 0)` trên bảng R `[[1,0],[1,1]]`: ra `3`.
- Góc `(0, 1)` trên bảng R `[[0,1],[1,0]]`: ra `2`.
- Góc `(1, 0)` trên bảng R `[[1,1],[0,1]]`: ra `3`.
- Góc `(1, 1)` trên bảng R `[[1,0],[1,0]]`: ra `2`.

Ta thu được Feature Map 1 là `[[3, 2], [3, 2]]`. Làm tương tự với **Bộ lọc 2** (chuyên tìm màu Xanh dương: tấm B toàn `1`, R và G toàn `0`), ta được Feature Map 2 là `[[1, 3], [2, 2]]`. Xếp chồng 2 bản đồ lại, đầu ra có `shape = (2, 2, 2)`, giữ trọn vẹn vị trí không gian mà chỉ tốn `2 × 3 × 2 × 2 + 2 = 26` tham số.

---

### L3.2: Dilated Convolution & Tính Tay Receptive Field

**Vị trí trong chu trình:** Mở rộng tầm nhìn của mạng CNN (đặc biệt trong bài toán Segmentation cần nhìn ngữ cảnh rộng mà không muốn thu nhỏ ảnh).

**Vấn đề thực tế (Before):** Một lớp `Conv2d` thường với `k = 3` chỉ nhìn được vùng `3 × 3` pixel rất hẹp. Nếu tăng thẳng kích thước kernel lên `9 × 9`, số tham số phình to từ 9 lên 81 (gấp 9 lần). Nếu dùng `stride = 2` hay Pooling để nhìn rộng hơn, ảnh lại bị thu nhỏ và mất chi tiết đường viền.

**Giải pháp (Dilated Convolution):** Chèn `d - 1` ô trống vào giữa các phần tử của kernel để kéo giãn vùng nhìn rộng ra mà không tốn thêm một trọng số nào:

```text
Kernel k = 5, dilation d = 1:  [ X  X  X  X  X ]             -> k_eff = 5
Kernel k = 5, dilation d = 2:  [ X  .  X  .  X  .  X  .  X ] -> k_eff = 9
```

Kích thước kernel hiệu dụng và vùng cảm nhận (**Receptive Field — $RF$**, tức 1 neuron ở lớp $l$ nhìn thấy vùng bao nhiêu pixel trên ảnh gốc) tuân theo công thức đệ quy (khởi tạo $RF_0 = 1, j_0 = 1$):

$$k_{\text{eff}} = k + (k - 1)(d - 1), \qquad RF_l = RF_{l-1} + (k_{\text{eff}, l} - 1)\cdot j_{l-1}, \qquad j_l = j_{l-1}\cdot s_l$$

> Chú thích ký hiệu
> - **$k_{\text{eff}}$**: độ rộng thực tế của kernel sau khi giãn.
> - **$d$**: hệ số giãn (dilation).
> - **$RF_l$**: vùng cảm nhận (pixel ảnh gốc) của 1 neuron tại lớp $l$.
> - **$j_l$**: bước nhảy tích lũy (jump) trên ảnh gốc tại lớp $l$.

Thế số lần đầu cho CNN gồm **5 lớp Conv2D**, mỗi lớp có $\textcolor{#2563eb}{k = 5}$, $\textcolor{#059669}{d = 2}$, $s = 1$:

$$k_{\text{eff}} = \textcolor{#2563eb}{5} + (\textcolor{#2563eb}{5} - 1)(\textcolor{#059669}{2} - 1) = 9$$

Vì mọi lớp đều có $s = 1$ nên $j$ luôn bằng 1, mỗi lớp cộng thêm $k_{\text{eff}} - 1 = 8$ pixel vào $RF$: từ ảnh gốc `1 → 9 → 17 → 25 → 33 → 41`. Kết quả sau 5 lớp là **`41`**.

```python
import torch, torch.nn as nn

layers = [nn.Conv2d(1, 1, kernel_size=5, dilation=2, stride=1, padding=4, bias=False) for _ in range(5)]
for c in layers: nn.init.ones_(c.weight)
x = torch.zeros(1, 1, 101, 101); x[0, 0, 50, 50] = 1.0
print("Receptive Field đo được:", (nn.Sequential(*layers)(x)[0, 0, 50, :] > 0).sum().item())  # 41
```

🔓 **Checkpoint — Câu 16 (CV - Difficult):**
> *CNN with 5 Conv2D layers, each kernel size 5×5, dilation 2, stride 1. Compute receptive field of neurons in the last layer.*  
> **Đáp án D:** **`41`**.

---

### L3.3: Kiến Trúc Xương Sống — ResNet & U-Net

**ResNet** thêm đường tắt cộng `y = Conv(x) + x` để chống Vanishing Gradient, cho phép xếp chồng 50–152 lớp Conv2D và trở thành xương sống tiêu chuẩn cho phân loại ảnh.

**U-Net** giải quyết bài toán đầu ra cần giữ nguyên kích thước ảnh gốc (như Segmentation và Diffusion Models ở Nhánh 4): nhánh Encoder nén ảnh nhỏ dần để hiểu ngữ cảnh toàn cục, nhánh Decoder phóng to lại kích thước gốc, và các đường nối tắt (Skip Connections) chép trực tiếp chi tiết đường viền sắc nét từ Encoder sang Decoder.

---

## 🚀 LEVEL 4: Modern Computer Vision

### L4.1: Vision Transformer (ViT)

**Vị trí trong chu trình:** Thay thế CNN bằng kiến trúc Transformer (`01-nlp-and-llm`) cho thị giác máy tính và làm nền tảng trực tiếp cho **DiT** ở Nhánh 4.

**Vấn đề CNN gặp phải:** Mỗi lớp Conv2D chỉ nhìn một vùng cục bộ nhỏ; muốn góc trên-trái ảnh liên kết với góc dưới-phải phải xếp rất nhiều lớp sâu.

**Giải pháp (ViT) chạy từng bước trên ảnh màu `4 × 4` (`shape = (3, 4, 4)`):** Với kích thước mảnh cắt $P = 2$ và chiều ẩn $d_{\text{model}} = 8$:

1. Cắt ảnh `4 × 4` thành $N = \frac{4}{2} \times \frac{4}{2} = 4$ mảnh `2 × 2` không chồng lấn (trên-trái, trên-phải, dưới-trái, dưới-phải). Mỗi mảnh là khối `(3, 2, 2)` gồm 12 số.
2. Duỗi từng mảnh thành một hàng 12 số, gom 4 mảnh lại thành ma trận `(4, 12)`.
3. Chiếu qua ma trận học được `W_embed (12, 8)` (Patch Embedding) thành chuỗi **4 Token** có `shape = (4, 8)` — y hệt một câu 4 từ trong NLP.
4. Cộng Positional Embedding `(4, 8)` để đánh dấu vị trí 4 góc, rồi cho chạy qua Self-Attention (ma trận tương tác `(4, 4)`) để 4 góc ảnh nhìn trực tiếp nhau ngay từ tầng đầu tiên.

Quy luật hệ thống cực quan trọng từ công thức $N = \frac{H}{P} \times \frac{W}{P}$: khi tăng mỗi cạnh ảnh lên `2×` (như `512 × 512 → 1024 × 1024`), diện tích và số token $N$ tăng `4×`, kéo theo chi phí Self-Attention $O(N^2)$ tăng **`4² = 16×`**.

---

### L4.2: Object Detection & Segmentation

Trong sản phẩm thực tế, đặc trưng trích xuất từ CNN hoặc ViT được nối vào hai đầu ra phổ biến: **Object Detection** (YOLO, DETR) vẽ khung chữ nhật `(x, y, w, h)` quanh vật thể, dùng **IoU** (tỷ lệ phần giao chia phần hợp giữa hai khung) để chấm độ khớp và **NMS** để lọc bỏ các khung vẽ trùng lên cùng một vật thể. Còn **Segmentation** (U-Net, SAM) phân loại từng pixel một để xuất ra mặt nạ Mask $M$ dùng cho tách nền hay chỉnh sửa ảnh.

---

## 🧪 Mini-Lab Tổng Kết Nhánh 3

1. Viết 10 dòng NumPy ghép ảnh bằng `A * (1 - M) + B * M` và cắt ảnh `512 × 512` thành `7 × 7` patches chồng lấn 50%.
2. Dùng `cv2.getPerspectiveTransform` với 4 điểm góc để làm app CamScanner kéo phẳng tờ giấy chụp nghiêng.
3. Chạy đoạn code PyTorch ở mục `L3.2` để tự mắt kiểm chứng Receptive Field bằng `41`.

👉 **Bước tiếp theo:** Sang [Nhánh 4: Generative AI & Diffusion Models](../04-generative-ai-diffusion/README.md).
