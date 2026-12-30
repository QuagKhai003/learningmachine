# 🎨 Nhánh 4: Generative AI & Diffusion Models

**Vị trí trên cây:** Nhánh 4 (`Level 2 → Level 4`).  
**Điều kiện tiên quyết:** `Level 2` cần [00-foundations](../00-foundations/README.md) (`L0.4` Mean/Covariance, `L1.1` Held-out set). `Level 3` cần thêm `U-Net` ở [03-computer-vision](../03-computer-vision/README.md). `Level 4` cần thêm `Self-Attention` ở [01-nlp-and-llm](../01-nlp-and-llm/README.md) và `ViT` ở Nhánh 3.

---

## 🧭 Toàn Cảnh Chu Trình Một Hệ Thống Sinh Ảnh AI (5 Giai Đoạn)

```text
[1. Nén ảnh]         ──▶  [2. Học tạo sinh]         ──▶  [3. Đánh giá]
(VAE → Latent Space)      (GAN vs Diffusion DDPM)        (FID, Precision/Recall, Held-out)
                                                                 │
[5. Tối ưu tốc độ chạy thật]  ◀────────────  [4. Mở rộng kiến trúc]  ◀──────┘
(Step Distillation, Latency Profiling)       (Latent Diffusion, CFG, DiT)
```

---

## 🌲 Cấu Trúc Cây Của Nhánh 4

```text
04-generative-ai-diffusion
├── LEVEL 2: Nền Tảng Mô Hình Tạo Sinh, VAE & GAN (Giai đoạn 1, 2 & 3)
│   ├── L2.1: VAE — Nén ảnh vào Không gian ẩn (Latent Space)
│   ├── L2.2: GAN (Họa sĩ vs Cảnh sát) & Bệnh Mode Collapse
│   └── L2.3: Đánh giá bằng FID — Tại sao FID dễ đánh lừa?              [🔓 Câu 11]
│
├── LEVEL 3: Diffusion Models (Giai đoạn 2 & 4)
│   ├── L3.1: DDPM — Thêm nhiễu 1 bước & Học khử nhiễu
│   └── L3.2: Latent Diffusion (Stable Diffusion) & CFG
│
└── LEVEL 4: Kiến Trúc DiT, Step Distillation & Hệ Thống (Giai đoạn 4 & 5)
    ├── L4.1: Diffusion Transformer (DiT) & Tính tay Scaling x16        [🔓 Câu 13]
    ├── L4.2: Giảm số bước — Progressive & Consistency vs SDS/KD        [🔓 Câu 12]
    └── L4.3: Profiling Latency Hệ thống (25 → 5 → 1 bước = 10 ảnh/s)  [🔓 Câu 17]
```

---

## 🌿 LEVEL 2: Nền Tảng Mô Hình Tạo Sinh, VAE & GAN

### L2.1: VAE (Variational Autoencoder) & Không Gian Ẩn (Latent Space)

**Vị trí trong chu trình:** Giai đoạn 1 (Bộ nén ảnh đầu vào và giải nén ảnh đầu ra cho hầu hết mô hình tạo sinh ảnh/video hiện đại như Stable Diffusion, FLUX, Sora).

**Vấn đề thực tế (Before):** Một bức ảnh `512 × 512 × 3` chứa `786,432` con số pixel. Nếu chạy mô hình tạo sinh lặp đi lặp lại 50 bước trực tiếp trên 786,432 con số đó thì chi phí tính toán và VRAM quá khổng lồ. Còn nếu dùng Autoencoder nén thông thường, không gian nén bị rời rạc nên chọn bừa một điểm mã ẩn giải nén ra sẽ thành ảnh rác.

**Giải pháp (VAE):** VAE giống một bộ nén `.zip` thông minh nhưng mượt mà. **Encoder** nén ảnh `512 × 512 × 3` xuống một mảng ẩn gọn nhẹ `64 × 64 × 4` (**nhỏ hơn 48 lần**), gọi là **Latent**. **Decoder** phục hồi mảng `64 × 64 × 4` quay lại ảnh `512 × 512 × 3` sắc nét. Nhờ cộng thêm khoản phạt KL vào hàm lỗi tái tạo, VAE ép không gian ẩn tuân theo phân phối chuẩn mượt mà $\mathcal{N}(0, I)$, giúp nhích nhẹ các con số trong mã ẩn sẽ biến đổi khuôn mặt mượt mà từ cười sang nghiêm túc.

---

### L2.2: GAN (Generative Adversarial Networks) & Bệnh Mode Collapse

**Vị trí trong chu trình:** Giai đoạn 2 (Kiến trúc tạo sinh thế hệ trước, sinh ảnh chỉ trong 1 bước duy nhất).

GAN đặt hai mạng Neural đấu nhau: **Generator ($G$)** đóng vai kẻ vẽ tiền giả (nhận nhiễu ngẫu nhiên `z`, cố vẽ ảnh giống thật), còn **Discriminator ($D$)** đóng vai cảnh sát giám định (đoán xem ảnh là thật hay giả).

**Kịch bản lỗi kinh điển (Mode Collapse):** Giả sử tập dữ liệu thật có đủ 10 chữ số từ `0` đến `9` (10 modes). Vì Generator chưa bao giờ nhìn trực tiếp tập dữ liệu thật mà chỉ học qua điểm của Discriminator, nó dễ phát hiện ra đường tắt: *"Cứ vẽ mỗi số `8` thật sắc nét là qua mặt được cảnh sát rồi!"*. Kết quả là dù bạn đưa vào nhiễu `z` nào, Generator cũng chỉ vẽ đi vẽ lại đúng 1–2 kiểu ảnh đó, làm **mất sạch độ đa dạng (Coverage)**.

---

### L2.3: Đánh Giá Mô Hình Tạo Sinh — FID & 3 Cạm Bẫy Chẩn Đoán

**Vị trí trong chu trình:** Giai đoạn 3 (Chấm điểm chất lượng và kiểm tra lỗi sau khi huấn luyện mô hình tạo sinh).

Làm sao máy tính chấm điểm xem 10,000 ảnh AI vẽ có giống 10,000 ảnh thật không? **FID (Fréchet Inception Distance)** đưa cả hai tập ảnh qua mạng InceptionV3 để đổi mỗi ảnh thành 1 vector 2048 chiều, rồi tóm tắt mỗi đám mây bằng đúng 2 đại lượng đã học ở `L0.4` là **Mean ($\mu$, mô-men bậc 1)** và **Covariance Matrix ($\Sigma$, mô-men bậc 2)**, sau đó đo khoảng cách giữa chúng (FID càng thấp càng tốt):

$$\text{FID} = \|\mu_r - \mu_g\|_2^2 + \text{Tr}\Big(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\Big)$$

> Chú thích ký hiệu
> - **$\mu_r, \mu_g$**: vector trung bình đặc trưng của tập ảnh thật (real) và tập ảnh sinh (generated).
> - **$\Sigma_r, \Sigma_g$**: ma trận hiệp phương sai của tập ảnh thật và tập ảnh sinh.
> - **$\text{Tr}(\cdot)$**: tổng các phần tử trên đường chéo chính của ma trận (Trace).

**Ba cạm bẫy thực tế khi dùng FID chẩn đoán Mode Collapse:**

Thứ nhất, một mô hình vẫn có thể đạt **FID khá thấp dù đang bị Mode Collapse**, vì FID chỉ nhìn mô-men bậc 1 và bậc 2 (cái vỏ elip xấp xỉ) chứ không kiểm tra trọn vẹn độ phủ từng cụm (coverage). Do đó Mode Collapse không chắc chắn làm FID tăng vọt, và hai mô hình có cùng FID vẫn có thể khác hẳn nhau về độ đa dạng.

Thứ hai, **báo cáo mỗi FID là không đủ**; kỹ sư luôn dùng kèm các chỉ số bổ trợ như **Precision & Recall for Generative Models** (Precision đo ảnh có đẹp/thật không, Recall đo có phủ đủ mọi kiểu dữ liệu thật không) và kiểm tra bằng mắt thường.

Thứ ba, nếu Generator **học vẹt (memorize)** copy thuộc lòng một phần tập ảnh train, nó sẽ đạt FID trên tập train cực thấp giả tạo. Do đó bắt buộc phải đo FID trên **tập ảnh thật Held-out (chưa từng thấy)** để đánh giá đúng khả năng tổng quát hóa.

🔓 **Checkpoint — Câu 11 (ML - Difficult, chọn nhiều đáp án):**
> *Which statements about FID vs. mode collapse are correct (select all that apply)?*  
> **Đáp án đúng: A, C, D.**

---

## 🌳 LEVEL 3: Diffusion Models

### L3.1: DDPM — Thêm Nhiễu 1 Bước & Học Khử Nhiễu

**Vị trí trong chu trình:** Giai đoạn 2 (Thay thế GAN để giải quyết dứt điểm Mode Collapse và học ổn định như Supervised Learning).

**Giải pháp (DDPM):** Thay vì ép mạng vẽ ngay một bức ảnh hoàn chỉnh từ hư vô, Diffusion chia quá trình thành hai chiều. Ở **chiều xuôi (Forward)**, ta lấy ảnh sạch $x_0$ trộn thêm nhiễu Gaussian $\epsilon$ theo bước thời gian $t \in [0, 1000]$ bằng một công thức đóng nhảy cóc 1 bước:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$$

> Chú thích ký hiệu
> - **$x_0$**: ảnh gốc sạch 100%.
> - **$x_t$**: ảnh bị làm nhiễu ở bước thời gian $t$.
> - **$\bar{\alpha}_t$**: thanh trượt lịch trình nhiễu (Noise Schedule) giảm từ 1 (ảnh sạch) về 0 (nhiễu trắng hoàn toàn).
> - **$\epsilon$** (*epsilon*): nhiễu trắng Gaussian chuẩn $\mathcal{N}(0, I)$.

Lúc **huấn luyện**, ta chọn ngẫu nhiên bước $t$, tạo ảnh nhiễu $x_t$ rồi bắt mạng U-Net/DiT **đoán lại chính phần nhiễu $\epsilon$ đã thêm vào** bằng MSE Loss thông thường. Vì bắt buộc phải tái tạo mọi bức ảnh trong tập dữ liệu, Diffusion phủ dữ liệu cực tốt và không bị Mode Collapse như GAN. Lúc **sinh ảnh (Reverse)**, ta xuất phát từ nhiễu trắng $x_T$ và chạy mạng lặp ngược nhiều bước (ví dụ 25–50 bước) để bóc dần từng lớp nhiễu cho đến khi lộ ra ảnh sắc nét.

```python
t = torch.randint(0, 1000, (B,))
eps = torch.randn_like(x0)                              # Nhiễu thật
x_t = sqrt_alpha_bar[t] * x0 + sqrt_one_minus[t] * eps  # Trộn ảnh + nhiễu
eps_pred = model(x_t, t)                                # Mạng đoán lại nhiễu
loss = F.mse_loss(eps_pred, eps)                        # MSE Loss đơn giản
```

---

### L3.2: Latent Diffusion (Stable Diffusion) & CFG

**Vị trí trong chu trình:** Giai đoạn 4 (Ghép VAE ở `L2.1` với DDPM ở `L3.1` thành kiến trúc chuẩn của Stable Diffusion, SDXL, FLUX).

Khi bạn gõ prompt văn bản để sinh ảnh, dữ liệu chạy qua đúng 3 tầng tách biệt:

```text
[Prompt text] ──▶ (1) Text Encoder (chạy 1 lần) ──────────────┐
                                                              ▼
Nhiễu z_T (64×64×4) ──▶ (2) Denoiser U-Net/DiT (lặp k bước) ──▶ z_0 ──▶ (3) VAE Decoder (chạy 1 lần) ──▶ Ảnh 512×512
```

Nhờ chạy vòng lặp $k$ bước khử nhiễu trên mảng nén `64 × 64 × 4` thay vì pixel `512 × 512 × 3`, hệ thống giảm hàng chục lần chi phí tính toán. Đồng thời, để ảnh bám sát mô tả văn bản, mỗi bước khử nhiễu dùng **Classifier-Free Guidance (CFG)**: đoán nhiễu 2 lần (có prompt và không có prompt), rồi khuếch đại phần chênh lệch lên $w$ lần (thường `w = 7.5`):

$$\hat{\epsilon} = \epsilon_{\text{uncond}} + w \cdot (\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})$$

> Chú thích ký hiệu
> - **$\hat{\epsilon}$**: dự đoán nhiễu cuối cùng sau khi khuếch đại theo prompt.
> - **$\epsilon_{\text{cond}}$**: nhiễu dự đoán khi có prompt văn bản.
> - **$\epsilon_{\text{uncond}}$**: nhiễu dự đoán khi đưa vào prompt rỗng.
> - **$w$**: hệ số khuếch đại (`guidance_scale`, thường 7.5).

---

## 🚀 LEVEL 4: Kiến Trúc DiT, Step Distillation & Hệ Thống Inference

### L4.1: Diffusion Transformer (DiT) & Tính Tay Scaling $16\times$

**Vị trí trong chu trình:** Giai đoạn 4 (Thay khối U-Net trong Denoiser bằng Transformer — xương sống của Sora, Stable Diffusion 3 và FLUX).

**Vấn đề thực tế khi tăng độ phân giải:** Một nhóm kỹ sư muốn nâng ảnh đầu ra của mô hình DiT từ `512 × 512` lên `1024 × 1024` (giữ nguyên VAE nén `8×` và kích thước patch `2 × 2`). Chi phí tính toán trong các lớp Self-Attention sẽ tăng gấp mấy lần?

**Tính chậm từng bước (Before → After):** Ở độ phân giải `512 × 512`, ảnh latent là `64 × 64`, cắt patch `2 × 2` được $N_1 = 32 \times 32 = 1,024$ token. Khi tăng mỗi cạnh ảnh lên `2×` thành `1024 × 1024`, ảnh latent tăng lên `128 × 128`, nên số token tăng lên $N_2 = 64 \times 64 = 4,096$ token — tức số token tăng **`4×`** theo diện tích!

Vì Self-Attention tạo ma trận tương tác $Q K^T$ kích thước $N \times N$ có độ phức tạp $O(N^2)$ (`L1.6`), chi phí tính toán trong các lớp Self-Attention tăng:

$$\left(\frac{\textcolor{#2563eb}{4,096}}{\textcolor{#059669}{1,024}}\right)^2 = 4^2 = 16\text{ lần}$$

Đó là lý do sinh ảnh 1024px hay video độ phân giải cao bằng DiT tốn GPU khủng khiếp và cần các kỹ thuật tối ưu Attention.

🔓 **Checkpoint — Câu 13 (CV - Standard):**
> *Diffusion Transformer (DiT): scaling output resolution from 512×512 to 1024×1024, how much does computation cost in self-attention layers increase?*  
> **Đáp án E:** **`x16 times`**.

---

### L4.2: Giảm Số Bước Khử Nhiễu — Diffusion Step Distillation

**Vị trí trong chu trình:** Giai đoạn 5 (Rút ngắn vòng lặp $k$ từ 25–50 bước xuống còn 1–4 bước để sinh ảnh tức thời).

**Vấn đề thực tế:** Chạy Denoiser 50 lần để vẽ 1 tấm ảnh quá chậm cho ứng dụng real-time. Giới nghiên cứu phát triển hai kỹ thuật **Step Distillation** chuyên cắt giảm số bước thời gian:

- **Progressive Distillation:** huấn luyện lặp nhiều vòng; ở mỗi vòng, mô hình Student học nhảy 1 bước lớn khớp đúng kết quả 2 bước nhỏ của Teacher (`64 → 32 → 16 → 8 → 4 → 2 → 1` bước).
- **Consistency Distillation:** coi quá trình khử nhiễu là một quỹ đạo đường cong đi từ nhiễu về ảnh sạch $x_0$, rồi ép mô hình ánh xạ mọi điểm dọc trên quỹ đạo đó nhảy thẳng về cùng một ảnh gốc $x_0$ chỉ trong 1 bước duy nhất (nền tảng của Latent Consistency Models — LCM).

Cần phân biệt để tránh nhầm với hai kỹ thuật khác tên gần giống: **Score Distillation (SDS)** dùng Diffusion 2D để tối ưu vật thể **3D** (Text-to-3D), không phải để giảm số bước sampling; còn **Knowledge Distillation** là khái niệm tổng quát nén mạng nhiều tham số sang mạng ít tham số trong toàn bộ Deep Learning, không đặc thù cho việc cắt giảm bước thời gian của Diffusion.

🔓 **Checkpoint — Câu 12 (CV - Standard, chọn nhiều đáp án):**
> *Which of the following techniques can be used to reduce the number of steps in diffusion models?*  
> **Đáp án đúng: A (Progressive Distillation) và B (Consistency Distillation).**

---

### L4.3: Profiling Latency Hệ Thống Diffusion (Fixed Overhead vs Step Cost)

**Vị trí trong chu trình:** Giai đoạn 5 (Dự đoán tốc độ thực tế trên Production khi cắt giảm số bước bằng Step Distillation).

**Kịch bản sai lầm thường gặp (Before):** Một mô hình Diffusion chạy 25 bước sinh được `1 ảnh/giây`. Sau khi nén xuống 5 bước, nó sinh được `4 ảnh/giây`. Nhiều người tính nhẩm sai rằng giảm tiếp từ 5 bước xuống 1 bước thì tốc độ phải tăng 5 lần thành `20 ảnh/giây`!

**Tại sao sai và cách tính đúng (After):** Nhìn lại sơ đồ 3 tầng ở `L3.2`: khi giảm số bước $k$, chỉ có khối Denoiser (tầng 2) chạy ít đi, còn **Text Encoder (tầng 1) và VAE Decoder (tầng 3)** vẫn chạy cố định đúng 1 lần! Áp dụng công thức hệ thống từ `L1.6`:

$$T(k) = T_{\text{fixed}} + k \cdot T_{\text{step}}$$

> Chú thích ký hiệu
> - **$T(k)$**: tổng thời gian sinh 1 ảnh khi chạy $k$ bước (giây/ảnh).
> - **$T_{\text{fixed}}$**: chi phí cố định không đổi (Text Encoder + VAE Decoder + overhead).
> - **$k$**: số bước khử nhiễu.
> - **$T_{\text{step}}$**: thời gian chạy 1 bước Denoiser (giây/bước).

Đổi tốc độ (ảnh/giây) sang độ trễ (giây/ảnh): tại $\textcolor{#2563eb}{k = 25}$, `1 ảnh/s` $\implies T(25) = \textcolor{#059669}{1.00\text{ s}}$; tại $\textcolor{#c26d0a}{k = 5}$, `4 ảnh/s` $\implies T(5) = \textcolor{#be123c}{0.25\text{ s}}$. Trừ hai phương trình cho nhau để triệt tiêu $T_{\text{fixed}}$:

$$(\textcolor{#2563eb}{25} - \textcolor{#c26d0a}{5}) \cdot T_{\text{step}} = \textcolor{#059669}{1.00} - \textcolor{#be123c}{0.25} \implies 20 \cdot T_{\text{step}} = 0.75 \implies T_{\text{step}} = 0.0375\text{ s/step}$$

Thay ngược vào mốc 5 bước: $T_{\text{fixed}} = 0.25 - 5 \times 0.0375 = 0.0625\text{ s}$. Khi giảm xuống còn $k = 1$ bước, tổng thời gian sinh 1 ảnh là $T(1) = 0.0625 + 0.0375 = 0.10\text{ s/image}$, suy ra tốc độ thực tế là $\frac{1}{0.10} = \mathbf{10\text{ images/s}}$ (chứ không phải 20, vì lúc này phần cố định VAE/Text Encoder đã chiếm tới 62.5% tổng thời gian!).

🔓 **Checkpoint — Câu 17 (CV - Difficult):**
> *A 25-step diffusion model generates 1 img/s. At 5 steps, 4 img/s. At 1 step, how many img/s?*  
> **Đáp án C:** **`10`**.

---

## 🧪 Mini-Lab Tổng Kết Nhánh 4

1. Dùng `torchmetrics` tính FID giữa ảnh thật MNIST và tập ảnh giả lập bị Mode Collapse (chỉ lặp lại 2 chữ số) để tự thấy giới hạn của FID.
2. Chạy đoạn DDPM training loop 5 dòng ở mục `L3.1` trên MNIST (`28 × 28`).
3. Dùng `time.perf_counter()` đo riêng thời gian của Text Encoder, vòng lặp Denoiser và VAE Decoder khi chạy một pipeline `diffusers` ở 25, 5 và 1 bước để kiểm chứng phương trình $T(k) = T_{\text{fixed}} + k \cdot T_{\text{step}}$.
