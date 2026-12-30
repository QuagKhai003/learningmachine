# 🎨 Nhánh 4: Generative AI & Diffusion Models

> **Vị trí trên cây:** Nhánh 4 (`Level 2 → Level 4`).  
> **Điều kiện tiên quyết:**
> - `Level 2`: [00-foundations](../00-foundations/README.md) (`L0.4` Mean/Covariance, `L1.1` Held-out set).
> - `Level 3`: Thêm `U-Net` từ [03-computer-vision](../03-computer-vision/README.md) (`L3.3`).
> - `Level 4`: Thêm `Self-Attention` từ [01-nlp-and-llm](../01-nlp-and-llm/README.md) (`L3.1`) và `ViT Patching` từ `03-computer-vision` (`L4.1`).  
> **Cam kết sư phạm:** Giải mã rõ từng thuật ngữ ("Latent Space", "Mode Collapse", "mô-men bậc 1 & 2", "Noise Schedule", "CFG", "Step Distillation", "Fixed Overhead") bằng ví dụ con số cụ thể.

---

## 🌲 Cấu Trúc Cây Của Nhánh 4

```text
04-generative-ai-diffusion
├── LEVEL 2: Nền Tảng Mô Hình Tạo Sinh, VAE & GAN
│   ├── L2.1: VAE — Không gian ẩn (Latent Space) là gì?
│   ├── L2.2: GAN (Họa sĩ vs Cảnh sát) & Bệnh Mode Collapse
│   └── L2.3: Đánh giá bằng FID — Tại sao FID dễ đánh lừa?              [🔓 Câu 11]
│
├── LEVEL 3: Diffusion Models (DDPM & Latent Diffusion)
│   ├── L3.1: DDPM — Thêm nhiễu 1 bước & Học khử nhiễu (6 dòng code)
│   └── L3.2: Latent Diffusion (Stable Diffusion) & CFG
│
└── LEVEL 4: Kiến Trúc DiT, Step Distillation & Hệ Thống Inference
    ├── L4.1: Diffusion Transformer (DiT) & Tính tay Scaling x16        [🔓 Câu 13]
    ├── L4.2: Giảm số bước — Progressive & Consistency vs SDS/KD        [🔓 Câu 12]
    └── L4.3: Profiling Latency Hệ thống (25 → 5 → 1 bước = 10 ảnh/s)  [🔓 Câu 17]
```

---

## 🌿 LEVEL 2: Nền Tảng Mô Hình Tạo Sinh, VAE & GAN (Tuần 1)

### L2.1: VAE (Variational Autoencoder) & Không Gian Ẩn (Latent Space)
- **Điều kiện tiên quyết:** `L0.4` (Phân phối chuẩn Gaussian), `L1.3`.
- **Ẩn dụ Web Dev:** **VAE** giống như một **bộ nén file `.zip` thông minh cho ảnh**:
  - **Encoder (Nén):** Nhận bức ảnh lớn `512 × 512 × 3` (`786,432` con số) → nén xuống còn một mảng nhỏ gọn `64 × 64 × 4` (`16,384` con số — **nhỏ hơn 48 lần!**). Mảng nén nhỏ gọn này gọi là **Latent (mã ẩn)**, sống trong **Latent Space (Không gian ẩn)**.
  - **Decoder (Giải nén):** Nhận mảng nén `64 × 64 × 4` → phục hồi lại bức ảnh sắc nét `512 × 512 × 3`.
- **Khác gì file `.zip` thường?** File `.zip` chỉ cần đổi 1 bit là hỏng file; còn VAE ép không gian ẩn tuân theo phân phối chuẩn mượt mà $\mathcal{N}(0, I)$ (nhờ cộng thêm phạt KL vào loss tái tạo $\|x - \hat{x}\|^2$) → bạn nhích nhẹ vài số trong mảng latent, khuôn mặt trong ảnh sẽ chuyển mượt mà từ cười sang nghiêm túc!
- **Vai trò ngày nay:** VAE chính là bộ nén/giải nén nằm ở đầu vào và đầu ra của Stable Diffusion, FLUX và Sora!

---

### L2.2: GAN (Generative Adversarial Networks) & Mode Collapse
- **Điều kiện tiên quyết:** `L1.3`, `L2.1`.
- **Trò chơi mèo vờn chuột giữa 2 mạng Neural:**
  - **Generator ($G$ — Kẻ vẽ tiền giả):** Nhận một mảng số ngẫu nhiên `z`, cố vẽ ra ảnh giống thật nhất.
  - **Discriminator ($D$ — Cảnh sát giám định):** Nhận 1 bức ảnh, đoán xem là ảnh thật (`1`) hay ảnh giả do $G$ vẽ (`0`).
- **Căn bệnh kinh điển — Mode Collapse (Sụp đổ đa dạng):**
  - Tập dữ liệu thật có `10` chữ số từ `0` đến `9` (gọi là `10 modes` — 10 kiểu dữ liệu).
  - Generator phát hiện ra: *"Ôi, cứ vẽ số `8` thật đẹp là qua mặt được Cảnh sát $D$ rồi!"* → Nó lười biếng, dù bạn đưa vào bất kỳ nhiễu `z` nào nó cũng **chỉ vẽ đi vẽ lại mỗi số `8`**, bỏ quên sạch các số `0, 1, 2... 9`!
  - Hậu quả: Ảnh vẽ ra rất sắc nét, nhưng **mất hoàn toàn độ đa dạng (Coverage)**!

---

### L2.3: Đánh Giá Mô Hình Tạo Sinh — FID & 3 Cạm Bẫy Chết Người
- **Điều kiện tiên quyết:** `L0.4` (Mean $\mu$ & Covariance $\Sigma$), `L1.1` (Memorization vs Held-out set), `L2.2`.
- **Giải mã ký hiệu:** **FID (Fréchet Inception Distance)** đo xem tập ảnh AI sinh ra có "giống" tập ảnh thật không (**FID càng thấp càng tốt**).
  - Bước 1: Đưa tập ảnh thật và tập ảnh sinh qua mạng InceptionV3 để đổi mỗi ảnh thành 1 vector đặc trưng (`2048` số).
  - Bước 2: Tóm tắt đám mây ảnh thật bằng **chỉ 2 đại lượng**: Trung bình $\mu_r$ (**mô-men bậc 1**) và Ma trận hiệp phương sai $\Sigma_r$ (**mô-men bậc 2**). Làm tương tự cho ảnh sinh ($\mu_g, \Sigma_g$).
  - Bước 3: Đo khoảng cách giữa 2 hình elip Gaussian đó:
    $$\text{FID} = \|\mu_r - \mu_g\|_2^2 + \text{Tr}\Big(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\Big)$$

#### 3 Sự thật sống còn về FID vs Mode Collapse (Nắm chắc để không bị bẫy!)
1. **FID thấp VẪN có thể bị Mode Collapse (A đúng, B & E sai):**
   - Nhớ lại `L0.4`: Mean & Covariance (mô-men bậc 1 & 2) chỉ vẽ được **1 cái vỏ elip xấp xỉ** quanh đám mây điểm — nó không nhìn rõ bên trong có bị rỗng hay thiếu mode (thiếu coverage) hay không! Vì vậy mô hình bị Mode Collapse vẫn có thể đạt FID khá thấp (không chắc chắn tăng vọt), và 2 mô hình có FID bằng hệt nhau vẫn có thể có độ đa dạng hoàn toàn khác nhau.
2. **Chỉ báo cáo mỗi FID là KHÔNG ĐỦ (C đúng):**
   - Phải kết hợp thêm các chỉ số bổ trợ như **Precision & Recall for Generative Models** (Precision = ảnh có đẹp không; Recall = có đa dạng/phủ đủ các kiểu dữ liệu thật không) và kiểm tra bằng mắt thường (qualitative checks).
3. **Bẫy Học Vẹt — Train FID vs Held-out FID (D đúng):**
   - Nhớ lại `L1.1`: Nếu Generator gian lận bằng cách **copy thuộc lòng (memorize)** một phần tập ảnh train, nó sẽ đạt **FID trên tập train cực kỳ thấp**!
   - Do đó luôn phải đo FID trên **tập ảnh thật Held-out (tập Test chưa từng thấy)** để kiểm tra khả năng tổng quát hóa và phát hiện học vẹt/mode collapse.

- **🔓 Checkpoint — Câu 11 (ML - Difficult, chọn nhiều đáp án):**
  > *Which statements about FID vs. mode collapse are correct (select all that apply)?*  
  > **Đáp án đúng: A, C, D.**

---

## 🌳 LEVEL 3: Diffusion Models — DDPM & Latent Diffusion (Tuần 2)

### L3.1: DDPM — Thêm Nhiễu & Học Khử Nhiễu (Chỉ 6 Dòng Code!)
- **Điều kiện tiên quyết:** `L0.4`, `L1.3`, `03-computer-vision` (`L3.3` U-Net).
- **Ý tưởng thiên tài (giải quyết sạch Mode Collapse của GAN):**
  - **Chiều xuôi (Forward — phá ảnh bằng nhiễu):** Lấy ảnh sạch $x_0$, trộn thêm nhiễu trắng Gaussian $\epsilon$ theo tỷ lệ bước thời gian $t \in [0, 1000]$:
    $$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$$
    *(Hiểu cực đơn giản: $\bar{\alpha}_t$ là thanh trượt từ `1.0` về `0.0`. Lúc $t=0$ là 100% ảnh sạch; lúc $t=500$ là 50% ảnh + 50% nhiễu; lúc $t=1000$ là 100% nhiễu trắng TV mất sóng!).*
  - **Huấn luyện (Training — siêu đơn giản, dùng MSE Loss bình thường!):**
    Đưa ảnh nhiễu $x_t$ vào mạng U-Net/DiT, bắt mạng **đoán lại chính phần nhiễu $\epsilon$ đã thêm vào**:
    ```python
    t = torch.randint(0, 1000, (B,))
    eps = torch.randn_like(x0)                              # Nhiễu thật
    x_t = sqrt_alpha_bar[t] * x0 + sqrt_one_minus[t] * eps  # Trộn ảnh + nhiễu
    eps_pred = model(x_t, t)                                # Mạng đoán lại nhiễu
    loss = F.mse_loss(eps_pred, eps)                        # So sánh nhiễu đoán vs nhiễu thật!
    ```
  - **Sinh ảnh (Reverse / Inference):** Bắt đầu từ 1 tấm nhiễu trắng ngẫu nhiên, chạy mạng lặp lại $k$ bước (ví dụ `25` bước), mỗi bước đoán nhiễu rồi **bóc bớt nhiễu ra** cho đến khi lộ ra bức ảnh sắc nét!

---

### L3.2: Latent Diffusion (Stable Diffusion) & CFG
- **Điều kiện tiên quyết:** `L2.1` (VAE), `L3.1`.
- **Tại sao không chạy Diffusion trực tiếp trên ảnh pixel gốc?** Ở DDPM thuần (`L3.1`), việc chạy U-Net hoặc Attention lặp đi lặp lại 25–50 bước trực tiếp trên ảnh `512 × 512 × 3` (`786,432` số) tốn quá nhiều VRAM và thời gian. **Latent Diffusion** tận dụng bộ nén VAE ở `L2.1` (nén nhỏ 48 lần xuống `64 × 64 × 4`) rồi chỉ chạy vòng lặp khử nhiễu trên mảng nén nhỏ gọn đó, nhờ vậy Stable Diffusion mới chạy mượt được trên GPU cá nhân.
- **Sơ đồ 3 bước thực tế khi bạn gõ prompt vào Stable Diffusion / FLUX:**
  ```text
  [Prompt text] ──▶ (1) Text Encoder (chạy 1 lần) ──────────────┐
                                                                ▼
  Nhiễu z_T (64×64×4) ──▶ (2) Denoiser U-Net/DiT (lặp k bước) ──▶ z_0 ──▶ (3) VAE Decoder (chạy 1 lần) ──▶ Ảnh 512×512
  ```
  - **Ghi nhớ cấu trúc 3 tầng này!** Bước (1) và (3) là **chi phí cố định** (chạy đúng 1 lần); chỉ có bước (2) mới lặp lại **$k$ lần**!
- **Classifier-Free Guidance (CFG):** Ở mỗi bước khử nhiễu, mạng đoán 2 lần (1 lần *có prompt*, 1 lần *không prompt*), rồi nhân phần chênh lệch lên hệ số dẫn hướng $w$ (thường $w = 7.5$):
  $$\hat{\epsilon} = \epsilon_{\text{uncond}} + w \cdot (\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})$$

  > Chú thích ký hiệu
  > - **$\epsilon_{\text{uncond}}$**: nhiễu dự đoán khi không đưa prompt vào (mô hình vẽ tự do).
  > - **$\epsilon_{\text{cond}}$**: nhiễu dự đoán khi có prompt (mô hình bám theo mô tả chữ).
  > - **$w$**: hệ số dẫn hướng (guidance scale); nếu đặt $w = 1$ ảnh thường mờ nhạt hoặc bỏ sót chi tiết trong prompt, đặt $w \approx 7.5$ ảnh bám sát prompt sắc nét, còn đẩy quá cao (như $w = 20$) màu sắc sẽ bị cháy gắt.

---

## 🚀 LEVEL 4: Kiến Trúc DiT, Step Distillation & Hệ Thống Inference (Tuần 3 – 4)

### L4.1: Diffusion Transformer (DiT) & Tính Tay Scaling $16\times$
- **Điều kiện tiên quyết:** `L1.6` ($O(N^2)$), `01-nlp-and-llm` (`L3.1`), `03-computer-vision` (`L4.1` ViT).
- **DiT (Sora, SD3, FLUX)** thay khối U-Net bằng **Transformer**: cắt ảnh latent thành các ô vuông (patch) → biến thành chuỗi gồm $N$ token → chạy **Self-Attention** cho mọi patch nhìn thấy mọi patch khác!
- **Tính chậm từng bước khi nâng độ phân giải từ `512 × 512` lên `1024 × 1024`:**
  1. Chiều rộng tăng **`2×`**, chiều cao tăng **`2×`**.
  2. Diện tích ảnh (và số lượng patch/token $N$) tăng **$2 \times 2 = \mathbf{4\text{ lần}}$**!
     *(Ví dụ cụ thể với VAE nén `8×` và patch `2×2`: `512×512` có `32×32 = 1,024` token; `1024×1024` có `64×64 = 4,096` token — đúng gấp 4 lần!).*
  3. Nhớ lại `L1.6` & `01-nlp-and-llm (L3.1)`: Self-Attention tạo ma trận $Q K^T$ kích thước $N \times N$ có độ phức tạp **$O(N^2)$**.
  4. Khi $N$ tăng **`4×`**, chi phí tính toán của các lớp Self-Attention tăng:
     $$4^2 = \mathbf{16\text{ lần}}!$$

- **🔓 Checkpoint — Câu 13 (CV - Standard):**
  > *Diffusion Transformer (DiT): scaling output resolution from 512×512 to 1024×1024, how much does computation cost in self-attention layers increase?*  
  > **Đáp án E:** **`x16 times`**.

---

### L4.2: Giảm Số Bước Diffusion — Step Distillation
- **Điều kiện tiên quyết:** `L3.1`.
- **Mục tiêu & ứng dụng thực tế:** Trong pha triển khai (Inference), chạy 25–50 bước khử nhiễu khiến mỗi tấm ảnh mất vài giây và đội chi phí GPU server. Các kỹ thuật **Step Distillation** (ứng dụng trong SDXL Turbo, LCM, FLUX Schnell) cắt giảm số bước lặp $k$ xuống còn **`1–4` bước** để đạt tốc độ sinh ảnh gần như tức thời.
- **Phân biệt rõ 4 cái tên có chữ "Distillation" để không bao giờ nhầm:**
  1. **Progressive Distillation** ✅ **(Dùng để giảm bước Diffusion):** Dạy Student nhảy **1 bước lớn** khớp đúng kết quả **2 bước nhỏ** của Teacher, rồi lặp lại nhiều vòng: `64 → 32 → 16 → 8 → 4 → 2 → 1` bước!
  2. **Consistency Distillation** ✅ **(Dùng để giảm bước Diffusion):** Ép mọi điểm nằm trên cùng một đường cong khử nhiễu (ODE trajectory) đều ánh xạ trực tiếp về **cùng 1 ảnh gốc $x_0$ chỉ trong 1 bước**!
  3. **Score Distillation (SDS)** ❌ *(KHÔNG phải giảm bước!)*: Dùng Diffusion 2D để tối ưu hóa vật thể **3D** (Text-to-3D).
  4. **Knowledge Distillation** ❌ *(KHÔNG đặc thù giảm bước!)*: Khái niệm chung nén mạng nhiều tham số sang mạng ít tham số trong toàn bộ Deep Learning.

- **🔓 Checkpoint — Câu 12 (CV - Standard, chọn nhiều đáp án):**
  > *Which of the following techniques can be used to reduce the number of steps in diffusion models?*  
  > **Đáp án đúng: A (Progressive Distillation) và B (Consistency Distillation).**

---

### L4.3: Profiling Latency Hệ Thống Diffusion (Fixed Overhead vs Step Cost)
- **Điều kiện tiên quyết:** `L1.6` ($T(k) = T_{\text{fixed}} + k \cdot T_{\text{step}}$), `L3.2` (Sơ đồ 3 tầng Latent Diffusion).
- **Ý tưởng Web Backend cực dễ hiểu:** Nhìn lại sơ đồ 3 tầng ở `L3.2`. Tổng thời gian sinh 1 ảnh (giây/ảnh) luôn bằng:
  $$T(k) = \underbrace{T_{\text{fixed}}}_{\text{Text Encoder + VAE Decoder}} + k \cdot \underbrace{T_{\text{step}}}_{\text{1 denoiser step}}$$
- **Giải chậm từng dòng bài toán chuẩn (Câu 17):**
  - *Đề bài:* 25 bước sinh `1 ảnh/giây`; 5 bước sinh `4 ảnh/giây`. Hỏi 1 bước sinh mấy ảnh/giây?
  - **Bước 1 — Đổi từ "ảnh/giây" sang "giây/ảnh" (nghịch đảo):**
    - 25 bước: `1 ảnh/s` $\implies$ 1 ảnh tốn $\frac{1}{1} = \mathbf{1.00\text{ giây}}$:
      $$T_{\text{fixed}} + 25 \cdot T_{\text{step}} = 1.00 \quad (1)$$
    - 5 bước: `4 ảnh/s` $\implies$ 1 ảnh tốn $\frac{1}{4} = \mathbf{0.25\text{ giây}}$:
      $$T_{\text{fixed}} + 5 \cdot T_{\text{step}} = 0.25 \quad (2)$$
  - **Bước 2 — Lấy phương trình `(1)` trừ phương trình `(2)` để khử $T_{\text{fixed}}$:**
    $$(25 - 5) \cdot T_{\text{step}} = 1.00 - 0.25 \implies 20 \cdot T_{\text{step}} = 0.75 \implies T_{\text{step}} = \frac{0.75}{20} = \mathbf{0.0375\text{ s/step}}$$
  - **Bước 3 — Thay ngược vào `(2)` tìm chi phí cố định $T_{\text{fixed}}$:**
    $$T_{\text{fixed}} = 0.25 - 5 \times 0.0375 = 0.25 - 0.1875 = \mathbf{0.0625\text{ giây}}$$
  - **Bước 4 — Tính thời gian khi còn $k = 1$ bước:**
    $$T(1) = T_{\text{fixed}} + 1 \cdot T_{\text{step}} = 0.0625 + 0.0375 = \mathbf{0.10\text{ s/image}}$$
  - **Bước 5 — Đổi ngược về "ảnh/giây":**
    $$\frac{1}{0.10} = \mathbf{10\text{ images/s}}!$$

- **🔓 Checkpoint — Câu 17 (CV - Difficult):**
  > *A 25-step diffusion model generates 1 img/s. At 5 steps, 4 img/s. At 1 step, how many img/s?*  
  > **Đáp án C:** **`10`**.

---

## 🧪 Mini-Lab Tổng Kết Nhánh 4

1. **Lab Level 2:** Dùng `torchmetrics` tính FID giữa ảnh thật MNIST và tập ảnh giả lập bị Mode Collapse (chỉ lặp lại 2 chữ số) để tự thấy bẫy FID.
2. **Lab Level 3:** Chạy đoạn DDPM training loop 6 dòng ở mục `L3.1` trên tập MNIST (`28×28`).
3. **Lab Level 4:** Dùng `time.perf_counter()` đo riêng thời gian của Text Encoder, vòng lặp Denoiser và VAE Decoder khi chạy 1 pipeline `diffusers` ở 25, 5 và 1 bước để kiểm chứng công thức $T(k) = T_{\text{fixed}} + k \cdot T_{\text{step}}$.
