# 🌳 Lộ Trình Học Machine Learning & AI (Chuẩn 20/80 — Từ Web Dev đến Chuyên Sâu)

> **Đối tượng:** Lập trình viên IT / Web App chưa biết gì về Machine Learning (Zero ML Background).  
> **Triết lý thiết kế:** **Quy tắc Pareto 20/80** — Học đúng 20% kiến thức cốt lõi nhất để làm chủ 80% toàn bộ lĩnh vực.  
> **Nguyên tắc bất di bất dịch:**
> 1. **Không nhảy cóc (Zero Skip):** Mọi khái niệm mới chỉ được dạy sau khi bạn đã nắm vững toàn bộ khái niệm nền tảng của nó.
> 2. **Không đảo thứ tự, không rò rỉ kiến thức (Zero Leakage):** Đang học Bài A tuyệt đối không nhồi nhét khái niệm của Bài C vào khi chúng chưa liên quan.
> 3. **Cấu trúc Hình Cây (Knowledge Tree):**
>    - Đi **xuống sâu hơn (Level 0 → Level 4)** = kiến thức ngày càng chuyên sâu.
>    - **Rẽ nhánh ở cùng một tầng** = kiến thức cùng cấp độ, cùng chủ đề hoặc bổ trợ trực tiếp cho chủ đề cha.
> 4. **Gom nhóm & Thực hành liền mạch:** Kiến thức bổ trợ nhau được gom thành từng cụm (Cluster) đi kèm ví dụ tính tay và bài tập mini-lab ngay sau cụm đó.

---

## 🧭 Bản Đồ Tư Duy: Chuyển Đổi Từ Web Dev Sang Machine Learning

Trước khi bắt đầu, hãy dùng những thứ bạn **đã biết ở Web Dev** để hình dung ML:

| Khái niệm Web / Software Engineering | Tương đương trong Machine Learning |
| :--- | :--- |
| Viết logic `if / else` bằng tay | **Traditional Programming** |
| Đưa Input + Output mẫu để máy tự tìm ra hàm `f(x)` | **Machine Learning** |
| File config JSON chứa hàng triệu con số `float` | **Model Weights (Trọng số)** |
| `Array 1D / 2D / 3D` (Mảng nhiều chiều) | **Vector / Matrix / Tensor** |
| Hàm `validate()` đo xem kết quả sai bao nhiêu | **Loss Function (Hàm mất mát)** |
| `git blame` ngược từ lỗi ở Output về từng dòng code để sửa | **Backpropagation (Lan truyền ngược)** |
| Thuật toán tinh chỉnh tham số cho đến khi hết lỗi | **Optimizer (SGD, Adam)** |
| API Latency = Overhead cố định (Auth/DB) + vòng lặp xử lý từng item | **Inference Latency** (Encoder/Decoder + số bước sinh ảnh/token) |
| Docker Layer / `git diff` đè lên Base Image chỉ đọc | **LoRA (Low-Rank Adaptation)** |

---

## 🌳 Cây Kiến Thức Tổng Thể (Master Knowledge Tree)

> **Cách đọc cây:** Bạn **bắt buộc** đi hết phần **Thân Cây (00 — Foundations)** từ trên xuống dưới trước. Sau khi xong Thân Cây, bạn có thể rẽ vào bất kỳ **Nhánh Chính (01 → 04)** nào tùy mục tiêu, nhưng **nhánh 02 (RLHF)** cần nhánh **01 (NLP/LLM)** ở tầng chuyên sâu, và **nhánh 04 (Diffusion/DiT)** cần nhánh **03 (CV)** + phần Attention ở nhánh **01**.

```mermaid
flowchart TD
    Root["🌱 LEVEL 0: Nền Tảng Toán & Dữ Liệu Thực Dụng<br/>(Python/NumPy, Vector/Matrix, Đạo hàm, Xác suất)"]
    L1["🪵 LEVEL 1: Cốt Lõi Machine Learning & Deep Learning<br/>(Hồi quy, Phân loại, Mạng Neural, Backprop, Softmax, Adam)"]
    Root --> L1

    %% 4 Main Branches
    B1["📘 NHÁNH 1: NLP & LLMs<br/>(Ngôn ngữ & Mô hình lớn)"]
    B2["🎮 NHÁNH 2: Reinforcement Learning & Alignment<br/>(Học tăng cường & Căn chỉnh LLM)"]
    B3["👁️ NHÁNH 3: Computer Vision<br/>(Thị giác máy tính & Hình học 3D)"]
    B4["🎨 NHÁNH 4: Generative AI & Diffusion<br/>(AI tạo sinh ảnh & Tối ưu tốc độ)"]

    L1 --> B1
    L1 --> B2
    L1 --> B3
    L1 --> B4

    %% Branch 1 sub-tree
    B1 --> B1_1["L2: Biểu diễn văn bản & Mô hình chuỗi<br/>(Token, Embedding, RNN, LSTM, TBPTT)"]
    B1_1 --> B1_2["L3: Kiến trúc Transformer<br/>(Scaled Dot-Product Attention, Self-Attention)"]
    B1_2 --> B1_3["L4: Huấn luyện, Hiệu chuẩn & Fine-tuning<br/>(Label Smoothing, LoRA, Memory Profiling)"]

    %% Branch 2 sub-tree
    B2 --> B2_1["L2: Nền tảng RL<br/>(MDP, Reward, Value vs Policy)"]
    B2_1 --> B2_2["L3: Policy Gradient & PPO<br/>(REINFORCE, Actor-Critic, Clipping)"]
    B2_2 --> B2_3["L4: LLM Post-Training / Alignment<br/>(SFT, RLHF, DPO, GRPO)"]
    B1_2 -. "Cần hiểu LLM" .-> B2_3

    %% Branch 3 sub-tree
    B3 --> B3_1["L2a: Xử lý ảnh số cơ bản<br/>(Pixel, Mask, Alpha Blending, Patching)"]
    B3 --> B3_2["L2b: Hình học 2D/3D cổ điển<br/>(Camera, Homography, Epipolar Geometry)"]
    B3_1 --> B3_3["L3: Deep Vision - CNN<br/>(Conv2D, Stride, Dilation, Receptive Field)"]
    B3_3 --> B3_4["L4: Modern Vision<br/>(ResNet, ViT, Detection & Segmentation)"]

    %% Branch 4 sub-tree
    B4 --> B4_1["L2: Nền tảng Tạo sinh & GAN<br/>(Latent Space, VAE, GAN, Mode Collapse, FID)"]
    B4_1 --> B4_2["L3: Diffusion Models<br/>(Forward/Reverse Noise, DDPM, Latent Diffusion)"]
    B4_2 --> B4_3["L4: Kiến trúc & Tối ưu Diffusion<br/>(UNet vs DiT Scaling, Distillation, Latency)"]
    B3_3 -. "Cần hiểu CNN/Patch" .-> B4_2
    B1_2 -. "Cần hiểu Self-Attention" .-> B4_3
```

---

## 📚 Danh Mục Các Học Phần (Đi Theo Đúng Thứ Tự)

| Thứ tự | Học phần | Vai trò trong Cây | Thời lượng ước tính (20/80) | Tài liệu chi tiết |
| :---: | :--- | :--- | :---: | :--- |
| **00** | **Foundations: Toán thực dụng, ML & Deep Learning** | 🪵 **Thân cây (Bắt buộc học đầu tiên)** | 3 – 4 tuần | [00-foundations/README.md](./00-foundations/README.md) |
| **01** | **NLP & Large Language Models (LLMs)** | 📘 **Nhánh 1** | 3 – 4 tuần | [01-nlp-and-llm/README.md](./01-nlp-and-llm/README.md) |
| **02** | **Reinforcement Learning & LLM Alignment** | 🎮 **Nhánh 2** *(Học sau 00; L4 học sau 01)* | 2 – 3 tuần | [02-rl-and-alignment/README.md](./02-rl-and-alignment/README.md) |
| **03** | **Computer Vision (Pixel, 3D Geometry & CNN)** | 👁️ **Nhánh 3** *(Độc lập sau 00)* | 3 – 4 tuần | [03-computer-vision/README.md](./03-computer-vision/README.md) |
| **04** | **Generative AI & Diffusion Models** | 🎨 **Nhánh 4** *(Học sau 00, 03 & Attention của 01)* | 3 – 4 tuần | [04-generative-ai-diffusion/README.md](./04-generative-ai-diffusion/README.md) |

---

## 🎯 Bản Đồ Mở Khóa 17 Câu Hỏi Chuẩn Qualcomm (Checkpoint Map)

Thay vì học vẹt 17 câu hỏi rời rạc, mỗi câu hỏi trong bộ đề gốc được đặt làm **Bài kiểm tra mở khóa (Boss Checkpoint)** tại đúng tầng kiến thức mà bạn đã đủ công cụ để tự suy luận ra đáp án:

| Câu | Chủ đề trong đề gốc | Mở khóa tại Học phần & Tầng nào? |
| :---: | :--- | :--- |
| **Câu 1** | Label Smoothing & Calibration | `00-foundations` (L1.4) → chốt lại ở `01-nlp-and-llm` (L4.1) |
| **Câu 2** | Truncated BPTT (TBPTT) | `01-nlp-and-llm` (L2.3 — Huấn luyện mô hình chuỗi) |
| **Câu 3** | Direct Preference Optimization (DPO) | `02-rl-and-alignment` (L4.3 — Alignment không cần Reward Model) |
| **Câu 4** | LoRA & Bộ nhớ Optimizer States | `00-foundations` (L1.5) → chốt lại ở `01-nlp-and-llm` (L4.2) |
| **Câu 5** | Scaled Dot-Product Attention ($1/\sqrt{d}$) | `01-nlp-and-llm` (L3.1 — Cơ chế Attention) |
| **Câu 6** | LSTM & Additive Cell-State Update | `01-nlp-and-llm` (L2.2 — Khắc phục Vanishing Gradient) |
| **Câu 7** | GRPO vs PPO (Bỏ Critic Model) | `02-rl-and-alignment` (L4.4 — Reasoning RL) |
| **Câu 8** | PPO Clipping Policy Updates | `02-rl-and-alignment` (L3.3 — Ổn định Policy Gradient) |
| **Câu 9** | Alpha Blending (`A*(1-M) + B*M`) | `03-computer-vision` (L2a.2 — Pixel Compositing) |
| **Câu 10** | Overlapping Patches (`512x512`, `128`, `50%`) | `03-computer-vision` (L2a.3 — Sliding Window & Patching) |
| **Câu 11** | GAN, FID & Mode Collapse | `04-generative-ai-diffusion` (L2.3 — Đánh giá mô hình tạo sinh) |
| **Câu 12** | Diffusion Step Distillation | `04-generative-ai-diffusion` (L4.2 — Progressive & Consistency) |
| **Câu 13** | DiT Resolution Scaling (`x16` compute) | `04-generative-ai-diffusion` (L4.1 — DiT & Độ phức tạp $O(N^2)$) |
| **Câu 14** | Epipolar Constraint ($(x')^T F x = 0$) | `03-computer-vision` (L2b.3 — Hình học đa góc nhìn) |
| **Câu 15** | Planar Homography (4 cặp điểm) | `03-computer-vision` (L2b.2 — Biến đổi mặt phẳng) |
| **Câu 16** | CNN Receptive Field (5 Conv, k=5, d=2) | `03-computer-vision` (L3.2 — Dilation & Receptive Field) |
| **Câu 17** | Diffusion Inference Latency (25 → 5 → 1 step) | `04-generative-ai-diffusion` (L4.3 — Fixed Overhead vs Step Cost) |

---

## 🌐 Nguồn Mở & Chương Trình Chuẩn Được Tích Hợp

Lộ trình này tổng hợp tinh hoa từ các chương trình open-source uy tín nhất thế giới, đã được lọc lại theo tỷ lệ 20/80:

1. **Nền tảng Toán & Deep Learning:**
   - [3Blue1Brown — Essence of Linear Algebra / Calculus / Neural Networks](https://www.3blue1brown.com/) (Trực quan hóa tốt nhất thế giới).
   - [Andrej Karpathy — Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) (`micrograd`, `makemore`, `nanoGPT`).
   - [Dive into Deep Learning (d2l.ai)](https://d2l.ai/) — Sách giáo khoa mã nguồn mở có code PyTorch chạy trực tiếp.
2. **NLP & LLM:**
   - [Hugging Face NLP / LLM Course](https://huggingface.co/learn/llm-course)
   - [Stanford CS224n (NLP with Deep Learning)](https://web.stanford.edu/class/cs224n/) & [Stanford CS336 (Language Modeling from Scratch)](https://stanford-cs336.github.io/spring2025/)
3. **Reinforcement Learning & Alignment:**
   - [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/)
   - [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course)
   - [Nathan Lambert — RLHF Book](https://rlhfbook.com/)
4. **Computer Vision & 3D Geometry:**
   - [Stanford CS231n (Deep Learning for Computer Vision)](https://cs231n.stanford.edu/)
   - [OpenCV Official Python Tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
   - *Multiple View Geometry in Computer Vision* (Hartley & Zisserman — chỉ lấy 20% cốt lõi về Camera, Homography, Fundamental Matrix).
5. **Generative AI & Diffusion:**
   - [Hugging Face Diffusion Models Course](https://huggingface.co/learn/diffusion-course)
   - [MIT 6.S184 — Introduction to Flow Matching and Diffusion Models](https://diffusion.csail.mit.edu/)
   - [LabML.ai Annotated Deep Learning Paper Implementations](https://nn.labml.ai/)

---

## 🛠️ Quy Trình Học Hiệu Quả Cho Mỗi Bài

Với mỗi nút lá trong cây kiến thức, hãy làm đúng 4 bước sau (không đốt cháy giai đoạn):
1. **Đọc Ẩn dụ Web Dev (2 phút):** Gắn khái niệm mới vào thứ bạn đã quen thuộc.
2. **Nắm 20% Cốt lõi & Tự tính Ví dụ nhỏ (15 phút):** Lấy giấy bút hoặc Python chạy lại ví dụ 2–3 con số.
3. **Code Mini-Lab (30–45 phút):** Tự gõ lại 20–50 dòng NumPy/PyTorch (không copy-paste).
4. **Giải Checkpoint:** Tự giải thích bằng lời của mình *tại sao* đáp án đúng và *tại sao* các đáp án khác sai.
