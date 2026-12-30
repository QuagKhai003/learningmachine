# 🎮 Nhánh 2: Reinforcement Learning (RL) & LLM Alignment (Post-Training)

**Vị trí trên cây:** Nhánh 2 (`Level 2 → Level 4`).  
**Điều kiện tiên quyết:** `Level 2` và `Level 3` chỉ cần [00-foundations](../00-foundations/README.md). `Level 4` cần thêm kiến thức về LLM ở [01-nlp-and-llm](../01-nlp-and-llm/README.md) (`Level 3`).

---

## 🧭 Toàn Cảnh Chu Trình Học Tăng Cường & Căn Chỉnh LLM (5 Giai Đoạn)

```text
[1. Mô hình hóa]   ──▶  [2. Tự chơi & Thu thưởng]  ──▶  [3. Tính Advantage]  ──▶  [4. Cập nhật Policy]
(MDP, Return G_t)       (Rollout, Reward r_t)           (Critic V(s) / Group)     (Policy Gradient, PPO)
                                                                                          │
                                                        [5. Ứng dụng lên LLM]  ◀──────────┘
                                                        (SFT → RLHF / DPO / GRPO)
```

---

## 🌲 Cấu Trúc Cây Của Nhánh 2

```text
02-rl-and-alignment
├── LEVEL 2: Nền Tảng Reinforcement Learning (Giai đoạn 1 & 2)
│   ├── L2.1: Bài toán RL & MDP (State, Action, Policy, Reward, Return)
│   └── L2.2: Value Function V(s), Q(s,a) & Advantage A(s,a)
│
├── LEVEL 3: Deep Policy Gradients & PPO (Giai đoạn 3 & 4)
│   ├── L3.1: Policy Gradient (REINFORCE) — Học từ điểm thưởng cuối trận
│   ├── L3.2: Actor-Critic — Tách Người chơi và Giám khảo
│   └── L3.3: PPO — Giải phẫu Clipping chống sập Policy                 [🔓 Câu 8]
│
└── LEVEL 4: LLM Post-Training & Alignment (Giai đoạn 5)
    ├── L4.1: Pipeline Post-training (Base Model → SFT → Alignment)
    ├── L4.2: RLHF với PPO — KL Penalty & Bài toán 4 Mô hình trên GPU
    ├── L4.3: DPO — Tối ưu trực tiếp trên cặp ưa thích                  [🔓 Câu 3]
    └── L4.4: GRPO — Xóa sổ Critic Model bằng chuẩn hóa theo Nhóm       [🔓 Câu 7]
```

---

## 🌿 LEVEL 2: Nền Tảng Reinforcement Learning

### L2.1: Bài Toán RL & MDP (Học Qua Thử-Và-Sai)

**Vị trí trong chu trình:** Giai đoạn 1 (Định nghĩa bài toán) và Giai đoạn 2 (Agent tương tác với môi trường để thu điểm thưởng).

**Vấn đề thực tế nếu dùng Supervised Learning:** Trong học có giám sát, bạn có sẵn file đáp án đúng cho từng bước. Nhưng khi dạy một con bot chơi cờ hay một LLM giải bài toán khó, không ai chấm đúng sai cho từng bước nhỏ ở giữa; bạn chỉ biết kết quả thắng (`+1`) hay thua (`-1`) ở tận cuối ván.

**Giải pháp (Khung MDP):** Bài toán thử-và-sai được mô hình hóa bằng 5 thành phần: trạng thái hiện tại ($s_t$), hành động Agent chọn ($a_t$), bộ não ra quyết định gọi là **Policy** ($\pi_\theta(a \mid s)$, trả về xác suất chọn hành động $a$ khi đang ở trạng thái $s$), điểm thưởng tức thời ($r_t$), và tổng điểm thưởng tương lai có chiết khấu (**Return $G_t$**):

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots$$

> Chú thích ký hiệu
> - **$G_t$**: tổng điểm thưởng chiết khấu tính từ bước $t$ đến hết ván.
> - **$r_t$**: điểm thưởng nhận được ngay tại bước $t$.
> - **$\gamma$** (*gamma*): hệ số chiết khấu trong khoảng $[0, 1)$, phản ánh việc phần thưởng đến sớm giá trị hơn phần thưởng đến muộn.

Thế số lần đầu cho một ván game dài 3 bước với $\textcolor{#059669}{\gamma = 0.9}$ và chuỗi điểm thưởng $\textcolor{#2563eb}{r_0 = 0}$, $\textcolor{#2563eb}{r_1 = 0}$, $\textcolor{#c26d0a}{r_2 = 10}$ (chỉ thắng ở bước cuối):

$$G_0 = \textcolor{#2563eb}{0} + \textcolor{#059669}{0.9}\cdot\textcolor{#2563eb}{0} + \textcolor{#059669}{0.9}^2\cdot\textcolor{#c26d0a}{10} = 8.1$$

Nhờ hệ số $\gamma$, nước đi mở màn ở bước 0 (vốn chỉ nhận $r_0 = 0$) vẫn nhận được tín hiệu $+8.1$ để biết nó góp phần dẫn tới chiến thắng ở bước 2.

---

### L2.2: Value Function $V(s)$, $Q(s,a)$ & Advantage $A(s,a)$

**Vị trí trong chu trình:** Giai đoạn 3 (Chấm xem một hành động thật sự tốt hơn hay tệ hơn mức trung bình trước khi cập nhật Policy).

**Vấn đề thực tế nếu dùng thẳng tổng điểm $G_t$ (Before):** Giả sử một màn chơi dễ luôn cho điểm trong khoảng từ `+100` đến `+110`, tức mọi nước đi đều cho điểm dương. Nếu bạn cập nhật Policy dựa thẳng vào $G_t$, cả nước đi xuất sắc (`+109`) lẫn nước đi dở (`+101`) đều được tăng xác suất, khiến việc học rất nhiễu và chậm.

**Giải pháp (Hàm Advantage $A(s, a)$):** Ta định nghĩa $V(s)$ là tổng điểm trung bình kỳ vọng ở trạng thái $s$, và $Q(s, a)$ là tổng điểm kỳ vọng nếu chọn riêng hành động $a$ tại $s$. Hiệu của chúng là **Advantage**:

$$A(s, a) = Q(s, a) - V(s)$$

> Chú thích ký hiệu
> - **$A(s, a)$**: lợi thế của hành động $a$ so với mức trung bình tại trạng thái $s$.
> - **$Q(s, a)$**: tổng điểm kỳ vọng khi chọn hành động $a$ tại trạng thái $s$.
> - **$V(s)$**: tổng điểm kỳ vọng trung bình (mốc so sánh) tại trạng thái $s$.

Áp dụng vào đúng màn chơi trên với mức trung bình $\textcolor{#059669}{V(s) = 105}$: nước đi xuất sắc ($\textcolor{#2563eb}{Q = 109}$) cho $A = \textcolor{#2563eb}{109} - \textcolor{#059669}{105} = +4$ (khen, tăng xác suất), còn nước đi dở ($\textcolor{#be123c}{Q = 101}$) cho $A = \textcolor{#be123c}{101} - \textcolor{#059669}{105} = -4$ (chê, kéo xác suất xuống). Nhờ trừ đi mốc $V(s)$, tín hiệu học trở nên sắc nét và giảm mạnh độ nhiễu.

---

## 🌳 LEVEL 3: Deep Policy Gradients & PPO

### L3.1: Policy Gradient (REINFORCE)

**Vị trí trong chu trình:** Giai đoạn 4 (Cập nhật trọng số $\theta$ của Policy từ dữ liệu tự chơi).

**Vấn đề thực tế:** Trong Supervised Learning, hàm lỗi khả vi nên ta chạy Backprop thẳng qua nhãn đúng. Trong RL, môi trường (game, trình biên dịch code, người chấm điểm) là hộp đen không đạo hàm được.

**Giải pháp:** Policy Gradient coi hành động $a_t$ mà bot vừa bấm là "nhãn", tính $-\log \pi_\theta(a_t \mid s_t)$ tương tự Cross-Entropy, rồi nhân thêm trọng số Advantage $A_t$:

$$L_{\text{PG}} = -\log \pi_\theta(a_t \mid s_t) \cdot A_t$$

> Chú thích ký hiệu
> - **$L_{\text{PG}}$**: hàm mục tiêu cần tối thiểu hóa của Policy Gradient.
> - **$\pi_\theta(a_t \mid s_t)$**: xác suất Policy hiện tại chọn hành động $a_t$ tại trạng thái $s_t$.
> - **$A_t$**: lợi thế (Advantage) của hành động đó.

Khi $A_t > 0$ (nước đi tốt), tối thiểu hóa $L_{\text{PG}}$ sẽ đẩy $\log \pi_\theta(a_t \mid s_t)$ tăng lên để lần sau bot dễ chọn lại hành động đó. Khi $A_t < 0$ (nước đi tệ), hai dấu trừ triệt tiêu thành dấu cộng, nên tối thiểu hóa $L_{\text{PG}}$ sẽ kéo xác suất hành động đó tụt xuống.

---

### L3.2: Kiến Trúc Actor-Critic

**Vị trí trong chu trình:** Kết nối Giai đoạn 3 và Giai đoạn 4.

Để tính được $A_t = G_t - V(s_t)$ ở mọi bước mà không phải chờ hết ván, kiến trúc **Actor-Critic** nuôi đồng thời hai mạng Neural: **Actor ($\pi_\theta$)** đóng vai người chơi chọn hành động, và **Critic ($V_\phi$)** đóng vai giám khảo chuyên dự đoán điểm trung bình $V(s_t)$ (học bằng MSE Loss so với điểm thật).

Đánh đổi kỹ thuật cần ghi nhớ cho Level 4: có Critic giúp việc học mượt và ít nhiễu hơn hẳn, nhưng hệ thống phải tốn bộ nhớ VRAM lưu và huấn luyện thêm **một mạng Neural thứ hai** song song với Actor.

---

### L3.3: PPO (Proximal Policy Optimization)

**Vị trí trong chu trình:** Giai đoạn 4 (Cập nhật Policy an toàn trong Deep RL và RLHF).

**Kịch bản lỗi thực tế nếu dùng Policy Gradient thường (Before):** Khác với Supervised Learning có tập ảnh cố định, dữ liệu học của RL do chính Policy hiện tại tự chơi sinh ra. Nếu một bước cập nhật gradient quá mạnh đẩy xác suất hành động thay đổi đột ngột (ví dụ tăng gấp 3 lần chỉ sau một đợt cập nhật), Policy có thể nhảy sang một chiến thuật hỏng. Ở ván sau, chiến thuật hỏng đó lại tự sinh ra toàn dữ liệu thua cuộc, khiến mô hình sập hoàn toàn và không bao giờ gượng dậy được.

**Giải pháp (PPO Clipping):** PPO đo tỷ lệ thay đổi xác suất $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ giữa Policy mới và Policy cũ (lúc mới bắt đầu cập nhật trên batch thì $r_t = 1.0$), rồi kẹp tỷ lệ này trong vùng an toàn $[1 - \epsilon, 1 + \epsilon]$ (thường $\epsilon = 0.2$, tức `[0.8, 1.2]`):

$$L_{\text{CLIP}}(\theta) = \min\Big(r_t(\theta) \cdot A_t,\; \text{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big) \cdot A_t\Big)$$

> Chú thích ký hiệu
> - **$r_t(\theta)$**: tỷ lệ xác suất giữa Policy mới $\pi_\theta$ và Policy cũ $\pi_{\theta_{\text{old}}}$.
> - **$A_t$**: lợi thế (Advantage) của hành động $a_t$.
> - **$\epsilon$** (*epsilon*): biên độ thay đổi tối đa cho phép trong một đợt cập nhật (thường 0.2).

**Chạy thử trực tiếp bằng số (After):** Xét nước đi tốt có $\textcolor{#059669}{A_t = +2.0}$ và $\textcolor{#c26d0a}{\epsilon = 0.2}$ (vùng an toàn `[0.8, 1.2]`). Khi Policy mới tăng nhẹ lên $r_t = 1.1$, giá trị mục tiêu là $2.2$ vẫn có đạo hàm để tăng tiếp. Nhưng nếu nó cố nhảy quá đà lên $\textcolor{#2563eb}{r_t = 1.5}$:

$$L_{\text{CLIP}} = \min\big(\textcolor{#2563eb}{1.5}\cdot\textcolor{#059669}{2.0},\; \text{clip}(\textcolor{#2563eb}{1.5}, 0.8, 1.2)\cdot\textcolor{#059669}{2.0}\big) = \min(3.0,\; 1.2\cdot 2.0) = 2.4$$

Hàm bị cắt phẳng tại hằng số `2.4`, nên đạo hàm bằng 0 và PPO lập tức phanh lại không cho nhảy xa hơn. Trường hợp nước đi tệ ($A_t = -2.0$) khi $r_t$ tụt quá sàn `0.8` xuống `0.5` cũng bị cắt phẳng tại `-1.6` tương tự.

```python
ratio = torch.exp(new_log_probs - old_log_probs)     # r_t = pi_new / pi_old
surr1 = ratio * advantages
surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * advantages
policy_loss = -torch.min(surr1, surr2).mean()
```

🔓 **Checkpoint — Câu 8 (NLP/RL - Difficult):**
> *In Reinforcement Learning, Proximal Policy Optimization (PPO) reduces training instability by:*  
> **Đáp án D:** **Clipping policy updates that would move too far from the old policy.**

---

## 🚀 LEVEL 4: LLM Post-Training & Alignment

Ở Giai đoạn 5, toàn bộ khái niệm RL được ánh xạ trực tiếp sang LLM: **State ($s$)** là Prompt cùng các token đã sinh, **Action ($a$)** là chọn token tiếp theo, **Policy ($\pi_\theta$)** là chính mô hình LLM, và **Reward ($r$)** là điểm chất lượng của câu trả lời.

### L4.1: Pipeline Post-Training (Base Model → SFT → Alignment)

Một Base Model sau Pre-training (`01-nlp-and-llm`) chỉ biết nối tiếp văn bản theo kiểu tự động điền; nếu hỏi *"Thủ đô Việt Nam là gì?"*, nó có thể viết tiếp một loạt câu hỏi trắc nghiệm khác thay vì trả lời.

Bước **SFT (Supervised Fine-Tuning)** huấn luyện mô hình trên hàng chục nghìn cặp `(Câu hỏi, Câu trả lời mẫu)` để nó học định dạng trợ lý hội thoại. Tuy nhiên SFT chỉ dạy bắt chước mẫu, chưa dạy mô hình phân biệt câu trả lời *tốt hơn so với tệ hơn*, trung thực hơn hay suy luận chính xác hơn — đó là vai trò của bước **Alignment** (RLHF, DPO, GRPO).

---

### L4.2: RLHF Với PPO — KL Penalty & Bài Toán 4 Mô Hình Trên GPU

**Vị trí trong chu trình:** Giai đoạn 5 (Cách OpenAI huấn luyện ChatGPT đời đầu).

Quy trình gồm ba bước: thu thập cặp dữ liệu người dùng so sánh câu trả lời hay hơn ($y_w$) với câu dở hơn ($y_l$); huấn luyện một **Reward Model** chấm điểm câu trả lời; rồi dùng **PPO** tối ưu LLM để đạt điểm Reward cao nhất.

**Vấn đề 1 (Reward Hacking):** Nếu chỉ chạy theo điểm Reward Model, LLM sẽ tìm ra kẽ hở (như lặp lại các từ hoa mỹ vô nghĩa) để ăn điểm ảo. Do đó ta trừ thêm phạt **KL-divergence** so với bản sao gốc đóng băng **Reference Model ($\pi_{\text{ref}}$)** để giữ LLM không lệch quá xa ngôn ngữ tự nhiên.

**Vấn đề 2 (Gánh nặng VRAM khổng lồ):** Để chạy RLHF-PPO cho một LLM 7B, hệ thống phải nạp cùng lúc **4 mô hình 7B lên GPU**: Policy (trainable), **Critic Model (trainable — tốn nguyên một bộ Weights + Gradients + Adam states thứ hai!)**, Reward Model (frozen), và Reference Model (frozen). Sự cồng kềnh và tốn kém này là động lực trực tiếp sinh ra DPO và GRPO bên dưới.

---

### L4.3: DPO (Direct Preference Optimization)

**Vị trí trong chu trình:** Giai đoạn 5 (Thay thế gọn nhẹ cho RLHF-PPO khi có sẵn bộ dữ liệu cặp so sánh).

**Vấn đề DPO giải quyết (Before):** RLHF-PPO quá đắt và khó cân chỉnh vì phải nuôi 4 mô hình và chạy vòng lặp RL phức tạp.

**Giải pháp (After):** Các tác giả DPO chứng minh toán học rằng bài toán tối ưu RLHF với phạt KL có thể biến đổi trực tiếp thành một hàm Loss phân loại đơn giản trên chính các cặp dữ liệu ưa thích $(x, y_w, y_l)$, **bỏ hoàn toàn Reward Model, bỏ Critic Model và bỏ vòng lặp RL**:

$$L_{\text{DPO}}(\theta) = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)$$

> Chú thích ký hiệu
> - **$x$**: câu hỏi (prompt) đầu vào.
> - **$y_w, y_l$**: câu trả lời được ưa thích (winner) và câu bị chê (loser).
> - **$\pi_\theta$**: mô hình LLM đang huấn luyện.
> - **$\pi_{\text{ref}}$**: mô hình tham chiếu (bản SFT đóng băng) đóng vai trò neo giữ.
> - **$\beta$** (*beta*): hệ số kiểm soát mức độ bám sát mô hình tham chiếu (thường 0.1).
> - **$\sigma$**: hàm Sigmoid.

Hiểu trực quan: DPO chỉ cần đúng 2 mô hình ($\pi_\theta$ và $\pi_{\text{ref}}$), đẩy xác suất tương đối của câu được thích $y_w$ tăng lên và kéo xác suất tương đối của câu bị chê $y_l$ giảm xuống dưới sự ràng buộc của $\pi_{\text{ref}}$. Đây là chuẩn phổ biến để căn chỉnh các LLM mã nguồn mở (Llama, Zephyr, Qwen) về phong cách và độ an toàn.

🔓 **Checkpoint — Câu 3 (NLP - Standard):**
> *In Direct Preference Optimization (DPO), the model is trained primarily to:*  
> **Đáp án A:** **Adjust relative likelihoods of preferred vs. dispreferred responses using preference pairs under a reference constraint.**

---

### L4.4: GRPO (Group-Relative Policy Optimization)

**Vị trí trong chu trình:** Giai đoạn 5 (RL online rèn tư duy suy luận Toán/Code, vũ khí cốt lõi của DeepSeek-R1).

**Vấn đề GRPO giải quyết (Before):** DPO học trên cặp dữ liệu cố định (offline) nên yếu hơn RL online ở các bài toán suy luận dài như Toán và Lập trình, nơi mô hình cần tự thử nhiều hướng giải và nhận điểm đúng/sai từ trình biên dịch. Nhưng quay lại dùng PPO thì lại vướng **Critic Model 7B/70B ngốn gần nửa VRAM**.

**Giải pháp (After):** Nhớ lại vai trò duy nhất của Critic Model trong PPO là ước lượng điểm trung bình $V(s)$ làm mốc tính Advantage. **GRPO xóa sổ hoàn toàn Critic Model**: với mỗi câu hỏi $x$, cho Policy sinh ra một **nhóm $G$ câu trả lời khác nhau** $\{o_1, \dots, o_G\}$, chấm điểm từng câu $\{r_1, \dots, r_G\}$, rồi lấy luôn trung bình và độ lệch chuẩn của chính nhóm đó để tính Advantage tương đối:

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}$$

> Chú thích ký hiệu
> - **$A_i$**: lợi thế tương đối của câu trả lời thứ $i$ trong nhóm.
> - **$r_i$**: điểm thưởng của câu trả lời thứ $i$ (ví dụ 1 nếu chạy pass unit test, 0 nếu fail).
> - **$G$**: số câu trả lời sinh ra cho cùng một prompt (ví dụ 8 hoặc 16).

Thế số lần đầu cho một prompt lập trình sinh ra nhóm $G = 4$ đoạn code có điểm `[1, 1, 0, 0]` (nên $\textcolor{#059669}{\text{mean} = 0.5}$ và $\textcolor{#c26d0a}{\text{std} = 0.5}$): đoạn code chạy đúng ($\textcolor{#2563eb}{r_1 = 1}$) nhận $A_1 = \frac{\textcolor{#2563eb}{1} - \textcolor{#059669}{0.5}}{\textcolor{#c26d0a}{0.5}} = +1.0$ (PPO đẩy xác suất lên), còn đoạn code sai ($\textcolor{#be123c}{r_3 = 0}$) nhận $A_3 = \frac{\textcolor{#be123c}{0} - \textcolor{#059669}{0.5}}{\textcolor{#c26d0a}{0.5}} = -1.0$ (PPO kéo xác suất xuống). Loại bỏ hoàn toàn Critic Model giúp cắt giảm gần một nửa bộ nhớ huấn luyện so với PPO.

| Thuật toán | Cần Reward Model? | Cần Critic Model? | Cách tính tín hiệu học |
| :--- | :---: | :---: | :--- |
| **RLHF (PPO)** | Có | Có (rất tốn VRAM) | Dùng mạng Critic riêng ước lượng $V(s)$ |
| **DPO** | Không | Không | Tối ưu trực tiếp cặp $(y_w, y_l)$ so với $\pi_{\text{ref}}$ |
| **GRPO** | Tùy chọn (Verifier) | Không (tiết kiệm lớn VRAM) | Chuẩn hóa điểm tương đối trong nhóm $G$ câu trả lời |

🔓 **Checkpoint — Câu 7 (NLP - Difficult):**
> *Compared to PPO, Group-Relative Policy Optimization (GRPO) reduces training memory by:*  
> **Đáp án C:** **Removing the need for a separate critic model.**

---

## 🧪 Mini-Lab Tổng Kết Nhánh 2

1. Chạy [CleanRL `ppo.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py) trên môi trường `CartPole-v1`, thử tăng `clip_coef` từ `0.2` lên `100.0` (tương đương tắt clipping) để thấy sự khác biệt rõ rệt về độ ổn định.
2. Mở hàm `compute_loss` của `DPOTrainer` và `GRPOTrainer` trong [Hugging Face TRL](https://github.com/huggingface/trl) để đối chiếu từng dòng code với công thức ở Level 4.
