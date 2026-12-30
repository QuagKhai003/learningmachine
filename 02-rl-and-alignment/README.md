# 🎮 Nhánh 2: Reinforcement Learning (RL) & LLM Alignment (Post-Training)

> **Vị trí trên cây:** Nhánh 2 (`Level 2 → Level 4`).  
> **Điều kiện tiên quyết:**
> - `Level 2` & `Level 3`: Chỉ cần [00-foundations](../00-foundations/README.md).
> - `Level 4` (LLM Alignment): Cần thêm kiến thức về LLM từ [01-nlp-and-llm](../01-nlp-and-llm/README.md) (`Level 3`).  
> **Cam kết sư phạm:** Giải mã rõ từng ký hiệu RL ($\pi_\theta(a|s)$, $\mathbb{E}$, $\gamma$, $A_t$, $r_t(\theta)$, `clip`, $\pi_{\text{ref}}$) bằng ví dụ con số cụ thể trước khi dùng.

---

## 🌲 Cấu Trúc Cây Của Nhánh 2

```text
02-rl-and-alignment
├── LEVEL 2: Nền Tảng Reinforcement Learning (RL Core)
│   ├── L2.1: Bài toán RL & MDP (State, Action, Policy, Reward, Return)
│   └── L2.2: Value Function V(s), Q(s,a) & Advantage A(s,a)
│
├── LEVEL 3: Deep Policy Gradients & PPO
│   ├── L3.1: Policy Gradient (REINFORCE) — Học từ điểm thưởng cuối trận
│   ├── L3.2: Actor-Critic — Tách Người chơi (Actor) & Giám khảo (Critic)
│   └── L3.3: PPO — Giải phẫu Clipping (cả A > 0 lẫn A < 0) & Code       [🔓 Câu 8]
│
└── LEVEL 4: LLM Post-Training & Alignment (Cần thêm Nhánh 1)
    ├── L4.1: Pipeline Post-training (Base Model → SFT → Alignment)
    ├── L4.2: RLHF với PPO — KL Penalty & Bài toán 4 Mô hình trên GPU
    ├── L4.3: DPO — Tối ưu trực tiếp trên cặp (Thích vs Không thích)     [🔓 Câu 3]
    └── L4.4: GRPO — Xóa sổ Critic Model bằng chuẩn hóa theo Nhóm        [🔓 Câu 7]
```

---

## 🌿 LEVEL 2: Nền Tảng Reinforcement Learning (Tuần 1)

### L2.1: Bài Toán RL & MDP (Học Qua Thử-Và-Sai)
- **Điều kiện tiên quyết:** `00-foundations`.
- **Giải mã ký hiệu lạ trước khi đọc:**
  - $\pi_\theta(a \mid s)$ (đọc là *"pi của a khi biết s"*): **Policy** — chính là mạng Neural có trọng số $\theta$. Dấu gạch đứng `|` nghĩa là **"với điều kiện đang ở trạng thái $s$"** → hàm này trả về **xác suất chọn hành động $a$**! Ví dụ: đang thấy chướng ngại vật ($s$), xác suất nhảy lên = `80%`, đi thẳng = `20%`.
  - $\mathbb{E}[\dots]$ (chữ E nét đôi): **Kỳ vọng** — chỉ đơn giản là **"giá trị trung bình sau khi chơi thử rất nhiều ván"**!

#### 5 mảnh ghép của 1 bài toán RL (MDP)
Hãy tưởng tượng bạn dạy 1 con bot chơi game Mario:
1. **State ($s_t$):** Màn hình game hiện tại ở bước $t$.
2. **Action ($a_t$):** Nút bấm con bot chọn (`Trái`, `Phải`, `Nhảy`).
3. **Policy ($\pi_\theta(a|s)$):** Bộ não của con bot (1 mạng Neural).
4. **Reward ($r_t$):** Điểm thưởng tức thời sau khi bấm nút (ăn nấm `+10`, rớt hố `-100`, bước bình thường `0`).
5. **Return ($G_t$) & Hệ số chiết khấu ($\gamma \in [0, 1)$, đọc là "gam-ma"):** Tổng điểm thưởng từ bước $t$ đến hết ván, trong đó điểm ở tương lai xa bị giảm nhẹ theo lũy thừa của $\gamma$:
   $$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots$$

   > Chú thích ký hiệu
   > - **$G_t$**: tổng điểm thưởng tích lũy (Return) tính từ bước $t$ đến hết ván.
   > - **$r_t$**: điểm thưởng tức thời nhận được ở bước $t$.
   > - **$\gamma$** (*gamma*): hệ số chiết khấu trong khoảng $[0, 1)$, xác định mức độ coi trọng phần thưởng ở tương lai.

   Ví dụ tính tay với $\textcolor{#059669}{\gamma = 0.9}$ trên một ván chơi 3 bước có thưởng $r_0 = 0$, $r_1 = 0$, $\textcolor{#2563eb}{r_2 = 10}$ (thắng ở bước cuối):
   - Bước 2: $G_2 = \textcolor{#2563eb}{10}$
   - Bước 1: $G_1 = 0 + \textcolor{#059669}{0.9} \times \textcolor{#2563eb}{10} = \mathbf{9.0}$
   - Bước 0: $G_0 = 0 + \textcolor{#059669}{0.9} \times 9.0 = \mathbf{8.1}$

   Phần thưởng đến càng sớm càng giá trị; đồng thời bước 0 vẫn nhận được tín hiệu `+8.1` để biết nước đi mở màn đó góp phần giúp thắng ván.

---

### L2.2: Value Function $V(s)$, $Q(s,a)$ & Khái Niệm Advantage $A(s,a)$
- **Điều kiện tiên quyết:** `L2.1`.

Đừng để 3 chữ cái $V, Q, A$ làm bạn rối — chúng chỉ trả lời 3 câu hỏi đời thường cực kỳ đơn giản:
1. **$V(s)$ (State-Value — Giá trị trung bình của thế trận $s$):**
   *"Đang ở thế cờ này, trung bình tôi kỳ vọng kiếm được tổng bao nhiêu điểm?"*
2. **$Q(s, a)$ (Action-Value — Giá trị nếu chọn nước đi $a$):**
   *"Đang ở thế cờ này, nếu tôi đi nước $a$, tôi kỳ vọng kiếm được tổng bao nhiêu điểm?"*
3. **$A(s, a)$ (Advantage — Lợi thế hơn mức trung bình):**
   $$A(s, a) = Q(s, a) - V(s)$$
   - **Ví dụ cực dễ hiểu:** Giả sử ở màn chơi dễ, trung bình kiểu gì bạn cũng ăn được **`100 điểm`** ($V(s) = 100$).
     - Bạn đi nước $a_1$ ăn được `108 điểm` $\implies A(s, a_1) = 108 - 100 = \mathbf{+8}$ (**Tốt hơn trung bình → khen, tăng xác suất chọn $a_1$!**).
     - Bạn đi nước $a_2$ chỉ ăn được `95 điểm` $\implies A(s, a_2) = 95 - 100 = \mathbf{-5}$ (**Tệ hơn trung bình → chê, giảm xác suất chọn $a_2$!**).
   - *Tại sao phải trừ đi $V(s)$?* Vì nếu không trừ, nước dở `95 điểm` vẫn là số dương nên máy lại tưởng là nước hay và đi khuyến khích nó!

---

## 🌳 LEVEL 3: Deep Policy Gradients & PPO (Tuần 2)

### L3.1: Policy Gradient (REINFORCE) — Học Từ Điểm Thưởng
- **Điều kiện tiên quyết:** `L1.3`, `L1.4` (Cross-Entropy), `L2.2`.
- **Vấn đề:** Trong Supervised Learning (`L1.4`), ta có sẵn nhãn đúng để tính Cross-Entropy Loss $-\log p(\text{đúng})$. Trong RL, không ai chỉ cho bot từng nút bấm đúng — chỉ có điểm thưởng cuối ván!
- **Ý tưởng thiên tài (Policy Gradient):**
  1. Cho bot tự chơi 1 ván, ghi lại mọi hành động $a_t$ nó đã bấm và điểm lợi thế $A_t$ tương ứng.
  2. Coi hành động $a_t$ vừa bấm là "nhãn", tính $-\log \pi_\theta(a_t \mid s_t)$ (y hệt Cross-Entropy!), rồi **nhân thêm hệ số $A_t$**:
     $$\text{Loss} = -\log \pi_\theta(a_t \mid s_t) \cdot A_t$$
  - **Kiểm tra logic bằng dấu:**
    - Nếu $A_t > 0$ (nước đi **tốt**): giảm `Loss` $\iff$ tăng $\log \pi_\theta(a_t \mid s_t)$ $\iff$ **lần sau dễ bấm lại nút $a_t$ hơn!** ✅
    - Nếu $A_t < 0$ (nước đi **tệ**): dấu trừ gặp dấu trừ thành cộng $\implies$ giảm `Loss` $\iff$ **lần sau tránh bấm nút $a_t$!** ✅

---

### L3.2: Kiến Trúc Actor-Critic (Người Chơi & Giám Khảo)
- **Điều kiện tiên quyết:** `L2.2`, `L3.1`.
- Để tính được Advantage $A_t = G_t - V(s_t)$ (với $G_t$ là tổng điểm thực tế, đã định nghĩa ở `L2.1`), ta cần biết mức trung bình $V(s_t)$.
- **Actor-Critic** nuôi đồng thời **2 mạng Neural**:
  1. **Actor (Mạng Policy $\pi_\theta$):** "Người chơi" — trực tiếp chọn hành động.
  2. **Critic (Mạng Value $V_\phi$):** "Giám khảo" — chỉ làm 1 việc là đoán xem ở trạng thái $s_t$ trung bình sẽ kiếm được bao nhiêu điểm $V_\phi(s_t)$ (học bằng MSE Loss so với điểm thật).
- **Đánh đổi quan trọng:** Có Critic giúp tính $A_t$ mượt mà, ít nhiễu hơn hẳn; **nhưng phải tốn VRAM lưu và huấn luyện thêm nguyên 1 mạng Critic thứ hai!** *(Ghi nhớ điểm này cho GRPO ở Level 4!).*

---

### L3.3: PPO (Proximal Policy Optimization) — Giải Phẫu Cơ Chế Clipping
- **Điều kiện tiên quyết:** `L3.2`.

#### Tại sao Policy Gradient rất dễ "sập"?
Trong RL, dữ liệu huấn luyện do chính Policy hiện tại tự chơi sinh ra (pha Rollout) rồi mới đem vào cập nhật trọng số (pha Update). Giả sử trong một ván Mario ăn may, bot bấm nhảy liên tục và nhận được điểm lợi thế rất lớn; nếu bước cập nhật không có giới hạn, Policy mới $\pi_\theta$ có thể tăng vọt xác suất bấm nhảy lên 99%. Sang vòng chơi kế tiếp, chiến thuật cực đoan đó khiến bot nhảy xuống hố liên tục, sinh ra toàn dữ liệu thua cuộc và không bao giờ gượng dậy được nữa.

#### Giải pháp của PPO: Cắt ngưỡng tỷ lệ thay đổi (`clip`)
Đặt **tỷ lệ thay đổi xác suất** giữa Policy mới và Policy cũ là:
$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

Ban đầu Policy mới bằng Policy cũ nên $r_t = 1.0$. Nếu Policy mới tăng xác suất chọn $a_t$ lên gấp đôi thì $r_t = 2.0$, nghĩa là đã thay đổi quá đà. PPO quy định một **vùng an toàn** $[1-\epsilon,\; 1+\epsilon]$ (thường $\epsilon = 0.2$, tức **`[0.8, 1.2]`**, chỉ cho phép xác suất đổi tối đa $\pm 20\%$ trong 1 đợt cập nhật) bằng hàm `clamp` / `clip`:

$$L^{\text{CLIP}}(\theta) = \min\Big(r_t \cdot A_t,\; \text{clip}(r_t, 1-\epsilon, 1+\epsilon) \cdot A_t\Big)$$

> Chú thích ký hiệu
> - **$r_t(\theta)$**: tỷ lệ xác suất chọn hành động $a_t$ của Policy mới chia cho Policy cũ.
> - **$A_t$**: lợi thế (Advantage) của hành động $a_t$ so với mức trung bình.
> - **$\epsilon$** (*epsilon*): biên độ cắt ngưỡng, thường chọn $0.2$ để giữ tỷ lệ trong đoạn $[0.8, 1.2]$.

**Kiểm tra bằng số thật ở cả 2 trường hợp (cực kỳ rõ ràng!):**
1. **Nước đi TỐT ($A_t = +2.0$):** Máy muốn đẩy $r_t$ tăng lên càng cao càng tốt.
   - Khi $r_t = 1.1$ (trong vùng an toàn): $\min(2.2,\; 2.2) = 2.2$ → vẫn cho tăng tiếp ✅.
   - Khi $r_t = 1.5$ (vượt trần `1.2`!): `clip(1.5, 0.8, 1.2) = 1.2` $\implies \min(3.0,\; 2.4) = \mathbf{2.4}$ (đứng yên ở hằng số `2.4` → đạo hàm = **`0`** → **PPO phanh lại ngay!**).
2. **Nước đi TỆ ($A_t = -2.0$):** Máy muốn kéo $r_t$ giảm xuống càng thấp càng tốt.
   - Khi $r_t = 0.9$ (trong vùng an toàn): $\min(-1.8,\; -1.8) = -1.8$ → vẫn cho kéo giảm tiếp ✅.
   - Khi $r_t = 0.5$ (vượt sàn `0.8`!): `clip(0.5, 0.8, 1.2) = 0.8` $\implies \min(-1.0,\; -1.6) = \mathbf{-1.6}$ (đứng yên ở hằng số `-1.6` → đạo hàm = **`0`** → **PPO phanh lại ngay!**).

```python
# Toàn bộ PPO Policy Loss chỉ có đúng 4 dòng PyTorch!
ratio = torch.exp(new_log_probs - old_log_probs)     # e^(log(a) - log(b)) = a / b
surr1 = ratio * advantages
surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * advantages
policy_loss = -torch.min(surr1, surr2).mean()        # Dấu trừ vì optimizer đi tìm MIN
```

- **🔓 Checkpoint — Câu 8 (NLP/RL - Difficult):**
  > *In Reinforcement Learning, Proximal Policy Optimization (PPO) reduces training instability by:*  
  > **Đáp án D:** **Clipping policy updates that would move too far from the old policy.**

---

## 🚀 LEVEL 4: LLM Post-Training & Alignment (Tuần 3)

> **Điều kiện tiên quyết:** Đã học `Level 3` ở trên và `Level 3` của [01-nlp-and-llm](../01-nlp-and-llm/README.md).  
> **Quy đổi RL sang LLM trong 10 giây:**
> - **State ($s$):** Câu Prompt của user + các từ LLM đã viết ra.
> - **Action ($a$):** Chọn từ tiếp theo để viết.
> - **Policy ($\pi_\theta$):** Chính mô hình LLM.
> - **Reward ($r$):** Điểm chất lượng của cả câu trả lời.

### L4.1: Quy Trình 3 Bước (Base Model → SFT → Alignment)
1. **Base Model (Pre-trained):** Chỉ biết nối tiếp văn bản theo kiểu tự động điền; chưa biết làm trợ lý.
2. **SFT (Supervised Fine-Tuning):** Cho học trên hàng chục nghìn cặp `(Câu hỏi, Câu trả lời mẫu hay)` bằng Cross-Entropy → biết cách hội thoại.
3. **Alignment (RLHF / DPO / GRPO):** Dạy mô hình phân biệt câu trả lời *tốt hơn vs tệ hơn*, trung thực hơn, hoặc tự rèn kỹ năng giải Toán/Code!

---

### L4.2: RLHF Với PPO — Tại Sao Ngốn 4 Mô Hình Trên GPU?
- **Điều kiện tiên quyết:** `L3.3`, `L4.1`.
- **Cách làm RLHF cổ điển (tạo ra ChatGPT đời đầu):**
  1. Thu thập dữ liệu con người so sánh: với câu hỏi $x$, câu trả lời $y_w$ (**winner** — hay hơn) thắng câu $y_l$ (**loser** — dở hơn).
  2. Train 1 **Reward Model** chấm điểm mọi câu trả lời.
  3. Dùng **PPO** cho LLM tự trả lời, nhận điểm từ Reward Model, đồng thời phạt nếu LLM lệch quá xa bản sao gốc **Reference Model ($\pi_{\text{ref}}$)** (để tránh "lách luật" nói nhảm ăn điểm ảo).
- **Nỗi đau chí mạng về VRAM:** Để chạy RLHF-PPO cho một LLM **7B** (chỉ riêng trọng số FP16 đã là 14 GB mỗi bản), GPU phải gánh cùng lúc **4 mô hình 7B**:
  1. **Policy (Actor, 7B — Trainable):** ~112 GB (gồm weights + gradients + Adam states).
  2. **Critic / Value Model (7B — Trainable):** thêm ~112 GB nữa! *(Ghi nhớ con số này cho GRPO ở `L4.4`).*
  3. **Reward Model (7B — Frozen):** ~14 GB.
  4. **Reference Model (7B — Frozen):** ~14 GB.

Tổng cộng chỉ riêng bộ nhớ tĩnh cho 4 mô hình đã chạm ngưỡng ~250 GB VRAM (chưa tính activations), buộc phải dùng cả cụm nhiều GPU 80 GB. Chính nút thắt này là lý do hai giải pháp gọn hơn là DPO và GRPO ra đời ngay sau đó.

---

### L4.3: DPO (Direct Preference Optimization) — Đơn Giản Hóa Tối Đa
- **Điều kiện tiên quyết:** `L4.2`.
- **Ý tưởng đột phá (2023):** Thay vì phải train Reward Model riêng + nuôi Critic + chạy vòng lặp RL phức tạp, **DPO** chứng minh toán học rằng ta có thể dạy LLM **trực tiếp** ngay trên các cặp dữ liệu so sánh `(x, y_w, y_l)`!
- **Công thức DPO (chỉ cần đúng 2 mô hình: Policy $\pi_\theta$ trainable và Reference $\pi_{\text{ref}}$ frozen):**
  $$\mathcal{L}_{\text{DPO}} = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)$$

  > Chú thích ký hiệu
  > - **$x$**: câu hỏi (prompt) đầu vào.
  > - **$y_w$** (*winner*): câu trả lời hay hơn được con người chọn.
  > - **$y_l$** (*loser*): câu trả lời dở hơn bị loại.
  > - **$\pi_\theta$**: mô hình LLM đang huấn luyện.
  > - **$\pi_{\text{ref}}$**: bản sao đóng băng của mô hình gốc (sau SFT) dùng làm mỏ neo để không bị lệch quá xa.
  > - **$\beta$** (*beta*): hệ số phạt độ lệch so với $\pi_{\text{ref}}$ (thường từ `0.1` đến `0.5`).
  > - **$\sigma$**: hàm Sigmoid ép giá trị về khoảng $(0, 1)$.

  Hiểu một cách trực quan, cụm thứ nhất đo mức độ ưu tiên của mô hình mới cho câu hay ($y_w$) so với bản gốc, cụm thứ hai đo mức độ ưu tiên cho câu dở ($y_l$). Hàm Loss kéo khoảng cách giữa câu hay và câu dở ngày càng rộng ra mà không cần train Reward Model hay nuôi Critic Model, giảm số mô hình trên GPU từ 4 xuống còn 2 (nếu kết hợp thêm LoRA ở `01-nlp-and-llm`, ta có thể chạy DPO cho model 7B ngay trên 1 GPU 24 GB).

- **🔓 Checkpoint — Câu 3 (NLP - Standard):**
  > *In Direct Preference Optimization (DPO), the model is trained primarily to:*  
  > **Đáp án A:** **Adjust relative likelihoods of preferred vs. dispreferred responses using preference pairs under a reference constraint.**

---

### L4.4: GRPO (Group-Relative Policy Optimization) — Xóa Sổ Critic Model
- **Điều kiện tiên quyết:** `L3.2`, `L3.3`, `L4.2`.
- **Bối cảnh (DeepSeek-R1):** Với Toán và Code (chấm đúng/sai tự động bằng trình biên dịch/đáp số), ta muốn dùng RL online giống PPO để mô hình tự khám phá cách suy luận, **nhưng không muốn tốn 50% VRAM nuôi Critic Model khổng lồ!**
- **Mẹo cực thông minh của GRPO:**
  - Nhớ lại mục đích duy nhất của Critic Model trong PPO là ước lượng *điểm trung bình $V(s)$* để tính Advantage $A = r - V(s)$.
  - **GRPO xóa bỏ hoàn toàn Critic Model!** Thay vào đó, với mỗi câu hỏi $x$:
    1. Cho LLM sinh ra **1 nhóm gồm $G$ câu trả lời khác nhau** (ví dụ $G = 4$ câu).
    2. Chấm điểm từng câu: ví dụ `[1, 1, 0, 0]` (`1` = giải đúng, `0` = giải sai).
    3. Lấy luôn **trung bình (`mean`) và độ lệch chuẩn (`std`) của chính nhóm 4 câu đó** làm mốc so sánh để tính Advantage:
       $$A_i = \frac{r_i - \text{mean}}{\text{std}}$$
       - Ở ví dụ trên: `mean = 0.5`, `std = 0.5`.
       - Hai câu đúng: $A_i = \frac{1 - 0.5}{0.5} = \mathbf{+1.0}$ (đẩy xác suất lên bằng PPO clip).
       - Hai câu sai: $A_i = \frac{0 - 0.5}{0.5} = \mathbf{-1.0}$ (kéo xác suất xuống bằng PPO clip).
- **Bảng tổng kết nhớ suốt đời:**

| Thuật toán | Cần Reward Model? | Cần Critic Model? | Cách tính Advantage / Mục tiêu |
| :--- | :---: | :---: | :--- |
| **RLHF (PPO)** | Có | **Có (rất tốn VRAM)** | Dùng mạng Critic riêng ước lượng $V(s)$ |
| **DPO** | Không | Không | Tối ưu trực tiếp cặp $(y_w, y_l)$ so với $\pi_{\text{ref}}$ |
| **GRPO** | Tùy chọn (Verifier) | **Không (tiết kiệm lớn VRAM)** | Chuẩn hóa điểm tương đối ngay trong nhóm $G$ câu trả lời |

- **🔓 Checkpoint — Câu 7 (NLP - Difficult):**
  > *Compared to PPO, Group-Relative Policy Optimization (GRPO) reduces training memory by:*  
  > **Đáp án C:** **Removing the need for a separate critic model.**

---

## 🧪 Mini-Lab Tổng Kết Nhánh 2

1. **Lab Level 3 (PPO):** Chạy [CleanRL `ppo.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py) trên game `CartPole-v1` (giữ thăng bằng cây gậy), thử đổi `clip_coef` từ `0.2` lên `100.0` (tắt clipping) để thấy đường cong học bị rung lắc và sập như thế nào.
2. **Lab Level 4:** Đọc hàm `compute_loss` trong `DPOTrainer` và `GRPOTrainer` của [Hugging Face TRL](https://github.com/huggingface/trl) — bạn sẽ hiểu từng dòng code một!
