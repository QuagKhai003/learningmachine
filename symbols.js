/* =========================================================
   Learning Machine — Deep-Dive Symbol Dictionary
   Explains what each math symbol REALLY is in memory (shape),
   how it is computed with concrete numbers, and how it is used.
   ========================================================= */

window.SYMBOL_GLOSSARY = [
  /* ---------- 00. FOUNDATIONS ---------- */
  {
    id: "w_weight",
    symbol: "w, W",
    name: "Trọng số (Weight / Ma trận trọng số)",
    module: "00-foundations",
    section: "l1-2",
    moduleLabel: "00. Foundations • L1.2",
    matchKeys: ["w", "W", "w_1", "w_2", "W_1", "W_2", "W_h", "W_x", "W_0"],
    hoverSummary: "Các con số có thể vặn chỉnh trong quá trình huấn luyện để mạng ghi nhớ tri thức.",
    whatIsIt:
      "Trong ví dụ nhỏ 1 biến, $w$ chỉ là 1 con số thực (ví dụ `2.5`). Nhưng trong mạng Neural thật, $W$ là một **ma trận hàng triệu con số thực** (ví dụ lớp Linear từ 512 chiều sang 1024 chiều có `shape = (512, 1024)` = 524,288 con số). Chính những con số này là thứ được lưu vào file `.safetensors` nặng hàng chục GB khi bạn tải một mô hình AI về máy.",
    howCalculated:
      "Lúc mới khởi tạo, $W$ là các số ngẫu nhiên nhỏ (như `0.02`, `-0.05`). Sau mỗi lần mạng đoán sai, thuật toán Backpropagation tính ra hướng vặn $g = \\frac{\\partial L}{\\partial w}$, rồi Optimizer cập nhật từng con số: nếu $w = 2.0$, $g = -4.0$, $\\text{lr} = 0.1$ thì $w_{\\text{new}} = 2.0 - 0.1 \\cdot (-4.0) = 2.4$.",
    howUsed:
      "Khi chạy xuôi (Forward), đầu vào $x$ nhân với $W$ để trích xuất đặc trưng quan trọng (trọng số dương lớn nghĩa là khuếch đại đặc trưng đó, gần 0 nghĩa là phớt lờ). Trong RNN, $W_h$ là ma trận nhân với ký ức cũ còn $W_x$ là ma trận nhân với từ mới; trong LoRA, $W_0$ là ma trận gốc bị đóng băng."
  },
  {
    id: "b_bias",
    symbol: "b",
    name: "Độ lệch (Bias)",
    module: "00-foundations",
    section: "l1-2",
    moduleLabel: "00. Foundations • L1.2",
    matchKeys: ["b", "b_1", "b_2"],
    hoverSummary: "Hằng số cộng thêm vào đầu ra của lớp Linear để dịch chuyển ngưỡng kích hoạt.",
    whatIsIt:
      "Nếu một lớp Linear xuất ra `128` đặc trưng thì $b$ là một mảng 1 chiều `shape = (128,)`, mỗi phần tử ứng với 1 neuron. Nó giống như mức giá khởi điểm (giá mở cửa) của taxi trước khi tính tiền theo số km.",
    howCalculated:
      "Giống $w$, $b$ được khởi tạo gần 0 và tự học qua Backpropagation. Nếu đầu vào $x = 0$ nhưng đầu ra thực tế cần bằng `5`, mạng chỉ việc học $b = 5$ thay vì bất lực vì $w \\cdot 0$ luôn bằng `0`.",
    howUsed:
      "Trong phép tính $z = W x + b$, $b$ giúp đường thẳng phân chia không bị ép phải đi qua gốc tọa độ `(0, 0)`, giúp mạng linh hoạt hơn rất nhiều khi khớp dữ liệu."
  },
  {
    id: "z_logit",
    symbol: "z",
    name: "Logit (Điểm số thô trước Softmax)",
    module: "00-foundations",
    section: "l1-4",
    moduleLabel: "00. Foundations • L1.4",
    matchKeys: ["z", "z_i", "z_1", "z_2"],
    hoverSummary: "Điểm số tự do từ âm vô cực đến dương vô cực do lớp Linear cuối cùng xuất ra.",
    whatIsIt:
      "Không phải xác suất phần trăm! $z$ là một mảng số thực thô có độ dài đúng bằng số lớp cần đoán (ví dụ đoán 3 con vật thì `shape = (3,)`, như `[2.0, 1.0, 0.1]`; với LLM có 128,000 từ thì `shape = (128000,)`). Giá trị trong $z$ có thể âm hoặc rất lớn.",
    howCalculated:
      "Lớp cuối cùng của mạng lấy vector đặc trưng ẩn $h$ nhân với ma trận trọng số cuối rồi cộng bias: $z = W_{\\text{out}} h + b_{\\text{out}}$. Ví dụ nếu đặc trưng \"có ria + tai nhọn\" khớp mạnh với hàng trọng số của lớp Mèo, ô $z_{\\text{Mèo}}$ sẽ vọt lên `4.2`, còn ô $z_{\\text{Xe}}$ chỉ là `-1.5`.",
    howUsed:
      "Điểm thô $z$ được đưa thẳng vào hàm **Softmax** để chuyển thành xác suất phần trăm $p$ (cộng lại bằng 100%). Trong hàm Cross-Entropy, đạo hàm theo $z$ rút gọn cực đẹp thành $p - y$."
  },
  {
    id: "p_prob",
    symbol: "p, p_i",
    name: "Xác suất dự đoán (Probability sau Softmax)",
    module: "00-foundations",
    section: "l1-4",
    moduleLabel: "00. Foundations • L1.4",
    matchKeys: ["p", "p_i", "p_1", "p_2", "p_true"],
    hoverSummary: "Tỷ lệ phần trăm từ 0 đến 1 biểu thị mức độ tự tin của mô hình cho từng lựa chọn.",
    whatIsIt:
      "Là một mảng số thực cùng kích thước với Logit $z$, nhưng mọi phần tử đều nằm trong khoảng $(0, 1)$ và **cộng tất cả lại bằng đúng `1.0` (100%)**. Ví dụ `[0.70, 0.25, 0.05]` nghĩa là 70% Mèo, 25% Chó, 5% Chim.",
    howCalculated:
      "Đi qua hàm Softmax: $p_i = \\frac{e^{z_i}}{\\sum_j e^{z_j}}$. Với $z = [2.0, 1.0, 0.1]$, ta lấy $e^2 \\approx 7.39$, $e^1 \\approx 2.72$, $e^{0.1} \\approx 1.11$ (tổng `11.22`), rồi chia từng số cho tổng sẽ ra `[0.66, 0.24, 0.10]`.",
    howUsed:
      "Trong pha Training, $p$ được so với nhãn thật $y$ bằng Cross-Entropy Loss để chấm điểm phạt. Trong pha Inference (như ChatGPT gõ chữ), mô hình bốc ngẫu nhiên từ tiếp theo dựa trên bảng xác suất $p$ này."
  },
  {
    id: "L_loss",
    symbol: "L, \\mathcal{L}",
    name: "Hàm mất mát (Loss)",
    module: "00-foundations",
    section: "l1-3",
    moduleLabel: "00. Foundations • L1.3",
    matchKeys: ["L", "\\mathcal{L}", "L_{\\text{total}}", "L_{\\text{CE}}"],
    hoverSummary: "Một con số duy nhất chấm điểm mức độ đoán sai của mô hình trên dữ liệu hiện tại.",
    whatIsIt:
      "Khác với $W$ hay $h_t$ (là mảng nhiều số), Loss $L$ **luôn là đúng 1 con số thực duy nhất (scalar, `shape = ()`)** và luôn $\\ge 0$. Số $L$ càng lớn nghĩa là mô hình đoán càng tệ; $L \\to 0$ nghĩa là đoán gần như trùng khớp đáp án.",
    howCalculated:
      "Tùy bài toán: nếu đoán giá nhà (số liên tục) ta dùng MSE $L = (y - \\hat{y})^2$; nếu phân loại hoặc đoán từ tiếp theo ta dùng Cross-Entropy $L = -\\ln(p_{\\text{đúng}})$. Ví dụ mô hình chỉ tự tin `50%` vào đáp án đúng thì $L = -\\ln(0.5) \\approx 0.69$; nếu tự tin `99%` thì $L \\approx 0.01$.",
    howUsed:
      "Loss là điểm khởi phát của toàn bộ quá trình Backpropagation (`loss.backward()`). Mạng không tự biết đúng hay sai — nó chỉ cố gắng tìm cách vặn các trọng số $w$ sao cho con số $L$ này nhỏ dần sau từng bước."
  },
  {
    id: "g_grad",
    symbol: "g, \\frac{\\partial L}{\\partial w}",
    name: "Đạo hàm riêng / Gradient",
    module: "00-foundations",
    section: "l0-3",
    moduleLabel: "00. Foundations • L0.3",
    matchKeys: ["g", "\\nabla L", "\\frac{\\partial L}{\\partial w}", "\\frac{\\partial L}{\\partial z}"],
    hoverSummary: "Kim chỉ nam cho biết nếu nhích trọng số tăng thêm một chút thì Loss sẽ tăng hay giảm.",
    whatIsIt:
      "Mỗi trọng số $w$ đều có một con số gradient $g$ đi kèm, nên mảng gradient của ma trận $W$ có **cùng `shape` y hệt $W$**. Dấu của $g$ cho biết hướng vặn, còn độ lớn của $g$ cho biết độ dốc (vặn mạnh hay nhẹ).",
    howCalculated:
      "Tính bằng Quy tắc dây chuyền (Chain Rule) chạy ngược từ Loss $L$ về từng lớp. Nếu tăng $w$ thêm `0.01` làm Loss giảm `0.04` thì $g = \\frac{-0.04}{0.01} = -4.0$.",
    howUsed:
      "Optimizer dùng $g$ để cập nhật trọng số theo chiều ngược dấu: $w \\leftarrow w - \\text{lr} \\cdot g$. Khi $g = -4.0$ (âm), dấu trừ gặp dấu trừ thành cộng nên máy sẽ **tăng** $w$ lên để kéo Loss xuống."
  },
  {
    id: "lr_lambda",
    symbol: "\\text{lr}, \\lambda",
    name: "Learning Rate & Hệ số Weight Decay",
    module: "00-foundations",
    section: "l1-5",
    moduleLabel: "00. Foundations • L1.5",
    matchKeys: ["\\text{lr}", "\\eta", "\\lambda"],
    hoverSummary: "Hai siêu tham số do kỹ sư đặt trước để kiểm soát tốc độ học và chống trọng số phình to.",
    whatIsIt:
      "Cả hai đều là các hằng số thực dương rất nhỏ (scalar) do người huấn luyện cấu hình (hyperparameter), không phải trọng số mạng tự học. Ví dụ thường dùng $\\text{lr} = 3 \\times 10^{-4}$ và $\\lambda = 0.01$.",
    howCalculated:
      "Trong bước cập nhật có Weight Decay: $w \\leftarrow w - \\text{lr} \\cdot (g + 2\\lambda w)$. Nếu `lr` quá lớn (như `1.0`), mỗi bước nhảy quá đà làm Loss văng tung tóe; nếu `lr` quá nhỏ (`1e-8`), mạng học cả tuần không nhích.",
    howUsed:
      "Hệ số $\\lambda$ kéo nhẹ mọi trọng số về gần `0` ở mỗi bước, ngăn mô hình đẩy trọng số lên quá lớn để học vẹt dữ liệu huấn luyện (Overfitting)."
  },

  /* ---------- 01. NLP & LLM ---------- */
  {
    id: "h_t",
    symbol: "h_t, h_{t-1}",
    name: "Trạng thái ẩn (Hidden State trong RNN / LSTM)",
    module: "01-nlp-and-llm",
    section: "l2-2",
    moduleLabel: "01. NLP & LLM • L2.2",
    matchKeys: ["h_t", "h_{t-1}", "h"],
    hoverSummary: "Bản ghi chú tóm tắt ngữ cảnh câu đến từ thứ t — thực tế là một vector hàng trăm số, không chỉ 1 số.",
    whatIsIt:
      "Trong ví dụ tính tay ở bài `L2.2`, ta cố tình rút gọn $h_t$ thành **1 con số duy nhất** (như `0.8`) để bạn thấy rõ phép nhân và hàm $\\tanh$ mà không bị ngợp. Nhưng trong một mạng RNN/LSTM thật, $h_t$ là một **vector gồm hàng trăm con số thực** (ví dụ `shape = (512,)`). Hãy tưởng tượng 512 con số đó giống như 512 ô ghi chú nhỏ: ô số 1 âm thầm ghi nhớ chủ ngữ là số ít hay số nhiều, ô số 2 ghi nhớ thì quá khứ hay hiện tại, ô số 3 ghi nhớ sắc thái vui hay buồn...",
    howCalculated:
      "Xét ví dụ vector 2 chiều cho câu `\"Mèo ngủ\"`. Trước khi đọc gì cả, bộ nhớ ban đầu $h_0 = [0.0, 0.0]$. Bước $t = 1$, đọc từ `\"Mèo\"` ($x_1 = [1.0, 0.2]$), mạng trộn $h_0$ với $x_1$ qua công thức $h_1 = \\tanh(W_h h_0 + W_x x_1 + b)$ để ra $h_1 = [0.76, 0.15]$ (bây giờ $h_1$ đang mang thông tin \"có con mèo\"). Sang bước $t = 2$, đọc từ `\"ngủ\"` ($x_2$), mạng lấy chính $h_1$ đó làm $h_{t-1}$ rồi trộn với $x_2$ để sinh ra $h_2 = [0.60, -0.82]$ (mang ngữ cảnh cả cụm \"mèo đang ngủ\").",
    howUsed:
      "$h_t$ làm hai việc cùng lúc: (1) truyền sang bước $t + 1$ làm bộ nhớ đầu vào $h_{t-1}$ cho từ kế tiếp; và (2) được đẩy vào lớp Linear cuối + Softmax ($z = W_{\\text{out}} h_t + b$) để dự đoán từ tiếp theo trong câu hoặc phân loại cảm xúc của cả đoạn văn."
  },
  {
    id: "x_t",
    symbol: "x_t, x",
    name: "Vector đầu vào tại bước t (Input Embedding)",
    module: "01-nlp-and-llm",
    section: "l2-1",
    moduleLabel: "01. NLP & LLM • L2.1",
    matchKeys: ["x_t", "x"],
    hoverSummary: "Mảng số thực đại diện cho từ thứ t sau khi tra bảng Embedding.",
    whatIsIt:
      "Là một vector 1 chiều `shape = (d,)` (ví dụ 768 hoặc 4096 số thực) lấy ra từ bảng Embedding `E` ứng với ID của từ thứ $t$. Trong câu `\"Mèo ăn cá\"`, $x_1$ là vector của `\"Mèo\"`, $x_2$ là vector của `\"ăn\"`, $x_3$ là vector của `\"cá\"`.",
    howCalculated:
      "Không tính bằng công thức phức tạp mà chỉ là phép tra bảng mảng `E[token_id]` (giống `array[12]` trong JavaScript/Python). Ban đầu các số trong bảng `E` là ngẫu nhiên, sau đó được cập nhật dần bằng Backpropagation.",
    howUsed:
      "Là nguyên liệu thô đưa vào mạng ở bước $t$. Trong RNN, $x_t$ được nhân với $W_x$ để nạp thông tin mới vào trạng thái ẩn $h_t$; trong Transformer, toàn bộ các $x_t$ được xếp thành ma trận $X$ rồi nhân để tạo $Q, K, V$."
  },
  {
    id: "c_t",
    symbol: "c_t, c_{t-1}",
    name: "Cell State (Bộ nhớ dài hạn trong LSTM)",
    module: "01-nlp-and-llm",
    section: "l2-2",
    moduleLabel: "01. NLP & LLM • L2.2",
    matchKeys: ["c_t", "c_{t-1}", "\\tilde{c}_t"],
    hoverSummary: "Băng chuyền trí nhớ chạy thẳng xuyên suốt câu giúp LSTM không quên thông tin từ 100 từ trước.",
    whatIsIt:
      "Cũng là một vector cùng kích thước với $h_t$ (ví dụ `shape = (512,)`), nhưng nằm tách riêng bên trong ô LSTM. Nếu $h_t$ là \"lời phát biểu ra ngoài\" ở mỗi bước thì $c_t$ là \"cuốn sổ ghi chép nội bộ\" chỉ cập nhật bằng phép cộng/trừ nhẹ nhàng chứ không bị bóp méo liên tục qua hàm $\\tanh$ như RNN.",
    howCalculated:
      "Tính bằng phép cộng tuyến tính $c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t$. Chẳng hạn một ô trong $c_{t-1}$ đang lưu `2.0` (ghi nhớ chủ ngữ số ít). Khi đọc qua 20 từ mệnh đề phụ không liên quan, cổng quên đặt $f_t = 0.99$ và cổng ghi đặt $i_t = 0.01$, nên $c_t = 0.99 \\cdot 2.0 + 0.01 \\cdot 0.5 = 1.985$ — ký ức gần như nguyên vẹn.",
    howUsed:
      "Truyền thẳng sang bước $t+1$ để bảo toàn ngữ cảnh dài, đồng thời tạo ra đường cao tốc giúp gradient chảy ngược qua hàng trăm bước mà không bị triệt tiêu (Vanishing Gradient)."
  },
  {
    id: "gates_fio",
    symbol: "f_t, i_t, o_t",
    name: "Ba cổng điều tiết (Forget / Input / Output Gate)",
    module: "01-nlp-and-llm",
    section: "l2-2",
    moduleLabel: "01. NLP & LLM • L2.2",
    matchKeys: ["f_t", "i_t", "o_t"],
    hoverSummary: "Ba mảng van điều chỉnh chứa các số từ 0 đến 1 quyết định quên gì, ghi gì và xuất gì.",
    whatIsIt:
      "Mỗi cổng ($f_t, i_t, o_t$) là một vector cùng `shape` với $h_t$ (ví dụ `512` số), nhưng nhờ đi qua hàm Sigmoid $\\sigma$ nên **mọi phần tử đều nằm gọn trong khoảng `(0, 1)`**. Số `0.99` giống như mở van 99%, còn `0.01` giống như khóa van 99%.",
    howCalculated:
      "Mỗi cổng đều là một lớp Linear nhỏ nhìn vào từ hiện tại $x_t$ và bộ nhớ cũ $h_{t-1}$ rồi qua Sigmoid: ví dụ $f_t = \\sigma(W_f [h_{t-1}, x_t] + b_f)$. Mạng tự học cách đóng/mở van dựa trên ngữ cảnh (ví dụ gặp dấu chấm hết câu `.` thì $f_t \\to 0$ để xóa bớt chủ ngữ câu cũ).",
    howUsed:
      "Nhân từng phần tử ($\\odot$) với bộ nhớ: $f_t$ điều khiển mức giữ ký ức cũ $c_{t-1}$, $i_t$ điều khiển mức nạp thông tin mới $\\tilde{c}_t$, và $o_t$ lọc từ $c_t$ phần nào cần phát ra thành $h_t$."
  },
  {
    id: "tanh_sigmoid",
    symbol: "\\tanh, \\sigma",
    name: "Hàm kích hoạt Tanh & Sigmoid",
    module: "01-nlp-and-llm",
    section: "l2-2",
    moduleLabel: "01. NLP & LLM • L2.2",
    matchKeys: ["\\tanh", "\\sigma"],
    hoverSummary: "Hai hàm nén số thực về khoảng (-1, 1) cho dữ liệu và (0, 1) cho tỷ lệ/van cổng.",
    whatIsIt:
      "Cả hai đều là hàm toán học áp dụng độc lập lên từng con số trong mảng (không làm đổi `shape`). $\\tanh(x)$ nén mọi số về $(-1, +1)$ (có âm có dương, đối xứng quanh 0); còn Sigmoid $\\sigma(x) = \\frac{1}{1 + e^{-x}}$ nén về $(0, 1)$ (giống tỷ lệ phần trăm 0% đến 100%).",
    howCalculated:
      "Với đầu vào `0`: $\\tanh(0) = 0$, $\\sigma(0) = 0.5$. Với đầu vào lớn `+5`: $\\tanh(5) \\approx 0.9999$, $\\sigma(5) \\approx 0.993$. Với đầu vào âm `-5`: $\\tanh(-5) \\approx -0.9999$, $\\sigma(-5) \\approx 0.007$.",
    howUsed:
      "$\\tanh$ dùng để giữ giá trị trạng thái ẩn $h_t$ không bùng nổ lên vô cực qua nhiều bước; $\\sigma$ dùng làm cổng đóng/mở (trong LSTM), phân loại nhị phân (0 hoặc 1), và trong công thức DPO."
  },
  {
    id: "qkv",
    symbol: "Q, K, V",
    name: "Query, Key, Value trong Self-Attention",
    module: "01-nlp-and-llm",
    section: "l3-1",
    moduleLabel: "01. NLP & LLM • L3.1",
    matchKeys: ["Q", "K", "V"],
    hoverSummary: "Ba góc nhìn tạo ra từ cùng một câu văn để các từ tự tìm kiếm và trộn thông tin với nhau.",
    whatIsIt:
      "Với một câu dài $T$ từ (ví dụ $T = 4$ từ) và kích thước mỗi đầu $d_k = 64$, cả ba đều là ma trận `shape = (4, 64)` — mỗi hàng ứng với 1 từ trong câu. Khác nhau ở vai trò: $Q$ là câu hỏi từ đó muốn tìm, $K$ là nhãn để từ khác đối chiếu, $V$ là nội dung thực sự sẽ được lấy ra nếu khớp.",
    howCalculated:
      "Lấy ma trận đầu vào $X$ nhân với ba ma trận trọng số học được khác nhau: $Q = X W_Q$, $K = X W_K$, $V = X W_V$. Nhờ ba ma trận trọng số riêng, cùng một từ `\"mèo\"` sẽ có vector đi tìm ($q$) khác với vector nhãn giới thiệu ($k$) và vector nội dung ($v$).",
    howUsed:
      "$Q$ nhân với $K^T$ để đo độ khớp giữa mọi cặp từ (ra bảng điểm `4 × 4`), qua chia $\\sqrt{d_k}$ và Softmax thành tỷ lệ phần trăm, rồi nhân với $V$ để tổng hợp thành vector ngữ cảnh mới cho từng từ."
  },
  {
    id: "d_k",
    symbol: "d_k, T",
    name: "Chiều mỗi đầu Attention (d_k) & Độ dài câu (T)",
    module: "01-nlp-and-llm",
    section: "l3-1",
    moduleLabel: "01. NLP & LLM • L3.1",
    matchKeys: ["d_k", "T"],
    hoverSummary: "Hai kích thước cốt lõi định hình mọi ma trận trong Transformer và quyết định chi phí O(T²).",
    whatIsIt:
      "$T$ là số lượng token trong đoạn văn bản đầu vào (ví dụ câu 4 từ thì $T = 4$, ngữ cảnh dài thì $T = 128,000$). $d_k$ là số chiều của mỗi vector Query/Key trong 1 đầu Attention (thường là `64` hoặc `128`, ví dụ mô hình 512 chiều chia làm 8 đầu thì $d_k = 512 / 8 = 64$).",
    howCalculated:
      "Cả hai là số nguyên dương cố định theo cấu trúc kiến trúc và độ dài prompt. Khi tính $Q K^T$, ta nhân `(T, d_k)` với `(d_k, T)` ra bảng tương tác `T × T` (chi phí tỷ lệ với $T^2$), và ta chia điểm cho $\\sqrt{d_k}$ (với $d_k = 64$ thì chia cho `8`) để chống Softmax bão hòa.",
    howUsed:
      "Là hai con số cần kiểm tra đầu tiên khi debug `shape` trong PyTorch hoặc ước lượng VRAM khi chạy LLM ngữ cảnh dài."
  },
  {
    id: "lora_ab",
    symbol: "A, B, r, \\alpha",
    name: "Cặp ma trận hạng thấp LoRA",
    module: "01-nlp-and-llm",
    section: "l4-2",
    moduleLabel: "01. NLP & LLM • L4.2",
    matchKeys: ["A, B", "A", "B", "r", "\\alpha"],
    hoverSummary: "Hai tấm ma trận siêu mỏng gắn song song vào trọng số gốc để fine-tune LLM với VRAM cực nhỏ.",
    whatIsIt:
      "Thay vì sửa trực tiếp ma trận vuông khổng lồ $W_0$ `shape = (4096, 4096)` (16.7 triệu số), LoRA tách phần thay đổi thành 2 tấm mỏng: $A$ có `shape = (r, 4096)` và $B$ có `shape = (4096, r)`, với hạng $r$ rất nhỏ (như `r = 8`). Tổng tham số chỉ còn `65,536` (nhỏ hơn 256 lần).",
    howCalculated:
      "Lúc bắt đầu train, $A$ khởi tạo ngẫu nhiên còn $B$ khởi tạo toàn số `0` nên $\\frac{\\alpha}{r} B A = 0$ (mô hình xuất phát y hệt bản gốc). Trong lúc train, chỉ $A$ và $B$ nhận gradient và lưu trạng thái Adam; $\\alpha$ (thường chọn $\\alpha = 2r$) giúp giữ độ lớn bước học ổn định.",
    howUsed:
      "Sau khi fine-tune xong (ví dụ cho chatbot y tế), ta chỉ cần lưu file adapter $A, B$ nặng vài chục MB thay vì cả model 14 GB, hoặc cộng gộp hẳn $W_{\\text{merged}} = W_0 + \\frac{\\alpha}{r} B A$ để chạy Inference không hề tốn thêm độ trễ."
  },

  /* ---------- 02. RL & ALIGNMENT ---------- */
  {
    id: "policy_pi",
    symbol: "\\pi_\\theta, \\pi_{\\text{ref}}",
    name: "Policy & Reference Model",
    module: "02-rl-and-alignment",
    section: "l2-1",
    moduleLabel: "02. RL & Alignment • L2.1",
    matchKeys: ["\\pi_\\theta", "\\pi_{\\text{ref}}"],
    hoverSummary: "Bộ não ra quyết định (đang học) và bản sao gốc đóng băng dùng làm mỏ neo chống nói nhảm.",
    whatIsIt:
      "$\\pi_\\theta(a \\mid s)$ không phải một biến số mà là **cả một mạng Neural có bộ trọng số $\\theta$** nhận trạng thái $s$ và xuất ra bảng xác suất chọn từng hành động $a$. Trong LLM Alignment, $\\pi_\\theta$ chính là mô hình LLM đang fine-tune, còn $\\pi_{\\text{ref}}$ là một bản sao đóng băng chụp lại từ ngay trước khi chạy RLHF/DPO.",
    howCalculated:
      "Đưa prompt $x$ vào mạng LLM, lớp Softmax cuối trả về xác suất của từng token trong câu trả lời $y$; nhân (hoặc cộng log) các xác suất đó lại ta được $\\pi_\\theta(y \\mid x)$.",
    howUsed:
      "$\\pi_\\theta$ được cập nhật liên tục để kiếm điểm thưởng cao hơn, còn $\\pi_{\\text{ref}}$ đứng làm thước đo neo giữ: nếu $\\pi_\\theta$ lệch quá xa $\\pi_{\\text{ref}}$ (ví dụ lặp từ vô nghĩa để lách luật ăn điểm Reward Model), hàm Loss sẽ phạt ngay lập tức."
  },
  {
    id: "return_gamma",
    symbol: "G_t, \\gamma",
    name: "Return (Tổng điểm tương lai) & Hệ số chiết khấu",
    module: "02-rl-and-alignment",
    section: "l2-1",
    moduleLabel: "02. RL & Alignment • L2.1",
    matchKeys: ["G_t", "\\gamma", "r_t"],
    hoverSummary: "Tổng điểm thưởng từ bước t đến hết ván, có giảm nhẹ điểm ở tương lai xa bằng gamma.",
    whatIsIt:
      "$G_t$ là một con số thực (scalar) đo tổng giá trị thực tế mà agent thu về kể từ bước $t$ trở đi; $\\gamma$ (thường `0.9` đến `0.99`) là hằng số chiết khấu. Nếu $\\gamma = 0$, bot chỉ nhìn lợi ích trước mắt; nếu $\\gamma = 0.99$, bot biết hy sinh ngắn hạn để thắng cuối ván.",
    howCalculated:
      "Tính ngược từ cuối ván về đầu ván: $G_t = r_t + \\gamma G_{t+1}$. Ví dụ ván 3 bước có điểm `[0, 0, 10]` và $\\gamma = 0.9$: bước 2 được `10`, bước 1 được `0 + 0.9 × 10 = 9.0`, bước 0 được `0 + 0.9 × 9.0 = 8.1`.",
    howUsed:
      "Là mục tiêu để mạng Critic học đoán mức điểm trung bình $V(s_t)$, và là cơ sở tính Advantage $A_t = G_t - V(s_t)$ để khen hay chê hành động ở bước $t$."
  },
  {
    id: "v_q_a",
    symbol: "V(s), Q(s,a), A_t",
    name: "Value Function & Advantage (Lợi thế)",
    module: "02-rl-and-alignment",
    section: "l2-2",
    moduleLabel: "02. RL & Alignment • L2.2",
    matchKeys: ["V(s)", "Q(s,a)", "A_t", "A_i"],
    hoverSummary: "Mức điểm trung bình của thế trận V(s) và phần hơn/kém trung bình A_t của nước đi vừa chọn.",
    whatIsIt:
      "Cả ba đều là các con số thực (scalar) tại mỗi bước $t$. $V(s)$ đánh giá cả thế trận $s$, $Q(s,a)$ đánh giá riêng hành động $a$ tại thế trận $s$, còn Advantage $A_t = Q(s,a) - V(s)$ là phần chênh lệch (dương là tốt hơn trung bình, âm là tệ hơn trung bình).",
    howCalculated:
      "Nếu ở thế cờ đó trung bình kiếm được `100` điểm ($V(s) = 100$) mà nước đi $a_1$ mang lại `108` điểm thì $A = +8$; nước đi $a_2$ chỉ mang lại `95` điểm thì $A = -5$. Trong GRPO, ta không cần mạng Critic đoán $V(s)$ mà lấy luôn $A_i = \\frac{r_i - \\text{mean}}{\\text{std}}$ trong một nhóm câu trả lời.",
    howUsed:
      "Làm trọng số dấu trong Policy Gradient và PPO: nước đi có $A_t > 0$ sẽ được tăng xác suất xuất hiện, còn $A_t < 0$ sẽ bị giảm xác suất."
  },
  {
    id: "ppo_ratio",
    symbol: "r_t(\\theta), \\epsilon",
    name: "Tỷ lệ xác suất Policy & Ngưỡng cắt PPO",
    module: "02-rl-and-alignment",
    section: "l3-3",
    moduleLabel: "02. RL & Alignment • L3.3",
    matchKeys: ["r_t(\\theta)", "\\epsilon"],
    hoverSummary: "Thước đo xem Policy mới vừa thay đổi bao nhiêu phần trăm so với Policy cũ, bị khóa trong [0.8, 1.2].",
    whatIsIt:
      "$r_t(\\theta)$ là một số thực dương (scalar) bằng tỷ số xác suất mới chia xác suất cũ cho cùng một hành động $a_t$. Lúc bắt đầu đợt cập nhật, $r_t = 1.0$. $\\epsilon$ là biên độ an toàn, gần như luôn chọn `0.2`.",
    howCalculated:
      "$r_t(\\theta) = \\frac{\\pi_\\theta(a_t \\mid s_t)}{\\pi_{\\theta_{\\text{old}}}(a_t \\mid s_t)}$. Nếu xác suất bấm nút Nhảy tăng từ `0.40` lên `0.60` thì $r_t = 0.60 / 0.40 = 1.5$ — đã vượt trần `1 + 0.2 = 1.2`.",
    howUsed:
      "Hàm `clip(r_t, 0.8, 1.2)` chặn đứng gradient ngay khi $r_t$ vượt ra ngoài khoảng `[0.8, 1.2]`, đóng vai trò bộ phanh ngăn Policy nhảy quá đà làm sập cả quá trình học RL."
  },
  {
    id: "dpo_symbols",
    symbol: "y_w, y_l, \\beta",
    name: "Cặp câu Thắng/Thua & Hệ số phạt lệch DPO",
    module: "02-rl-and-alignment",
    section: "l4-3",
    moduleLabel: "02. RL & Alignment • L4.3",
    matchKeys: ["y_w", "y_l", "\\beta"],
    hoverSummary: "Cặp câu trả lời hay hơn / dở hơn do con người chọn và hệ số giữ mô hình không lệch xa bản gốc.",
    whatIsIt:
      "$y_w$ (winner) và $y_l$ (loser) là hai chuỗi token câu trả lời cho cùng một prompt $x$ (ví dụ câu trả lời đúng và lịch sự là $y_w$, câu trả lời bịa đặt hoặc cộc lốc là $y_l$). $\\beta$ là hằng số dương nhỏ (thường `0.1` đến `0.5`).",
    howCalculated:
      "Mô hình tính log-xác suất tương đối $\\beta \\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)}$ rồi trừ đi cụm tương tự của $y_l$. Hiệu này càng dương lớn thì Loss DPO càng nhỏ.",
    howUsed:
      "Cho phép căn chỉnh LLM trực tiếp từ dữ liệu so sánh mà không cần huấn luyện Reward Model riêng hay nuôi Critic Model như RLHF-PPO."
  },

  /* ---------- 03. COMPUTER VISION ---------- */
  {
    id: "cv_mask",
    symbol: "M",
    name: "Mặt nạ ảnh (Alpha / Segmentation Mask)",
    module: "03-computer-vision",
    section: "l2a-2",
    moduleLabel: "03. Computer Vision • L2a.2",
    matchKeys: ["M"],
    hoverSummary: "Bản đồ 1 kênh chứa các số từ 0 đến 1 đánh dấu pixel nào thuộc vật thể, pixel nào thuộc nền.",
    whatIsIt:
      "Là một ma trận 2D `shape = (H, W)` (cùng chiều cao và chiều rộng với bức ảnh) trong đó mỗi ô mang giá trị trong `[0.0, 1.0]`: `1.0` là vật thể, `0.0` là nền, còn `0.5` là vùng biên bán trong suốt như sợi tóc.",
    howCalculated:
      "Được tạo ra bởi mô hình Segmentation (như U-Net, SAM) hoặc phần mềm chỉnh ảnh. Khi ghép ảnh $B$ lên nền $A$: tại pixel có $A = 100$, $B = 200$, $M = 0.5$, đầu ra là $100 \\cdot (1 - 0.5) + 200 \\cdot 0.5 = 150$.",
    howUsed:
      "Dùng trong tách nền gọi video (Zoom/Meet), xóa vật thể (Inpainting), và ghép ảnh tự nhiên không bị viền cứng."
  },
  {
    id: "cv_dilation",
    symbol: "k_{\\text{eff}}, d, RF",
    name: "Effective Kernel, Dilation & Receptive Field",
    module: "03-computer-vision",
    section: "l3-2",
    moduleLabel: "03. Computer Vision • L3.2",
    matchKeys: ["k", "d", "k_{\\text{eff}}", "RF"],
    hoverSummary: "Độ rộng vùng ảnh thực tế mà 1 neuron CNN nhìn thấy khi chèn ô trống vào giữa bộ lọc.",
    whatIsIt:
      "$k$ là số điểm trọng số trên 1 cạnh kernel (ví dụ `5`), $d$ là hệ số giãn cách (ví dụ `2` nghĩa là chèn 1 ô trống giữa mỗi cặp điểm), $k_{\\text{eff}}$ là độ rộng thực tế phủ trên ảnh, còn $RF$ (Receptive Field) là tổng kích thước vùng ảnh gốc ảnh hưởng đến 1 pixel ở lớp cuối.",
    howCalculated:
      "$k_{\\text{eff}} = k + (k - 1)(d - 1)$. Với $k = 5, d = 2$ ta có $k_{\\text{eff}} = 9$. Xếp 5 lớp như vậy (`stride = 1`), mỗi lớp cộng thêm `9 - 1 = 8` pixel vào vùng nhìn nên $RF = 1 + 5 \\times 8 = 41$ pixel.",
    howUsed:
      "Giúp mạng Segmentation (như DeepLab) nhìn thấy ngữ cảnh rộng cả vật thể lớn mà không phải thu nhỏ độ phân giải ảnh và không tăng thêm số trọng số."
  },

  /* ---------- 04. GENERATIVE AI & DIFFUSION ---------- */
  {
    id: "diff_cfg",
    symbol: "\\epsilon_{\\text{cond}}, \\epsilon_{\\text{uncond}}, w",
    name: "Classifier-Free Guidance (CFG)",
    module: "04-generative-ai-diffusion",
    section: "l3-2",
    moduleLabel: "04. Generative AI • L3.2",
    matchKeys: ["\\epsilon_{\\text{uncond}}", "\\epsilon_{\\text{cond}}", "w"],
    hoverSummary: "Hai bản dự đoán nhiễu (có prompt vs không prompt) và thanh trượt ép ảnh bám sát câu lệnh.",
    whatIsIt:
      "Cả $\\epsilon_{\\text{cond}}$ và $\\epsilon_{\\text{uncond}}$ đều là mảng latent cùng `shape = (4, 64, 64)` biểu thị lượng nhiễu cần bóc đi ở bước hiện tại. Còn $w$ là 1 con số thực (guidance scale) người dùng hay thấy trong Stable Diffusion (mặc định `7.5`).",
    howCalculated:
      "Ở mỗi bước khử nhiễu, mạng chạy 2 lần (có thể gộp vào 1 batch 2 ảnh): một lần đưa prompt thật, một lần đưa chuỗi rỗng `\"\"`. Sau đó lấy hướng chênh lệch $(\\epsilon_{\\text{cond}} - \\epsilon_{\\text{uncond}})$ nhân với $w$ rồi cộng lại.",
    howUsed:
      "Nếu $w = 1$, mô hình thường vẽ đẹp nhưng hay lờ đi một vài chi tiết trong prompt; nâng lên $w = 7.5$ ép ảnh bám sát mô tả; đẩy quá cao ($w = 20$) làm ảnh bị cháy màu và gắt nét."
  },
  {
    id: "diff_latency",
    symbol: "T_{\\text{fixed}}, T_{\\text{step}}",
    name: "Chi phí cố định & Chi phí mỗi bước Diffusion",
    module: "04-generative-ai-diffusion",
    section: "l4-3",
    moduleLabel: "04. Generative AI • L4.3",
    matchKeys: ["T_{\\text{fixed}}", "T_{\\text{step}}"],
    hoverSummary: "Phân tách thời gian sinh ảnh thành phần chạy 1 lần (Text Encoder + VAE) và phần lặp k bước (Denoiser).",
    whatIsIt:
      "Cả hai đều là thời gian tính bằng giây/ảnh. $T_{\\text{fixed}}$ là tổng thời gian của Text Encoder và VAE Decoder (luôn chạy đúng 1 lần dù bạn đặt 50 bước hay 1 bước). $T_{\\text{step}}$ là thời gian chạy 1 bước của mạng Denoiser (U-Net hoặc DiT).",
    howCalculated:
      "Từ công thức $T(k) = T_{\\text{fixed}} + k \\cdot T_{\\text{step}}$, chỉ cần đo tốc độ ở 2 mốc bước khác nhau (ví dụ $k = 25$ mất `1.00s`, $k = 5$ mất `0.25s`) rồi trừ hai phương trình là tìm ra ngay $T_{\\text{step}} = 0.0375\\text{s}$ và $T_{\\text{fixed}} = 0.0625\\text{s}$.",
    howUsed:
      "Dùng để profiling hệ thống triển khai thực tế: khi đã rút xuống còn 1–4 bước bằng Step Distillation, $T_{\\text{fixed}}$ (đặc biệt là VAE Decoder) trở thành nút thắt mới cần tối ưu tiếp."
  }
];
