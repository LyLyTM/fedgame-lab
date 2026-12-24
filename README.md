# fedgame-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của trò chơi zero-sum giữa luật tổng hợp federated
learning và tấn công đầu độc Byzantine: khi nào ngẫu nhiên hoá luật tổng hợp
thật sự mua được gì so với luật cố định tốt nhất — lấy cảm hứng từ abstract
của arXiv:2612.38202 — *Game-Theoretic Federated Aggregation for 6G Edge
Intelligence Under Byzantine Attacks* (Farhan Hamid, Nicolò Michelusi, nộp
23/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập mô phỏng hay số accuracy của
> tác giả (cân bằng thắng Krum mọi cấu hình, thắng Multi-Krum hầu hết cấu
> hình là khẳng định của tác giả, chưa tái lập). Nó tự định nghĩa một trò
> chơi hữu hạn nhỏ mà mọi payoff đều tính exact, để soi cơ chế.

## Mô hình

- **`n` client** gửi vector cập nhật 2D hữu tỉ; `f` client Byzantine.
  Client thật lệch bất đối xứng quanh trung bình thật với độ trải
  `spread`; chế độ *clustered* tách hai cụm xa nhau (cực đoan đơn-lớp).
  Đích là trung bình exact của client thật.
- **Phòng thủ** chọn 1 trong 7 luật: `mean`, `median` theo toạ độ,
  `trimmed` (cắt `f_hat` mỗi phía), `clipped` (kẹp toạ độ rồi mean),
  `krum`, `multi_krum`, `trust` (trọng số `1/(1+d²)` quanh median).
  `f_hat` là niềm tin của phòng thủ về số Byzantine, có thể sai.
- **Tấn công** chọn 1 trong 6 cơ chế ở thang `scale`: `signflip`,
  `shift`, `collude` (cụm chặt không trải nội bộ), `mimic` (copy client
  thật rồi dịch), `extremes` (cực trị đối xứng), `orthogonal`.
- **Payoff** = sai số bình phương `||aggregate − trung bình thật||²`;
  tấn công tối đa hoá, phòng thủ tối thiểu hoá. Cân bằng zero-sum giải
  exact bằng liệt kê support + khử Gauss hữu tỉ, kiểm chứng
  exploitability = 0. Kèm census lưới tham số, replay tuần tự (tấn công
  best-respond mỗi vòng) và nhiễu ước lượng payoff.

## Phát hiện chính (số exact, xem `benchmarks/bench.py`)

1. **Ngẫu nhiên hoá chỉ đáng giá trong một góc hẹp của không gian tham
   số.** Census 312 cấu hình `(n, f, spread, scale, clustered)`: chỉ
   **40/312 = 12,82%** có cân bằng trộn thật (support > 1) và gain ngẫu
   nhiên hoá > 0; **226/312** giá trị trò chơi đúng bằng 0. Gain lớn nhất
   0,4083 tại `n=7, f=2, spread=2, scale=4, clustered`. Ngoài góc đó một
   luật cố định đã là cân bằng thuần — ngẫu nhiên hoá không mua thêm gì.
2. **Góc đó là: dị thể cụm + tấn công tàng hình vừa.** Cụm hoá nhân giá
   trị trò chơi trung bình ~7 lần (0,2921 so 0,0423) và tập trung 28/40
   trường hợp trộn. Ví dụ `n=10, f=3, spread=1, scale=2, clustered`: cân
   bằng trộn trimmed 0,570 / clipped 0,358 / multi_krum 0,072 cho giá trị
   **0,5641**, thấp hơn **21,89%** luật cố định tốt nhất (trimmed, worst
   0,7222). Tấn công quá mạnh (`scale ≥ 4`) lại dễ: Multi-Krum chọn đúng
   tập client thật, sai số **đúng 0**; tấn công quá yếu (`scale ≤ 1/2`,
   clustered) thì `mean` thuần thắng mọi luật robust vì thuế dị thể của
   chúng đắt hơn thiệt hại đầu độc.
3. **Multi-Krum exact-hoặc-sụp, Krum có vách đá `f > k`.** Khi `f_hat = f`
   và tấn công tách xa, Multi-Krum khôi phục trung bình thật với sai số
   đúng 0 — nhưng khi cụm Byzantine chặt lọt vào vùng chọn (shift ở
   `scale=2` clustered: sai số 1,8022, tệ nhất bảng) nó sụp không vùng
   đệm. Krum sụp thảm khi số Byzantine vượt số láng giềng
   `k = n − f − 2`: `n=13, f=6` (k=5) worst **32,0000** so `f=5` (k=6)
   worst 0,0016; `n=7, f=3` (k=2) worst 32,0000 so `f=2` worst 0,0029 —
   cụm thông đồng tự lấp điểm Krum bằng khoảng cách 0 tới nhau. Median
   cùng các điểm đó chỉ 0,0815/0,0620: điều kiện `n ≥ 2f + 3` của Krum
   là vách đá thật, không phải hằng số kỹ thuật.
4. **Đoán sai `f` đắt cả hai chiều, bất đối xứng.** `n=13, f=3` thật,
   clustered, `scale=4`: `f_hat=3` giá trị 0; đoán thiếu `f_hat=2` giá
   trị 0,2635, `f_hat ≤ 1` giá trị 0,4952 (Multi-Krum worst 0,8889 ở
   `f_hat=1`); đoán thừa `f_hat=4/5/6` giá trị 0,0151/0,0736/0,0245.
   Thiếu một Byzantine đắt hơn thừa một khoảng một bậc độ lớn — nhưng
   thừa vẫn phá tính exact của Multi-Krum.
5. **Replay tuần tự: luật cố định bị đẩy một hướng, drift bình phương
   theo vòng.** 20 vòng tấn công best-respond mỗi vòng (`eta=1/2`):
   mean drift² **102,65** (signflip mọi vòng), trimmed 72,22, krum
   87,33, cân bằng trộn **50,66**. Luật cố định đối mặt cột tệ nhất của
   nó mỗi vòng và drift tích luỹ tuyến tính (drift² gấp 4 khi vòng gấp
   đôi, kiểm chứng exact trong test); trộn cân bằng chặn sai số mỗi
   vòng ở giá trị trò chơi 0,5641 so 1,0265 của mean.
6. **Ước lượng payoff bằng mô phỏng hữu hạn ăn mất gain cân bằng.**
   Giải cân bằng trên ma trận payoff nhiễu `eps` rồi đánh giá trên ma
   trận thật: regret 0,0084 ở `eps=1/100`, 0,0476 ở `1/20`, 0,0926 ở
   `1/10`, **0,1740 ở `1/4`** — tức nhiễu ước lượng cỡ 1/4 đã ăn hơn
   toàn bộ gain ngẫu nhiên hoá 0,1581 của cấu hình đó, và 0,4294 ở
   `eps=1/2`. Cân bằng tính từ payoff ước lượng chỉ đáng giá khi sai số
   ước lượng nhỏ hơn gain mà nó hứa.
7. **`extremes` là tấn công yếu nhất với mọi luật trung bình** (cực trị
   đối xứng tự triệt tiêu: mean sai số 0,0800 ở `scale=2` so signflip
   1,0265) nhưng vẫn phạt median/krum qua thuế dị thể; `signflip` là cột
   tấn công xuất hiện trong support cân bằng thường xuyên nhất của
   census. Thứ hạng cơ chế tấn công phụ thuộc luật phòng thủ — đúng tiền
   đề của trò chơi, nhưng phần lớn bảng payoff bị một luật trội hoá.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 8 bảng benchmark (~15 giây)
```

## Giới hạn

Vector 2D, client thật xác định (không lấy mẫu dữ liệu), tấn công không
thích ứng trong một vòng, payoff là sai số một vòng (không phải accuracy
sau huấn luyện), niềm tin `f_hat` dùng chung cho mọi luật cần `f`, nhiễu
ước lượng là mẫu xác định tự định nghĩa. Kết luận là về cơ chế trong mô
hình đồ chơi, không phải về hệ thống của tác giả.

## English summary

Exact rational toy model of the zero-sum game between federated aggregation
rules and Byzantine poisoning mechanisms, inspired by the abstract of
arXiv:2612.38202; the authors' simulations and accuracy numbers are not
reproduced. Findings: randomising the aggregation rule only pays in a narrow
corner of parameter space (40/312 census configurations have a genuinely
mixed equilibrium; 226/312 have game value exactly 0); that corner is
clustered heterogeneity plus mid-scale stealth attacks, where mixing beats
the best fixed rule by 21.89% in the worked example, while very strong
attacks are exactly filtered by Multi-Krum (error 0) and very weak attacks
make plain mean optimal; Krum has a cliff at `f > n-f-2` (worst-case error
32.0 vs 0.0016 across the boundary); mis-estimating the Byzantine count
hurts in both directions, under-estimating roughly an order of magnitude
more; in sequential replay a fixed rule faces its worst column every round
and squared drift grows quadratically (102.65 vs 50.66 for the equilibrium
mix over 20 rounds); payoff-estimation noise of 1/4 already eats more than
the entire randomisation gain.

MIT License. Tác giả: Ly Ly.
