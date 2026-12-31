# 計算實驗室

六個在瀏覽器裡即時運算的數值模擬與機器學習實驗：不可壓縮流體、三維碎形、反應擴散、神經網路、傅立葉級數與混沌系統。每一幀都直接從方程式算出來，沒有影片，也沒有預先算好的畫面。

![計算實驗室首頁：左側是標題與即時讀數，右側是 GPU 上的流體模擬](preview.jpg)

**線上展示：** https://inawenn.github.io/lab/

整個專案只有一個 `index.html`。沒有框架，也沒有建置步驟，數值計算與繪圖不依賴任何函式庫；唯一的外部程式是排版方程式用的 [KaTeX](https://katex.org/)，字型取自 Google Fonts。

## 六個實驗

| 實驗 | 方法 | 運算位置 |
|---|---|---|
| 不可壓縮流體 | Stable Fluids：半拉格朗日平流、Jacobi 壓力投影、渦度約束 | GPU（WebGL2） |
| Mandelbulb 碎形 | 距離估計光線步進、軟陰影、軌道陷阱著色 | GPU（WebGL2） |
| 圖靈斑圖 | Gray–Scott 反應擴散、9 點拉普拉斯算子、顯式 Euler | GPU（WebGL2） |
| 神經網路 | 多層感知器、反向傳播、Adam、marching squares | CPU |
| 傅立葉周轉圓 | 弧長重取樣、離散傅立葉轉換、Parseval 誤差 | CPU |
| Lorenz 混沌 | 四階 Runge–Kutta、Benettin 法估計李雅普諾夫指數 | CPU |

---

### 不可壓縮流體（Stable Fluids）

```math
\frac{\partial \mathbf u}{\partial t}+(\mathbf u\cdot\nabla)\mathbf u=-\nabla p+\nu\nabla^2\mathbf u+\varepsilon\,(\mathbf N\times\boldsymbol\omega)+\mathbf f,\qquad \nabla\cdot\mathbf u=0
```

所有物理量都存在浮點紋理裡，每一步是一次全螢幕的片段著色器，在兩張紋理之間來回渲染（ping-pong）。每一幀依序執行：

1. **渦度**：用中央差分算 ω = ∂v/∂x − ∂u/∂y。
2. **渦度約束**：f = ε (N × ω)，其中 N = ∇|ω| / (|∇|ω|| + δ)。分母加上 δ = 1，梯度很小的地方（平靜區、渦核正中央）力就跟著消失，避免把捨入誤差放大成假漩渦。
3. **黏性**：顯式算一步 u ← u + νΔt ∇²u（νΔt / h² = 0.08），壓掉網格尺度的雜訊，大尺度的漩渦幾乎不受影響。
4. **散度**：∇·u，牆面用反射邊界。
5. **壓力暖啟動**：把上一幀的壓力乘 0.8 當作初始猜測。
6. **Jacobi 迭代**：解 Poisson 方程 ∇²p = ∇·u，預設 25 次（可調 1–80）。
7. **投影**：u ← u − ∇p。梯度刻意不乘 1/2，也就是修正量加倍：同位網格上的中央差分散度和緊緻拉普拉斯並不一致，Jacobi 又只跑有限次，加倍修正讓中高頻的散度殘差降得最快。
8. **平流**：半拉格朗日法，沿速度場往回追蹤一步，用硬體雙線性濾波取樣速度與染料。這個方法無條件穩定，時間步再大也不會爆掉。速度每步乘上 1/(1 + 0.15Δt)，染料乘上 1/(1 + kΔt)，k 可以調。

規格與細節：

- 速度、壓力、散度、渦度場的短邊是 176 格，長邊依畫面比例，存成半精度浮點（`RG16F`、`R16F`）。染料場的短邊和畫布的像素數相同，上限 1024（`RGBA16F`）。
- 每幀的 GPU pass 數是 Jacobi 次數加 9。頁面上即時顯示每秒片段著色器的運算量。
- 顯示模式：染料加上浮雕光照與 1 − e^(−2.4c) 的色調映射；速度以色相表示方向、亮度表示大小；壓力與渦度用發散色階（紅色為正、鋼藍為負）。速度、壓力、渦度三種檢視在顯示時做 3×3 帳篷濾波（四次雙線性取樣），只影響畫面，不影響模擬。
- 互動：游標或手指拖曳時，把位移乘上 6000 當作高斯外力注入，點一下換顏色。閒置 2.5 秒後，每 0.5–1.6 秒自動注入一團染料。

### Mandelbulb：距離估計光線步進

```math
\mathbf z\mapsto\mathbf z^{n}+\mathbf c,\qquad \mathbf z^{n}=r^{n}\big(\sin n\theta\cos n\phi,\ \cos n\theta,\ \sin n\theta\sin n\phi\big)
```

```math
d(\mathbf c)\approx\frac{r\ln r}{2\,|\mathbf z'|},\qquad |\mathbf z'_{k+1}|=n\,r_k^{\,n-1}\,|\mathbf z'_k|+1
```

其中 θ = arccos(y / r)、φ = atan2(z, x)。畫面裡沒有任何多邊形網格，整個碎形都在一個片段著色器裡算出來：

- 每個像素射出一條光線，先和半徑 1.2 的包圍球求交，跳過空白區域。
- 每條光線最多走 160 步，每步前進 0.9d。當 d 小於一個像素在該距離的張角，就算打中表面。
- 迭代最多 8 次，逃逸半徑為 2。
- 法向量：在四面體的四個頂點取樣距離場，求梯度。
- 軟陰影：朝光源最多走 28 步，記錄最小的 10·d / t。
- 環境光遮蔽：用步進次數近似，越深的縫隙要走越多步。
- 著色：用軌道陷阱 min |z|² 在紅色與鋼灰之間配色；沒打中但擦過表面的光線留下紅色輝光。
- 自動解析度：每 20 幀檢查一次平均幀時間，超過 25 ms 就把算圖解析度乘 0.85，低於約 17.9 ms 就乘 1.08，範圍在 40% 到 100% 之間。
- 互動：拖曳旋轉；次方 n 可調 2–12，也可以讓 n 在 2 到 9 之間週期變化。

### 圖靈斑圖：Gray–Scott 反應擴散

```math
\partial_t a=D_a\nabla^2 a-ab^2+F(1-a),\qquad \partial_t b=D_b\nabla^2 b+ab^2-(F+k)\,b
```

- 9 點拉普拉斯算子：上下左右權重 0.2、對角 0.05、中心 −1。
- D_a = 1、D_b = 0.5、Δt = 1（以格點為單位）。這個模板最負的特徵值是 −1.6（棋盤模式），顯式 Euler 的擴散部分需要 D·Δt ≤ 1.25，D_a = 1 落在穩定範圍內。
- 用單精度 `RG32F`：半精度在 0.5 到 1 之間的間距是 2⁻¹¹ ≈ 4.9×10⁻⁴，a ≈ 1 附近每步 10⁻⁴ 量級的變化會被捨入掉。
- 環面邊界（紋理設為 `REPEAT`）；網格約為畫面寬度的 1/2.2，上限 560 格。預設每幀積分 16 步。
- 播種：在間距 26 格的格子裡，每格有 20% 機率放一個半徑 3–7 格的圓，再加上正中央半徑 9 格的圓，圓內設為 (a, b) = (0.5, 0.25)。拖曳時，筆刷半徑 7 格內設為 (0.5, 0.5)。

| 預設 | F | k |
|---|---|---|
| 珊瑚 | 0.0545 | 0.062 |
| 細胞分裂 | 0.0367 | 0.0649 |
| 迷宮 | 0.029 | 0.057 |
| 蠕蟲 | 0.078 | 0.061 |
| 孤立斑點 | 0.03 | 0.062 |

### 神經網路：從零寫的反向傳播

```math
\delta^{(l)}=\big(W^{(l+1)\top}\delta^{(l+1)}\big)\odot\big(1-\tanh^{2}z^{(l)}\big),\qquad \frac{\partial\mathcal L}{\partial W^{(l)}}=\delta^{(l)}a^{(l-1)\top}
```

```math
\theta\leftarrow\theta-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon},\qquad \hat m_t=\frac{m_t}{1-\beta_1^{t}},\quad \hat v_t=\frac{v_t}{1-\beta_2^{t}}
```

- 預設結構是 2 → 16 → 16 → 16 → 1，共 609 個參數；每層寬度（2–32）與隱藏層數（1–4）都可以調。隱藏層用 tanh，輸出層用 sigmoid。
- 損失函數是二元交叉熵。sigmoid 配交叉熵時，輸出層的誤差剛好是 ŷ − y。
- 最佳化器：Adam（β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁸），權重另加 10⁻⁴ 的 L2 正則化，每步用全部資料點算梯度（全批次）。
- 初始化：Glorot 均勻分布，範圍 ±√(6 / (n_in + n_out))。
- 輸入座標先乘上 2 再送進網路，讓第一層的 tanh 一開始就有足夠的變化幅度。在預設設定下，雙螺旋資料通常幾百步內就超過 97% 準確率。
- 學習率滑桿是對數刻度，範圍 5×10⁻⁴ 到 0.2；每幀訓練步數可調 1–20。
- 決策邊界：在 40 ×（40 × 寬高比）的格點上評估網路，畫成影像後雙線性放大；再用 marching squares 在相鄰格點之間線性內插，抽出 p = 0.5 的等值線。
- 資料集有雙螺旋、同心圓、XOR、雙月，各 240 個點；點擊畫面可以加入新的資料點。

### 傅立葉周轉圓

```math
c_n=\frac1M\sum_{k=0}^{M-1} z_k\,e^{-2\pi i nk/M},\qquad z(t)\approx\sum_{n\in S_N} c_n\,e^{2\pi i n t}
```

```math
\frac{\|z-z_N\|^2}{\|z\|^2}=\frac{\sum_{n\notin S_N}|c_n|^2}{\sum_{n}|c_n|^2}
```

- 沿弧長把封閉曲線重新取樣成 M = 512 個等距點，平移到質心，再把最大半徑正規化成 1。
- 直接做 O(M²) 的離散傅立葉轉換（262,144 次複數乘加），旋轉因子事先查表；每條曲線只算一次。
- 係數依振幅排序，頻率對應到 (−M/2, M/2]，取前 N 項（1–200）。
- 誤差直接用 Parseval 定理從係數算出：保留能量是前 N 項 |c_n|² 的和除以全部的和，相對誤差是 √(1 − 保留能量)。
- 預設曲線有心形、星形、方形、三葉結，也可以直接在畫面上畫（至少 13 個點）。星形與方形有尖角，係數只以約 1/n² 的速度衰減，要很多項才能把角畫尖。

### Lorenz 吸引子與李雅普諾夫指數

```math
\dot x=\sigma(y-x),\qquad \dot y=x(\rho-z)-y,\qquad \dot z=xy-\beta z
```

```math
\lambda_{1}=\lim_{t\to\infty}\frac1t\ln\frac{\|\delta(t)\|}{\|\delta_0\|}
```

- σ = 10、β = 8/3，ρ 可調 0–50（預設 28）。
- 4000 個點放在邊長 10⁻³ 的立方體裡，立方體中心是一個已經在吸引子上的點（從 (1, 1, 1) 先積分 4000 步）。
- 四階 Runge–Kutta，步長 h = 0.004，每 1/60 秒走 5 步。
- 點依起始的 x 偏移分成三種顏色，看得出相空間被拉伸與摺疊的過程。
- 點雲半徑（到質心的均方根距離）取對數後對時間作圖，斜率對照最大李雅普諾夫指數。
- Benettin 法：參考軌跡和一條相距 δ₀ = 10⁻⁸ 的擾動軌跡一起積分，每步累加 ln(d / δ₀)，再把距離拉回 δ₀；λ₁ ≈ Σ ln(d / δ₀) / t。標準參數下的文獻值約為 0.906。
- 試試把 ρ 調到 13.9 以下：每條軌跡最後都落到兩個固定點之一，λ₁ 的估計值會逐漸變成負數；ρ < 1 時這兩個固定點消失，所有點都收縮到原點。

---

## 程式架構

- 一個 `requestAnimationFrame` 迴圈驅動全部實驗。`IntersectionObserver` 讓捲出畫面的實驗暫停，第一次捲到時才初始化；`ResizeObserver` 處理版面變化。
- 每幀的 Δt 上限是 1/30 秒，避免切回分頁時一次跳太大；幀率以 0.5 秒為視窗計算。
- WebGL2 小工具：全螢幕三角形、浮點 framebuffer、成對紋理的 ping-pong。浮點渲染目標需要 `EXT_color_buffer_float`。
- 每個實驗寫在自己的 `{ }` 區塊裡，透過 `demo({ init, frame, render, resize, stats })` 接上排程器。
- 系統設定為「減少動態效果」時，每個實驗先算幾步，然後停在暫停狀態。
- 淺色與深色主題跟隨系統設定（CSS `light-dark()`）。

## 在本機執行

直接用瀏覽器打開 `index.html` 就可以，不需要伺服器。KaTeX 與字型需要網路；離線時方程式會隱藏、字型改用系統字型，模擬照常運作。

瀏覽器需要支援 WebGL2 與 `EXT_color_buffer_float`，近年版本的 Chrome、Edge、Firefox、Safari 一般都支援。如果不支援，該實驗的畫面會顯示提示，其他實驗照常執行。

## 想動手改的話

| 想改什麼 | 在 `index.html` 裡搜尋 |
|---|---|
| 流體的網格解析度 | `dims(176)` |
| 流體的預設參數 | `const cfg={iter:25` |
| 染料的配色 | `function pick()` |
| 反應擴散的預設圖案 | `const PRE=` |
| 神經網路的資料集 | `function gen(kind)` |
| 傅立葉的預設曲線 | `const shapes=` |
| Lorenz 的粒子數 | `const NP=4000` |
| 整頁的配色與字型 | 檔案開頭的 `:root{` |

## 參考文獻

- J. Stam, “Stable Fluids,” *SIGGRAPH 1999*.
- R. Fedkiw, J. Stam, H. W. Jensen, “Visual Simulation of Smoke,” *SIGGRAPH 2001*.（渦度約束）
- J. C. Hart, “Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces,” *The Visual Computer*, 1996.
- Mandelbulb：Daniel White 與 Paul Nylander，2009。
- A. M. Turing, “The Chemical Basis of Morphogenesis,” *Philosophical Transactions of the Royal Society B*, 1952.
- P. Gray, S. K. Scott, “Autocatalytic Reactions in the Isothermal, Continuous Stirred Tank Reactor,” *Chemical Engineering Science*, 1984.
- J. E. Pearson, “Complex Patterns in a Simple System,” *Science*, 1993.
- D. E. Rumelhart, G. E. Hinton, R. J. Williams, “Learning Representations by Back-Propagating Errors,” *Nature*, 1986.
- X. Glorot, Y. Bengio, “Understanding the Difficulty of Training Deep Feedforward Neural Networks,” *AISTATS 2010*.
- D. P. Kingma, J. Ba, “Adam: A Method for Stochastic Optimization,” *ICLR 2015*.
- W. E. Lorensen, H. E. Cline, “Marching Cubes: A High Resolution 3D Surface Construction Algorithm,” *SIGGRAPH 1987*.（marching squares 是它的二維版本）
- E. N. Lorenz, “Deterministic Nonperiodic Flow,” *Journal of the Atmospheric Sciences*, 1963.
- G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn, “Lyapunov Characteristic Exponents for Smooth Dynamical Systems and for Hamiltonian Systems,” *Meccanica*, 1980.
- J. C. Sprott, *Chaos and Time-Series Analysis*, Oxford University Press, 2003.（Lorenz 系統的 λ₁ ≈ 0.9056）
