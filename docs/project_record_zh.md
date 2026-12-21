---
title: "專案紀錄（公開版）：CT 肝臟體積與脂肪肝自動分析——檔案清單與分析過程"
subtitle: "期間：2026 年 12 月 8 日至 12 月 21 日"
---

# 1. 專案概要

| 項目 | 內容 |
|---|---|
| 研究題目 | Open-source automated CT liver volumetry and attenuation measurement: a multi-dataset validation |
| 作者 | Lien-Feng Chou^1,2^、Bing-Ru Peng^1\*^（通訊作者）、Shou-Wei Chien^3^ |
| 目的 | 以開源 AI 分割模型（TotalSegmentator）自動量測 CT 上的肝臟體積與肝、脾 CT 值，並以三種公開資料驗證 |
| 驗證一 | 肝體積：MSD Task03 共 131 例，與專家遮罩比較 |
| 驗證二 | 脂肪肝模擬：20 例 CT × 11 個 PDFF 等級 × 4 種情境，共 880 筆量測 |
| 驗證三 | 與 UNIFESP 資料集「肝 < 脾」標記的一致性：226 位病人、243 份非顯影 CT |
| 程式碼 | GitHub：peterbee628/liver-ct-volumetry（MIT 授權） |

# 2. 時間軸

| 日期 | 工作內容 |
|---|---|
| 12/08 | 文獻搜尋：AI 影像辨識與脂肪肝（超音波、CT、病理） |
| 12/09 | 撰寫主程式 `liver_ct_analysis.py`；搜尋 GitHub 類似工具；加入血管與腫瘤排除、自動判斷顯影時相；安裝 TotalSegmentator 並以範例 CT 實測；查詢 MRI-PDFF 資料來源；閱讀 Sci Data 小鼠資料集論文 |
| 12/09–12/10 | MSD Task03 肝體積驗證（20 例）與脂肪肝模擬（20 例 × 11 等級） |
| 12/10–12/13 | 尋找訓練資料；取得 UNIFESP（Kaggle）資料：接受比賽規則後選擇性下載約 20 GB |
| 12/13 | UNIFESP 分割（fast 與 normal 兩種模式）、特徵擷取、交叉驗證訓練、測試集預測 |
| 12/13–12/16 | 撰寫完整稿件，製作圖（PNG/SVG/Python）與表；填寫 CLAIM 2024 檢核表 |
| 12/16–12/17 | 依修訂計畫執行補充分析 A1–A8，重寫正文 |
| 12/17 | 建立 GitHub repo；產生參考文獻（RIS） |
| 12/19 | 英文潤飾並製作修改前後對照 |
| 12/21 | 撰寫本紀錄 |

# 3. 運算環境與軟體

- **硬體**：雲端容器，4 vCPU、約 15 GB 記憶體（cgroup 上限），無 GPU。
- **主要軟體**：
  - Python 3.13
  - TotalSegmentator 2.18（nnU-Net v2 2.8.1、PyTorch 2.15，CPU 版，由 PyPI 安裝）
  - SimpleITK 2.5、nibabel 5.5、NumPy、SciPy、pandas 3.0
  - scikit-learn 1.9.1、XGBoost 3.4.1、pydicom 3.0.2
  - matplotlib（繪圖）
  - pandoc 3.1、python-docx、LibreOffice（DOCX 轉 PDF）
- **網路限制與處理**：
  - download.pytorch.org、zenodo.org、nature.com、PMC 網頁都被擋。PyTorch 改從 PyPI 安裝；論文全文改用 PubMed 工具取得。
  - 下載資料需要開放 www.kaggle.com、storage.googleapis.com、arxiv.org。

# 4. 使用的資料

| 資料 | 來源 | 內容 | 本地位置 | 用途 |
|---|---|---|---|---|
| TotalSegmentator 範例 CT | TotalSegmentator 官方 | 1 份非顯影 CT | `realtest/` | 實際跑通流程 |
| MSD Task03 Liver | Medical Segmentation Decathlon（公開 S3：msd-for-monai），衍生自 LiTS | 131 例顯影腹部 CT＋專家肝臟／腫瘤遮罩 | `data/Task03_Liver/`（保留前 20 例 CT，3.5 GB）；索引 `data/task03_index.json` | 肝體積驗證（131 例）、脂肪肝模擬（前 20 例） |
| UNIFESP Chest CT Fatty Liver | Kaggle 比賽 unifesp-fatty-liver；資料集論文 arXiv:2611.28164 | 訓練組 226 位病人、243 份研究有標記（住院醫師判讀「肝 < 脾」）；測試組 38 位病人、標記未公開 | `data/unifesp/`（NIfTI 約 20 GB；train.csv、zipindex.json、selected_series.json、series_meta.csv、series_headers.csv 等） | 分類訓練與一致性驗證 |

**下載方式**

- **Task03**：完整 tar 檔約 29 GB，直接串流太慢（約 4 MB/s）。改為以 HTTP Range 讀取 tar 檔頭、建立索引，只下載需要的病例：20 例以 12 條平行連線下載，約 2 分鐘完成。其餘 111 例在 A7 分析時逐例下載，跑完分割後即刪除 CT，只保留遮罩。
- **UNIFESP**：Kaggle 壓縮檔約 30 GB。解析 zip 中央目錄（99,885 個項目）後，以 HTTP Range 只下載選定的 series（訓練 243 份、測試 42 份，共 285 份），再轉成 NIfTI。DICOM 檔頭（kVp、mAs、kernel 等）另以部分解壓讀取，共 344 個 series。

**資料使用限制**：UNIFESP 受 Kaggle 比賽規則約束，因此 GitHub repo 不放 UNIFESP 衍生的逐病人資料表，只放程式與模型參數。

# 5. 程式檔案清單

根目錄：`/home/user/liver_ct/`（GitHub repo 為整理後的版本，位於 `/home/user/liver-ct-volumetry/`）

## 5.1 主程式與測試

| 檔案 | 行數 | 功能 |
|---|---|---|
| `liver_ct_analysis.py` | 590 | 主程式。讀取 DICOM／NIfTI → 判斷顯影時相（`totalseg_get_phase`）→ 分割肝、脾（TotalSegmentator）→ 選擇性排除血管與腫瘤（`liver_vessels`）→ 3D 侵蝕（肝 5 mm、脾 3 mm）、HU 視窗 −100～150、取中位數 → 肝體積、標準肝體積（Urata／Vauthey）、L − S、L/S、PDFF（−0.58 × HU + 38.2）、S0–S3 分級、UNIFESP 邏輯迴歸機率 → JSON 報告與分割疊圖；附品質警示（時相不確定、肝臟超出掃描範圍、指標不一致等） |
| `test_synthetic.py` | 115 | 合成假體測試：體積誤差、S0–S3 分級、顯影時拒絕分級、血管與腫瘤排除（41.5 → 29.0 HU）、標準肝體積、時相解析。結果為「全部測試通過」 |
| `models/steatosis_logreg_unifesp.json` | — | 部署用模型：9 個特徵的邏輯迴歸參數（插補中位數、標準化常數、係數、截距），推論時不需要 scikit-learn |
| `models/steatosis_logreg_unifesp_v1_10feat.json` | — | 舊版 10 個特徵的模型（含肝臟截斷指標），只作備份 |
| `README.md` | — | 中文使用說明、驗證結果 |

## 5.2 資料下載工具（`tools/`）

| 檔案 | 功能 |
|---|---|
| `remote_zip.py` | 取得 Kaggle 下載網址；以 HTTP Range 讀取遠端 zip |
| `fetch_unifesp.py` | 依選取清單下載 UNIFESP 的 series，解壓 DICOM 並轉成 NIfTI，寫出 series_meta.csv |
| `fetch_dicom_headers.py` | （A4）每個 series 只讀一個 DICOM 檔頭，擷取 kVp、mAs、kernel、切片厚度，寫出 series_headers.csv |

## 5.3 驗證與模擬（`validation/`）

| 檔案 | 功能 | 輸出 |
|---|---|---|
| `sim_validate.py` | 分階段執行 segment → volume → simulate → reseg → summary：分割 Task03 前 20 例、計算體積 Dice、產生模擬脂肪肝影像，並跑三種情境（oracle、自動遮罩＋參考排除、自動遮罩無排除） | `results/volume_validation.csv`、`simulation_results.csv`、`reseg_results.csv`、`summary.json`、`validation_summary.png` |
| `sim_auto.py` | （A1＋A2）在全部 220 張模擬影像上重新分割（fast 模式）並跑 `liver_vessels`，即第 4 種「全自動」情境；同時記錄 Dice 與 PDFF 的關係 | `results/sim_auto_results.csv` |
| `volume_all.py` | （A7）逐例下載並分割全部 131 例 Task03 | `results/volume_validation_all.csv` |

## 5.4 UNIFESP 訓練與修訂分析（`training/`）

| 檔案 | 功能 | 輸出 |
|---|---|---|
| `train_unifesp.py` | 分階段執行 segment → features → train → predict；環境變數 `LIVER_SEG_MODE` 可選 fast 或 normal；病人層級分層 5 折交叉驗證重複 10 次；邏輯迴歸、XGBoost 與 L − S 門檻；匯出 JSON 模型；測試集預測 | `results/`（fast）、`results_normal/`（normal）：features.csv、patient_features.csv、oof_mean.npy、train_summary.json、xgb_unifesp.json、submission_unifesp.csv、unifesp_training.png |
| `revision_analyses.py` | （A3、A4、A6、A8、A5 彙整）特徵刪減、校準（Brier、截距、斜率、可靠度曲線）、ΔAUC 以觀察值作點估計、掃描參數分層 | `results_normal/revision_stats.json`、`revision_oof_sets.npy`、`revision_patient_acquisition.csv`、`revision_a5_steps.csv` |
| `a5_settings.py` | （A5）重現資料集論文的量測設定（3 mm 模型、軸向 6 mm 侵蝕、平均值、無 HU 視窗），再逐步換成本研究的設定 | `results_normal/a5_settings_studies.csv` |
| `unifesp_vessels.py` | （A1）在 40 份真實非顯影 UNIFESP CT（胸、腹各 20 份）上測試 `liver_vessels` 實際排除了多少 | `results_normal/unifesp_vessels.csv` |
| `results_normal_v1/` | — | 修訂前（10 個特徵）的結果備份 |

## 5.5 稿件產生程式（`manuscript/code/`）

| 檔案 | 功能 |
|---|---|
| `make_figures_tables.py` | 從上述結果重新產生所有圖（Figure 1–4、S1–S2；PNG 300 dpi＋SVG）、表（Table 1–5、S2–S3；CSV＋Markdown）與 `stats.json` |
| `build_manuscript.py` | 共用函式（Word 樣式範本、表格讀取）；也產生最早的長版稿件 Manuscript.docx |
| `build_submission.py` | 產生稿件與補充資料（DOCX） |
| `build_claim.py` | 產生 CLAIM 檢核表 DOCX（橫向、固定欄寬） |
| `build_single_pdf.py` | 產生單一 PDF 版本（圖表內嵌） |
| `make_redline.py` | 產生英文潤飾前後的對照檔（紅色刪除線、藍色底線） |

# 6. 分析過程

## 6.1 主程式開發（12/09）

1. **文獻與現有工具調查**：
   - 文獻顯示，超音波 AI 已能分辨中重度脂肪肝；CT 可在其他目的的檢查中順便篩檢；參考標準以 MRI-PDFF 或病理為佳。
   - GitHub 上的 TotalSegmentator、Comp2Comp、BOA 能算體積和 CT 值，但不做脂肪肝分級。
2. **撰寫主程式**：分割後的計算與分級，用合成假體驗證。
3. **參考現有工具新增兩項功能**：肝內血管與腫瘤排除（`liver_vessels`）、自動判斷顯影時相。
4. **實測**：安裝 TotalSegmentator 後以官方範例 CT 實測。
   - 結果：非顯影；肝體積 1,126.7 mL；肝 47 HU、脾 36 HU；L − S +11 HU；PDFF 10.9%（S1）。
   - 實測後修正三個問題：疊圖左右顛倒；PDFF 與肝脾差不一致時沒有提醒；`liver_vessels` 沒找到東西時沒有說明。
5. **MRI-PDFF 資料來源**：查無可公開下載、同時有 CT 與 MRI-PDFF 的人類資料集，建議以院內回溯資料驗證。Sci Data 小鼠資料集沒有 PDFF，不適用。

## 6.2 實驗一：肝體積驗證

- **初版（12/09）**：Task03 前 20 例，比較 normal（1.5 mm）與 fast（3 mm）模式後，選用 normal。結果：Dice 0.967 ± 0.007。
- **擴充（A7）**：擴充到全部 131 例，依腫瘤大小（< 50 vs ≥ 50 mL）與切片厚度（≤ 1.5 vs > 1.5 mm）分層。
- **統計方法**：Dice、Bland–Altman、Lin CCC、Pearson r。
- **大體積處理**：超過 1.5 億體素的影像先重取樣到 1.5 mm 再分割，遮罩再插值回原尺寸，避免記憶體不足。

## 6.3 實驗二：脂肪肝模擬

- **作法**：把顯影 CT 轉成已知 PDFF 的「假非顯影」影像。
  - 肝實質中位數移到 (38.2 − PDFF)/0.58 HU，保留原本紋理。
  - 加入平滑不均勻場（SD 5 HU，σ 15 mm）與雜訊（SD 8 HU）。
  - PDFF ≥ 10% 時加入一個局部脂肪豁免球（+20 HU，半徑 15 mm）。
  - 血管設為 42 HU、腫瘤 35 HU、脾臟 48 HU。
- **PDFF 等級**：0、3、6、10、14、17、19、21、24、28、33%，共 11 級，隨機種子 42。
- **4 種情境**：
  1. oracle：專家遮罩＋參考排除
  2. 自動遮罩＋參考排除
  3. 自動遮罩無排除
  4. 全自動（A1）：在模擬影像上重新分割，並以本程式自己的 `liver_vessels` 排除
- **A2**：在 220 張影像上計算 Dice 隨 PDFF 的變化（最小平方斜率，以 bootstrap 求 95% CI）。
- **限制**：模擬與估算用的是同一條 HU–PDFF 公式，所以這個實驗驗證的是量測的穩健度，不是公式本身。

## 6.4 實驗三：UNIFESP 一致性分析

1. **影像前處理**：每份研究取最厚的重組影像分割。量測主動脈 CT 值，確認沒有打顯影劑（最高 64 HU）。
2. **分割**：先用 fast 模式，再用 normal 模式各跑一次（285 份研究；normal 模式每份約 85 秒）。
3. **特徵**：9 個 CT 值特徵（肝中位數、平均、四分位數、SD；脾中位數、平均；L − S；L/S）。同一病人有多份研究時取平均。
4. **比較方法**：
   - 固定門檻：肝 < 40 HU、L − S < −10、PDFF ≥ 5%、L − S < 0
   - 學習型方法：L − S 最佳切點（Youden）、L2 邏輯迴歸、XGBoost
5. **驗證方式**：病人層級分層 5 折交叉驗證，重複 10 次。超參數事先固定、不調整。
6. **統計**：Wilson 95% CI；AUC 與 ΔAUC 以 2000 次病人層級 bootstrap 求 CI；加權 κ。
7. **部署模型**：以全部病人擬合最終的邏輯迴歸，匯出成 JSON 供主程式使用。
8. **測試集預測**：38 位測試病人的預測寫成 submission_unifesp.csv，未上傳 Kaggle。

## 6.5 補充分析 A1–A8

| 編號 | 內容 | 主要發現 |
|---|---|---|
| A1 | 全自動排除：模擬影像與 40 份真實非顯影 CT | 模擬影像上幾乎偵測不到血管（中位數 1.1 mL）；兩個大腫瘤只偵測到一部分。真實非顯影 CT 上血管中位數 0 mL，但常把脂肪肝實質誤標為腫瘤（中位數 16 mL，15/40 例超過 50 mL） |
| A2 | 220 張模擬影像全部重新分割 | Dice 從 0.955 降到 0.941，每 10 pp 下降 0.004，影響很小 |
| A3 | 移除肝臟截斷指標，比較只用單一特徵的模型 | 截斷指標其實代表檢查部位（胸 77%、腹 1%），移除後 AUC 變化 0.000；只用單一特徵的模型最多下降 0.007 |
| A4 | 擷取 DICOM 掃描參數 | 243 份研究中 242 份為 120 kVp，無法依管電壓分層 |
| A5 | 重現資料集論文的量測設定 | 研究層級一致 217/243（論文報告 218），病人層級 κ 0.80（論文 0.81）；換成本研究的設定後 AUC 幾乎不變 |
| A6 | 校準 | Brier 0.064、校準截距 0.01、斜率 1.08；盛行率 65%，用於其他族群前需重新校正截距 |
| A7 | 全部 131 例的肝體積 | 見第 7 節 |
| A8 | ΔAUC 點估計 | 改用觀察到的差值，不用 bootstrap 平均 |

此外也完成：

- 主程式新增 Vauthey 標準肝體積公式選項，並把所用公式寫入 JSON 報告。
- Table 4 合併 L/S < 1.0 與 L − S < 0 兩列（兩者分類完全相同）。
- 參考文獻補齊。
- 執行時間與硬體一起報告。

# 7. 主要結果彙整

**肝體積（131 例）**

- Dice 0.963 ± 0.016（中位數 0.967，範圍 0.854–0.981）
- 偏差 +22.9 mL，一致性界限 −93～+139 mL
- 平均絕對誤差 2.8%；113/131 例在 5% 以內，129 例在 10% 以內
- CCC 0.991

**脂肪肝模擬（每種情境 220 張）**

| 情境 | PDFF 平均絕對誤差 | 分級正確率 |
|---|---|---|
| Oracle | 0.68 pp | 95.9% |
| 自動遮罩＋參考排除 | 0.72 pp | 95.9% |
| 自動遮罩無排除 | 1.17 pp | 92.7%（κ 0.968） |
| 全自動（本程式自己排除） | 1.17 pp | 93.6%（κ 0.972） |

大腫瘤（≥ 50 mL）是主要誤差來源：無排除時誤差 2.76 pp，參考排除後 1.31 pp。

**UNIFESP（226 位病人，147 位陽性，65%）**

| 方法 | 敏感度 | 特異度 | AUC |
|---|---|---|---|
| 肝 < 40 HU | 63.9% | 100% | — |
| L − S < −10 HU | 56.5% | 100% | — |
| PDFF ≥ 5% | 99.3% | 46.8% | — |
| L − S < 0（標記準則） | 83.7% | 96.2% | — |
| 邏輯迴歸（交叉驗證） | 93.2% | 88.6% | 0.969（0.945–0.987） |
| XGBoost | — | — | 0.966 |
| 只用 L − S | — | — | 0.964 |

- 邏輯迴歸與只用 L − S 的差值 ΔAUC 為 0.005（95% CI −0.003～0.015）。
- 依檢查部位：胸部 AUC 0.987、腹部 0.931。
- fast 與 normal 模式結果幾乎相同（L − S 偏差 −0.09 HU；AUC 0.967 vs 0.968）。
- 每份研究的分割時間：fast 28 秒、normal 86 秒（4 核 CPU）。

# 8. 稿件

**稿件相關決定**

- **聲明**：
  - 公開資料，不需 IRB；無利益衝突；無經費。
  - CRediT：LFC 負責主要分析與初稿；BRP 負責構想、督導與修訂；SWC 負責軟體、運算資源與修訂。
- **AI 使用聲明**：說明 Claude（Anthropic）用於撰寫並執行分析程式，以及協助草擬和英文編修；作者負責驗證並承擔全部責任。
- **英文潤飾**：加入謹慎用語（例如 suggest、may、appears to）；把「radiologist」改為「radiology resident」；製作修改前後對照檔。
- **報告準則**：STARD 2015、CLAIM 2024。

# 9. 遇到的問題與解決方式

| 問題 | 解決方式 |
|---|---|
| PyTorch 官方下載站被擋 | 改從 PyPI 安裝 CPU 版 |
| Task03 串流太慢（2 小時／29 GB） | 建立 tar 索引，以 Range 平行下載所需病例 |
| 模擬太慢（每例 6.5 分鐘） | 距離轉換只在器官邊界框內計算並裁切影像，降到每例 25 秒 |
| 大型影像（800+ 切片）分割卡住 | 先重取樣到 1.5 mm；儲存改用單執行緒（nr_thr_saving=1） |
| Kaggle 下載出現 403 錯誤 | 先在 Kaggle 網站接受比賽規則 |
| Kaggle 檔案清單分頁中斷 | 改為解析 zip 中央目錄 |
| 平行分割時記憶體不足（OOM） | 改為一次只跑一個分割，並加上卡住偵測的序列執行器 |
| 依檢查部位分組不一致（111/115 vs 114/112） | 依資料集論文的方式，以 DICOM StudyDescription 判定 |
| 肝臟截斷指標其實代表檢查部位 | 從模型中移除（A3） |
| 修訂後的稿件和腳本中有錯字或數字錯誤 | 逐句核對並修正（例如「212 of 148 mL」、未經驗證的「dome」描述） |

# 10. 如何重現分析

```bash
# 0. 安裝
pip install TotalSegmentator xgboost scikit-learn pydicom pandas matplotlib

# 1. 主程式測試
python test_synthetic.py

# 2. 實驗一、二（MSD Task03）
cd validation
python sim_validate.py segment volume simulate reseg summary -n 20 --n-reseg 4
python sim_auto.py --cases 20 --threads 4        # A1+A2 全自動情境
python volume_all.py 4                           # A7 全部 131 例

# 3. 實驗三（UNIFESP，需 Kaggle 帳號並接受比賽規則）
cd ..
python tools/fetch_unifesp.py data/unifesp
python tools/fetch_dicom_headers.py              # A4
LIVER_SEG_MODE=normal python training/train_unifesp.py segment features train predict --workers 1
LIVER_SEG_MODE=fast   python training/train_unifesp.py segment features train
python training/a5_settings.py                   # A5
python training/unifesp_vessels.py 20 2          # A1（真實非顯影 CT）
python training/revision_analyses.py             # A3/A4/A6/A8

# 4. 圖、表與稿件
cd manuscript
python code/make_figures_tables.py
python code/build_submission.py                         # 需要稿件原始檔（未放在 repo）
```

注意：

- 一次只跑一個 TotalSegmentator 程序，以免記憶體不足。
- 執行 fast 模式的訓練會覆寫 `models/` 中的模型，跑完後需把 `training/results_normal/steatosis_logreg_unifesp.json` 複製回 `models/`。

# 11. 磁碟空間與資料保存

| 目錄 | 大小 | 說明 |
|---|---|---|
| `data/` | 約 24 GB | 原始影像；可從公開來源重新下載 |
| `training/work*`、`validation/work` | 約 1 GB | 分割遮罩快取 |
| `manuscript/` | 約 32 MB | 稿件與圖表 |

原始影像可從公開來源重新下載；分析結果檔位於 `training/results_normal/` 與 `validation/results/`。UNIFESP 衍生的逐病人資料受 Kaggle 規則約束，不放在本 repo。

# 12. 後續工作

1. 正式發表時在 Zenodo 為程式碼取得 DOI。
2. 尚未完成的驗證：沒有 MRI-PDFF 或病理資料，所以 PDFF 換算與篩檢門檻仍需以院內配對資料（30 天內的非顯影 CT＋MRI-PDFF）驗證。
