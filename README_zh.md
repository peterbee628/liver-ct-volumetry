# 腹部 CT 自動評估肝臟體積與脂肪肝程度

> 研究用途，未經臨床驗證，不可作為診斷依據。

## 流程
1. 讀取 CT：NIfTI 檔或 DICOM 資料夾。
2. 用 TotalSegmentator 自動分割肝臟與脾臟；已有分割遮罩的話，可以用 `--liver-mask` 跳過這步。
   - 另外用 TotalSegmentator 的 `liver_vessels` 模型切出**肝內血管與腫瘤**，量 CT 值時排除（血管再往外擴 2 mm）。這兩者仍計入肝臟體積。不想跑這一步可加 `--no-vessel-seg`；已有遮罩可用 `--vessel-mask`、`--tumor-mask` 提供。
   - **自動判斷顯影時相**（`--phase auto`，預設值）：呼叫 `totalseg_get_phase`。判為 native 才會做脂肪肝分級；信心度低於 1.0 會提醒人工確認；判斷失敗會把時相標為 unknown，並且不分級。
3. **肝臟體積** = 遮罩體素數 × 體素體積（mL）。
4. **CT 值**：肝臟遮罩向內縮 5 mm，脾臟向內縮 3 mm，避開邊緣；只取 −100～150 HU 的體素，排除強化血管和鈣化；最後取中位數。
5. **脂肪肝指標**（僅限非顯影 CT）：
   | 指標 | 門檻 |
   |---|---|
   | 肝臟 CT 值 | < 40 HU：符合中重度脂肪肝 |
   | 肝脾差 L−S | < −10 HU |
   | 肝脾比 L/S | < 1.0 |
   | 推估 PDFF | PDFF(%) = −0.58 × HU + 38.2 |
   | 分級 | S0 < 5%；S1 5–17.4%；S2 17.4–22.1%；S3 ≥ 22.1% |
6. 選用：輸入身高、體重後算標準肝體積（`--slv-formula urata`，日本成人；或 `vauthey`，西方成人），報告實測體積佔標準體積的百分比，使用的公式會寫入 JSON。

## 安裝
```bash
pip install nibabel scipy SimpleITK matplotlib
pip install TotalSegmentator xgboost   # 需要 PyTorch；有 GPU 會快很多，第一次執行會自動下載模型權重；xgboost 供時相判斷使用
```

## 使用
```bash
# 全自動分割＋分析
python liver_ct_analysis.py patient01.nii.gz -o out/patient01 --overlay

# DICOM 資料夾，加上身高體重
python liver_ct_analysis.py ./dicom/patient01 -o out/p01 --height-cm 170 --weight-kg 72

# 已有遮罩
python liver_ct_analysis.py ct.nii.gz --liver-mask liver.nii.gz --spleen-mask spleen.nii.gz

# 手動指定時相（略過自動判斷）
python liver_ct_analysis.py ct.nii.gz --phase non-contrast
# 顯影 CT：只回報體積和 CT 值，不做分級
python liver_ct_analysis.py ct.nii.gz --phase portal-venous
```
輸出包括 `report.json`（各項數值、分級、警示），以及選用的 `overlay.png`（分割疊圖，供人工複核）。

## 驗證
`python test_synthetic.py` 用已知體積和 CT 值的合成假體做測試：體積誤差 < 0.1%，CT 值能正確排除血管和雜訊，S0～S3 分級正確。另外放入 120 HU 的血管和 80 HU 的腫瘤：不排除時，肝臟 CT 值被拉高到 41.5 HU，誤判為 S1；排除後回到 29 HU，正確判為 S2。時相判斷失敗時也確認不會分級。

### 實際測試（TotalSegmentator 官方範例 CT `example_ct.nii.gz`，3 mm，CPU、`--fast`）
- 全程約 2 分鐘：肝脾分割約 15 秒，`liver_vessels` 約 55 秒，時相判斷數秒，首次執行另需下載模型權重。
- 時相自動判為 native（信心度 1.0）。肝臟 1,126.7 mL、47 HU；脾臟 36 HU；肝脾差 +11 HU，推估 PDFF 10.9%（S1）。程式同時提示「指標不一致」與「肝臟頂部超出掃描範圍、體積可能低估」。
- 非顯影 CT 上，`liver_vessels` 沒有偵測到血管，屬預期現象；報告會註明。
- 分割疊圖經目視確認：肝臟、脾臟輪廓正確，方向符合放射科慣例。

### 公開資料庫驗證與模擬（`validation/sim_validate.py`）
資料：Medical Segmentation Decathlon Task03_Liver（LiTS），取 liver_0～liver_19 共 20 例，含專家標註的肝臟與腫瘤遮罩。TotalSegmentator 使用 normal 模式、CPU 執行。

```bash
cd validation
python sim_validate.py segment volume simulate reseg summary -n 20 --n-reseg 4
```

**1. 肝體積準確度（TotalSegmentator 對比專家標註，n = 20）**
- Dice 平均 0.967（最低 0.949）。
- 體積絕對誤差平均 3.0%，最大 7.9%。
- 偏差 +23 mL，95% 一致性界限 −89 ～ +136 mL。
- 包含一例腫瘤約 990 mL 的肝臟：Dice 0.969，體積誤差 −2.0%。

**2. 脂肪肝模擬（20 例 × 11 個 PDFF 程度 × 3 種情境）**

模擬方法：
- 以顯影 CT 為基底，將肝實質中位數改寫為目標 HU。
- 血管設為 42 HU、腫瘤 35 HU、脾臟 48 HU，模擬非顯影的外觀。
- 加入平滑不均勻場（SD 5 HU）、額外雜訊（SD 8 HU），PDFF ≥ 10% 時再加一個 +20 HU 的局部「sparing」區。

| 情境 | PDFF MAE（百分點） | 偏差 | 分級正確率 | 誤差 ≤ 1 級 | 脂肪肝敏感度／特異度 |
|---|---|---|---|---|---|
| oracle（專家肝遮罩＋已知血管／腫瘤） | 0.68 | −0.52 | 95.9% | 100% | 97.8% / 100% |
| realistic（全自動，不排除血管／腫瘤） | 1.17 | −0.88 | 92.7% | 100% | 99.4% / 95.0% |
| masked（自動分割＋排除血管／腫瘤） | 0.72 | −0.58 | 95.9% | 100% | 97.2% / 100% |

- 分級錯誤幾乎都落在臨界值附近，例如真值 PDFF 6%、19%、24%，緊鄰 5、17.4、22.1 的切點。
- 腫瘤負荷是主要誤差來源：
  - realistic 情境下，腫瘤 < 50 mL 的 MAE 為 0.99，≥ 50 mL 的 MAE 為 2.76。
  - liver_4（約 990 mL 腫瘤）中，真值 S0 被判為 S1。
  - 排除腫瘤後（masked），誤差回到 oracle 水準。這支持全自動流程中加入 `liver_vessels` 腫瘤排除步驟。

**3. 脂肪肝影像對 AI 分割的影響（4 例，在模擬影像上重新分割）**

| 模擬 PDFF | 肝 Dice 平均 | PDFF MAE |
|---|---|---|
| 0% | 0.951 | 0.35 |
| 17% | 0.947 | 0.77 |
| 33% | 0.943 | 1.32 |

肝臟變暗後分割略有下降，但 Dice 仍 > 0.92，分級全部正確。

**限制**
- 模擬資料是由同一條 HU→PDFF 公式產生的，因此只能驗證「量測與分割流程」的穩健度，無法驗證公式本身與真實 PDFF 的關係。這部分仍需配對的非顯影 CT 與 MRI-PDFF 資料。
- 假的非顯影影像來自門脈期 CT，紋理與真實非顯影 CT 不同。
- 樣本只有 20 例，且皆為肝腫瘤病人。

結果檔：`validation/results/`（`volume_validation.csv`、`simulation_results.csv`、`reseg_results.csv`、`summary.json`、`validation_summary.png`）。

### 以 UNIFESP 真實資料訓練與校正（`training/train_unifesp.py`）

**資料：** Kaggle *UNIFESP Chest CT Fatty Liver*（https://www.kaggle.com/competitions/unifesp-fatty-liver）。
- 規模：226 位有公開標籤的病人，共 243 次非顯影 CT（腹部 126、胸部 117），陽性 147 人（65%）。
- 標籤定義：放射科住院醫師以 ROI 量測，「肝臟 CT 值 < 脾臟」即判為脂肪肝（二元標籤，非 MRI-PDFF）。
- 下載：每次檢查只取最厚層的 series。以 HTTP Range 從 30 GB 的 zip 中只抓這些檔案，約 17 GB，再轉成 NIfTI。使用前須在 Kaggle 接受競賽規則。

```bash
python tools/fetch_unifesp.py data/unifesp          # 需先有 zipindex.json / selected_series.json
python training/train_unifesp.py segment features train
```

**評估方式：** TotalSegmentator（fast）分割肝、脾、主動脈，以本程式的 `organ_stats` 抽取特徵；以病人為單位做 5 折交叉驗證，重複 10 次。所有檢查的主動脈 CT 值都 < 100 HU，確認沒有誤混入顯影影像。

| 方法 | 正確率 | 敏感度 | 特異度 | AUC |
|---|---|---|---|---|
| 現行 L−S < −10 HU | 72.1% | 57.1% | 100% | — |
| 現行 L < 40 HU | 76.5% | 63.9% | 100% | — |
| 現行 PDFF ≥ 5%（S1 以上） | 81.0% | 99.3% | 46.8% | — |
| 現行 L/S < 1.0（等同 L < S） | 88.9% | 85.0% | 96.2% | — |
| 由資料找出的 L−S 門檻（約 +1 HU） | 88.0% | 86.7% | 90.2% | 0.962 |
| **邏輯迴歸（10 個 CT 值特徵）** | **91.1%** | **93.2%** | **87.1%** | **0.967** |
| XGBoost | 91.3% | 94.0% | 86.1% | 0.961 |

分組結果（邏輯迴歸）：
- 胸部 CT：AUC 0.988、正確率 95.5%。
- 腹部 CT：AUC 0.928、正確率 87.0%。
- 腹部組有約 20% 的標籤與自動量測的 L < S 不一致，而且多數是肝臟約 50 HU、高於脾臟卻被標為陽性，可能是標籤雜訊。論文作者自己的自動量測與標籤的一致率也只有 91%。

**結論與對程式的影響**
1. 「L−S < −10」和「L < 40 HU」的特異度是 100%，但敏感度只有 57～64%。它們適合確認中重度脂肪肝，不適合篩檢輕度脂肪肝。程式維持把它們列為「支持發現」。
2. 由 HU 換算的「PDFF ≥ 5%」會過度判讀（特異度 47%）：肝臟低於約 57 HU 就會被判為 S1，但正常肝臟常落在 50～60 HU。因此 S0/S1 的界線請合併肝脾比判讀，程式本來就會在指標不一致時提出警示。
3. 主程式新增 `steatosis_probability` 欄位：非顯影 CT 且有脾臟時，用訓練好的邏輯迴歸（`models/steatosis_logreg_unifesp.json`，純 JSON 參數，推論不需 scikit-learn）輸出「肝 < 脾」型脂肪肝的機率。
4. 模型刻意不使用「胸部／腹部」作為特徵。兩組陽性率不同（56% vs 74%），放入會讓模型學到掃描部位，而不是肝臟本身。

**限制**
- 標籤是單一住院醫師以 CT 值判定，不是病理或 MRI-PDFF，所以模型學的是「肝 < 脾」，不是真正的脂肪含量。
- 單一中心（巴西 UNIFESP），沒有外部驗證。
- 38 位測試集病人的標籤未公開，沒有用在這裡。

**fast 與 normal 分割模式比較**（`LIVER_SEG_MODE=normal python training/train_unifesp.py segment features train predict --workers 1`）

| | fast（3 mm） | normal（1.5 mm） |
|---|---|---|
| 邏輯迴歸 AUC／log loss | 0.967 / 0.221 | 0.968 / 0.217 |
| 腹部組 AUC | 0.928 | 0.931 |
| L − S 差異（normal − fast） | — | 平均 −0.1 HU（SD 1.3） |
| CPU 時間／例 | 約 25 秒 | 約 85 秒，記憶體最多約 7 GB |

兩種模式幾乎沒有差別。腹部組準確度較低的原因是標籤雜訊，不是分割問題。主程式預設使用 normal 模式分割，所以部署的 `models/steatosis_logreg_unifesp.json` 換成 normal 版；測試集兩版預測有 97% 一致。

結果檔：`training/results/`（`train_summary.json`、`features.csv`、`patient_features.csv`、`unifesp_training.png`、`xgb_unifesp.json`）。

**修訂版（依預審意見）**
- 部署模型改為 **9 個特徵**（移除 `liver_truncated`：胸部 77%、腹部 1% 截斷，等於把檢查類型放回模型）。交叉驗證 AUC 0.969，與 10 特徵版相同（ΔAUC 0.000，−0.003～0.004）；舊版保留為 `models/steatosis_logreg_unifesp_v1_10feat.json`。
- 校準：Brier 0.064、校準截距 +0.01、斜率 1.08。訓練資料陽性率 65%，用在一般族群前需重新校準截距。
- 胸部／腹部分組改依資料集慣例（任何序列 StudyDescription 為 Chest 即歸胸部）：114／112 人。
- 掃描參數（`tools/fetch_dicom_headers.py`）：344 個序列中 343 個為 120 kVp；CTDIvol 與廠牌已被移除。
- 其他修訂分析：`training/revision_analyses.py`（特徵刪減、校準、曝露分層）、`training/a5_settings.py`（資料集論文量測設定逐步比較）、`training/unifesp_vessels.py`（非顯影 CT 上 liver_vessels 排除量）、`validation/sim_auto.py`（模擬影像全自動重新分割＋排除）、`validation/volume_all.py`（Task03 全部 131 例體積驗證）。

## 注意事項
- 這兩個指標各自獨立：「< 40 HU」是中重度脂肪肝的單一門檻，PDFF 分級則是連續換算。HU 在 31～40 之間時，可能同時出現「PDFF 為 S1」和「< 40 HU」，請合併判讀。
- 鐵沉積（血色素沉著症）、amiodarone、肝醣累積會讓肝臟 CT 值升高，可能掩蓋脂肪肝。
- 不同廠牌的機器、管電壓（kVp）和重建方式都會影響 HU。實際用在自己醫院前，建議先用 MRI-PDFF 或肝切片做本地校正，調整 `Thresholds` 的參數。
- 掃描範圍沒有完整涵蓋肝臟時，程式會發出警示，體積可能低估。
- 正式使用前，請抽樣檢查 `overlay.png`，確認分割正確。
