# AI來點名 — KNEO Pi (KL730 NPU) 智慧人像互動點名與情緒辨識系統

基於耐能 **KNEO Pi (Kneron KL730 SoC)** 開發之離線邊緣 AI 智慧點名系統，結合 **YuNet 人臉偵測**、**KL730 NPU INT8 ArcFace ResNet50 + 等距殘差適配器** 與 **非同步 FER 表情辨識**，提供 HDMI Kiosk 互動介面與和風 Web 控制台。

> **隱私聲明**：本 GitHub 公開版本已完整移除所有個人資料、真實 IP 位址、圖片、簡報、模型權重與資料庫紀錄，僅保留純淨程式碼與部署範本。

---

## 核心特色

1. **三執行緒非阻塞架構 (`main.py`)**
   - **攝影機擷取執行緒 (`_cam_loop`)**：獨立持續讀取 UVC 攝影機，並量測真實硬體輸入幀率 (`cam_fps`)。
   - **AI 推論與追蹤執行緒 (`_ai_loop`)**：採用 IoU 追蹤快取免去每幀重複推論 NPU，並對 FER 表情推論進行 `0.45s` 節流。
   - **主渲染與按需串流迴圈**：支援 1280×720 HDMI Kiosk 與雙路 MJPEG 串流（`/stream.mjpg` 與純鏡頭 `/cam_stream.mjpg`），僅在有用戶端連線時按需編碼並以 `Condition` 通知推送。
2. **局部髒區快取與人身上即時資訊卡 (`avatar_ui.py`)**
   - 將 1280×720 靜態外框、頂部時鐘條與小K 智慧助教頭像拆離局部重繪，並快取人身上半透明圓角標籤卡，降低 CPU 負擔。
   - 直接於畫面中每位人物頭頂（或胸口防裁切位置）疊加顯示：**姓名（編號）＋ 簽到狀態（`✓ 簽到成功 · 準時`／`遲到`／`訪客打卡`／`待簽到`）＋ 即時心情（中文標籤與信心度）**。
3. **點擊鏡頭放大並即時簽到 (`web_app.py` & `main.py`)**
   - **Web 控制台**：點一下「即時觀景窗」立即暫停小圖串流、開啟放大視窗（`/cam_stream.mjpg`）並觸發 `POST /api/checkin` 完成簽到。
   - **HDMI 觸控／滑鼠端**：左鍵點一下鏡頭區即切換為全螢幕放大模式並拍照簽到，按 `ESC`／右鍵／右上角按鈕縮小返回。

---

## 專案結構

```text
.
├── .gitignore
├── README.md
├── open_dashboard.bat              # Windows 控制台快速開啟腳本（可自訂 BOARD_IP）
├── kneo-checkin.service.example    # systemd 開機自啟動設定範本
├── start.sh                        # 切換 nnm-usb-loopback 並啟動主程式
├── main.py                         # 三執行緒管線、自動/手動點名與 HDMI 互動控制
├── avatar_ui.py                    # 和風 Kiosk UI、局部髒區快取與人身上資訊標籤卡
├── npu_engine.py                   # YuNet + KL730 NPU ArcFace + FER 推論引擎
├── web_app.py                      # ThreadingHTTPServer 與和風 Web 控制台（含放大簽到 Modal）
├── db.py                           # SQLite 名冊與打卡紀錄管理
├── sound_fx.py                     # 提示音效生成與播放（啟動時自動建立 WAV）
├── assets/                         # 放置自訂圖示或自動生成之音效檔案
└── pc_tools/
    └── split_faces_to_dataset.py   # PC 端人臉對齊與分群工具（透過環境變數指定路徑）
```

---

## 部署與啟動

1. 將本目錄部署至 KNEO Pi（例如 `/opt/kneo_checkin`），並依需求放入已編譯之模型檔案（`models/yunet.onnx`、`models/arcface_r50_730.nef`、`models/fer_int8.onnx`）與 KL730 韌體（`firmware/kp_firmware.tar`）。
2. 設定開機自動啟動（將 `<INSTALL_DIR>` 替換為實際安裝路徑）：
   ```bash
   sed 's|<INSTALL_DIR>|/opt/kneo_checkin|g' kneo-checkin.service.example | sudo tee /etc/systemd/system/kneo-checkin.service >/dev/null
   chmod +x start.sh
   sudo systemctl daemon-reload
   sudo systemctl enable --now kneo-checkin.service
   ```
3. 瀏覽器開啟：`http://<BOARD_IP>:8000/`（例如 `http://192.0.2.10:8000/`），或於 Windows 執行 `open_dashboard.bat`。

### PC 端人臉分群工具環境變數 (`pc_tools/split_faces_to_dataset.py`)
- `FACE_DATASET_BASE_DIR`：資料集工作目錄（預設為程式同層 `dataset_workspace/`）
- `FACE_ENGINE_DIR`：人臉偵測引擎模組路徑（選填）
- `TORCH_LIB_DIR`：CUDA / PyTorch 動態連結庫路徑（選填）
