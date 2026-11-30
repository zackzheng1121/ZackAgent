# ZackAgent

一個 **Local-first、Hardware-aware、Privacy-first** 的 AI Agent。

> 目前狀態：**Phase 1（初始骨架）**。下方「已實作」以外的功能都還沒有做。

## 設計理念

| 理念 | 目前在程式中的具體做法 |
| --- | --- |
| Local-first | LLM 走本地 Ollama；資料存在本機 SQLite（預設 `~/.zackagent/zackagent.db`） |
| Hardware-aware | 只用標準函式庫偵測 CPU / 記憶體 / GPU（NVIDIA `nvidia-smi`、Apple Silicon） |
| Privacy-first | API 預設只綁 `127.0.0.1`；LLM 端點若不是 loopback 會被拒絕，除非明確設定 `allow_remote`；SQLite 檔案權限為 owner-only（見下方）；沒有任何遙測 |

## 已實作（Phase 1）

- **硬體偵測** `zackagent.hardware`：Linux（`/proc`）、macOS（`sysctl`）、Windows（記憶體）；偵測不到的項目變成 `warnings`，不會丟例外。
- **LLM Provider 介面** `zackagent.llm`：`LLMProvider` 抽象類別、`OllamaProvider`（`/api/chat`、`/api/tags`，支援 tool calling）、測試用的 `ScriptedProvider`。
- **Agent Runtime** `zackagent.agent`：模型 → 工具呼叫 → 工具結果 → … → 最終回答。兩個獨立上限：`max_steps` 限制**模型呼叫次數**；`max_tool_calls` 限制**整次 run 的工具執行總數**（單一模型回應可能要求多個工具；超過上限的呼叫不會執行，`stop_reason` 為 `max_tool_calls`）。
- **明確註冊的工具** `zackagent.tools`：沒有全域註冊表、沒有自動掃描；參數會先依 JSON Schema 子集驗證，未知參數直接拒絕；工具例外不會讓 runtime 崩潰。內建 `current_time`、`hardware_info` 兩個唯讀工具，需呼叫 `register_builtin_tools()` 才會啟用。
- **SQLite 執行紀錄** `zackagent.storage`：保存每次 run 與其事件。在 POSIX 系統上資料庫檔案強制為 `0600`；由程式新建的資料目錄為 `0700`（已存在的目錄不會被修改）。Windows 目前**沒有**額外設定 ACL，依賴使用者目錄本身的權限。
- **HTTP API**（UI 層）`zackagent.api`：FastAPI，只負責把 core 接到 HTTP。

## 架構

```
src/zackagent/
├── config.py      # Settings（可用環境變數覆寫）
├── hardware/      # 硬體偵測（core）
├── llm/           # Provider 介面與實作（core）
├── tools/         # 工具註冊與驗證（core）
├── agent/         # Agent Runtime（core）
├── storage/       # SQLite（core）
├── api/           # FastAPI adapter（UI 層，core 不 import 它）
└── cli.py         # zackagent hardware / serve
```

Core 不依賴 FastAPI（有測試保證：`tests/test_config_cli.py::test_core_does_not_import_fastapi`）。

## 安裝與使用

需求：Python 3.11+；若要真的對話，需另外安裝並啟動 [Ollama](https://ollama.com) 且 pull 模型。

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # 只要 core：pip install -e .；要 API：pip install -e ".[api]"

zackagent hardware          # 印出硬體資訊 JSON
zackagent serve             # 啟動 API 於 http://127.0.0.1:8765
pytest                      # 執行測試
```

> ⚠️ **不要把 API 暴露到不可信任的網路。** `zackagent serve --host 0.0.0.0`（或任何非 loopback 位址）是允許的，CLI 會在 stderr 印出警告；但 API 目前**沒有任何驗證／權限控管**，能連到該位址的人都能執行 Agent 並讀取執行紀錄。

### API

| Method | Path | 說明 |
| --- | --- | --- |
| GET | `/health` | 健康檢查 |
| GET | `/hardware` | 硬體資訊 |
| GET | `/tools` | 已註冊工具 |
| GET | `/models` | Provider 的本地模型（Ollama 未啟動時回 503） |
| POST | `/agent/run` | `{"input": "...", "model": null}` 執行一次 Agent（Provider 錯誤回 502） |
| GET | `/runs`, `/runs/{id}` | 查詢執行紀錄 |
| DELETE | `/runs/{id}` | 刪除執行紀錄 |

### 環境變數

| 變數 | 預設 |
| --- | --- |
| `ZACKAGENT_DATA_DIR` | `~/.zackagent` |
| `ZACKAGENT_API_HOST` / `ZACKAGENT_API_PORT` | `127.0.0.1` / `8765` |
| `ZACKAGENT_OLLAMA_URL` | `http://127.0.0.1:11434` |
| `ZACKAGENT_MODEL` | `llama3.1:8b` |
| `ZACKAGENT_ALLOW_REMOTE_LLM` | `false` |
| `ZACKAGENT_MAX_STEPS` | `8`（模型呼叫次數上限） |
| `ZACKAGENT_MAX_TOOL_CALLS` | `32`（每次 run 工具執行總數上限） |

## 尚未實作

串流回應、多輪對話記憶 API、依硬體自動挑選模型、Ollama 以外的 Provider、前端 UI、驗證／權限。

## License

MIT
