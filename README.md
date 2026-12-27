# Phase2 喷涂产线智能监测预测看板（Dashboard 分支）

本分支为 **HA 热喷涂产线（Booth2）智能监测与预测性维护看板** 的正式应用代码仓库。

为保持长期可维护性，本分支采用**算法与看板解耦**设计：
- **不包含**原始采集数据、训练数据集（`dataset/`）或模型权重（`model/`）；
- 通过标准契约 [docs/MODEL_INTERFACE.md](docs/MODEL_INTERFACE.md) 对接 `main` 分支的算法模型（如 V7 / V7.2 / V7.3 等）；
- **统一核心源码 `app/`**，同时支撑**公司现场正式部署（`deploy/`）**与**本地零依赖测试调试（`local/`）**。

---

## 目录结构

```text
.
├── app/                         # 统一看板核心应用（FastAPI + 原生 JS / Plotly）
│   ├── api/                     # 后端路由、实时采集快照、AI 助手（John）
│   ├── domain/                  # 28 路传感器契约、因果特征与数据索引
│   ├── inference/               # 模型接入协议（model_interface.py）与适配器
│   ├── networks/                # 神经网络可视化结构定义
│   └── static/                  # 前端页面、组件、样式（支持中英文与深浅主题）
├── deploy/                      # 公司现场正式版：Docker、发布包校验与 SSH 隧道脚本
│   ├── Dockerfile
│   ├── compose.yaml
│   ├── release/                 # 打包、增量升级、浏览器/交付验证脚本
│   └── scripts/                 # 连接公司现场看板.ps1（18890 -> 18790）
├── local/                       # 本地测试版入口（复用 ../app）
│   ├── local_server.py          # 本机回环测试服务（默认 Mock 模式，零数据/权重依赖）
│   └── scripts/                 # 一键启动 / 停止本地测试看板脚本
├── configs/                     # 环境变量模板（company.env.example / local.env.example）
├── docs/                        # 正式工程文档
│   ├── MODEL_INTERFACE.md       # ★ 标准双剩余工作时间模型接入契约
│   └── DEPLOYMENT.md            # 公司正式部署与本地测试运维说明
└── tests/                       # 契约与接口单元测试（无需真实数据或模型权重）
```

---

## 快速开始

### 1. 本地零依赖启动（Mock 演示模式）
无需准备任何历史数据集或模型权重，直接启动本机回环服务查看完整 UI 与双剩余工作时间接口：

```powershell
python -m pip install -r app/requirements.txt
.\local\scripts\启动本地公司看板.ps1
# 打开 http://127.0.0.1:18925/
```

停止本地服务：
```powershell
.\local\scripts\停止本地公司看板.ps1
```

### 2. 公司现场正式部署与连接
- 详细构建、容器编排、安全只读边界与交付核验流程见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。
- 本地通过 Tailscale SSH 转发查看公司现场看板（映射至 `http://127.0.0.1:18890/`）：
  ```powershell
  .\deploy\scripts\连接公司现场看板.ps1
  ```

### 3. 运行契约测试
```powershell
python -B tests/test_model_interface.py
```

---

## 核心双输出口径
详见 [docs/MODEL_INTERFACE.md](docs/MODEL_INTERFACE.md)：
1. **剩余电极时间（`voltage`）**：距下一件低压产品开工（有效喷涂段均压 `< 51 V`）的剩余**带电工作分钟**；
2. **距送粉速率异常时间（`feed`）**：距下一件送粉越界产品开工（活动料斗均速 `< 9.1` 或 `> 11.1 g/min`）的剩余**带电工作分钟**。

停机不扣减工作寿命；未挂载外部模型权重时看板自动降级为“待模型接入”状态，不中断传感器实时监测。
