# 部署与运行手册（Deployment Guide）

## 1. 公司现场正式版（`deploy/`）

### 安全与只读边界
- 容器以非 root 用户运行，根文件系统只读（`read_only: true`），仅绑定 `127.0.0.1`。
- 看板对现场 PLC / Kepware / 历史数据档案**严格只读**，不向 PLC 或 MES 写入任何控制指令。
- 模型权重与现场数据均通过外部只读卷挂载，禁止提交到代码仓库。

### 容器启动（Docker Compose）
```bash
cp configs/company.env.example .env
docker compose -f deploy/compose.yaml up -d --build panel
```

### 现场端口转发（Windows）
运行 [deploy/scripts/连接公司现场看板.ps1](../deploy/scripts/连接公司现场看板.ps1)，将公司机 `18790` 转发至本机 `http://127.0.0.1:18890/`。

### 增量打包与交付校验
`deploy/release/` 保留完整的发布包构建、服务器更新、SHA-256 清单与浏览器验收脚本（基线：`company-booth2-board-20261211`），便于在公司机升级前完成自测与一键回滚。

---

## 2. 本地测试版（`local/`）

### Mock 模式（默认，零外部依赖）
适用于前端开发、UI 评审和接口联调：
```powershell
$env:PHASE2_LOCAL_MODE = "mock"
python -B local/local_server.py
```
- 仅监听 `127.0.0.1:18925`，不连接任何外部网络或公司服务器。
- 健康检查：`GET http://127.0.0.1:18925/api/health`
- 双输出模型接口：`GET http://127.0.0.1:18925/api/real/field-snapshot?model=booth2_display`
- 无模型降级测试：`GET http://127.0.0.1:18925/api/real/field-snapshot?model=unconfigured`

### 接入真实模型适配器
算法工程师只需按 [MODEL_INTERFACE.md](MODEL_INTERFACE.md) 实现 `DualForecastPredictor`，并在服务启动时替换 `MockDualPredictor()`，即可将 V7 / V7.2 / V7.3 或后续版本直接接入看板。
