/* Shared localization for dynamic reports, chart labels and legacy DOM. */
(() => {
  "use strict";
  const pairs = `产线智能平台|Production Intelligence
工作空间|Workspace
平台总览|Overview
ANN 实时预测|ANN Realtime
数据中心|Data Center
训练工作台|Training Workbench
AI 对话|AI Chat
本地模拟环境|Local simulation
浅色模式|Light mode
深色模式|Dark mode
总览|Overview
模型报告|Model report
刷新报告|Refresh report
刷新|Refresh
刷新训练状态|Refresh status
训练结果总览|Training results
当前查看模型|Selected model
神经网络|Neural network
实时预测|Realtime prediction
模型组|Model group
模型族|Model family
模型版本|Model version
预测与模拟真值|Prediction and simulated truth
模拟真值|Simulated truth
平均误差|MAE
近失效误差|Near-end MAE
均方根误差|RMSE
解释度|R²
模型谱系|Model candidates
全部已训练候选|All trained candidates
训练动态|Training status
已完成本地训练|Local training complete
独立测试窗口|Test windows
各输出测试结果|Output test results
当前寿命误差|Current life MAE
压力预测|Pressure prediction
当前异常|Current anomaly
历史信息|History context
累计观测|Cumulative observations
断流与换枪重置历史|History resets on gaps or gun replacement
改进幅度|Improvement
寿命误差改善|Life MAE reduction
相对旧 ExtraTrees · 正值为改善|vs. ExtraTrees · positive is better
旧模型寿命误差|Previous life MAE
同一测试集|Same test set
寿命范围实测覆盖|Measured interval coverage
模拟测试 · 未校准时留空|Synthetic test · blank if uncalibrated
趋势分析|Trend analysis
生命周期|Lifecycle
导入与管理|Import & manage
当前喷枪周期|Gun lifecycle
带电寿命|Energized life
截尾观察|Censored observation
日历时长|Elapsed time
完成工件|Completed pieces
完整周期|Complete cycle
运行趋势|Operating trends
标准化对比|Standardized comparison
导出窗口|Export window
周期内起点|Start within cycle
查看该秒预测|Predict this sample
查看|View
标准化|Standardized
机器状态|Machine state
周期起点|Cycle start
原始采样|Source sampling
时间|Time
选中样本|Selected sample
选择参数|Select parameters
常用|Common
电气|Electrical
送粉|Powder
周期统计与相关性|Cycle statistics & correlation
按完整周期计算，独立于当前图表窗口|Calculated over the complete cycle
展开分析|Open analysis
模拟数据源|Simulated source
模拟数据流|Simulated stream
启动模拟流|Play stream
暂停|Pause
速度|Speed
按模拟时间逐秒送入模型|Feed one sample per simulated second
定位样本|Locate sample
前进1秒|Step 1 s
从头开始|Restart
跳转|Jump
数据按时间顺序送入现有模型，测试实时预测流程。当前不连接设备；加速只改变查看节奏。|Chronological simulated samples; playback speed changes viewing pace only.
采集参数流|Input stream
实时推理流程|Inference
数据窗口 · 最近 60 个采样|Latest 60 samples
窗口标准化对比 · 阴影为换件 · UTC+8|Window z-scores · exchange shading · UTC+8
特征提取|Feature extraction
项派生特征|derived features
同工况偏移 Top 3|Top 3 state-relative deviations
神经网络推理|Neural inference
历史表征|History encoding
隐藏层|Hidden layer
寿命输出|Life output
个单元|units
真实全连接输出头 · 时序特征已编码|Learned dense head · encoded temporal features
风险校准|Risk calibration
充足|Healthy
关注|Watch
警告|Warning
严重|Critical
稳定工况偏离 > 3σ 预警|Alert above 3σ in stable operation
模型输出|Model outputs
剩余带电寿命|Remaining energized life
推理耗时|Inference time
喷枪健康度|Gun health
剩余寿命范围（小时）|Remaining life range (hours)
剩余件数范围|Remaining piece range
剩余可喷件数|Remaining pieces
剩余件数|Remaining pieces
未来5分钟异常风险|Next 5 min anomaly risk
当前未识别到异常|No anomaly detected
未识别到异常|No anomaly detected
等待完整窗口|Waiting for a complete window
模拟输入|Simulated input
每秒生成 · 输入与预测同步|1 Hz generation · synchronized predictions
根据已有数据分布生成新样本，并送入模型实时推理|Generate new samples from existing data distributions and run live model inference
料斗健康度|Tank health
60 秒后料斗压力|Tank pressure in 60 s
压力趋势|Pressure trend
平稳|Stable
上升|Rising
下降|Falling
预计异常发生时间|Estimated time to anomaly
暂无明确预报|No specific forecast
查看全部模型输出|View all outputs
新对话|New chat
本地模型未连接|Local model disconnected
重新检查|Check again
围绕当前产线数据展开讨论|Discuss current production data
结合模拟工况、模型预测和测试报告，理解设备运行状态。|Explore simulated operation, predictions and evaluation reports.
21项过程参数|21 process parameters
当前预测样本|Current sample
独立测试报告|Holdout report
理解当前预测|Understand predictions
寿命、健康度与风险等级|Life, health and risk
分析异常原因|Explore anomaly causes
参数变化与模型贡献|Parameter changes and contributions
阅读模型报告|Read model report
误差、区间与未达标项|Errors, intervals and unmet targets
AI入口已恢复。模型就绪后即可对话；当前不会生成预设回答。|Chat is available once a local model is connected. No canned answers.
发送|Send
本轮仅恢复入口与连接状态，本地模型尚未启用。|Local model not yet enabled.
连接信息|Connection details
本地模型服务|Local model service
原 Open WebUI 配置|Original Open WebUI configuration
仅检查本机地址，不连接远程服务器。|Local addresses only; no remote server connection.
本地数据与模型已就绪|Local data and models ready
模拟数据|Simulated data
条逐秒记录|one-second records
完整寿命周期|Complete lifecycles
整枪更换 · 另有|Whole-gun replacement · plus
个截尾周期|censored cycle
过程参数|Process parameters
运行状态|Operation state
机器消息|Machine message
采样间隔|Sampling interval
工件逐件送入 · 单支在役喷枪|Sequential pieces · one active gun
当前预测|Current prediction
数据源：本地模拟数据|Source: local simulation
进入实时预测|Open realtime prediction
由已训练神经网络计算|Computed by the trained neural network
独立测试结果|Holdout evaluation
合成数据|Synthetic data
寿命平均误差|Life MAE
寿命解释度|Life R²
异常识别准确率|Anomaly accuracy
宏平均|Macro
寿命误差、寿命解释度、异常 F1 三项中，|Across life MAE, life R² and anomaly F1,
项未达标|target(s) unmet
。当前为独立合成数据测试结果。|. Results are from synthetic holdout data.
查看完整模型报告|Full model report
快捷访问|Quick access
参数趋势|Parameter trends
寿命周期|Lifecycle
当前模型|Current model
更新于|Updated
神经元与连接|Neurons & connections
关闭神经网络细览|Close neural detail
关闭详情|Close details
关闭|Close
采集参数|Input parameters
同工况偏移|State-relative deviation
当前预警原因|Current warning reasons
寿命 / 健康|Life / health
料斗压力|Tank pressure
异常 / 原因|Anomaly / causes
窗口状态|Window status
剩余带电寿命与日历时间不同。|Energized life differs from elapsed calendar time.
料斗当前压力|Current tank pressure
60秒后预测压力|Predicted pressure in 60 s
预测趋势|Predicted trend
当前异常类型|Current anomaly type
当前异常概率|Current anomaly probability
未来5分钟最可能状态|Most likely state in next 5 min
未来5分钟异常概率|Next 5 min anomaly probability
原因候选|Candidate causes
当前未识别到异常，因此不列出异常原因。|No anomaly detected; no candidate causes listed.
已识别到异常，但目前没有足够的参数贡献证据。|Anomaly detected; insufficient contribution evidence.
贡献率表示模型敏感性，不等于物理因果；同工况3σ偏离只在稳定工况判定。|Contributions indicate sensitivity, not causality. State-relative 3σ alerts apply only in stable operation.
当前轨迹|Current trace
正常|Normal
真实激活|Real activations
对照基线|Reference baseline
小时|hours
预测|Prediction
独立测试|Holdout test
有效窗口|valid windows
训练窗口|training windows
单产线|Single line
数值|numeric
参数|parameters
采样|sampling
状态|state
消息|message
周期内|Within cycle
喷枪|Gun
寿命|Life
误报|false positives
目标|target
宏F1|Macro F1
截尾|Censored
启动吹扫|Startup purge
点火稳定|Ignition
送粉准备|Feed prepare
清粉|Powder clear
更换工件|Piece exchange
停机吹扫|Shutdown purge
冷却|Cooling
待机|Standby
整枪更换|Gun replacement
喷涂|Spraying
当前样本|Current sample
周期|cycles
推理|Inference
个|\u0020
项|\u0020
件|pieces
秒|s
约|about`;
  const extra =
    "19 项数值与 2 项离散输入形成 88 项近期特征；完整历史另生成 61 项累计与慢变化特征。下方为同工况偏移。|19 numeric and 2 categorical inputs form 88 recent features; complete history adds 61 cumulative and slow-changing features.\n同工况偏移 · 条长按 |偏移| / 3σ 显示，超过满格仍保留实际数值。|Bar length: absolute deviation / 3σ; values beyond the scale remain visible.\n完整预测输出|Complete predictions\n寿命提示|Life status\n剩余带电寿命尚未进入24小时提示范围。|Remaining energized life is above the 24-hour alert threshold.\n判断当前是否出现五类已建模异常；与寿命提示分别计算。|Detects five modeled anomaly classes, independently of life status.\n未来300秒内出现异常的模型估计，不是喷枪报废概率。|Estimated anomaly risk over 300 seconds, not gun failure probability.\n模拟真值（仅对照）|Simulated truth (reference only)\n独立模拟测试平均误差|Synthetic holdout MAE\n保持当前值的对照误差|Last-value baseline MAE\n稳定工况偏离 > 3σ：参数警告|Stable-operation deviation > 3σ: parameter warning\n整枪更换时寿命不可用。时间阈值为模拟测试口径。|Life is unavailable during replacement. Thresholds apply to simulated tests.\n当前无触发原因|No current triggers\n当前：|Current:\n";
  const map = new Map(
    (pairs + "\n" + extra)
      .trim()
      .split("\n")
      .map((l) => {
        const i = l.lastIndexOf("|");
        return [l.slice(0, i), l.slice(i + 1)];
      }),
  );
  for (const l of "稳定工况偏离 > 3σ：参数预警|Stable-operation deviation > 3σ: parameter warning\n60秒后压力 MAE|Pressure MAE at +60 s\n选择一个模型查看报告。|Select an output to view its report.\n回归输出|regression outputs\n有效测试窗口|valid test windows\n剩余喷涂件数|Remaining pieces\n60秒后料斗压力|Tank pressure at +60 s\n整枪隔离|Gun-level split\n源数据每秒1条；训练每60秒提取一个60秒窗口。标签不作为输入特征。|Source: 1 Hz; one 60-s training window per minute. Labels excluded from inputs.\n源数据行数|Source rows\n训练 / 校准 / 测试|Train / calibration / test\n终点前≤4h MAE|Near-end ≤4h MAE\n执行方案输出核对|Output requirements\n数据范围|Data coverage\n冷却水路受限|Cooling circuit restriction\n载气泄漏|Carrier gas leak\n送粉机构卡滞|Powder feeder jam\n主气供给下降|Primary gas reduction\n料斗压力损失|Tank pressure loss\n全周期运行轨迹|Full lifecycle trace\n查看选中时段|Explore selected range\n当前周期|Current cycle\n异常与维护|Anomalies & maintenance\n下载完整数据|Download full dataset\n导入小样本，检验预测流程|Import a sample to test predictions\n下载示例 CSV|Download sample CSV\n拖入 CSV 文件，或点击选择|Drop a CSV file or click to select\n在内存中检查，不覆盖已有数据|Validated in memory; existing data retained\n检查并试推理|Validate & predict\n数据完整性|Data integrity\n已检查记录|Checked records\n缺失过程值|Missing process values\n时间间隔异常|Irregular time intervals\n重复记录|Duplicate records\n过程值、时间间隔与重复记录|Values, intervals and duplicate records\n参数与文件格式|parameters & file format\n查看字段名称、单位和模拟数值范围|Field names, units and simulated ranges\n查看字典|Open dictionary\n搜索参数或单位|Search parameter or unit\n逐秒|1 Hz\n分钟|min\n每秒采样|1 Hz sampling\n条记录|records\n最大|max.\n文件|file\n窗口|windows\n输入|Inputs\n输出|Outputs\n回归|Regression\n分|points\n支|guns\n"
    .trim()
    .split("\n")) {
    const i = l.lastIndexOf("|");
    map.set(l.slice(0, i), l.slice(i + 1));
  }
  map.set("清空选择", "Clear");
  for (const [zh, en] of [
    ["显示间隔", "Display interval"],
    ["定位", "Position"],
    ["完整带电寿命", "Complete energized life"],
    ["异常事件", "Anomaly events"],
    ["喷枪安装顺序", "Gun installation order"],
    ["带电小时", "Energized hours"],
    ["持续", "Duration"],
    ["查看曲线", "View trace"],
    ["整支喷枪更换", "Whole-gun replacement"],
    ["寿命终点", "End of life"],
    ["次", "events"],
    ["21参数 / 1秒采样", "21 parameters / 1 Hz"],
  ])
    map.set(zh, en);
  // Whole realtime phrases are translated before the legacy word substitutions.
  // This also covers accessible names; partial substitutions produced mixed scripts.
  for (const [zh, en] of [
    ["此服务未配置模拟数据与模型产物，训练与测试报告暂不可用。实测模型的输出见实时预测，实测数据见数据中心。", "Simulation artifacts are unavailable. View measured outputs in Realtime prediction and recorded data in Data center."],
    ["数据质量", "Data quality"],
    ["采集时间轴", "Recording timeline"],
    ["时间轴范围", "Timeline range"],
    ["曲线布局", "Chart layout"],
    ["送料量", "Feed rate"],
    ["喷枪电压", "Gun voltage"],
    ["料斗重量", "Hopper weight"],
    ["超出", "outside"],
    ["低于", "below"],
    ["设备参数视图", "Equipment parameter views"],
    ["收起导航", "Collapse navigation"],
    ["展开导航", "Expand navigation"],
    ["主导航", "Main navigation"],
    ["切换深浅主题", "Switch theme"],
    ["切换语言", "Switch language"],
    ["设备工作区", "Equipment workspace"],
    ["趋势参数", "Trend parameter"],
    ["数据视图", "Data views"],
    ["工作台导航", "Workbench navigation"],
    ["启动进度", "Launch progress"],
    ["待启动", "Waiting"],
    ["剩余带电寿命仪表", "Remaining life gauge"],
    ["HA ANN 实时预测可视化", "Realtime prediction \u00b7 DePuy Synthes"],
    ["数据中心 · HA", "Data center \u00b7 DePuy Synthes"],
    ["HA 模型训练工作台", "Training workbench \u00b7 DePuy Synthes"],
    ["训练报告尚未接入", "Training reports unavailable"],
    ["此服务未配置模拟数据与模型产物，训练与测试报告暂不可用。实测模型的输出见实时预测。", "Simulation artifacts are unavailable. View measured model outputs in Realtime prediction."],
    ["打开实时预测", "Open realtime prediction"],
    ["打开数据中心", "Open data center"],
    ["本地模型已连接", "Local model connected"],
    ["设置", "Settings"],
    ["重新检查连接", "Check connection"],
    ["对话数据范围", "Conversation data scope"],
    ["建议问题", "Suggested questions"],
    ["输入问题", "Enter a question"],
    ["本地模型", "Local model"],
    ["选择本地AI模型", "Select local AI model"],
    ["HA 产线 ANN 实时预测推理流程", "HA line realtime neural inference"],
    ["选择推理模型", "Select inference model"],
    ["实时工艺参数", "Recorded process inputs"],
    ["最近数据窗口", "Recent data window"],
    ["特征提取、神经网络推理与风险校准", "Features, neural inference and risk thresholds"],
    ["特征提取、模型推理与风险校准", "Features, model inference and risk thresholds"],
    ["放大查看完整特征提取", "Inspect features"],
    ["放大神经元与连接", "Inspect neurons and connections"],
    ["神经元与连接；激活仅在适配的神经网络接入后显示", "Neurons and connections; activations require a connected neural model"],
    ["放大查看完整风险校准", "Inspect risk thresholds"],
    ["放大查看全部预测输出", "Inspect all predictions"],
    ["剩余寿命", "Remaining life"],
    ["更多预测指标", "Risk details"],
    ["查看全部模型输出", "All predictions"],
    ["DS 智能助手", "Equipment assistant"],
    ["设备智能助手", "Equipment assistant"],
    ["μs（原标注，待确认）", "µS (source unit, unverified)"],
  ]) map.set(zh, en);
  let sorted = [];
  function prepare() {
    for (const d of Object.values(window.P2Translations || {}))
      for (const k of Object.keys(d.zh || {}))
        if (d.en?.[k] && !map.has(d.zh[k])) map.set(d.zh[k], d.en[k]);
    sorted = [...map].sort((a, b) => b[0].length - a[0].length);
  }
  const enabled = () =>
    document.documentElement.lang === "en" || localStorage.getItem("haLang") === "en";
  function text(v) {
    if (typeof v !== "string" || !enabled() || !/[\u4e00-\u9fff]/.test(v)) return v;
    if (map.has(v.trim())) return v.replace(v.trim(), map.get(v.trim()));
    for (const [zh, en] of sorted) v = v.split(zh).join(en);
    return v;
  }
  function object(v) {
    if (typeof v === "string") return text(v);
    if (Array.isArray(v)) return v.map(object);
    if (v && typeof v === "object")
      return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, object(x)]));
    return v;
  }
  const attrOriginals = new WeakMap();
  const originals = new WeakMap();
  const titleOriginal = document.title;
  let queued = false;
  function apply() {
    queued = false;
    document.title = enabled() ? text(titleOriginal) : titleOriginal;
    for (const el of document.querySelectorAll("[title],[placeholder],[aria-label]")) {
      const memo = attrOriginals.get(el) || {};
      for (const attr of ["title", "placeholder", "aria-label"]) {
        if (!el.hasAttribute(attr)) continue;
        const current = el.getAttribute(attr),
          old = memo[attr],
          original = old && old.output === current ? old.original : current,
          output = enabled() ? text(original) : original;
        if (output !== current) el.setAttribute(attr, output);
        memo[attr] = { original, output };
      }
      attrOriginals.set(el, memo);
    }
    // Whole subtrees are skipped: scripts and fields, and text that someone wrote (questions and
    // model answers in the AI chat). Substituting words inside an answer would change what it says,
    // and walking a long answer on every streamed frame made the reply stutter.
    const w = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
      acceptNode: (node) =>
        node.nodeType === 3
          ? NodeFilter.FILTER_ACCEPT
          : node.matches("script,style,textarea,[data-no-i18n],.markdown,.thinking-flow,.chat-message .bubble")
            ? NodeFilter.FILTER_REJECT
            : NodeFilter.FILTER_SKIP,
    });
    let n;
    while ((n = w.nextNode())) {
      const old = originals.get(n);
      let original = old && n.textContent === old.output ? old.original : n.textContent;
      const output = enabled() ? text(original) : original;
      if (output !== n.textContent) n.textContent = output;
      originals.set(n, { original, output });
    }
  }
  function schedule() {
    if (!queued) {
      queued = true;
      requestAnimationFrame(apply);
    }
  }
  window.P2Locale = { text, object, apply: schedule };
  document.addEventListener("DOMContentLoaded", () => {
    prepare();
    apply();
    new MutationObserver(schedule).observe(document.body, {
      subtree: true,
      childList: true,
      characterData: true,
    });
    new MutationObserver(schedule).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["lang"],
    });
  });
})();
