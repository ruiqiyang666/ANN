(() => {
  const say = (zh,en) => P2.say(zh,en);
  const reasons = {
    offline:['现场采集未连接','Collector offline'], stalled:['现场采样停止更新','Collector has stopped updating'],
    connection_error:['看板连接中断','Dashboard connection interrupted'], unpowered:['设备未带电','Equipment not energized'],
    waiting_samples:['等待有效现场读数','Waiting for valid live readings'], idle:['等待连续加工的十秒决策点','Waiting for a 10-second processing decision'],
    waiting_history:['正在准备本周期的现场历史','Preparing current-cycle field history'],
    history_delayed:['现场历史尚未同步到当前时刻','Field history is catching up'],
    waiting_cycle:['等待核对喷枪登记和工时归零','Waiting for gun registration and hours reset'],
    paused_stale:['上次加工预测已过期','Last processing prediction is stale'],
    model_unavailable:['研究模型或采集档案不可用','Model or field archive unavailable'],
    error:['推理失败，正在重试','Inference failed; retrying'],
    warming_up:['正在读取所选模型','Loading selected model'], ok:['现场加工预测','Live processing prediction']
  };
  const blank = '—';
  function setText(node, value) {
    if (node.textContent !== value) node.textContent = value;
  }
  const formats = {};
  function clock(value) {
    const stamp = Date.parse(value);
    if (!Number.isFinite(stamp)) return blank;
    const lang = P2.lang();
    formats[lang] ??= new Intl.DateTimeFormat(lang === 'en' ? 'en-GB' : 'zh-CN', {
      timeZone:'Asia/Shanghai', year:'numeric', month:'2-digit', day:'2-digit',
      hour:'2-digit', minute:'2-digit', second:'2-digit', hourCycle:'h23'
    });
    return formats[lang].format(stamp);
  }
  const yesNo = value => typeof value === 'boolean' ? (value ? say('是','Yes') : say('否','No')) : blank;
  const plain = value => value == null || value === '' ? blank : String(value);
  const minutes = (value, unit) => Number.isFinite(value)
    ? P2.fmt(value, 1) + (unit === 'calendar_min' ? say(' 自然分钟', ' calendar min') : say(' 带电工作分钟', ' working min'))
    : blank;
  const signedMinutes = (value, unit) => Number.isFinite(value) && value > 0 ? '+' + minutes(value, unit) : minutes(value, unit);
  const timing = [
    ['predicted_product_start','预计产品开工（北京）','Expected product start (Beijing)',clock],
    ['suggested_notification_at','建议通知时刻（北京）','Suggested notice (Beijing)',clock],
    ['predicted_alarm_offset_min','距预警门槛余量','Margin to alert threshold',signedMinutes]
  ];
  const record = [
    ['alarm_triggered','该记录首次触发','First triggered at this record',yesNo],
    ['alarm_latched','该段预警已锁存','Alert latched',yesNo],
    ['first_alarm_at','首次预警（北京）','First alert (Beijing)',clock],
    ['notification_id','通知标识','Notification ID',plain],
    ['published_failures','已发布越界产品数','Published failures',plain],
    ['processing_eligible','符合该通道加工条件','Eligible processing record',yesNo],
    ['model_version','模型版本','Model version',plain],
    ['model_id','模型标识','Model ID',plain]
  ];
  const targets = {
    terminal_continuous_low_voltage_first_start:['距末期连续低压首件开工','Time to terminal low-voltage run'],
    next_single_low_voltage_product_start:['距下一件低压产品开工','Time to next low-voltage product'],
    next_single_feed_outside_product_start:['距下一件送粉越界产品开工','Time to next out-of-range feed product']
  };
  function rows(list, definitions, channel, unit) {
    if (!list.childElementCount) {
      for (const [key] of definitions) {
        const value = document.createElement('dd');
        value.dataset.value = key;
        list.append(document.createElement('dt'), value);
      }
    }
    for (const [key,zh,en,format] of definitions) {
      const value = list.querySelector('[data-value="' + key + '"]');
      const hideClock = unit !== 'calendar_min' && (key === 'predicted_product_start' || key === 'suggested_notification_at') && !channel?.[key];
      value.hidden = value.previousElementSibling.hidden = hideClock;
      setText(value.previousElementSibling, say(zh,en));
      setText(value, format(channel?.[key], unit));
    }
  }
  window.P2Booth2 = {
    draw(selected, inference, connected) {
      const box = document.getElementById('booth2Results');
      const method = document.getElementById('booth2Method');
      box.hidden = method.hidden = !selected;
      document.documentElement.toggleAttribute('data-booth2-view', selected);
      if (!selected) return;
      const tag = inference?.status || 'warming_up';
      const candidate = inference?.booth2;
      const recordAllowed = ['ok','paused_stale','idle','unpowered'].includes(tag);
      const board = connected && recordAllowed && inference.model_id === 'booth2_display' &&
        candidate?.data_mode === 'external_inputs' && candidate.model_status === 'research_display' ? candidate : null;
      const retained = Boolean(board && (tag !== 'ok' || board.stale));
      box.toggleAttribute('data-retained', retained);
      const reason = tag === 'ok' && !board ? 'waiting_history' : tag;
      let status = say(...(reasons[reason] || reasons.waiting_history));
      if (retained && tag !== 'paused_stale') {
        status += board.stale ? say(' · 上次加工预测（已过期）',' · Last processing prediction (stale)')
          : say(' · 上次加工预测',' · Last processing prediction');
      } else if (!board && ['unpowered','idle'].includes(tag) && reasons[inference?.history_status]) {
        status += ' · ' + say(...reasons[inference.history_status]);
      }
      const isCalendar = (board?.clock_unit || board?.voltage?.clock_unit) === 'calendar_min';
      setText(box.querySelector('h2'), say('剩余电极与送粉异常时间预测','Electrode & feed-rate remaining time'));
      setText(box.querySelector('.booth2-status'), say('模型接口 · ','Model interface · ') + status);
      setText(method, isCalendar
        ? say('按实际加工记录估计距产品开工的自然时间。建议通知设在预计开工前 150 分钟。该记录距建议通知为零或负数时已到门槛。',
          'Forecasts use calendar time to product start. Suggested notice is 150 minutes before that start. A zero or negative offset means the threshold was reached at the record.')
        : say('按带电工作分钟分别预测距下一件低压产品（< 51 V）与下一件送粉越界产品（< 9.1 或 > 11.1 g/min）开工的剩余时长，停机不扣减工作寿命。预警门槛默认 150 工作分钟，仅作只读辅助参考。',
          'Forecasts remaining energized working minutes until the next low-voltage (< 51 V) and out-of-range feed (< 9.1 or > 11.1 g/min) product start. Downtime does not consume working life; read-only advisory.'));
      for (const section of box.querySelectorAll('[data-forecast]')) {
        const key = section.dataset.forecast, channel = board?.[key];
        const unit = channel?.clock_unit || board?.clock_unit || 'working_min';
        const fallback = key === 'voltage'
          ? ['距下一件低压产品开工','Time to next low-voltage product']
          : ['距下一件送粉越界产品开工','Time to next out-of-range feed product'];
        setText(section.querySelector('h3'), say(...(targets[channel?.prediction_target] || fallback)));
        const value = channel?.processing_eligible ? channel.predicted_remaining_min : null;
        setText(section.querySelector('strong'), minutes(value, unit));
        const times = section.querySelector('.booth2-times'), details = section.querySelector('details');
        times.hidden = details.hidden = !channel;
        section.dataset.alert = String(channel?.alarm_latched === true);
        setText(details.querySelector('summary'), say('预警与加工记录','Alert and processing record'));
        rows(times, timing, channel, unit);
        rows(details.querySelector('dl'), record, channel, unit);
      }
      const stamp = box.querySelector('.booth2-stamp');
      const age = board?.data_age_seconds;
      setText(stamp, board ? say('周期 ','Cycle ') + plain(board.cycle_id) +
        say(' · 加工时刻（北京） ',' · Processing time (Beijing) ') + clock(board.last_processing_at) +
        (Number.isFinite(age) ? say(' · 记录距请求 ',' · Record age ') + Math.floor(age) + say(' 秒',' s') : '') : '');
    }
  };
})();
