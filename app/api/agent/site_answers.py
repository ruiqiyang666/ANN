"""Precise site facts rendered from this turn's cited evidence, never model guesses."""
import re
import math


def site_greeting(question, english=False):
    text=re.sub(r'[\s，,。.!！?？]+',' ',question).strip()
    if not re.fullmatch(r'(?:(?:你好|您好|hello|hi) ?)?(?:你能做什么|你有什么功能|介绍一下你的功能|what can you do)?',text,re.I) or not text:
        return None
    return ('I am Vega. I can check live equipment readings and model estimates, trace gun ID changes and counter resets, and compare historical trends, threshold events and collection quality. Tell me what you want to check.' if english else
            '我是 Vega，可以查询现场读数和模型预测，追溯枪号变化与计数重置，也可以比较历史参数、阈值越界和采集质量。你可以直接告诉我想查的参数或时段。')


def _prediction_lines(data, english, ref):
    prediction=data['prediction']
    def number(value):return f'{value:.6f}'.rstrip('0').rstrip('.')
    def valid(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    lines=[('Model: ' if english else '模型：')+data['model_id']+ref]
    moment=prediction.get('origin') or prediction.get('prediction_landmark') or prediction.get('timestamp')
    if moment:
        lines.append(('Prediction timestamp: ' if english else '预测时刻：')+str(moment).replace('T',' ')+ref)
    if valid(prediction.get('rul_hours')):
        lines.append(('Estimated remaining life: ' if english else '预计剩余寿命：')+number(prediction['rul_hours'])+(' hours' if english else ' 小时')+ref)
        interval=prediction.get('rul_interval_hours')
        if isinstance(interval,list) and len(interval)==2 and all(valid(v) for v in interval):
            lines.append(('Model interval: ' if english else '模型估计区间：')+' – '.join(number(v) for v in interval)+(' hours' if english else ' 小时')+ref)
        if valid(prediction.get('rul_pieces')):
            lines.append(('Estimated remaining pieces: ' if english else '预计剩余件数：')+number(prediction['rul_pieces'])+ref)
    elif data['model_id']=='electrode':
        lines.append('This model provides end-of-life warnings, not a remaining-life estimate.' if english else '该模型提供末期预警，不输出剩余寿命。')
    if valid(prediction.get('score')):
        lines.append(('Warning score: ' if english else '预警分数：')+number(prediction['score'])+ref)
    if valid(prediction.get('threshold')):
        lines.append(('Warning threshold: ' if english else '预警阈值：')+number(prediction['threshold'])+ref)
    if isinstance(prediction.get('alarm_active'),bool):
        lines.append((('Warning active.' if prediction['alarm_active'] else 'No active warning.') if english else ('当前已触发预警。' if prediction['alarm_active'] else '当前未触发预警。'))+ref)
    for risk in data.get('prediction_risks',[]):
        lines.append((risk['field'] if english else risk['label'])+(' risk probability: ' if english else '风险概率：')+number(risk['value'])+ref)
    lines.append('These are experimental model estimates; the warning score is not prediction confidence.' if english else '以上为实验模型估计；预警分数不代表预测置信度。')
    return lines


def site_answer(question, ledger, english=False):
    gun_question = re.search(r'换枪|枪号|Gun_Hours|点火|gun\s+(?:change|replacement|id)',question,re.I)
    for key, entry in reversed(list(ledger.records.items())):
        data=entry['data']
        if entry['error']:continue
        ref=f' [{key}]'
        def when(text):return str(text).replace('T',' ')[:19]
        def number(v):return f'{v:.3f}'.rstrip('0').rstrip('.') if isinstance(v,(int,float)) else str(v)
        if data.get('source')=='plc_history' and gun_question:
            rows=data.get('records',[])
            if not rows:
                return ('No gun ID changes were found within the covered PLC history. Counter resets alone do not confirm a physical replacement.' if english else '在已覆盖的 PLC 历史范围内，未查到枪号切换记录；单独计数重置不能确认机械换枪。')+ref
            plural=bool(re.search(r'所有|记录|几次|哪些|历次|all|records|how many',question,re.I))
            selected=rows if plural else rows[:1]
            lines=[('The records below show observed gun ID changes; physical replacement times remain unconfirmed. Times are collector reception times in Beijing time.' if english else '以下是检测到的枪号切换；机械换枪完成时间尚未确认。时间均为北京时间的采集接收时刻。')]
            if plural:lines.append(('Gun ID change records: ' if english else '枪号变化记录数：')+str(data['total_records'])+ref)
            for r in selected:
                lines.append(f"- {when(r['observed_at'])} "+('gun ID: ' if english else '枪号：')+f"{r['previous_gun_id']} → {r['gun_id']}"+ref)
                for reset in r.get('counter_resets',[]):
                    lines.append(f"- {when(reset['observed_at'])} "+('counter reset: ' if english else '计数重置：')+f"{reset['field']} {number(reset['before'])} → {number(reset['after'])}"+ref)
                powered=r.get('first_powered_observation')
                if powered:lines.append(f"- {when(powered['observed_at'])} "+('first subsequent powered observation, current ' if english else '随后首次观测到带电，电流 ')+number(powered['value'])+' A'+ref)
                if re.search(r'下降|回落|为什么|为何|why|drop',question,re.I):
                    for name,c in r.get('counters_at_change',{}).items():
                        if c['before'] is not None and c['after'] is not None:lines.append(f"- {when(r['observed_at'])} {name}: {number(c['before'])} → {number(c['after'])}"+ref)
            lines.append(('Gun_Hours units and reset rules still need confirmation from the PLC definition. These observations do not establish the cause of a counter decrease.' if english else 'Gun_Hours 的单位和复位条件仍待 PLC 定义核实；上述记录不能单独确定计数下降的原因。'))
            return '\n'.join(lines)
        if data.get('source')=='company_kepware_live':
            simple=gun_question and bool(re.search(r'当前|现在|目前|current|now',question,re.I)) and not re.search(r'为什么|为何|why|寿命|风险|life|risk|模型|model',question,re.I)
            prediction_question=bool(re.search(r'寿命|风险|预测|预警|life|risk|predict|warning',question,re.I))
            complex_question=bool(re.search(r'为什么|为何|对比|比较|解释|算法|why|compar|explain|algorithm',question,re.I))
            unavailable=data.get('prediction') is None and prediction_question
            ready=bool(data.get('prediction')) and prediction_question and not complex_question
            if not simple and not unavailable and not ready:continue
            states={
                'offline':('采集连接已断开，无法确认当前设备状态。','The collector is offline; current equipment state is unknown.'),
                'unknown':('状态参数质量不足，无法确认加工状态。','State inputs have insufficient quality; processing is unconfirmed.'),
                'unpowered':('当前未带电。','The equipment is not energized.'),
                'powered_not_confirmed':('设备已带电，但尚未满足确认加工的条件。','The equipment is energized, but processing conditions are not confirmed.'),
                'processing':('当前满足加工判定条件。','Current readings meet the processing conditions.')}
            lines=[states.get(data.get('operating_state'),states['unknown'])[bool(english)]+ref]
            if simple and data.get('connected'):
                if data.get('gun_id'):lines.append(('Gun ID: ' if english else '当前枪号：')+data['gun_id']+ref)
                for name,pattern in [('Ingitions',r'点火|ignition'),('Gun_Hours',r'Gun_Hours|运行时长')]:
                    if not re.search(pattern,question,re.I):continue
                    counter=(data.get('gun_counters') or {}).get(name) or {}
                    if counter.get('quality')=='good' and counter.get('value') is not None:
                        lines.append(name+': '+number(counter['value'])+ref)
                    else:lines.append(name+(': no valid current reading.' if english else '：当前无有效读数。')+ref)
                if re.search(r'Gun_Hours|运行时长',question,re.I):lines.append('Gun_Hours units and reset rules are unconfirmed.' if english else 'Gun_Hours 的单位和复位条件尚未核实，此处显示 PLC 原值。')
            if unavailable:
                lines.append(('Model ' if english else '模型 ')+data['model_id']+(' has no current prediction.' if english else ' 当前没有可用预测。')+ref)
                if not english and data.get('reason'):lines.append(data['reason']+ref)
            if ready:lines.extend(_prediction_lines(data,english,ref))
            return '\n'.join(lines)
    return None
