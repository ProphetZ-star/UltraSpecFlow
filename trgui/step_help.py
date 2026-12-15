"""「这一步做了什么」: what a step does with the parameters now in the form (applied or not), and for a choice how
its options differ, with notes on what they change for the data at hand. Rich text for a QLabel."""
from html import escape

import numpy as np

from . import style


def fmt(*args, **kwargs):          # imported here, not at the top: widgets imports this module for its labels
    from .widgets import fmt as f
    return f(*args, **kwargs)

# step → param → [(value, short label, what it does)]
OPTIONS = {
    'subtract_recorded_background': {'source': [
        ('auto', '自动', '文件里有仪器记录的背景谱就扣它，没有时扣每帧基线。'),
        ('recorded', '记录的背景谱', '扣仪器单独记录的一条背景光谱：每个波长一个值，所有轮次和延时共用，按曝光时间换算成每秒计数。'
                                 '能去掉杂散光、环境光等随波长变化的背景；但测量过程中背景若有变化（如激光功率漂移），扣不干净。'),
        ('frame_baseline', '每帧基线', '每一帧取最低 5 % 像素的平均作为一个常数，从这一帧整条光谱里扣掉。'
                                     '能跟上每一帧的偏置和整体漂移，但只是常数，去不掉随波长变化的背景。'),
    ]},
    'round_average': {
        'weighting': [
            ('frames', '按帧（Kerr Studio）', '每个延时上，各轮的平均值按这一轮在该点的有效帧数加权，相当于把所有有效帧放在一起平均。'
                                             '有效帧多的轮次分量重。'),
            ('rounds', '按轮等权', '每轮在该点的平均值算一次，不管它有几帧。某轮某点只剩很少有效帧时，它的噪声也按一整轮计。'),
        ],
        'saturation': [
            ('window', '按窗口（Kerr Studio）', '取动力学时，某轮在某个延时，只要波长窗口里有一个像素饱和，就去掉这一轮在该延时的整个点。'
                                               '保守：部分饱和的点不会混进平均。'),
            ('pixel', '只去饱和像素', '只去掉饱和的像素，窗口里其余像素照常参与平均。保留的数据更多，但窗口平均可能因个别像素缺失略有偏差。'),
        ],
    },
    'to_energy': {'jacobian': [
        (False, '数值不变', '只把横轴从波长换成光子能量 E = hc/λ，每个通道的数值不变。适用于每像素计数、ΔA 等不是谱密度的量。'),
        (True, '乘 λ²/hc', '数据是“每 nm”的谱密度（如经过辐射定标的 PL 光谱）时，换成“每 eV”要乘 λ²/hc；长波一侧被放大，峰形和峰位会变。'),
    ]},
}


def choices(step, param):
    """[(value, short label)] for a ParamForm combo."""
    return [(v, short) for v, short, _ in OPTIONS[step][param]]


def _p(text):
    return f'<p style="margin:0 0 6px 0">{text}</p>'


def _option_list(title, options, chosen):
    rows = []
    for value, short, what in options:
        if value == chosen:
            rows.append(f'<p style="margin:0 0 4px 0; color:{style.TEXT}">● <b>{escape(short)}</b>（当前）：{escape(what)}</p>')
        else:
            rows.append(f'<p style="margin:0 0 4px 0; color:{style.TEXT_3}">○ {escape(short)}：{escape(what)}</p>')
    head = f'<p style="margin:2px 0 4px 0"><b>{escape(title)}</b></p>' if title else ''
    return head + ''.join(rows)


def _note(text):
    return f'<p style="margin:2px 0 6px 0; color:{style.TEXT_2}">{escape(text)}</p>'


def _range(values):
    a, b = float(np.nanmin(values)), float(np.nanmax(values))
    return fmt(a) if a == b else f'{fmt(a)}–{fmt(b)}'


def explain(step, values, ds):
    """Rich text for the step `step` with parameters `values`, on the data `ds` that enter the step (or None)."""
    v = values or {}
    aux = getattr(ds, 'aux', {}) if ds is not None else {}
    out = []
    if step == 'subtract_recorded_background':
        out.append(_option_list('背景来源', OPTIONS[step]['source'], v.get('source', 'auto')))
        if ds is not None:
            has_bg, has_fb = 'background' in aux, 'frame_baseline' in aux
            if has_bg:
                out.append(_note('这份数据有记录的背景谱，「自动」会扣它。'))
            else:
                out.append(_note('这份数据没有记录的背景谱' + ('，「自动」会用每帧基线。' if has_fb else '，也没有帧基线：这一步无法运行。')))
            if v.get('source') == 'recorded' and not has_bg:
                out.append(_note('选「记录的背景谱」会报错。'))
            if v.get('source') == 'frame_baseline' and not has_fb:
                out.append(_note('选「每帧基线」会报错：需要重新导入原始帧。'))
    elif step == 'round_average':
        out.append(_p('这一步不改数据，只记下规则；之后对各轮求平均、取动力学时按它来。'))
        out.append(_option_list('多轮合并', OPTIONS[step]['weighting'], v.get('weighting', 'frames')))
        if ds is not None:
            if 'frame_counts' in aux:
                fc = np.asarray(aux['frame_counts'], float)
                out.append(_note(f'这份数据每轮每点的有效帧数都是 {_range(fc)}，两种合并方式结果相同。' if np.nanmin(fc) == np.nanmax(fc)
                                 else f'这份数据每轮每点的有效帧数为 {_range(fc)}，两种合并方式的结果会有差别。'))
            else:
                out.append(_note('这份数据没有帧数信息，两种方式都按轮等权。'))
        out.append(_option_list('饱和点', OPTIONS[step]['saturation'], v.get('saturation', 'window')))
        out.append(_note('光谱和二维图总是只去掉饱和像素；这个选项只影响动力学。'))
        if ds is not None:
            n = int(np.asarray(aux['saturated']).any(axis=2).sum()) if 'saturated' in aux else 0
            out.append(_note('这份数据没有饱和点，两种规则结果相同。' if n == 0
                             else f'这份数据有 {n} 个（轮 × 延时）含饱和像素，两种规则的动力学会不同。'))
        if ds is not None and ds.n_rounds < 2:
            out.append(_note('这份数据只有 1 轮，多轮合并方式不起作用。'))
    elif step == 'to_energy':
        out.append(_option_list('数值', OPTIONS[step]['jacobian'], bool(v.get('jacobian', False))))
    elif step == 'apply_response':
        frac = v.get('min_fraction', 0.05)
        src = f'用文件 {escape(str(v["file"]))} 中的 R(λ)，插值到数据的波长上。' if v.get('file') else \
            '用数据自带的 R(λ)；数据没有时，这一步只记一条说明，不改数据。'
        out.append(_p('每个波长的信号除以强度响应 R(λ)，信号单位变成 a.u.。' + src))
        out.append(_p(f'R 低于其最大值 {fmt(frac)} 倍（{fmt(100 * float(frac or 0))} %）的波长设为缺失：除以很小的 R 只会放大噪声。'
                      '调高会去掉更多边缘波长，调低会保留更多但边缘更噪。'))
    elif step == 'select_rounds':
        rounds = v.get('rounds'); thr = v.get('min_correlation')
        n = ds.n_rounds if ds is not None else None
        out.append(_p('每一轮与各轮中位矩阵求相关系数 r，用来找出与其他轮不一致的轮次。'))
        out.append(_p('使用的轮次：' + ('全部' + (f' {n} 轮' if n else '') if not rounds
                                     else '第 ' + ', '.join(str(int(r) + 1) for r in rounds) + ' 轮') + '。'))
        out.append(_p('自动剔除：不自动剔除。' if thr is None else
                      f'自动剔除：在上面选中的轮次里只保留 r ≥ {fmt(thr)} 的轮；没有一轮达到时保留原选择并给出提示。'))
        if n == 1:
            out.append(_note('这份数据只有 1 轮，这一步不起作用。'))
    elif step == 'fix_bad_pixels':
        thr = v.get('threshold', 8.0)
        out.append(_p('修补探测器上每一帧都读数异常的像素：坏点、响应偏弱的像素或热像素。它们在每一轮、每个延时、'
                      '记录的背景里都比邻点高或低同样多，所以扣背景和去尖峰（按轮比较）都去不掉，扣完背景后在光谱上留下一根固定的尖刺或尖坑。'))
        out.append(_p('识别：在所有在用轮次、所有延时的平均光谱里（文件有记录的背景谱时也在背景谱里），'
                      f'找只有 1–2 个像素宽、比左右两侧都高或都低、超过 {fmt(thr)} 倍局部尺度的点。'
                      '局部尺度取局部噪声和邻点间起伏中较大的那个，所以光滑的谱峰不会被当成坏像素；三个像素以上宽的结构也不算。'))
        out.append(_p('修补：用两侧最近的正常像素按波长线性插值，数据和记录的背景一起修补，所以随后扣背景时不会再出现尖峰。'
                      '阈值越小找出的像素越多。'))
        if ds is not None:
            out.append(_note('这份数据有记录的背景谱，背景里的坏像素也会一起找出并修补。' if 'background' in aux
                             else '这份数据没有记录的背景谱，只在平均光谱里找。'))
    elif step == 'despike':
        size, thr = int(v.get('size', 5)), v.get('threshold', 6.0)
        k = int(np.count_nonzero(ds.round_used)) if ds is not None else None
        out.append(_p('只替换孤立的尖峰（宇宙射线、坏点）：沿光谱很窄、比左右两侧都高（或都低），'
                      f'并且超过 {fmt(thr)} 倍当地噪声的点。噪声按光谱各段分别估计，强信号处较大的正常起伏不算尖峰。'))
        rounds = _p('<b>3 轮及以上在用</b>：拿每一轮和其他轮比，用其他轮的中位数替换。某一轮整段波长的偏差不算尖峰。')
        single = _p(f'<b>少于 3 轮</b>：和光谱上相邻的 {size - 1} 个点比，用它们的中位数替换。')
        if k is not None:
            out.append((rounds if k >= 3 else single) + _note(f'这份数据有 {k} 轮在用，按上面这种方式。'))
        else:
            out.append(rounds + single)
        out.append(_p(f'窗口 {size}：越大，越能容忍宽一些的尖峰；阈值 {fmt(thr)}：越小替换越多，可能误伤噪声。'))
    elif step == 'subtract_pre_t0':
        lo, hi = v.get('t_min'), v.get('t_max', -0.5)
        out.append(_p(f'每轮、每个波长，减去零点前 {"最早" if lo is None else fmt(lo)} 到 {fmt(hi)} ps 这一段的平均值。'
                      '窗口按各列自己的 t₀(λ)，有啁啾时相干伪影不会落进窗口。'))
    elif step == 'subtract_baseline':
        out.append(_p(f'每条光谱减去它自己的第 {fmt(v.get("percentile", 5))} 百分位数，作为一个常数偏置。'
                      '适合没有记录背景的 TRPL；百分位越高扣得越多，可能把真实信号也扣掉一部分。'))
    elif step == 'shift_time':
        out.append(_p(f'整个时间轴平移，使 {fmt(v.get("t0", 0))} ps 成为新的零点。数据不变，只改时间坐标。'))
    elif step == 'chirp':
        out.append(_p('只记录各波长的零点 t₀(λ)，不插值数据：拟合按各列的物理时间计算，二维图和导出才按 t₀(λ) 对齐显示。'))
    elif step == 'mask_wavelengths':
        out.append(_p('把所列波长区间（如泵浦散射）设为缺失，之后的平均、拟合都跳过它们；原始数据不删除。'))
    elif step == 'crop':
        out.append(_p('只保留范围内的延时和波长。时间范围按物理时间（扣掉各列的 t₀），有啁啾时范围外的点设为缺失。'))
    elif step == 'bin_wavelength':
        out.append(_p(f'每 {int(v.get("factor", 2))} 个相邻波长列取平均：信噪比提高，光谱分辨率相应降低。'))
    elif step == 'svd_denoise':
        out.append(_p(f'每轮只保留前 {int(v.get("k", 5))} 个奇异分量。只用于看图，拟合默认跳过这一步。'
                      'k 太小会把弱的真实成分当噪声去掉。'))
    elif step == 'scale':
        out.append(_p(f'所有数值乘以 {fmt(v.get("factor", 1000))}，单位改为 {escape(str(v.get("unit", "")))}。'))
    return ''.join(out)
