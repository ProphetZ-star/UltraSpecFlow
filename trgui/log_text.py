"""Chinese presentation of core log messages. Dataset.log keeps the original text."""
import re

from trcore.steps import STEPS


def _units(note):
    return (note.replace('times in ps (no unit written: assumed)', '时间单位缺省，按 ps 读取')
            .replace('times converted to ps per header cell', '按各表头标注的单位换算至 ps')
            .replace('times ×', '时间乘以 ').replace(' to ps (unit from the header)', ' 换算至 ps（按表头）')
            .replace('times in ', '时间单位为 ').replace(' (set)', '（手动指定）')
            .replace('spectral axis in ', '光谱轴单位为 ').replace(' (assumed)', '（推定）')
            .replace('; ', '；'))


_RULES = [
    (r"Baseline window contains fewer than two usable delays \(upper edge (.+)\): offset fitted freely",
     r"基线窗内有效延时不足两个（上界 \1 ps），本次偏置已改为自由拟合"),
    (r"Subtracted the recorded background spectrum", "已扣除仪器记录的背景光谱"),
    (r"Subtracted each frame's lowest-5 % baseline \(mean over the frames of each point\)", "已扣除逐帧最低 5% 基线，每个时间点按帧取均值"),
    (r"Intensity response: none stored with the data and no file given; not applied", "数据未附强度响应，也未指定响应文件，已跳过校正"),
    (r"Divided by the intensity response (.+) \((\d+) pixel\(s\) without a response or below (.+?) of its peak set to NaN\)",
     lambda m: f"已用{('数据自带的响应' if m[1] == 'stored with the data' else m[1].removeprefix('from '))}校正强度，{m[2]} 个像素缺少有效响应或未超过峰值的 {m[3]} 倍，已置为 NaN"),
    (r"Rounds used (\d+)/(\d+)(?:, dropped ([^;]+))?(?:; correlation with median (.*))?",
     lambda m: f"采用 {m[1]}/{m[2]} 轮" + (f"，剔除 {m[3]}" if m[3] else "") + (f"；各轮与中位数的相关系数 {m[4]}" if m[4] else "")),
    (r"Round correlations: (\d+) measurable, (\d+) undefined, (\d+) passed",
     r"选中轮次中，\1 轮可计算相关系数，\2 轮无法计算，\3 轮达标"),
    (r"Correlation threshold (.+) not applied: no measurable correlations",
     r"选中轮次均无法计算相关系数，本次未按阈值 \1 剔除，请检查信号和缺失值"),
    (r"Correlation threshold (.+) not applied: no round reaches it \(best (.+)\); the signal may be too weak",
     r"没有轮次与中位数的相关系数达到 \1（最高 \2），可能信号太弱；本次未按相关系数剔除轮次"),
    (r"Bad pixels: none found \((.+) × local scale\)", r"坏像素：未发现（阈值 \1 倍局部尺度）"),
    (r"Bad pixels: (\d+) column\(s\) repaired by interpolation from their neighbours \(at (.+); (.+) × local scale\)",
     r"坏像素：修补 \1 列（\2），用两侧正常像素插值；数据和记录的背景一并修补"),
    (r"Despike: (\d+) point\(s\) replaced by the running median \(window (.+), (.+) σ\)", r"去尖峰，用滑动中位数替换 \1 个点（窗口 \2，阈值 \3 σ）"),
    (r"Despike \(rounds compared \((\d+) in use\)\): (\d+) point\(s\) replaced \((.+); window (.+), (.+) σ local\)",
     r"去尖峰（\1 轮互相比较）：替换 \2 个点（\3），阈值 \5 倍局部噪声"),
    (r"Despike \(along each spectrum\): (\d+) point\(s\) replaced \((.+); window (.+), (.+) σ local\)",
     r"去尖峰（沿光谱与邻点比较，窗口 \3）：替换 \1 个点（\2），阈值 \4 倍局部噪声"),
    (r"Masked (\d+) column\(s\) in (.*)", r"已屏蔽 \1 列，范围 \2"),
    (r"Cropped to (\d+) delays × (\d+) columns(?:; (\d+) point\(s\) per round outside the physical time range set to NaN)?",
     lambda m: f"裁剪后保留 {m[1]} 个延时 × {m[2]} 列" + (f"，每轮有 {m[3]} 个点超出物理时间范围，已置为 NaN" if m[3] else "")),
    (r"Pre-t0 background: no delays at or before (.+); NOT subtracted \(set the window or switch the step off for this dataset\)",
     r"零点前背景未扣除，没有 ≤ \1 的延时。可调整窗口或对该数据停用此步"),
    (r"Subtracted the mean of the delays up to (.+) before each column's t0 \((.+) delays per column, per round\)(?:; (\d+) column\(s\) had none and were left as they were)?",
     lambda m: f"逐轮逐列扣除背景，取相对各列 t₀ 不晚于 {m[1]} 的均值，每列 {m[2]} 个延时" + (f"；{m[3]} 列没有有效延时，保留原值" if m[3] else "")),
    (r"Subtracted each spectrum's (.+)th percentile as a constant offset", r"已扣除每个光谱的第 \1 百分位数作为常数基线"),
    (r"Time zero moved to (.+)", r"时间零点移至 \1"),
    (r"Chirp set: t0\(λ\) spans (.+) \(order (.+), reference (.+)\); data not resampled", r"已设定啁啾，t₀(λ) 跨度 \1（\2 阶，参考位置 \3），保留原始采样"),
    (r"Wavelength binning: factor 1, nothing changed", "分箱因子为 1，保留原始波长轴"),
    (r"Binned (\d+) columns → (\d+) columns(?:; t0\(λ\) varies by up to (.+) inside a bin \(averaged: the onset is broadened by that much\))?",
     lambda m: f"每 {m[1]} 列合并，得到 {m[2]} 列" + (f"；箱内零点最大差为 {m[3]}，平均后起始信号会相应展宽" if m[3] else "")),
    (r"SVD denoise: kept (\d+) component\(s\); (\d+) isolated NaN point\(s\) interpolated for the decomposition only", r"SVD 降噪保留 \1 个分量，仅在分解时对 \2 个孤立缺失点进行插值"),
    (r"Scaled by (.+) → (.*)", r"信号乘以 \1，单位变为 \2"),
    (r"Axis converted to photon energy \(eV\) with the λ²/hc Jacobian \(values are a density per eV\)", "光谱轴转换为 eV，已乘以 λ²/hc，信号为每 eV 的谱密度"),
    (r"Axis converted to photon energy \(eV\); values unchanged \(per channel, not a spectral density\)", "光谱轴转换为 eV，保留每通道信号值"),
    (r"Jacobian condition number (.+): the lifetime errors may be unreliable", r"Jacobian 条件数 \1，寿命误差可能不可靠"),
    (r"Two adjacent lifetimes are within a factor 1\.5: compare with a fit with one component fewer",
     "相邻寿命比小于 1.5，请与少一个分量的拟合比较"),
    (r"(\w+): skipped \(not for (.+)\)", lambda m: f"{STEPS[m[1]].title if m[1] in STEPS else m[1]}不适用于 {m[2]}，已跳过"),
]

_ROUND = {
    'Round average: ': '轮次合并：', 'rounds pooled by frame': '按帧数加权', 'rounds pooled by round (equal weight)': '各轮等权',
    'frames per point ': '每点帧数 ', 'no frame counts with this data: rounds weighted equally': '无逐点帧数，各轮等权',
    ' saturated point(s)': ' 个饱和点', 'kinetics drop the whole point of the round in a window with a saturated pixel': '动力学窗口内出现饱和像素时，剔除该轮整个时间点',
    'kinetics drop saturated pixels only': '动力学仅剔除饱和像素', '; ': '；',
}
_KERR = {
    'no background recorded': '未记录背景', 'background recorded': '含记录背景',
    'no intensity response in the file': '未记录强度响应', 'intensity response stored': '含强度响应',
    'saturated points: ': '饱和点数 ', ' (saturated pixels excluded)': '（已剔除饱和像素）',
    'unstable-temperature frames: ': '温度不稳帧数 ', ' (excluded)': '（已剔除）',
    'off-position frames: ': '位移超差帧数 ', 'position tolerance: off': '未启用位移容差', '; ': '；',
}


def _phrases(line, phrases):
    for source, translation in phrases.items():
        line = line.replace(source, translation)
    return line


def log_text(line):
    if line.startswith('Imported matrix '):
        m = re.fullmatch(r'Imported matrix (.+): (\d+) delays × (\d+) columns \((rows|columns) are delays; (.*)\)', line)
        if m:
            axis = '行' if m[4] == 'rows' else '列'
            return f'已导入矩阵 {m[1]}，{m[2]} 个延时 × {m[3]} 列（延时按{axis}排列；{_units(m[5])}）'
    if line.startswith('Imported Kerr Studio HDF5 '):
        m = re.fullmatch(r'Imported Kerr Studio HDF5 (.+): (\d+) frames → (\d+) round\(s\) × (\d+) delays × (\d+) px \(raw counts per second; background and response are recipe steps\); (.*)', line)
        if m:
            return (f'已导入 {m[1]}，{m[2]} 帧，{m[3]} 轮 × {m[4]} 个延时 × {m[5]} 像素。'
                    f'原始单位为计数/秒，背景和响应在处理链中校正。{_phrases(m[6], _KERR)}')
    if line.startswith('Round average: '):
        return _phrases(line, _ROUND)
    if line.startswith('times '):
        return _units(line)
    for pattern, translation in _RULES:
        match = re.fullmatch(pattern, line)
        if match:
            return translation(match) if callable(translation) else match.expand(translation)
    return line
