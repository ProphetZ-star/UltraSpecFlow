# TR Studio（暂名）· 时间分辨光谱处理

从 Kerr Studio 拆出来的离线处理软件：处理 Kerr 门控 TRPL 和二维瞬态吸收（TA）数据，出版图交给 NatureStyle。
设计见画布 https://claude.ai/artifact/Wt9PF5gXUTP5LkvfzNVFGJ 。

当前进度：**处理内核 `trcore` 与图形界面 `trgui`（PySide6 + pyqtgraph）的第一版都已完成，并按 2026-12-11 审核报告修订。**
分析页的系列汇总、谱特征、各向异性是 v2，做好之前不在界面上出现。

## 2026-12-11 审核后的修订

审核报告（Codex 工作区 `TR Studio/TR Studio 审核报告.md`）的问题逐条复现后处理如下，对应测试在 `tests/test_review.py`（只用合成数据，离开这台电脑的目录结构也能跑）：

| 问题 | 处理 |
| --- | --- |
| Kerr 有效帧权重与饱和口径 | 导入保留每轮每延时的有效帧数 `frame_counts` 和逐像素饱和掩膜 `saturated`；新步骤“轮次合并与饱和规则” `round_average`：按帧（Kerr Studio，1 帧 10 + 3 帧 30 → 25）或按轮等权（→ 20）；饱和按窗口（窗口内有饱和像素就去掉该轮该点，Kerr Studio）或按像素。Kerr-默认模板用 Kerr Studio 的两条规则 |
| 啁啾后裁剪留下区间外的点 | 裁剪把物理时间区间外的点设为 NaN |
| `aligned()` 跨缺口插值 | 只有前后两个实测点都有值才插值，缺测、掩膜、饱和点不会被补出来；饱和掩膜随之对齐 |
| 单曲线窗口与分箱的啁啾展宽 | 拟合警告写明窗口内 t₀ 跨度；分箱记录箱内 t₀ 最大差（`bin_t0_spread`），超过 IRF 的 20 % 时警告“不分箱再拟合起始段” |
| 单位静默出错 | 矩阵表头逐格识别时间单位（`0.5ns, 1ps, 2ps` → 500, 1, 2 ps），有的写单位有的不写则拒绝；光谱轴识别 eV / cm⁻¹；导入页可手动指定，预览写明是识别的还是“假定”的。实测 IRF 用 `read_irf`，表头没有时间单位就要在拟合页选单位，不再把 200 fs 当 200 ps |
| 默认 TA 模板缺负延时报错 | 零点前背景没有可用延时时不报错，跳过并在日志里写“未执行” |
| nm → eV 雅可比 | 改为可选（默认不乘）：只有每 nm 的谱密度才乘 λ²/hc，单位随之改为每 eV |
| 固定参数被重排错位 | 用户固定了某个 A 或 τ 时不再按寿命重排，固定标记、值和误差留在同一行；没有固定时重排也同步固定列表。给定 τ 时其他寿命的初值避开它（否则两分量会粘在一起） |
| 双分子模型发散 | 改为 A / (1 + k\|A\|t)：A 的符号是信号符号，\|A\| 定衰减尺度 |
| 光谱轮间误差 | 先逐轮平均延时窗口，再算轮间标准误（共享偏置的例子由 0.354 改为正确的 0.500） |
| χ²ᵣ 含义 | 未加权时界面显示“残差方差（不是拟合优度）”，按 σ 加权时才称 χ²ᵣ |
| 拟合出图 | 使用 TR Studio 的拟合列直接画观测、拟合、残差及可用的 IRF。 |
| 导出删整行 | 二维图里少量孤立缺失点（≤ 5 % 列）只为画图沿波长补齐，更多才删行；删了多少、补了多少显示在出图任务详情里；同时写完整数据表 `_全部数据.csv`（空格 = 无值） |
| “仅此数据”移除步骤删了模板 | 单数据范围下变为本数据停用（覆盖），模板不变；模板范围按钮写明“影响 N 份数据”，多于一份要确认 |
| 拟合只在内存 | 单曲线和全局分析的设置与结果摘要存进项目（`Entry.analysis`）；重开项目后拟合页按原设置自动重拟合，分析页恢复设置 |
| 替换源文件后缓存与出图状态不变 | 读文件的缓存键和数据指纹含文件大小与修改时间，处理链和拟合里引用的响应、IRF 文件也计入；出图任务自己的设置也进指纹 |
| 相对路径检查与加载不一致 | 统一按项目文件所在目录解析；`Project.relink()` 可把条目指向移动后的文件 |
| 外部 R(λ) 极小值 | `apply_response` 把低于峰值 5 % 的像素设为无响应（与 Kerr Studio 相同，可调） |
| 去拟合不带宽度、出图不带归一化 | 探索页带中心和半宽到拟合页；动力学和光谱出图按屏幕上的归一化方式（峰 / 某点 / 面积）在 TR Studio 里算好写入 CSV |
| 图表可读性 | 对数段按每个数量级的像素宽度决定标 1、2、5 还是全部；预处理前后二维图在单位相同时共用色标 |
| 拟合表 | 拆成“初值（输入）”和只读“拟合值”两列 |

### 集成版使用说明

- 在导入队列中选中一行可编辑该文件的设置。读取期间锁定设置，“取消导入”仍可用。要改变已登记数据的单位，请使用“重导当前数据”并核对确认框。
- 修改初值、固定项或其他拟合条件后，旧曲线、残差和参数值会清空。请重新拟合，再导出参数表或加入出图。已加入的任务保留创建时的拟合设置，重算使用当前处理链。
- 单曲线拟合和动力学出图记住原光谱单位。切换 nm / eV 时按窗口两端分别换算，多条曲线逐条换算。探索页的共用半宽按光标位置换算。若只要最近的单个测量通道，半宽填 0。中心越界或非零窗口内没有测量通道时，请重新选区。
- 旧项目中未记录光谱单位的单曲线拟合不会自动重算。请核对中心和半宽后重新拟合，并重新添加缺少单位的拟合、动力学及按光谱位置归一化的出图任务。
- 单曲线拟合默认以初始 t₀ − 2·FWHM 之前的观测均值固定偏置，用整条曲线选基线。自动窗口仅在噪声尺度可分辨、异常只出现在同一侧时修剪连续的边界异常。知道无信号区间时，可填写“基线起 / 止”，软件对指定区间直接取平均；两端均用 ps，终点早于初始 t₀。偏置行的提示可查看取点数量和剔除延时。基线不足两个有效点时，本次改为自由拟合。固定基线所得局部标准误以该基线值为条件，未计入基线估计的不确定度。
- 调用 `fit_trace` 时，`initial['t0']` 和 `initial['fwhm']` 分别优先于同名参数。t₀ 的拟合上下界围绕生效的初值设置，半宽为 2 ps 与 5 倍 FWHM 中的较大值。采用实测 IRF 时，宽度由响应核的等效 FWHM 决定。
- “零点前平均”模式下，`fit_rounds` 对每轮使用与总拟合相同的初始 t₀ 和初始宽度，使候选基线窗一致。各轮根据自己的有效点计算偏置。此前各轮从总拟合求出的 t₀ 起步，起点变化可能让轮间标准误略有变化。
- TA 拟合图按实际拟合区间出图，主图与残差使用相同的时间轴。正延时跨越至少一个数量级时用对数轴；覆盖零点并延伸到长延时的常见 TA 窗口使用前段线性、后段对数的坐标。完整观测仍保存在绘图 CSV 中。
- 探索页按数据集保存钉点并随光谱单位换算。分析页可检查覆盖率、多起点稳定性及条件数；“编辑”菜单可撤销或重做本会话的处理链编辑。

## 已定的范围（2026-12-10）

- 数据来源：先按 Kerr Studio 的 HDF5（schema v2）写；另有通用矩阵 CSV/TXT 导入，用于 TA 路径和 SimData 测试。TA 厂商格式等有样例文件再加。
- 使用 SciPy（拟合与全局分析）。
- 出版图只在装了 Origin 的电脑上生成；没有 Origin 时仍可导出 CSV 和任务表 `jobs.json`。

## 结构

```
trcore/
  model.py      Dataset：Z(t, λ) 按轮次保存 data[r, t, λ]，NaN 表示缺失或剔除
  io/           导入：kerr_h5（帧 → 每轮每延时的原始计数率；逐帧的饱和/温度/位置筛选在这里，背景与 R(λ) 存进 aux 交给处理链）、matrix（通用矩阵；read_columns 读两列文件如响应、IRF）
  steps.py      处理步骤与 Recipe（JSON）；6 个物理阶段，阶段内顺序也固定
  slices.py     动力学切片、光谱切片、积分；双极信号安全的归一化
  fit.py        单曲线拟合：n 指数 / 拉伸指数 / 二阶复合 ⊗ 高斯或实测 IRF；局部误差 + 轮间误差
  globalfit.py  SVD；全局寿命拟合（变量投影，按列解析代入啁啾，可拟合 t₀(λ) 修正）→ DAS，并换算 EAS
  export.py     按 NatureStyle 预设写 CSV（按信号类型推荐预设，ps/ns 换算），生成任务；run_jobs() 调 Origin 出图
  ns_runner.py  在 Origin MCP 的 Python 里执行 plot_batch.batch()
  project.py    项目文件 .trsproj（JSON，原子写入：源文件路径 + SHA-256、导入选项、Recipe 或模板 + 单数据覆盖、出图任务）
trgui/
  session.py    界面背后的状态：项目、当前数据、处理结果缓存、模板 / 仅此数据两种修改范围、钉住的切片、拟合结果、出图任务
  mainwindow.py 顶栏（六个页面、模板标签、覆盖计数）、左栏、中间与右侧面板；文件菜单（新建 / 打开 / 保存项目）
  sidebar.py    左栏：按系列分组的数据；按阶段分组的处理链（复选框就地启停，点名称进预处理，“仅此数据”标记，添加步骤）
  plotting.py   时间轴（线性 / 线性–对数 / 对数）、二维图（光标、啁啾叠加）、曲线图
  widgets.py    分段按钮、卡片、右侧面板、切片标签、步骤参数表单
  pages/        导入、预处理、探索、拟合、分析、出图
tests/          内核、离屏界面与审核回归测试，部分用例需要相邻的 Kerr 和 SimData 样例
```

处理步骤：`subtract_recorded_background`、`apply_response`（Kerr 仪器校正）、`select_rounds`（轮次选择 / 按相关系数剔除）、`round_average`（按帧或按轮合并、饱和按窗口或按像素）、`despike`、`mask_wavelengths`、`crop`、`subtract_pre_t0`、
`subtract_baseline`、`shift_time`、`chirp`（配套 `estimate_chirp` / `fit_chirp`）、`bin_wavelength`、`svd_denoise`、
`scale`、`to_energy`（雅可比可选，只用于每 nm 的谱密度）。

数据契约（按 2026-12-10 设计审核与 2026-12-11 复核修订）：
- 只存逐轮的 `data[r, t, λ]`，所有步骤逐轮作用；`z`、`sigma` 是派生量，拟合时才归约。
- 顺序完全固定：仪器校正 → 质量筛选 → 时间零点与啁啾 → 背景 → 区域 → 网格与单位，阶段内按步骤定义顺序（扣背景 → 除 R(λ)；分箱 → SVD → 缩放 → nm → eV）。`Recipe.add` 自动放到位，同一步骤只出现一次，`check()` 报告乱序。
- Kerr：`read_kerr` 默认只给原始计数率（每秒），背景与响应由 `subtract_recorded_background`、`apply_response` 完成（线性，与逐帧处理结果相同）；文件没有 R(λ) 时 `apply_response` 记一条说明、不改数据。旧的 `subtract_background=True` / `apply_response=True` 参数仍可用，内部调用同样的步骤。
- 拟合里的 t0 是叠加在各列 t₀(λ) 之上的 Δt₀。对 SVD 降噪后的数据拟合会给警告；用 `Recipe.apply(ds, skip=('svd_denoise',))` 取拟合用的数据。
- 实测 IRF：`fit_trace(..., irf=(t, y))`，按质心对齐、指数模型解析重卷积。全局分析仍是高斯 IRF。
- 啁啾只写 `aux['t_shift']`（每列的物理零点），不插值。单曲线和全局拟合在实测延时上解析使用它；二维图、光谱切片、导出 CSV 用 `Dataset.aligned()` 插值到公共时间轴。零点前背景、裁剪都按各列的物理时间。
- SVD 降噪：整列掩膜不参与分解，孤立 NaN 只为分解临时插值，算完还原。
- 项目里的数据可以跟随模板（`Entry.template`），只对这份数据成立的改动放 `Entry.overrides`，优先于模板。

## 环境与测试

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
```

出图需要 `..\NatureStyle` 与 Origin MCP 的 Python（默认 `C:\Users\prozh\Documents\Codex\MCP\originlab-mcp\.venv\Scripts\python.exe`），
可用环境变量 `TRSTUDIO_NATURESTYLE`、`TRSTUDIO_ORIGIN_PYTHON` 改路径。

## 启动界面

```powershell
.venv\Scripts\python.exe -m trgui
```

可直接带参数：一个 `.trsproj` 打开项目，数据文件则放进导入队列。

各页要点：
- **导入**：拖入或选择文件；通量、温度从文件名识别后可在表里改；右侧的格式、信号类型、轴方向、Kerr 逐帧筛选一改，预览立即按新设置重读。默认处理链按类型自动选模板（Kerr-默认 / TA-默认 / TRPL-默认）。
- **预处理**：一次看一个步骤处理前后的二维图和光谱。轮次步骤是相关系数柱状图，点柱子切换保留 / 剔除（存为本数据覆盖）；啁啾步骤可估计 t₀ 点、拟合多项式并写入；SVD 步骤看奇异值。顶部选“模板”或“仅此数据（覆盖）”。
- **探索**：二维图单击放光标，钉住波长 / 延时后在下方比较动力学和光谱；归一化保留符号；色标可手动。
- **拟合**：多指数 / 拉伸指数 / 双分子 ⊗ 高斯、实测或无 IRF（实测 IRF 要有时间单位）；参数表“初值（输入）”一列填的值和勾选的“固定”参与下一次拟合，“拟合值”一列只读。默认跳过 SVD 步骤。设置和结果随项目保存。
- **分析**：先看 SVD 选 k，再跑全局分析（平行 → DAS，顺序 → EAS），可看浓度和残差图。
- **出图**：任务只存“画什么、用哪份数据”，生成时按当前数据重写 CSV（拟合与全局分析会重算），数据变了就标“需要重新生成”。宽度 60 / 89 / 120 / 183 mm、高度、时间单位可逐张设。没有 Origin 时用“只导出 CSV”。

## 用法示例

```python
from trcore.io import load
from trcore.steps import Recipe
from trcore.fit import fit_rounds
from trcore.globalfit import global_fit
from trcore import export

ds = load(r'..\Kerr studio\data\Sample 01 TRPL.h5')
ds = Recipe().add('crop', t_min=-1, wl_min=520, wl_max=700).add('bin_wavelength', factor=4).apply(ds)
fit = fit_rounds(ds, 605, half_width=5, model='exp', n=2, fwhm=0.2)
g = global_fit(ds, k=2, fwhm=0.2, fit_fwhm=True)
jobs = [export.ta_map(ds, 'out')[0], export.kinetics_table(ds, [560, 605, 650], 'out')[0],
        export.component_spectra(g, ds, 'out')[0]]
export.run_jobs(jobs, 'out/figures')        # Origin + NatureStyle
```

## 已知限制

- 拟合图使用带 fit_from=columns 的 NatureStyle 预设，需要包含该选项的版本。输入表使用数字 nan 标记缺测，拟合线在缺口处分段；有正的轮间标准误时显示加权残差。
- 早先联调发现的 `ta_map` 非负色标、色标标题裁切、10ⁿ 位置、短对数段刻度、时间单位写死等问题，已在 NatureStyle 提交 8c63325（2026-12-10）里改掉。
- 处理日志（预处理页“这一步做了什么”）来自内核，目前是英文。
