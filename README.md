# TR Studio（暂名）· 时间分辨光谱处理

从 Kerr Studio 拆出来的离线处理软件：处理 Kerr 门控 TRPL 和二维瞬态吸收（TA）数据，出版图交给 NatureStyle。
设计见画布 https://claude.ai/artifact/Wt9PF5gXUTP5LkvfzNVFGJ 。

当前进度：**处理内核 `trcore` 与图形界面 `trgui`（PySide6 + pyqtgraph）的第一版都已完成，37 项测试通过。**
分析页的系列汇总、谱特征、各向异性是 v2，界面上先占位。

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
tests/          37 项测试：内核 32 项（Kerr 样例文件、SimData 的已知真值），界面冒烟 5 项（离屏）
```

处理步骤：`subtract_recorded_background`、`apply_response`（Kerr 仪器校正）、`select_rounds`（轮次选择 / 按相关系数剔除）、`despike`、`mask_wavelengths`、`crop`、`subtract_pre_t0`、
`subtract_baseline`、`shift_time`、`chirp`（配套 `estimate_chirp` / `fit_chirp`）、`bin_wavelength`、`svd_denoise`、
`scale`、`to_energy`（TRPL 乘 λ²/hc 雅可比）。

数据契约（按 2026-12-10 设计审核与 2026-12-11 复核修订）：
- 只存逐轮的 `data[r, t, λ]`，所有步骤逐轮作用；`z`、`sigma` 是派生量，拟合时才归约。
- 顺序完全固定：仪器校正 → 质量筛选 → 时间零点与啁啾 → 背景 → 区域 → 网格与单位，阶段内按步骤定义顺序（扣背景 → 除 R(λ)；分箱 → SVD → 缩放 → nm → eV）。`Recipe.add` 自动放到位，同一步骤只出现一次，`check()` 报告乱序。
- Kerr：`read_kerr` 默认只给原始计数率（每秒），背景与响应由 `subtract_recorded_background`、`apply_response` 完成（线性，与逐帧处理结果相同）；文件没有 R(λ) 时 `apply_response` 记一条说明、不改数据。旧的 `subtract_background=True` / `apply_response=True` 参数仍可用，内部调用同样的步骤。
- 拟合里的 t0 是叠加在各列 t₀(λ) 之上的 Δt₀。对 SVD 降噪后的数据拟合会给警告；用 `Recipe.apply(ds, skip=('svd_denoise',))` 取拟合用的数据。
- 实测 IRF：`fit_trace(..., irf=(t, y))`，按质心对齐、指数模型解析重卷积。全局分析仍是高斯 IRF。
- 已知问题：NatureStyle 的 `decay_residuals` 在 Origin 里自己重拟合尾部，Kerr 样例上 ExpDec2 不收敛（2026-12-11），需改成直接画 TR Studio 的拟合。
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
- **拟合**：多指数 / 拉伸指数 / 双分子 ⊗ 高斯、实测或无 IRF；参数表里键入的初值和勾选的“固定”参与下一次拟合（表里显示的拟合值不会被当作初值）。默认跳过 SVD 步骤。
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

- NatureStyle 的 `decay_residuals` 在 Origin 里自己重拟合尾部，Kerr 样例上不收敛，所以 TRPL 的“拟合”出图任务目前会失败（二维图、动力学、光谱、成分谱可以出）。待 NatureStyle 改成直接画 TR Studio 的拟合曲线后，`decay_trace` 要加一列 Fit。
- 早先联调发现的 `ta_map` 非负色标、色标标题裁切、10ⁿ 位置、短对数段刻度、时间单位写死等问题，已在 NatureStyle 提交 8c63325（2026-12-10）里改掉。
- 处理日志（预处理页“这一步做了什么”）来自内核，目前是英文。
