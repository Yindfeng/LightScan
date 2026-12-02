# 源码运行与构建

[返回项目首页](../README.md) · [使用指南](guide.md) · [许可与来源](credits.md)

普通使用者可以直接下载 [Windows 发布包](https://github.com/Yindfeng/LightScan/releases/latest)。本文面向阅读、修改与重新构建源码的开发者。

## 运行与测试

构建环境使用 Windows x64 和 Python 3.12。以下命令在源码根目录的 PowerShell 中执行，首次安装依赖需要访问软件包仓库：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

依赖固定在 [requirements.txt](../requirements.txt)。桌面控件使用 PySide6-Essentials，图像处理使用 opencv-python-headless，图形显示统一由 Qt 负责。

运行软件不需要安装训练框架。四个图像模型及 OCR 资源应位于 `assets/`，模型文件、来源和 SHA-256 见 [assets/models.json](../assets/models.json)。

## 构建 Windows 发布包

```powershell
.\build.ps1 -Python .\.venv\Scripts\python.exe
```

默认输出位置为 `dist/`，包含以下产物；`<版本>` 代表当前发布版本：

| 产物 | 用途 |
| --- | --- |
| `LightScan/LightScan.exe` | 可直接运行的程序目录 |
| `LightScan-<版本>-Windows-x64.zip` | Windows x64 便携包 |
| `LightScan-<版本>-source.zip` | 含模型的完整源码包 |

可用 `-BuildRoot` 和 `-DistRoot` 指定独立的构建、输出目录。版本需要在项目元数据、窗口、安装器和压缩包中保持一致。

便携包包含源码与许可文件。其中 `LightScan-<版本>-source-code.zip` 复用程序 `_internal/assets` 的模型以避免重复打包；重新构建前，按源码包中的 `MODEL-ASSETS.txt` 复制资源。单独下载的完整源码包已包含模型。

### 中文安装程序

先完成程序构建，再用 Inno Setup 6.7.3 的 `ISCC.exe` 编译安装脚本。将 Inno Setup 加入当前终端的 `PATH` 后执行：

```powershell
ISCC.exe installer\LightScan.iss
```

默认安装器文件名为 `LightScan-<版本>-Windows-x64-Setup.exe`，输出到 `dist/`。安装脚本支持通过 `AppDir` 与 `ReleaseDir` 指定程序目录和安装器输出目录。中文语言文件来源见[许可与来源](credits.md)。

发布前应验证程序、安装器、便携包与完整源码包，检查 ZIP 完整性、模型校验值，并比较打包程序与源码运行对真实图片的输出。

## 模型与压缩

| 用途 | 模型 | 随包文件 | 大小（十进制 MB） |
| --- | --- | --- | ---: |
| 纸张四角 | DocAligner LCNet100 | `corners.onnx.gz` | 2.24 |
| 曲面网格 | UVDoc | `page-grid.onnx.gz` | 14.68 |
| 阅读方向 | PP-LCNet | `orientation.onnx.gz` | 6.28 |
| 纸面光照 | DocRes | `restoration.onnx.gz` | 28.20 |

四个模型合计约 51.40 MB。定位、网格与纸面光照模型采用 FP16 权重存储加 gzip，推理仍使用 FP32；方向模型只做无损 gzip。压缩目标是分发文件大小，不表示运行内存或耗时同比下降。

模型在缩略图上估计几何与光照，再将确认的参数应用到原分辨率像素。DocRes 仅提供低频光照估计，预测结果不直接覆盖正文或照片。曲面展平需要文字行或横线支持；网格折叠、边界不可靠或校正缺少明确改善时，保留透视处理或提示检查。复杂书脊、严重遮挡和模糊照片仍需人工检查。

压缩数值验证见：

- [定位与网格模型压缩对比](../validation/alignment-compression.json)：18 个输入。
- [DocRes 压缩对比](../validation/docres-compression.json)：7 个输入中，FP16 相对 FP32 的最大通道误差低于 1/255；INT8 因误差更大未采用。

这些小样本数值比较不等于各种拍摄条件下的识别率或视觉效果保证。文字算法变更应同时检查小字字缝、淡笔迹、粗标题、表格线、彩色印章和照片，不能只凭锐度指标或单张标题判断清晰度。

### 重新转换 DocRes

仅在需要重新转换模型时运行以下脚本，参数应替换为本机 Python 3.12 路径和独立工作目录：

```powershell
.\tools\prepare_docres.ps1 -Python <Python3.12路径> -OutputRoot <独立工作目录>
```

脚本在独立环境安装转换依赖，按 [来源清单](../validation/docres-sources.json)中的固定来源与 SHA-256 校验权重，生成 `restoration.onnx.gz`。转换过程需要联网；PyTorch 环境和原始训练权重不打入应用。脚本只写入指定输出目录，不自动替换应用资源。

## 源码结构

| 模块 | 职责 |
| --- | --- |
| `main.py`、`ui/` | 桌面入口、任务调度、导出对话框、预览与裁剪交互 |
| `core/sources.py`、`core/model.py` | 文件检查、PDF 分类、文档状态与物理页面布局 |
| `core/geometry.py`、`core/table_geometry.py`、`core/enhance.py` | 纸边检测、透视与表格校正、纸面增强与色彩保护 |
| `core/scanning.py`、`core/restoration.py`、`core/surface.py` | 模型调度、DocRes 光照估计、曲面网格与文字行验证 |
| `core/jobs.py`、`core/cache.py` | 后台任务、暂停取消、预览缓存与会话清理 |
| `core/export.py` | 高分辨率排版、矢量嵌入、压缩搜索与文件提交 |
| `core/corners.py`、`core/conversion.py` | 四角模型与逐边验证、Word 排版、PDF 版面重建与离线 OCR |
| `assets/`、`LightScan.spec`、`build.ps1`、`package_release.py` | 运行资源、图标、样式与 Windows 打包 |
| `tests/` | 扫描质量、PDF 保真、排版、体积限制与文件保护回归测试 |
