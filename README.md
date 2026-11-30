# 轻扫 LightScan 1.4.3

将照片拖进窗口，即可得到白底清晰的扫描页。软件在本机校正拍摄角度、均匀纸面亮度并增强墨迹，用同一种效果处理每张照片。

对于已经清晰的白底页面截图，轻扫会保留整页排版以及内嵌照片的色调。处理实拍件时，软件会检查自动裁切范围之外是否还有标题、批注等笔迹。复核后纸边仍然不可靠的页面会保留全幅并提示检查。

拍到桌面的表格会先按可见纸边裁正，再利用可辨认的多条横线和竖线校正轻微弯曲。纸边和横线已平直的材料使用透视矫正。软件从纸面分区估计偏色和亮度，处理同一页上的冷暖光与投影。证件照区域单独调整明暗，红章和彩笔保留颜色。边缘或表格线不足以支持校正时，可以在预览中检查原图和手动裁剪。

## 开始使用

Windows 10/11 x64 用户可直接下载 [中文安装程序](https://github.com/Yindfeng/LightScan/releases/download/v1.4.3/LightScan-1.4.3-Windows-x64-Setup.exe)。安装时可以勾选“创建桌面快捷方式”，也可以从开始菜单打开轻扫。在 Windows 的“已安装的应用”中可卸载。

1. 完整解压 Windows x64 便携包，双击 `LightScan.exe`。程序和同目录的 `_internal` 需要放在一起。
2. 拖入照片、PDF 或文件夹。左侧缩略图按顺序排列，中央默认显示扫描结果。文件夹递归读取，支持 JPG、JPEG、PNG、WEBP、BMP、TIFF 和 PDF，大批量材料可在后台处理。
3. 检查结果后点击导出。默认生成一份 A4、300 DPI 的合并 PDF。可在导出时更改保存位置、纸张、方向、页边距、分辨率和压缩品质，也可选择逐页 PDF、JPG 或 PNG。

当本机无法运行随包的定位或方向模型时，页面会标记“兼容处理”，仍可使用本地几何检测与扫描增强。预览失败时，导出窗口可重新读取源文件。

## 看图和整理

- 切换原图与扫描结果可检查笔画、手写批注和表格线。使用滚轮缩放，拖动画布查看细节。
- 扫描页按可阅读方向自动旋转。页边证据不足时会保留整个画面并标记检查；可手动拖动四角，或把页面再旋转 90°。
- 在页面列表中拖动即可调整顺序。可多选移除、清空列表，Ctrl+Z 撤销，Ctrl+Y 重做。清空操作只影响当前列表。
- 打开的会话保留缩略图及处理参数。导出时重新读取源文件，在高分辨率图像上使用预览确认过的几何参数。原始照片的细节决定实际清晰度。
- 原生数字 PDF 的文字及矢量默认保留，扫描型 PDF 逐页增强。导出为新文档时，表单和注释保留可见外观，不迁移交互状态与原数字签名。
- 可为合并 PDF 指定体积上限。软件先生成并测量实际文件，再调整 JPEG 品质与输出采样密度；达到 150 DPI、品质 65 的下限仍然超限时，会提示修改上限或拆分材料。

## Word 与 PDF 互转

在“更多”中选择相应转换工具。单独拖入 DOC 或 DOCX 可直接进入 Word 转 PDF。混合拖入 Word、图片及 PDF 时，轻扫先在本机把 Word 排版为临时 PDF，再按导入顺序合并。Word 排版需要本机的桌面版 Microsoft Word 或 LibreOffice Writer。

- **Word 转 PDF**按原文档版式转换，使用本机桌面版 Microsoft Word，或已安装的 LibreOffice Writer。DOCX 中外部链接的模板或图片需要先嵌入副本。
- **PDF 转 Word**无需安装 Word。需要每张扫描件完整占一页时，选择“保留页面外观”。横页和竖页按各自方向排版，纸张尺寸超出 Word 上限时，纸张与图片一起按比例缩至 297 mm 长边。普通的单张满版 JPEG 扫描页直接嵌入原图。
- 选择“可编辑文字”可重建文字页的段落与表格。图文混排页按 PDF 的可见图像区域放置配图。含侧转文字的复杂页面保留外观，并在文末附可编辑原文。扫描页的中英文 OCR 文字也按源页码附在文末，方便对照校正。

## 本地文件

图像处理和文字识别使用随包模型。源文件只读，导出重名先确认。预览缓存在会话结束时清理，导出文件经暂存后提交。加密或损坏文件会提示；单幅输入上限为 5500 万像素，单边最多 32000 像素。程序无法还原镜头没有拍到的内容，也不会重绘签名、公章或文字。

## 源码运行和重新打包

构建环境使用 Windows x64 和 Python 3.12。以下命令在源码目录的 PowerShell 中运行。首次安装构建依赖需要访问软件包仓库。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\build.ps1 -Python .\.venv\Scripts\python.exe
```

默认构建结果在 `dist/LightScan/`。构建脚本还会在 `dist/` 生成便携 ZIP 和源码 ZIP。便携包内含对应源码包和许可文件。依赖固定在 `requirements.txt`。桌面控件使用 PySide6-Essentials，图像处理使用 opencv-python-headless，两者分别提供所需 Qt Widgets 模块和 OpenCV 算法。图形显示统一由 Qt 负责。

要生成中文安装程序，先运行上述构建，再用 Inno Setup 6.7.3 的 `ISCC.exe installer\LightScan.iss` 编译。安装器中文语言文件来自 [Inno Setup 上游项目](https://github.com/jrsoftware/issrc/blob/main/Files/Languages/ChineseSimplified.isl)。

| 模块 | 职责 |
| --- | --- |
| `main.py`、`ui/` | 桌面入口、任务调度、设置、导出对话框、交互预览与裁剪 |
| `core/sources.py`、`core/model.py` | 文件检查、PDF 分类、文档状态、物理页面布局 |
| `core/geometry.py`、`core/table_geometry.py`、`core/enhance.py` | 纸边检测、方向与透视矫正、表格线校正、纸面和照片增强、色彩保护 |
| `core/jobs.py`、`core/cache.py` | 后台任务、暂停取消、预览缓存与会话清理 |
| `core/export.py` | 高分辨率排版、矢量嵌入、压缩搜索和文件提交 |
| `core/corners.py`、`core/conversion.py` | 四角模型与逐边验证、Word 排版引擎、PDF 版面重建及离线 OCR |
| `assets/`、`LightScan.spec`、`build.ps1` | 本地方向模型、图标、样式与 Windows 打包 |
| `tests/` | 扫描质量、PDF 保真、排版、体积上限及文件保护回归测试 |

## 许可与来源

四角预测使用 DocAligner 的 LCNet100 热图模型，由 ONNX Runtime CPU 本地执行。随包权重 SHA-256 为 `f4117b786e3a18470f3865c93f3c2bd69d9b998edd60f385574a5c665e79594e`。[DocAligner 项目与 Apache 2.0 许可](https://github.com/DocsaidLab/DocAligner)

纸面网格使用本机 UVDoc 推理。轻扫从 PaddlePaddle 发布的 ONNX 文件（SHA-256 为 54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6）保留至网格输出 p2o.pd_op.add.41.0，对照实际可见纸边后，在原始分辨率上重采样。修改版 assets/page-grid.onnx 的 SHA-256 为 a3b1cbf9ca5216c39cd53cb63af8fbe91414e74d0f0adb1a6f1ba38f56979ae6，许可见 assets/LICENSE-PaddleOCR.txt。[PaddlePaddle 模型](https://huggingface.co/PaddlePaddle/UVDoc_onnx) · [UVDoc 研究项目](https://github.com/tanguymagne/UVDoc)

纸边出框时，轻扫根据可见的纸张轮廓和桌面边界补充判断。表格微弯校正通过 OpenCV 定位连续横竖线，用这些线估算坐标映射，再对原图像素重采样。[OpenCV 几何变换](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)

OCR 使用 MuPDF 的 Tesseract 支持及 Tesseract fast 的 `chi_sim`、`eng` 权重，随包附 Apache 2.0 许可。Word 版面重建使用 pdf2docx 和 python-docx。[OCR 权重来源](https://github.com/tesseract-ocr/tessdata_fast/tree/87416418657359cb625c412a48b6e1d6d41c29bd) · [pdf2docx](https://github.com/ArtifexSoftware/pdf2docx) · [python-docx](https://github.com/python-openxml/python-docx)

本版 LightScan 源码以 GNU AGPL v3 发布，见 `LICENSE.txt`。第三方库及模型使用各自许可，便携包中的 `_internal/licenses` 收录依赖分发物的许可文件。PyMuPDF 提供 PDF 处理，Qt / PySide6 提供界面。相关上游项目为 [PyMuPDF](https://github.com/pymupdf/PyMuPDF)、[Qt for Python](https://code.qt.io/cgit/pyside/pyside-setup.git/)、[OpenCV](https://github.com/opencv/opencv)、[NumPy](https://github.com/numpy/numpy)、[Pillow](https://github.com/python-pillow/Pillow)、[psutil](https://github.com/giampaolo/psutil) 和 [PyInstaller](https://github.com/pyinstaller/pyinstaller)。

`assets/orientation.onnx` 是 PaddlePaddle 发布的 PP-LCNet_x1_0_doc_ori ONNX 权重，Apache License 2.0，见 `assets/LICENSE-PaddleOCR.txt`。随包权重固定在提交 `7330ab7039123e46af2dc03154b9969aa412c61d`，SHA-256 为 `af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92`。模型仅输出四个方向的分数。[模型来源](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/tree/7330ab7039123e46af2dc03154b9969aa412c61d)

