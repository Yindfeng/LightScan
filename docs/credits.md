# 许可与来源

[返回项目首页](../README.md) · [使用指南](guide.md) · [源码运行与构建](development.md)

LightScan 源码以 GNU AGPL v3 发布，见 [LICENSE.txt](../LICENSE.txt)。第三方库与模型使用各自的许可。分发包的 `_internal/licenses` 收录依赖分发物的许可文件，项目还在 [licenses/](../licenses/) 与 `assets/` 保留相关许可文本。

## 图像模型

随包模型的原始文件、压缩文件、解压后 SHA-256、大小与上游链接集中记录在 [assets/models.json](../assets/models.json)。下面说明各模型用途及来源，数值压缩验证见 [alignment-compression.json](../validation/alignment-compression.json) 与 [docres-compression.json](../validation/docres-compression.json)。

### DocAligner：纸张四角

四角预测使用 [DocsaidLab/DocAligner](https://github.com/DocsaidLab/DocAligner) 的 LCNet100 热图模型，由 ONNX Runtime CPU 在本机执行。许可为 Apache 2.0，见 [DocAligner-LICENSE.txt](../licenses/DocAligner-LICENSE.txt)。

- 随包文件：`assets/corners.onnx.gz`。
- 压缩前权重 SHA-256：`f4117b786e3a18470f3865c93f3c2bd69d9b998edd60f385574a5c665e79594e`。

### UVDoc：曲面网格

纸面网格来自 [PaddlePaddle 发布的 UVDoc ONNX 模型](https://huggingface.co/PaddlePaddle/UVDoc_onnx)，相关研究项目为 [tanguymagne/UVDoc](https://github.com/tanguymagne/UVDoc)。随包模型许可见 [LICENSE-PaddleOCR.txt](../assets/LICENSE-PaddleOCR.txt)。

LightScan 从上游 ONNX 文件保留至网格输出 `p2o.pd_op.add.41.0`。只有多条文字行或横线显示弯曲、且网格校正有明确改善时才启用曲面展平；扫描 PDF 额外固定整页边界。

- 上游 ONNX 文件 SHA-256：`54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6`。
- 压缩前裁剪模型 SHA-256：`a3b1cbf9ca5216c39cd53cb63af8fbe91414e74d0f0adb1a6f1ba38f56979ae6`。
- 随包文件：`assets/page-grid.onnx.gz`。

### PP-LCNet：阅读方向

方向模型为 PaddlePaddle 发布的 PP-LCNet_x1_0_doc_ori ONNX 权重，仅输出四个方向的分数。权重固定于提交 [`7330ab7039123e46af2dc03154b9969aa412c61d`](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/tree/7330ab7039123e46af2dc03154b9969aa412c61d)，采用 Apache 2.0 许可，见 [LICENSE-PaddleOCR.txt](../assets/LICENSE-PaddleOCR.txt)。

- 随包文件：`assets/orientation.onnx.gz`，为无损 gzip 压缩。
- 解压后 SHA-256：`af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92`。

### DocRes：纸面光照

DocRes 来自 [ZZZHANG-jx/DocRes](https://github.com/ZZZHANG-jx/DocRes)，采用 MIT 许可，见 [LICENSE-DocRes.txt](../assets/LICENSE-DocRes.txt)。架构固定在提交 `d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560`。

由于准备模型时官方下载入口不可用，使用了公开镜像在固定提交中的权重。完整来源，包括架构、官方推理代码、许可、镜像权重和上游示例的固定 URL、文件大小与 SHA-256，保留于 [validation/docres-sources.json](../validation/docres-sources.json)。镜像权重来源为 [DaVinciCode/doctra-docres-main 的固定提交](https://huggingface.co/DaVinciCode/doctra-docres-main/tree/bda6419b1ccb2a63f1f34de2adfc237986587205)。

- 原始 `docres.pkl` SHA-256：`1d6a89d754fe1e58ffd1865eab0ef3f03344798d39197b2d9a77ce4fbc8c02fd`。
- 随包文件：`assets/restoration.onnx.gz`。
- 转换仅导出 DocRes 网络，不包含 MBD 或训练状态。

LightScan 使用 DocRes 估计低频纸面光照，模型预测不直接替换文字、签名、印章或照片。重新转换流程见[构建文档](development.md#重新转换-docres)。

## OCR 与文档转换

OCR 使用 MuPDF 的 Tesseract 支持与 Tesseract fast 的 `chi_sim`、`eng` 权重，随包附 Apache 2.0 许可。权重来源固定在 [tesseract-ocr/tessdata_fast 提交 `87416418657359cb625c412a48b6e1d6d41c29bd`](https://github.com/tesseract-ocr/tessdata_fast/tree/87416418657359cb625c412a48b6e1d6d41c29bd)。

Word 版面重建使用 [pdf2docx](https://github.com/ArtifexSoftware/pdf2docx) 与 [python-docx](https://github.com/python-openxml/python-docx)。Word 转 PDF 调用用户本机安装的桌面版 Microsoft Word 或 LibreOffice Writer。

## 图像处理、界面与打包

纸边与表格线的几何检测、重采样使用 OpenCV，参考 [OpenCV 几何变换文档](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)。主要上游项目如下：

| 项目 | 用途 |
| --- | --- |
| [PyMuPDF](https://github.com/pymupdf/PyMuPDF) | PDF 读取、渲染与输出 |
| [Qt for Python / PySide6](https://code.qt.io/cgit/pyside/pyside-setup.git/) | 桌面界面与图形显示 |
| [OpenCV](https://github.com/opencv/opencv) | 图像处理与几何校正 |
| [NumPy](https://github.com/numpy/numpy) | 数组与数值计算 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 本机模型推理 |
| [Pillow](https://github.com/python-pillow/Pillow) | 图像读写 |
| [psutil](https://github.com/giampaolo/psutil) | 系统资源查询 |
| [PyInstaller](https://github.com/pyinstaller/pyinstaller) | Windows 程序打包 |
| [Inno Setup](https://github.com/jrsoftware/issrc) | Windows 安装器 |

安装器的简体中文语言文件来自 [Inno Setup 上游项目](https://github.com/jrsoftware/issrc/blob/main/Files/Languages/ChineseSimplified.isl)，相关许可见 [InnoSetup-LICENSE.txt](../installer/InnoSetup-LICENSE.txt)。
