<div align="center">
  <img src="docs/images/mascot.png" width="148" alt="LightScan 的卡通标识：一只抱着纸页的青绿色小风精灵，带着暖黄色点缀" />
  <h1>LightScan</h1>
  <p><strong>把拍下来的纸张，整理成方便保存和分享的扫描文档。</strong></p>
  <p>Windows 桌面工具 · 本机处理 · 保留原文件</p>
  <p>
    <a href="https://github.com/Yindfeng/LightScan/releases/latest"><strong>下载 Windows 版</strong></a>
    &nbsp; · &nbsp;
    <a href="#三步完成一份文档">三步上手</a>
    &nbsp; · &nbsp;
    <a href="docs/video.md">30 秒演示</a>
    &nbsp; · &nbsp;
    <a href="docs/guide.md">使用指南</a>
    &nbsp; · &nbsp;
    <a href="https://github.com/Yindfeng/LightScan/issues">问题反馈</a>
  </p>
</div>

---

手机拍下来的笔记、表格和纸质资料，常常有些歪、底色不均，还散落在不同文件里。LightScan 帮你检查纸边、校正角度、改善纸面明暗，再按顺序保存为 PDF 或图片。

**拖进来，检查一下，再保存。** 不需要先学会复杂的修图操作。

<p align="center">
  <img src="docs/images/workspace.png" width="1000" alt="LightScan 真实软件界面：左侧排列页面，中间查看扫描结果，上方可切换原图、编辑和导出 PDF" />
</p>

<p align="center"><sub>软件真实界面。页面内容为专门编写的虚构操作示例，不代表实拍照片的增强效果。</sub></p>

## 30 秒了解 LightScan

[![播放 LightScan 30 秒介绍视频：导入、对齐、旋转、排序与 PDF 导出](docs/images/intro-video.png)](https://github.com/Yindfeng/LightScan/releases/download/v1.5.2/LightScan-1.5.2-intro-30s.mp4)

**[观看 / 下载视频（MP4）](https://github.com/Yindfeng/LightScan/releases/download/v1.5.2/LightScan-1.5.2-intro-30s.mp4)** · 30 秒 · 1080p · 纯音乐，无配音。[画面与音乐说明](docs/video.md)

## 这些时候，用得上 LightScan

| 你想做什么 | LightScan 可以帮你 |
| --- | --- |
| 把拍歪的纸张摆正 | 自动识别纸边、校正角度；不放心时，可以自己拖动四角 |
| 整理一叠笔记、清单或表格 | 一次导入多张图片或整个文件夹，调整页序后合成一份 PDF |
| 让纸面更便于阅读 | 调整光照与底色，保留彩笔和印章的颜色；处理后可对照原图检查 |
| 把横着或倒着的页面转过来 | 旋转一页或多页，支持撤销和重做 |
| 提交文件时遇到大小限制 | 设置合并 PDF 的体积上限，在清晰度和文件大小之间选择 |
| 临时需要 Word / PDF 互转 | 在“更多”中打开转换工具，按需要保存页面外观或提取可编辑文字 |

## 下载与安装

**[打开下载页面 →](https://github.com/Yindfeng/LightScan/releases/latest)**

在页面下方的 **Assets（下载附件）** 中，选择适合你的文件。当前提供 Windows x64 版本。

| 选择 | 下载哪个文件 | 怎么打开 |
| --- | --- | --- |
| **安装版 · 推荐大多数人使用** | 名称以 `Windows-x64-Setup.exe` 结尾 | 双击安装，之后从桌面快捷方式或开始菜单打开 |
| **便携版 · 不想安装时使用** | 名称以 `Windows-x64.zip` 结尾 | 完整解压，再双击文件夹内的 `LightScan.exe` |
| 源码包 · 用于开发和重新构建 | 名称以 `source.zip` 结尾 | 按[构建说明](docs/development.md)准备环境；普通使用无需下载 |

便携版的 `LightScan.exe` 与 `_internal` 文件夹需要放在一起，无需执行卸载。安装版可在 Windows 的“已安装的应用”中卸载。

## 三步完成一份文档

| ① 拖入文件 | ② 检查页面 | ③ 保存结果 |
| :--- | :--- | :--- |
| 把照片、PDF 或文件夹拖进窗口，也可以点击“导入文件”。 | 对照原图检查纸边、文字和批注；需要时调整裁剪、方向与页序。 | 点击“导出 PDF”，选好文件名和位置；也可以改为逐页 PDF、JPG 或 PNG。 |

支持 JPG、PNG、WEBP、BMP、TIFF 等常见图片格式。默认导出为一份 A4、300 DPI 的合并 PDF；日常使用可以先保留默认设置。

> **看到“待检查”时，先核对纸边与阅读方向。** 这表示自动判断需要你确认。裁切不可靠时，软件会尽量保留更多内容；你可以在“编辑”中调整四角或旋转页面。

### 保存时，按你的用途选择

<p align="center">
  <img src="docs/images/export.png" width="480" alt="真实导出对话框：可设置文件名、位置、合并 PDF 格式，并展开纸张、方向、分辨率、图片品质及文件体积上限" />
</p>

- **想归档或分享：** 选择“合并 PDF”，多页资料放进一个文件。
- **只需要图片：** 选择 JPG；希望无损保存处理结果时，选择 PNG。
- **文件有大小要求：** 展开“导出选项”，填写“文件上限”。过小的上限会损失细节，无法满足时软件会提示。

## 常见问题

### 处理时需要联网吗？会上传我的文件吗？

扫描、图像处理和文字识别在本机完成，使用随包提供的模型，不需要把文档上传到服务器。

### 会改动原来的照片或 PDF 吗？

源文件只读，结果另存为新文件。清空软件里的页面列表不会删除原文件；导出遇到同名文件时会先确认。

### 模糊的照片，也能变清楚吗？

LightScan 可以调整角度、纸面明暗和文字显示，但无法补回拍摄时已经丢失的细节，也不会重新生成文字、签名或印章。拍摄时尽量对焦准确、光线均匀，并让纸张完整入镜。

严重模糊、强反光、书脊遮挡、很淡的笔迹或复杂照片区域，仍然需要人工检查。**更黑、更锐，不一定更清楚。**

### Word 和 PDF 互转需要装 Word 吗？

**Word 转 PDF** 需要电脑上安装桌面版 Microsoft Word 或 LibreOffice Writer。**PDF 转 Word** 不需要安装 Word；可以保留页面外观，也可以尝试提取可编辑文字。扫描页的文字识别可能有误，需要对照原页校正，复杂排版不保证完整还原。

### 能在手机或 Mac 上用吗？

当前提供的是 Windows x64 桌面程序，暂无手机或 macOS 安装包。

## 进一步了解

- [使用指南](docs/guide.md)：裁剪、旋转、排序、文件格式、快捷键与使用限制。
- [源码运行与构建](docs/development.md)：开发环境、模型资源和打包步骤。
- [许可与来源](docs/credits.md)：开源依赖、模型来源及校验信息。
- [版本更新](https://github.com/Yindfeng/LightScan/releases)：查看每次发布的变化和下载附件。
- [反馈问题](https://github.com/Yindfeng/LightScan/issues)：说明操作步骤、使用版本和遇到的现象；示例文件请先去除私人信息。

---

<p align="center">
  轻一点整理，清楚地留存。<br />
  <sub>由 <a href="https://github.com/Yindfeng">Yindfeng</a> 制作 · <a href="LICENSE.txt">AGPL-3.0</a> 开源</sub>
</p>
