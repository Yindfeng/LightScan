"""User-facing errors without document data or environment paths."""
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import pymupdf as pdf
from PIL import UnidentifiedImageError, Image


class DocumentError(ValueError):
    pass


def describe_error(exc, stage):
    if isinstance(exc, DocumentError):
        return str(exc)
    win = getattr(exc, "winerror", None)
    code = win or getattr(exc, "errno", None)
    detail = f"{type(exc).__name__}" + (f" {code}" if code is not None else "")
    if isinstance(exc, (MemoryError, Image.DecompressionBombError)):
        hint = "内存或图像尺寸超出处理范围，请降低分辨率或分批处理。"
    elif isinstance(exc, FileNotFoundError):
        hint = "找不到文件或目录。请确认文件已下载到本机，或重新选择文件夹。"
    elif isinstance(exc, PermissionError) or win in (32, 33):
        hint = "文件正被占用或目录无读写权限。请关闭占用文件的程序，或选择有权限的本机目录。"
    elif win == 112 or getattr(exc, "errno", None) == 28:
        hint = "磁盘空间不足。请检查临时目录和保存位置的可用空间。"
    elif isinstance(exc, UnidentifiedImageError):
        hint = "图片解码器无法识别文件内容。请确认实际格式与扩展名一致。"
    elif isinstance(exc, (BadZipFile, ParseError, pdf.FileDataError)):
        hint = "无法解析文档内容。请用原应用打开并另存为一份副本。"
    elif isinstance(exc, ImportError):
        hint = "程序组件不可用，请使用完整安装包修复。"
    elif type(exc).__name__ == "com_error":
        hint = "本机 Office 未完成排版。请检查 Word 能否打开文件，以及是否有待处理的 Office 提示。"
        detail += f" HRESULT {getattr(exc, 'hresult', 0) & 0xffffffff:08X}"
    else:
        hint = "请核对源文件和保存位置。如需反馈，请附上下方阶段和错误类型。"
    return f"{stage}失败：{hint}（{detail}）"
