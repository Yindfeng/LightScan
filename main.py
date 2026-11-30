from pathlib import Path
import sys

ASSETS = Path(__file__).resolve().parent/"assets"


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--conversion-worker":
        from core.conversion import worker
        return worker(*sys.argv[2:])
    from PySide6.QtGui import QFont, QIcon
    from PySide6.QtWidgets import QApplication
    from ui.window import Window
    app = QApplication(sys.argv)
    app.setApplicationName("轻扫 LightScan")
    app.setOrganizationName("LightScan")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setWindowIcon(QIcon(str(ASSETS/"LightScan.ico")))
    app.setStyleSheet((ASSETS/"workbench.qss").read_text(encoding="utf8"))
    window = Window()
    window.show()
    if sys.argv[1:]:
        window.start_import(sys.argv[1:])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

