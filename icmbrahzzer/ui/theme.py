"""Light, workbench-style theme (panels with tab-like title bars)."""

ACCENT = "#2f6fb5"
FELT = "#3f9a1a"
FELT_RIM = "#c8c8c8"

STYLESHEET = f"""
QMainWindow, QWidget {{
    background: #f3f3f3;
    color: #1e1e1e;
    font-size: 9pt;
}}
QMainWindow::separator {{ background: #d6d6d6; width: 4px; height: 4px; }}
QDockWidget {{
    titlebar-close-icon: none;
    font-weight: normal;
}}
QDockWidget::title {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #fafafa, stop:1 #e9e9e9);
    border: 1px solid #c9c9c9;
    border-bottom: 2px solid {ACCENT};
    padding: 4px 6px;
    text-align: left;
}}
QTabBar::tab {{
    background: #e6e6e6;
    border: 1px solid #c9c9c9;
    border-bottom: none;
    padding: 4px 10px;
    margin-right: 1px;
}}
QTabBar::tab:selected {{ background: #ffffff; border-top: 2px solid {ACCENT}; }}
QTableWidget, QTableView, QPlainTextEdit, QTextBrowser {{
    background: #ffffff;
    border: 1px solid #c9c9c9;
    gridline-color: #e1e1e1;
    selection-background-color: #cfe2f7;
    selection-color: #000000;
}}
QHeaderView::section {{
    background: #f0f0f0;
    border: none;
    border-right: 1px solid #d6d6d6;
    border-bottom: 1px solid #d6d6d6;
    padding: 3px 5px;
    font-weight: normal;
}}
QGroupBox {{
    border: 1px solid #cfcfcf;
    border-radius: 3px;
    margin-top: 14px;
    padding-top: 6px;
    background: #f8f8f8;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {ACCENT}; font-weight: bold; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: #ffffff;
    border: 1px solid #bdbdbd;
    border-radius: 2px;
    padding: 2px 4px;
    min-height: 18px;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {ACCENT}; }}
QPushButton {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #e8e8e8);
    border: 1px solid #b5b5b5;
    border-radius: 3px;
    padding: 4px 12px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #dcdcdc; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border-color: #245a94; font-weight: bold; }}
QToolBar {{ background: #ececec; border-bottom: 1px solid #d0d0d0; spacing: 6px; padding: 2px; }}
QStatusBar {{ background: #ececec; border-top: 1px solid #d0d0d0; }}
QLabel#hint {{ color: #666666; }}
QLabel#summary {{ color: #333333; }}
QProgressBar {{ border: 1px solid #bdbdbd; border-radius: 2px; background: white; text-align: center; max-height: 14px; }}
QProgressBar::chunk {{ background: {ACCENT}; }}
"""
