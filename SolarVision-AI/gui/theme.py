"""Agisoft Metashape Professional & ArcGIS Pro inspired dark GIS QSS theme."""

DARK_GIS_QSS = """
QMainWindow, QDialog {
    background-color: #1E222A;
    color: #E2E8F0;
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 9.5pt;
}
QTabWidget::pane {
    border: 1px solid #334155;
    background-color: #252A34;
}
QTabBar::tab {
    background-color: #1E222A;
    color: #94A3B8;
    padding: 6px 14px;
    border: 1px solid #2D3340;
    border-bottom: none;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #2D3545;
    color: #F8FAFC;
    border-top: 2px solid #38BDF8;
    font-weight: 600;
}
QDockWidget {
    color: #E2E8F0;
    titlebar-close-icon: none;
    font-weight: 600;
}
QDockWidget::title {
    background-color: #171A21;
    padding: 6px 8px;
    border-bottom: 1px solid #334155;
}
QToolButton, QPushButton {
    background-color: #2B3240;
    color: #E2E8F0;
    border: 1px solid #3E485B;
    border-radius: 3px;
    padding: 5px 10px;
}
QToolButton:hover, QPushButton:hover {
    background-color: #364154;
    border-color: #38BDF8;
}
QToolButton:pressed, QPushButton:pressed {
    background-color: #0284C7;
    color: #FFFFFF;
}
QTreeWidget, QListWidget, QTableWidget, QTextEdit, QPlainTextEdit {
    background-color: #161920;
    color: #E2E8F0;
    border: 1px solid #2F3747;
    alternate-background-color: #1C212B;
    selection-background-color: #0369A1;
}
QHeaderView::section {
    background-color: #252A34;
    color: #CBD5E1;
    padding: 4px 6px;
    border: 1px solid #334155;
    font-weight: 600;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #161920;
    color: #F1F5F9;
    border: 1px solid #3E485B;
    border-radius: 3px;
    padding: 4px 6px;
}
QStatusBar {
    background-color: #14171D;
    color: #94A3B8;
    border-top: 1px solid #334155;
}
QProgressBar {
    border: 1px solid #334155;
    background-color: #161920;
    text-align: center;
    color: #F8FAFC;
    border-radius: 3px;
}
QProgressBar::chunk {
    background-color: #0EA5E9;
}
"""
