"""Palette and layout styling for the desktop test workspace."""

STYLE = """
QWidget { color: #1c2d3b; }
QMainWindow, QWidget#workspace { background: #edf2f5; }
QFrame#topBar, QFrame#sidebar, QFrame#metric, QFrame#previewPanel {
    background: #ffffff;
}
QFrame#topBar { border-bottom: 1px solid #d7e1e8; }
QFrame#metric, QFrame#previewPanel { border: 1px solid #d7e1e8; border-radius: 8px; }
QFrame#divider { background: #dde5eb; }
QLabel#appTitle { color: #143746; font-size: 22px; font-weight: 700; }
QLabel#fileTitle { color: #203748; font-size: 19px; font-weight: 650; }
QLabel#sectionTitle { color: #243d4e; font-size: 14px; font-weight: 650; }
QLabel#muted { color: #516778; }
QLabel#countValue { color: #086c58; font-size: 23px; font-weight: 700; }
QLabel#metricValue { color: #243d4e; font-size: 16px; font-weight: 600; }
QPushButton, QComboBox, QSpinBox {
    background: #ffffff; color: #243d4e; border: 1px solid #cbd8e1;
    border-radius: 6px; min-height: 25px; padding: 3px 8px;
}
QPushButton:hover, QComboBox:hover, QSpinBox:hover { background: #f1f7fa; border-color: #91acbc; }
QPushButton:focus, QComboBox:focus, QSpinBox:focus { border-color: #0b7c68; }
QPushButton:pressed, QPushButton:checked { background: #e3eeef; }
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled {
    background: #f2f5f7; color: #82929e; border-color: #dce4ea;
}
QPushButton[role="primary"] { background: #087360; color: #ffffff; border-color: #087360; font-weight: 650; }
QPushButton[role="primary"]:hover { background: #096550; border-color: #096550; }
QPushButton[role="primary"]:disabled { background: #e7f0ed; color: #758b83; border-color: #dbe7e2; }
QPushButton[role="text"] { background: transparent; border: 1px solid transparent; padding: 1px 3px; }
QPushButton[role="text"]:hover { background: #eaf1f4; }
QComboBox { padding-right: 18px; }
QComboBox QAbstractItemView { background: #ffffff; color: #243d4e; selection-background-color: #d9eee9; selection-color: #174636; }
QCheckBox { spacing: 6px; }
QCheckBox:disabled { color: #8695a0; }
QTableWidget {
    background: #ffffff; alternate-background-color: #f7f9fb; border: 1px solid #d7e1e8;
    border-radius: 6px; selection-background-color: #d9ede9; selection-color: #173b33;
}
QHeaderView::section { background: #eef4f7; color: #3a5264; padding: 5px 7px; border: 0; border-bottom: 1px solid #d7e1e8; }
QTableWidget::item { padding: 0 6px; }
QProgressBar { background: #e1e9ee; border: 0; border-radius: 2px; }
QProgressBar::chunk { background: #0c886f; border-radius: 2px; }
QGraphicsView#imageView { border: 0; background: #17232d; }
QPlainTextEdit#diagnostics { background: #ffffff; border: 1px solid #d7e1e8; border-radius: 6px; padding: 5px; }
QSplitter::handle { background: transparent; width: 7px; }
QSplitter::handle:hover { background: #b8cbd6; }
QStatusBar { background: #f7f9fb; color: #455f70; border-top: 1px solid #d7e1e8; }
QStatusBar::item { border: none; }
"""
