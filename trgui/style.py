"""Colours and the Qt style sheet (the prototype's look: light grey canvas, white panels, one blue accent)."""

ACCENT = '#326bba'
ACCENT_DARK = '#26518f'
ACCENT_TINT = '#e8effa'
TEXT = '#1c2430'
TEXT_2 = '#4f5966'
TEXT_3 = '#8a93a0'
LINE = '#e2e5ea'
CANVAS = '#f3f4f6'
FIELD = '#f1f3f5'
GOOD = '#1f7a45'
WARN = '#855300'
WARN_TINT = '#fbf1df'
BAD = '#b3263a'
BAD_TINT = '#fbeef0'

# curve colours for pinned wavelengths / delays (distinct, print-safe)
PIN_COLORS = ['#326bba', '#d9822b', '#2e9e6b', '#b3263a', '#7c5cc4', '#0f8b8d', '#8a6d3b', '#c2185b']

FONT = 'Microsoft YaHei UI'

from pathlib import Path as _P
ICONS = (_P(__file__).parent / 'icons').as_posix()

QSS = f"""
* {{ font-family: '{FONT}'; font-size: 9pt; color: {TEXT}; }}
QMainWindow, #canvas {{ background: {CANVAS}; }}
#topbar {{ background: #ffffff; border-bottom: 1px solid {LINE}; }}
#sidebar, #rightpanel {{ background: #ffffff; }}
#sidebar {{ border-right: 1px solid {LINE}; }}
#sidebarHeader {{ background: #f0f4fa; border: 1px solid #e2eaf5; border-radius: 6px; min-height: 32px; }}
#sidebarPane[divider="true"] {{ border-top: 1px solid {LINE}; }}
#chainTree::item {{ border-radius: 0px; }}
#sidebarMark {{ background: {ACCENT}; border-radius: 1px; }}
#sidebarTitle {{ font-size: 10pt; font-weight: 700; color: #233b5b; }}
#sidebarHint {{ color: #64748b; font-size: 8.5pt; padding: 1px 3px; }}
#sidebarHeader QToolButton {{ color: {ACCENT_DARK}; padding: 3px 8px; font-size: 8.5pt; }}
#sidebarHeader QToolButton:hover {{ background: #dfe9f8; }}
#sidebarHeader QToolButton:disabled {{ color: {TEXT_3}; }}
#sidebarHeader QToolButton::menu-indicator {{ image: none; width: 0; }}
QTreeWidget#dataTree {{ show-decoration-selected: 1; }}
QTreeWidget#dataTree::item {{ border-radius: 0; }}
QTreeWidget#dataTree::branch {{ background: transparent; border: 0; }}
QTreeWidget#dataTree::item:hover, QTreeWidget#dataTree::branch:hover {{ background: #f3f5f8; }}
QTreeWidget#dataTree::item:selected, QTreeWidget#dataTree::branch:selected {{ background: {ACCENT_TINT}; }}
QTreeWidget#dataTree::branch:has-children:closed {{ image: url({ICONS}/right.svg); }}
QTreeWidget#dataTree::branch:has-children:open {{ image: url({ICONS}/down-branch.svg); }}
#rightpanel {{ border-left: 1px solid {LINE}; }}
#panelfoot {{ border-top: 1px solid {LINE}; background: #ffffff; }}
#card {{ background: #ffffff; border: 1px solid {LINE}; border-radius: 8px; }}
#cardhead {{ background: transparent; }}
#title {{ font-size: 11pt; font-weight: 600; }}
#sec {{ font-size: 8.5pt; font-weight: 600; color: {TEXT_2}; }}
#lbl, #hint {{ font-size: 8.5pt; color: {TEXT_2}; }}
#quiet {{ font-size: 8.5pt; color: {TEXT_3}; }}
#mono {{ font-family: Consolas; font-size: 8.5pt; color: {ACCENT_DARK}; }}
#warn {{ font-size: 8.5pt; color: {WARN}; background: {WARN_TINT}; border-radius: 5px; padding: 6px 8px; }}
#bad {{ font-size: 8.5pt; color: {BAD}; background: {BAD_TINT}; border-radius: 5px; padding: 6px 8px; }}
#good {{ font-size: 8.5pt; color: {GOOD}; }}
#badge {{ font-size: 8pt; font-weight: 600; color: {WARN}; background: {WARN_TINT}; border: 1px solid #efd9b0; border-radius: 5px; padding: 2px 7px; }}
#chipTpl {{ font-size: 8.5pt; color: #4f5966; background: #f6f8fb; border: 1px solid #e2e5ea; border-radius: 5px; padding: 2px 8px; }}
#hr {{ background: {LINE}; max-height: 1px; min-height: 1px; }}

QPushButton {{ background: #ffffff; border: 1px solid #d5d9e0; border-radius: 5px; padding: 4px 12px; min-height: 18px; }}
QPushButton:hover {{ background: #f6f7f9; }}
QPushButton:disabled {{ color: {TEXT_3}; background: #fafafa; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: #ffffff; font-weight: 600; }}
QPushButton#primary:hover {{ background: {ACCENT_DARK}; }}
QPushButton#primary:disabled {{ background: #9db5d8; border-color: #9db5d8; color: #ffffff; }}
QPushButton#small {{ padding: 1px 8px; font-size: 8.5pt; min-height: 14px; }}
QPushButton#link {{ border: 0; background: transparent; color: {ACCENT}; padding: 0; }}
QToolButton {{ border: 1px solid transparent; border-radius: 5px; padding: 2px 6px; background: transparent; }}
QToolButton:hover {{ background: {FIELD}; }}

#seg {{ background: #eceef1; border-radius: 6px; }}
#seg QPushButton {{ border: 0; background: transparent; color: {TEXT_2}; padding: 3px 8px; border-radius: 5px; font-size: 8.5pt; }}
#seg QPushButton:checked {{ background: #ffffff; color: {TEXT}; font-weight: 600; }}
#seg QPushButton:disabled {{ color: #b7bcc4; }}

#tabs QPushButton {{ border: 0; border-radius: 0; background: transparent; color: {TEXT_2}; padding: 8px 14px;
                     font-size: 10pt; border-bottom: 2px solid transparent; }}
#tabs QPushButton:checked {{ color: {ACCENT_DARK}; font-weight: 600; border-bottom: 2px solid {ACCENT}; }}
#tabs QPushButton:disabled {{ color: #b7bcc4; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: #fafbfd; border: 1px solid #d5dce6; border-radius: 5px;
                                                 padding: 3px 6px; min-height: 18px; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: #9cacc1; }}
QSpinBox QLineEdit, QDoubleSpinBox QLineEdit {{ border: 0; background: transparent; padding: 0; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; background: #ffffff; }}
QLineEdit:disabled {{ color: {TEXT_3}; }}
QLineEdit[invalid="true"] {{ border-color: {BAD}; background: {BAD_TINT}; }}
QComboBox QAbstractItemView {{ background: #ffffff; selection-background-color: {ACCENT_TINT}; selection-color: {TEXT}; }}

QTreeWidget, QListWidget, QTableWidget {{ background: #ffffff; border: 0; outline: 0; }}
QTreeWidget::item, QListWidget::item {{ padding: 3px 2px; border-radius: 4px; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {ACCENT_TINT}; color: {TEXT}; }}
QTableWidget {{ gridline-color: {LINE}; }}
QTableWidget::item:selected {{ background: {ACCENT_TINT}; color: {TEXT}; }}
QHeaderView::section {{ background: #f6f7f9; color: {TEXT_2}; font-weight: 600; font-size: 8.5pt; border: 0;
                        border-bottom: 1px solid {LINE}; padding: 4px 6px; }}
QScrollArea {{ border: 0; background: transparent; }}
QToolButton#iconButton {{ border: 1px solid transparent; border-radius: 6px; padding: 0; background: transparent; }}
QToolButton#iconButton:hover {{ background: #eef1f5; }}
QToolButton#iconButton:checked {{ background: {ACCENT_TINT}; border-color: #d3e1f6; }}
QToolButton#iconButton:checked:hover {{ background: #dde8f8; }}
QToolButton#iconButton::menu-indicator {{ image: none; width: 0; }}
QScrollBar {{ background: transparent; border: 0; margin: 0; }}
QScrollBar:vertical {{ width: 9px; }}
QScrollBar:horizontal {{ height: 9px; }}
QScrollBar::handle {{ background: #c3ceda; border-radius: 3px; margin: 1px; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::handle:hover {{ background: #889bb3; }}
QScrollBar::handle:pressed {{ background: #587aa8; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover, QSplitter::handle:pressed {{ background: #adc8ed; }}
QSplitter::handle:vertical {{ height: 6px; image: none; }}
QStatusBar {{ background: #ffffff; border-top: 1px solid {LINE}; }}
QStatusBar QLabel {{ color: {TEXT_2}; font-size: 8.5pt; }}
QPlainTextEdit {{ background: #f6f7f9; border: 0; border-radius: 5px; font-family: Consolas; font-size: 8.5pt; }}
QMenu {{ background: #ffffff; border: 1px solid {LINE}; }}
QMenu::item {{ padding: 4px 18px; }}
QMenu::item:selected {{ background: {ACCENT_TINT}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator, QTreeView::indicator, QTableView::indicator {{ width: 14px; height: 14px; border: 1px solid #b7bcc4;
                                                                    border-radius: 3px; background: #ffffff; }}
QCheckBox::indicator:checked, QTreeView::indicator:checked, QTableView::indicator:checked {{
    background: {ACCENT}; border-color: {ACCENT}; image: url({ICONS}/check.svg); }}
QCheckBox::indicator:disabled, QTreeView::indicator:disabled {{ background: #eceef1; border-color: #d5d9e0; }}
QCheckBox::indicator:checked:disabled {{ background: #9db5d8; border-color: #9db5d8; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; width: 16px; border: 0; background: transparent; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{ background: #e3e6ea; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({ICONS}/up.svg); width: 9px; height: 6px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({ICONS}/down.svg); width: 9px; height: 6px; }}
QComboBox::drop-down {{ border: 0; width: 18px; }}
QComboBox::down-arrow {{ image: url({ICONS}/down.svg); width: 9px; height: 6px; }}
"""
