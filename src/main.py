"""
TAGEye2025主程序
启动图形界面并初始化控制器
"""

import sys
import os
import json
from pathlib import Path

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtCore import QFile, QIODevice
from PySide6.QtUiTools import QUiLoader

from src.ui_controllers.main_window_controller import MainWindowController


def load_config(config_path):
    """
    加载配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        return config
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        return {}


def main():
    """主函数"""
    # 创建应用程序
    app = QApplication(sys.argv)
    app.setApplicationName("TAGEye2025")

    # 加载配置文件
    config_path = os.path.join(root_dir, "config", "app_config.json")
    config = load_config(config_path)

    # 确保资源目录存在
    os.makedirs(os.path.join(root_dir, "resources", "data"), exist_ok=True)

    # 加载UI文件
    ui_path = os.path.join(root_dir, "ui", "main_window.ui")
    ui_file = QFile(ui_path)
    if not ui_file.open(QIODevice.ReadOnly):
        print(f"无法加载UI文件: {ui_path}")
        return -1

    # 创建窗口
    loader = QUiLoader()
    window = loader.load(ui_file)
    ui_file.close()

    # 初始化控制器
    controller = MainWindowController(window, config)

    # 连接应用程序退出信号
    app.aboutToQuit.connect(controller.close_application)

    # 显示窗口
    window.show()

    # 运行应用程序
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
